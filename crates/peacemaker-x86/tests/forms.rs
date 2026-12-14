// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! A-form byte tests against the committed LLVM-MC receipt (design §4,
//! "Independent encoding oracle (R7)").
//!
//! `tests/fixtures/qt53-mc.json` is the receipt: the exact `llvm-mc` binary
//! (path, `--version`, SHA-256), its flags, the source revision, and one sample
//! per row: typed ordered operands, the encoding choices the sample pins, the
//! assembler line (with any `{vex3}`/`{disp32}` pin) and the expected bytes.
//!
//! The default tests consume only that JSON; no tool is needed. The ignored
//! test [`mc_receipt_regenerates_identically`] renders every sample from its
//! typed operands (the Rust [`samples`] list is the only source of truth, the
//! text is derived), runs `llvm-mc`, round-trips the bytes through
//! `llvm-mc --disassemble`, and diffs the result against the committed JSON.
//! It fails, never skips, when the tool is absent. With
//! `PM_X86_WRITE_MC_RECEIPT=1` it rewrites the JSON instead of diffing.
//!
//! MC is a byte oracle only. Choices MC cannot force (ignored `W`/`L`, ignored
//! extension bits) are *patched* samples: MC assembles the nearest forceable
//! encoding, a recorded XOR patch flips only the ignored field, and MC's
//! disassembler must still decode the patched bytes to the same typed operand
//! text, in the same order.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use peacemaker_x86::{table, Base, Choices, FormId, Inst, Map, Mem, Operand, Prefix, Reg, Width};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const SCHEMA: &str = "pm-x86-qt53-mc/1";
const SOURCE_REVISION: &str = "012a738a6c742d553c2f9ba77120a4f19f2a1626";
const INPUT_HEADER: &str = ".intel_syntax noprefix";
const MATTR: &str = "-mattr=+avx512f,+avx512vbmi,+avx2,+fma,+f16c";
const RECEIPT_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qt53-mc.json");

// ---------------------------------------------------------------------------
// Typed operand helpers.
// ---------------------------------------------------------------------------

const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;

fn x(i: u8) -> Operand {
    Operand::Reg(Reg::x(i).unwrap())
}
fn y(i: u8) -> Operand {
    Operand::Reg(Reg::y(i).unwrap())
}
fn z(i: u8) -> Operand {
    Operand::Reg(Reg::z(i).unwrap())
}
fn imm(v: u64) -> Operand {
    Operand::Imm(v)
}
fn g(i: u8) -> Base {
    Base::Gpr(i)
}
fn mem(base: Base, index: Option<u8>, scale: u8, disp: i32, bytes: u8) -> Operand {
    Operand::Mem(Mem::new(base, index, scale, disp, bytes).unwrap())
}
fn args(ops: &[Operand]) -> [Option<Operand>; 4] {
    let mut out = [None; 4];
    for (slot, op) in out.iter_mut().zip(ops) {
        *slot = Some(*op);
    }
    out
}

/// Editable view of the choices a sample may deviate on.
struct Fields {
    prefix: Prefix,
    w: bool,
    ll: u8,
    sib: bool,
    ss: u8,
    disp: Width,
    ignored: u8,
}

fn tweak(inst: &Inst, f: impl FnOnce(&mut Fields)) -> Inst {
    let c = inst.choices();
    let mut fields = Fields {
        prefix: c.prefix(),
        w: c.w(),
        ll: c.ll(),
        sib: c.sib(),
        ss: c.sib_scale_if_no_index(),
        disp: c.disp(),
        ignored: c.ignored_ext(),
    };
    f(&mut fields);
    let choices = Choices::new(
        fields.prefix,
        c.legacy(),
        fields.w,
        fields.ll,
        fields.sib,
        fields.ss,
        fields.disp,
        c.imm(),
        c.mask(),
        c.zero(),
        c.b(),
        fields.ignored,
    )
    .unwrap();
    Inst::new(table::row(inst.id()), *inst.args(), choices).unwrap()
}

/// One receipt sample, from typed data only.
struct Spec {
    id: String,
    canonical: bool,
    /// The typed instruction the sample certifies.
    inst: Inst,
    /// What the assembler is asked for (differs from `inst` only for patched
    /// samples, in fields MC cannot force).
    asm_inst: Inst,
    /// `(byte index, xor mask)` applied to MC's bytes.
    patch: Vec<(usize, u8)>,
}

#[derive(Default)]
struct Builder {
    specs: Vec<Spec>,
}

impl Builder {
    fn push(
        &mut self,
        id: String,
        canonical: bool,
        inst: Inst,
        asm_inst: Inst,
        patch: &[(usize, u8)],
    ) {
        assert!(
            !self.specs.iter().any(|s| s.id == id),
            "duplicate sample id {id}"
        );
        self.specs.push(Spec {
            id,
            canonical,
            inst,
            asm_inst,
            patch: patch.to_vec(),
        });
    }

    /// A sample with the canonical choices of `table::canonical`.
    fn canon(&mut self, tag: &str, form: FormId, ops: &[Operand]) -> Inst {
        let inst = table::canonical(form, args(ops)).unwrap();
        self.push(format!("{form:?}/{tag}"), true, inst, inst, &[]);
        inst
    }

    /// A sample whose choices differ from canonical in a way MC can force.
    fn alt(&mut self, tag: &str, form: FormId, ops: &[Operand], f: impl FnOnce(&mut Fields)) {
        let inst = tweak(&table::canonical(form, args(ops)).unwrap(), f);
        self.push(format!("{form:?}/{tag}"), false, inst, inst, &[]);
    }

    /// A sample MC cannot force: `f` edits the choices, `patch` flips the same
    /// bits in the bytes of the unedited encoding.
    fn patched(
        &mut self,
        tag: &str,
        form: FormId,
        ops: &[Operand],
        base: impl FnOnce(&mut Fields),
        edit: impl FnOnce(&mut Fields),
        patch: &[(usize, u8)],
    ) {
        let asm_inst = tweak(&table::canonical(form, args(ops)).unwrap(), base);
        let inst = tweak(&asm_inst, edit);
        self.push(format!("{form:?}/{tag}"), false, inst, asm_inst, patch);
    }
}

// ---------------------------------------------------------------------------
// The sample list.
// ---------------------------------------------------------------------------

fn samples() -> Vec<Spec> {
    use FormId::*;
    let mut b = Builder::default();
    let rip = Base::Rip;

    // The qt53 recipe's own operand shapes (design §3), canonical choices.
    b.canon(
        "qt53-ctl-rip",
        Vmovdqu64Zm,
        &[z(6), mem(rip, None, 1, 0, 64)],
    );
    b.canon(
        "qt53-ctl-rip-64",
        Vmovdqu64Zm,
        &[z(7), mem(rip, None, 1, 64, 64)],
    );
    b.canon(
        "qt53-mask-rip",
        VpbroadcastdZm,
        &[z(6), mem(rip, None, 1, 0, 4)],
    );
    b.canon(
        "qt53-mask-rdx",
        VpbroadcastdZm,
        &[z(7), mem(g(2), None, 1, 4, 4)],
    );
    for (tag, disp) in [
        ("g0j0", 4),
        ("g0j1", 12),
        ("g0j7", 60),
        ("g1j0", 72),
        ("g1j7", 128),
        ("g2j0", 140),
        ("g3j7", 264),
        ("g4j0", 276),
        ("g4j7", 332),
    ] {
        b.canon(
            &format!("qt53-row-{tag}"),
            VpmultishiftqbZZmb,
            &[z(8), z(6), mem(g(RDI), None, 1, disp, 8)],
        );
    }
    b.canon("qt53-and", VpanddZZZ, &[z(8), z(8), z(7)]);
    b.canon("qt53-cvt", Vcvtdq2psZZ, &[z(8), z(8)]);
    b.canon(
        "qt53-fma-x0",
        Vfmadd231psZZm,
        &[z(1), z(8), mem(g(RSI), None, 1, 0, 64)],
    );
    b.canon(
        "qt53-fma-x64",
        Vfmadd231psZZm,
        &[z(2), z(9), mem(g(RSI), None, 1, 64, 64)],
    );
    b.canon(
        "qt53-fma-x2496",
        Vfmadd231psZZm,
        &[z(5), z(12), mem(g(RSI), None, 1, 2496, 64)],
    );
    b.canon("qt53-extract256", Vextractf64x4YZi, &[y(9), z(1), imm(1)]);
    b.canon("qt53-zero", VpxordZZZ, &[z(1), z(1), z(1)]);
    b.canon("qt53-add256", VaddpsYYY, &[y(1), y(1), y(9)]);
    b.canon("qt53-extract128", Vextractf128XYi, &[x(9), y(1), imm(1)]);
    b.canon("qt53-add128-hi", VaddpsXXX, &[x(1), x(1), x(9)]);
    b.canon("qt53-add128", VaddpsXXX, &[x(1), x(1), x(2)]);
    b.canon("qt53-hadd", VhaddpsXXX, &[x(1), x(1), x(1)]);
    b.canon(
        "qt53-cvtph",
        Vcvtph2psXm,
        &[x(9), mem(g(RDI), None, 1, 68, 8)],
    );
    b.canon("qt53-shdup", VmovshdupXX, &[x(2), x(1)]);
    b.canon("qt53-mul", VmulssXXX, &[x(1), x(1), x(2)]);
    b.canon(
        "qt53-mul-sums",
        VmulssXXm,
        &[x(3), x(3), mem(g(RDX), None, 1, 4, 4)],
    );
    b.canon("qt53-add-ss", VaddssXXX, &[x(0), x(0), x(1)]);
    b.canon("qt53-vzeroupper", Vzeroupper, &[]);
    b.canon("qt53-ret", Ret, &[]);

    // VEX2 against `{vex3}` for the same operands, in the requested order.
    for (form, ops) in [
        (VaddpsYYY, vec![y(1), y(2), y(3)]),
        (VaddpsXXX, vec![x(1), x(2), x(3)]),
        (VhaddpsXXX, vec![x(1), x(2), x(3)]),
        (VmovshdupXX, vec![x(1), x(2)]),
        (VmulssXXX, vec![x(1), x(2), x(3)]),
        (VmulssXXm, vec![x(1), x(2), mem(g(RDX), None, 1, 16, 4)]),
        (VaddssXXX, vec![x(1), x(2), x(3)]),
        (Vzeroupper, vec![]),
    ] {
        b.canon("vex2", form, &ops);
        b.alt("vex3-pin", form, &ops, |f| f.prefix = Prefix::Vex3);
    }

    // Extended registers 7/8/15 in every VEX register position.
    let triples = [
        (7, 7, 7),
        (8, 7, 7),
        (7, 8, 7),
        (7, 7, 8),
        (8, 8, 8),
        (15, 15, 15),
        (15, 8, 7),
        (7, 15, 8),
    ];
    type Rvm = fn(u8) -> Operand;
    for (form, mk) in [
        (VaddpsYYY, y as Rvm),
        (VaddpsXXX, x as Rvm),
        (VhaddpsXXX, x as Rvm),
        (VmulssXXX, x as Rvm),
        (VaddssXXX, x as Rvm),
    ] {
        for (r, v, m) in triples {
            b.canon(&format!("r{r}-{v}-{m}"), form, &[mk(r), mk(v), mk(m)]);
        }
    }
    for (r, m) in [(7, 7), (8, 7), (7, 8), (15, 15), (8, 15)] {
        b.canon(&format!("r{r}-{m}"), VmovshdupXX, &[x(r), x(m)]);
    }
    for (xr, yr) in [(7, 7), (8, 7), (7, 15), (15, 8)] {
        b.canon(
            &format!("r{xr}-{yr}-0"),
            Vextractf128XYi,
            &[x(xr), y(yr), imm(0)],
        );
    }
    b.canon("imm255", Vextractf128XYi, &[x(1), y(2), imm(255)]);

    // EVEX registers 16/31 in reg, vvvv and rm positions (R', V', X).
    let ztriples = [
        (0, 0, 0),
        (7, 8, 15),
        (16, 17, 18),
        (31, 31, 31),
        (31, 0, 0),
        (0, 31, 0),
        (0, 0, 31),
        (8, 16, 31),
        (15, 24, 7),
        (16, 0, 0),
        (0, 16, 0),
        (0, 0, 16),
    ];
    for form in [VpanddZZZ, VpxordZZZ] {
        for (r, v, m) in ztriples {
            b.canon(&format!("r{r}-{v}-{m}"), form, &[z(r), z(v), z(m)]);
        }
    }
    for (r, m) in [
        (0, 0),
        (7, 15),
        (16, 17),
        (31, 31),
        (31, 0),
        (0, 31),
        (8, 16),
        (16, 8),
    ] {
        b.canon(&format!("r{r}-{m}"), Vcvtdq2psZZ, &[z(r), z(m)]);
    }
    for (yr, zr) in [
        (0, 0),
        (8, 8),
        (16, 16),
        (31, 31),
        (31, 0),
        (0, 31),
        (15, 16),
    ] {
        b.canon(
            &format!("r{yr}-{zr}-1"),
            Vextractf64x4YZi,
            &[y(yr), z(zr), imm(1)],
        );
    }
    b.canon("imm0", Vextractf64x4YZi, &[y(1), z(2), imm(0)]);
    b.canon("imm255", Vextractf64x4YZi, &[y(1), z(2), imm(255)]);
    for (r, v) in [(0, 0), (8, 16), (16, 8), (31, 31), (31, 0), (0, 31)] {
        b.canon(
            &format!("mem-r{r}-{v}"),
            Vfmadd231psZZm,
            &[z(r), z(v), mem(g(RSI), None, 1, 64, 64)],
        );
    }
    for r in [0, 8, 16, 31] {
        b.canon(
            &format!("mem-r{r}"),
            Vmovdqu64Zm,
            &[z(r), mem(g(RDI), None, 1, 0, 64)],
        );
        b.canon(
            &format!("mem-r{r}"),
            VpbroadcastdZm,
            &[z(r), mem(g(RDI), None, 1, 0, 4)],
        );
    }
    for (r, v) in [(0, 0), (8, 16), (16, 8), (31, 31)] {
        b.canon(
            &format!("mem-r{r}-{v}"),
            VpmultishiftqbZZmb,
            &[z(r), z(v), mem(g(RDI), None, 1, 8, 8)],
        );
    }
    // The broadcast row's register-direct sibling is a different physical form:
    // only the memory form exists in A.

    // VEX memory operands: B/X extension, map 0F38, no disp8 scaling.
    b.canon("vex-r9", Vcvtph2psXm, &[x(1), mem(g(9), None, 1, 8, 8)]);
    b.canon(
        "vex-r15-r8",
        Vcvtph2psXm,
        &[x(15), mem(g(15), Some(8), 4, 0, 8)],
    );
    b.canon(
        "vex-idx",
        VmulssXXm,
        &[x(1), x(2), mem(g(RDI), Some(9), 4, 8, 4)],
    );
    b.canon(
        "vex-base8",
        VmulssXXm,
        &[x(1), x(2), mem(g(8), None, 1, 8, 4)],
    );
    b.canon(
        "vex-base8-idx-rcx",
        VmulssXXm,
        &[x(8), x(9), mem(g(8), Some(RCX), 2, 8, 4)],
    );

    // Memory matrices. `n` is the disp8 scale (the tuple size, 1 for VEX).
    type Build = fn(Operand) -> Vec<Operand>;
    fn fma(m: Operand) -> Vec<Operand> {
        vec![z(1), z(8), m]
    }
    fn ms(m: Operand) -> Vec<Operand> {
        vec![z(8), z(6), m]
    }
    fn ss(m: Operand) -> Vec<Operand> {
        vec![x(1), x(2), m]
    }
    fn ld(m: Operand) -> Vec<Operand> {
        vec![z(6), m]
    }
    fn bc(m: Operand) -> Vec<Operand> {
        vec![z(6), m]
    }
    fn ph(m: Operand) -> Vec<Operand> {
        vec![x(1), m]
    }
    let matrices: [(FormId, Build, u8, i32, bool); 6] = [
        (Vfmadd231psZZm, fma as Build, 64, 64, true),
        (VmulssXXm, ss as Build, 4, 1, true),
        (VpmultishiftqbZZmb, ms as Build, 8, 8, true),
        (Vmovdqu64Zm, ld as Build, 64, 64, false),
        (VpbroadcastdZm, bc as Build, 4, 4, false),
        (Vcvtph2psXm, ph as Build, 8, 1, false),
    ];
    for (form, build, bytes, n, full) in matrices {
        let mm = |base: Base, idx: Option<u8>, sc: u8, d: i32| mem(base, idx, sc, d, bytes);
        let add = |b: &mut Builder, tag: String, m: Operand| {
            b.canon(&tag, form, &build(m));
        };
        // Disp8 boundaries: -128*N, +127*N, the next grid steps and off-grid.
        for (tag, d) in [
            ("d-128n", -128 * n),
            ("d127n", 127 * n),
            ("d128n", 128 * n),
            ("d-129n", -129 * n),
            ("d0", 0),
            ("d1n", n),
            ("d-1n", -n),
        ] {
            add(&mut b, format!("rsi-{tag}"), mm(g(RSI), None, 1, d));
        }
        if n > 1 {
            for (tag, d) in [
                ("off1", 1),
                ("off-1", -1),
                ("offn+1", n + 1),
                ("off-n-1", -n - 1),
            ] {
                add(&mut b, format!("rsi-{tag}"), mm(g(RSI), None, 1, d));
            }
        }
        // `{disp32}` where disp8 would fit.
        for (tag, d) in [("d0", 0), ("d1n", n), ("d-128n", -128 * n)] {
            let inst = table::canonical(form, args(&build(mm(g(RSI), None, 1, d)))).unwrap();
            let pinned = tweak(&inst, |f| f.disp = Width::B32);
            b.push(
                format!("{form:?}/rsi-{tag}-disp32pin"),
                false,
                pinned,
                pinned,
                &[],
            );
        }
        // RIP-relative: always disp32, including zero and the extremes.
        for (tag, d) in [
            ("rip0", 0),
            ("rip64", 64),
            ("rip-4096", -4096),
            ("rip-max", i32::MAX),
            ("rip-min", i32::MIN),
        ] {
            add(&mut b, tag.to_string(), mm(rip, None, 1, d));
        }
        // RBP/R13 zero displacement, RSP/R12 bases.
        for (tag, base) in [
            ("rax", RAX),
            ("rsp", RSP),
            ("rbp", RBP),
            ("r8", 8),
            ("r12", 12),
            ("r13", 13),
            ("r15", 15),
        ] {
            add(&mut b, format!("{tag}-d0"), mm(g(base), None, 1, 0));
            if full || matches!(base, RSP | RBP | 12 | 13) {
                add(&mut b, format!("{tag}-dn"), mm(g(base), None, 1, n));
            }
        }
        // SIB with an index, all four scales, extended base and index.
        for sc in [1u8, 2, 4, 8] {
            add(
                &mut b,
                format!("rdi-rcx-s{sc}"),
                mm(g(RDI), Some(RCX), sc, n * i32::from(sc)),
            );
        }
        for (tag, base, idx, sc, d) in [
            ("r8-r9-s8", 8u8, 9u8, 8u8, 2 * n),
            ("r13-r15-s4", 13, 15, 4, 0),
            ("rsp-r8-s2", RSP, 8, 2, 0),
            ("r12-rax-s1", 12, RAX, 1, n),
            ("rax-r12-s4", RAX, 12, 4, 0),
            ("rax-rbp-s2", RAX, RBP, 2, n),
            ("rbp-rax-s1", RBP, RAX, 1, 0),
            ("rsp-rbp-s8", RSP, RBP, 8, 127 * n),
            ("rdi-r15-s8-off", RDI, 15, 8, 127 * n + 1),
        ] {
            if full || tag.starts_with("r8") || tag.starts_with("r13") {
                add(&mut b, tag.to_string(), mm(g(base), Some(idx), sc, d));
            }
        }
        // No base: SIB with base=101 and a disp32; absolute and scaled index.
        for (tag, idx, sc, d) in [
            ("abs0", None, 1u8, 0),
            ("abs-64", None, 1, -64),
            ("abs4096", None, 1, 4096),
            ("nb-rcx-s4", Some(RCX), 4, 64),
            ("nb-r9-s8", Some(9), 8, 0),
            ("nb-r15-s2", Some(15), 2, -8),
        ] {
            add(&mut b, tag.to_string(), mm(Base::None, idx, sc, d));
        }
        // A redundant SIB with no index (index=100, ss recorded), not RSP/R12.
        for (tag, base, ss, d) in [
            ("sibnoidx-rbx", RBX, 0u8, 0),
            ("sibnoidx-rbx-s4", RBX, 2, n),
            ("sibnoidx-r13-s8", 13, 3, 0),
            ("sibnoidx-r9-s2", 9, 1, 3 * n),
        ] {
            if !full && ss != 0 {
                continue;
            }
            let inst = table::canonical(form, args(&build(mm(g(base), None, 1, d)))).unwrap();
            let t = tweak(&inst, |f| {
                f.sib = true;
                f.ss = ss;
            });
            b.push(format!("{form:?}/{tag}"), false, t, t, &[]);
        }
    }

    // Ignored fields MC cannot force. Each patch flips exactly the bit named,
    // and the disassembler must still print the same operands.
    // VEX3 W ignored (byte 2, bit 7).
    for (form, ops) in [
        (VaddpsYYY, vec![y(1), y(2), y(3)]),
        (VaddpsXXX, vec![x(1), x(2), x(3)]),
        (VhaddpsXXX, vec![x(1), x(2), x(3)]),
        (VmovshdupXX, vec![x(1), x(2)]),
        (VmulssXXX, vec![x(1), x(2), x(3)]),
        (VaddssXXX, vec![x(1), x(2), x(3)]),
        (VmulssXXm, vec![x(1), x(2), mem(g(RDX), None, 1, 4, 4)]),
        (Vzeroupper, vec![]),
    ] {
        b.patched(
            "vex3-w1",
            form,
            &ops,
            |f| f.prefix = Prefix::Vex3,
            |f| f.w = true,
            &[(2, 0x80)],
        );
    }
    // VEX.LIG: L set on a scalar op, VEX2 (byte 1, bit 2) and VEX3 (byte 2, bit 2).
    for form in [VmulssXXX, VaddssXXX] {
        let ops = [x(1), x(2), x(3)];
        b.patched("vex2-l1", form, &ops, |_| {}, |f| f.ll = 1, &[(1, 0x04)]);
        b.patched(
            "vex3-l1",
            form,
            &ops,
            |f| f.prefix = Prefix::Vex3,
            |f| f.ll = 1,
            &[(2, 0x04)],
        );
    }
    b.patched(
        "vex2-l1",
        VmulssXXm,
        &[x(1), x(2), mem(g(RDX), None, 1, 4, 4)],
        |_| {},
        |f| f.ll = 1,
        &[(1, 0x04)],
    );
    // VEX3 X ignored for a register-direct rm and for a SIB-less memory operand
    // (byte 1, bit 6 is the inverted X; ignored_ext bit 1).
    b.patched(
        "vex3-x-ignored-reg",
        VaddpsYYY,
        &[y(1), y(2), y(3)],
        |f| f.prefix = Prefix::Vex3,
        |f| f.ignored = 0b010,
        &[(1, 0x40)],
    );
    b.patched(
        "vex3-x-ignored-mem",
        VmulssXXm,
        &[x(1), x(2), mem(g(RDX), None, 1, 4, 4)],
        |f| f.prefix = Prefix::Vex3,
        |f| f.ignored = 0b010,
        &[(1, 0x40)],
    );
    // VEX3 B ignored for RIP-relative and for a no-base SIB (byte 1, bit 5).
    b.patched(
        "vex3-b-ignored-rip",
        VmulssXXm,
        &[x(1), x(2), mem(rip, None, 1, 64, 4)],
        |f| f.prefix = Prefix::Vex3,
        |f| f.ignored = 0b100,
        &[(1, 0x20)],
    );
    b.patched(
        "vex3-b-ignored-nobase",
        VmulssXXm,
        &[x(1), x(2), mem(Base::None, Some(RCX), 4, 64, 4)],
        |f| f.prefix = Prefix::Vex3,
        |f| f.ignored = 0b100,
        &[(1, 0x20)],
    );
    // EVEX X ignored for a memory operand without SIB, B ignored for RIP and no-base
    // (P0 bits 6 and 5; ignored_ext bits 1 and 2).
    b.patched(
        "evex-x-ignored-mem",
        Vfmadd231psZZm,
        &[z(1), z(8), mem(g(RSI), None, 1, 64, 64)],
        |_| {},
        |f| f.ignored = 0b010,
        &[(1, 0x40)],
    );
    b.patched(
        "evex-b-ignored-rip",
        Vfmadd231psZZm,
        &[z(1), z(8), mem(rip, None, 1, 64, 64)],
        |_| {},
        |f| f.ignored = 0b100,
        &[(1, 0x20)],
    );
    b.patched(
        "evex-b-ignored-nobase",
        Vmovdqu64Zm,
        &[z(1), mem(Base::None, Some(RCX), 4, 64, 64)],
        |_| {},
        |f| f.ignored = 0b100,
        &[(1, 0x20)],
    );
    b.patched(
        "evex-xb-ignored-rip",
        VpmultishiftqbZZmb,
        &[z(8), z(6), mem(rip, None, 1, 64, 8)],
        |_| {},
        |f| f.ignored = 0b110,
        &[(1, 0x60)],
    );

    b.specs
}

// ---------------------------------------------------------------------------
// Rendering typed operands to Intel syntax.
// ---------------------------------------------------------------------------

fn mnemonic(form: FormId) -> &'static str {
    use FormId::*;
    match form {
        Vmovdqu64Zm => "vmovdqu64",
        VpbroadcastdZm => "vpbroadcastd",
        VpmultishiftqbZZmb => "vpmultishiftqb",
        VpanddZZZ => "vpandd",
        Vcvtdq2psZZ => "vcvtdq2ps",
        Vfmadd231psZZm => "vfmadd231ps",
        Vextractf64x4YZi => "vextractf64x4",
        VpxordZZZ => "vpxord",
        VaddpsYYY | VaddpsXXX => "vaddps",
        Vextractf128XYi => "vextractf128",
        VhaddpsXXX => "vhaddps",
        Vcvtph2psXm => "vcvtph2ps",
        VmovshdupXX => "vmovshdup",
        VmulssXXX | VmulssXXm => "vmulss",
        VaddssXXX => "vaddss",
        Vzeroupper => "vzeroupper",
        Ret => "ret",
    }
}

const GPR64: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

fn reg_text(r: Reg) -> String {
    match r {
        Reg::X(i) => format!("xmm{i}"),
        Reg::Y(i) => format!("ymm{i}"),
        Reg::Z(i) => format!("zmm{i}"),
        Reg::K(i) => format!("k{i}"),
        Reg::Gpr(i, _) => GPR64[usize::from(i)].to_string(),
    }
}

fn mem_text(m: &Mem, broadcast: bool, sib: bool, ss: u8) -> String {
    let size = match m.bytes() {
        64 => "zmmword",
        32 => "ymmword",
        16 => "xmmword",
        8 => "qword",
        4 => "dword",
        2 => "word",
        _ => "byte",
    };
    let mut terms: Vec<String> = Vec::new();
    match m.base() {
        Base::Rip => terms.push("rip".into()),
        Base::Gpr(b) => terms.push(GPR64[usize::from(b)].into()),
        Base::None => {}
    }
    match m.index() {
        Some(i) if m.scale() == 1 => terms.push(GPR64[usize::from(i)].into()),
        Some(i) => terms.push(format!("{}*{}", m.scale(), GPR64[usize::from(i)])),
        None => {
            // A SIB with no index: RSP/R12 need it, anything else shows `riz`.
            let forced = matches!(m.base(), Base::Gpr(b) if b & 7 != 4);
            if sib && forced {
                terms.push(if ss == 0 {
                    "riz".into()
                } else {
                    format!("{}*riz", 1u8 << ss)
                });
            }
        }
    }
    let mut text = terms.join(" + ");
    let d = m.disp();
    if terms.is_empty() {
        text = d.to_string();
    } else if d > 0 {
        text.push_str(&format!(" + {d}"));
    } else if d < 0 {
        text.push_str(&format!(" - {}", i64::from(d).unsigned_abs()));
    }
    let mut out = format!("{size} ptr [{text}]");
    if broadcast {
        out.push_str(&format!("{{1to{}}}", 64 / m.bytes()));
    }
    out
}

fn operand_text(op: &Operand, inst: &Inst) -> String {
    match op {
        Operand::Reg(r) => reg_text(*r),
        Operand::Mem(m) => mem_text(
            m,
            inst.choices().b(),
            inst.choices().sib(),
            inst.choices().sib_scale_if_no_index(),
        ),
        Operand::Imm(v) => v.to_string(),
        Operand::Rel(v) => v.to_string(),
    }
}

/// The text MC's disassembler prints for `inst`: mnemonic and operands in
/// Intel order, no pins.
fn disassembly_text(inst: &Inst) -> String {
    let ops: Vec<String> = inst
        .args()
        .iter()
        .flatten()
        .map(|op| operand_text(op, inst))
        .collect();
    if ops.is_empty() {
        mnemonic(inst.id()).to_string()
    } else {
        format!("{} {}", mnemonic(inst.id()), ops.join(", "))
    }
}

/// Assembler pins MC needs to honour the typed choices.
fn pins(inst: &Inst) -> Vec<&'static str> {
    let c = inst.choices();
    let row = table::row(inst.id());
    let mut out = Vec::new();
    // MC picks VEX2 (and commutes commutative operands to reach it) whenever the
    // map is 0F; the pin keeps the requested encoding and operand order. Maps
    // 0F38/0F3A are VEX3-only and need none.
    if c.prefix() == Prefix::Vex3 && row.map() == Map::M0f {
        out.push("{vex3}");
    }
    if c.disp() == Width::B32 {
        if let Some(Operand::Mem(m)) = inst
            .args()
            .iter()
            .flatten()
            .find(|o| matches!(o, Operand::Mem(_)))
        {
            if let Base::Gpr(_) = m.base() {
                let n = i32::from(row.tuple_n().max(1));
                let d = m.disp();
                if d % n == 0 && i8::try_from(d / n).is_ok() {
                    out.push("{disp32}");
                }
            }
        }
    }
    out
}

fn asm_line(inst: &Inst) -> String {
    let mut line = String::new();
    for pin in pins(inst) {
        line.push_str(pin);
        line.push(' ');
    }
    line.push_str(&disassembly_text(inst));
    line
}

// ---------------------------------------------------------------------------
// Typed JSON.
// ---------------------------------------------------------------------------

fn prefix_name(p: Prefix) -> &'static str {
    match p {
        Prefix::Legacy => "legacy",
        Prefix::Rex => "rex",
        Prefix::Vex2 => "vex2",
        Prefix::Vex3 => "vex3",
        Prefix::Evex => "evex",
    }
}

fn prefix_parse(s: &str) -> Prefix {
    match s {
        "legacy" => Prefix::Legacy,
        "rex" => Prefix::Rex,
        "vex2" => Prefix::Vex2,
        "vex3" => Prefix::Vex3,
        "evex" => Prefix::Evex,
        other => panic!("unknown prefix {other}"),
    }
}

fn width_name(w: Width) -> &'static str {
    match w {
        Width::None => "none",
        Width::B8 => "b8",
        Width::B16 => "b16",
        Width::B32 => "b32",
        Width::B64 => "b64",
    }
}

fn width_parse(s: &str) -> Width {
    match s {
        "none" => Width::None,
        "b8" => Width::B8,
        "b16" => Width::B16,
        "b32" => Width::B32,
        "b64" => Width::B64,
        other => panic!("unknown width {other}"),
    }
}

fn operand_json(op: &Option<Operand>, broadcast: bool) -> Value {
    match op {
        None => Value::Null,
        Some(Operand::Reg(r)) => {
            let (class, index) = match r {
                Reg::X(i) => ("x", *i),
                Reg::Y(i) => ("y", *i),
                Reg::Z(i) => ("z", *i),
                Reg::K(i) => ("k", *i),
                Reg::Gpr(..) => panic!("A samples carry no general-purpose register operand"),
            };
            json!({"reg": {"class": class, "index": index}})
        }
        Some(Operand::Mem(m)) => {
            let base = match m.base() {
                Base::None => json!({"kind": "none"}),
                Base::Rip => json!({"kind": "rip"}),
                Base::Gpr(i) => json!({"kind": "gpr", "index": i}),
            };
            json!({"mem": {
                "base": base,
                "index": m.index(),
                "scale": m.scale(),
                "disp": m.disp(),
                "bytes": m.bytes(),
                "broadcast": broadcast,
            }})
        }
        Some(Operand::Imm(v)) => json!({"imm": v}),
        Some(Operand::Rel(v)) => json!({"rel": v}),
    }
}

fn choices_json(c: &Choices) -> Value {
    json!({
        "prefix": prefix_name(c.prefix()),
        "legacy": c.legacy(),
        "w": c.w(),
        "ll": c.ll(),
        "sib": c.sib(),
        "sib_scale_if_no_index": c.sib_scale_if_no_index(),
        "disp": width_name(c.disp()),
        "imm": width_name(c.imm()),
        "mask": c.mask(),
        "zero": c.zero(),
        "b": c.b(),
        "ignored_ext": c.ignored_ext(),
    })
}

fn u8_of(v: &Value, what: &str) -> u8 {
    u8::try_from(v.as_u64().unwrap_or_else(|| panic!("{what}: not a number"))).unwrap()
}

fn parse_operand(v: &Value) -> Option<Operand> {
    if v.is_null() {
        return None;
    }
    if let Some(r) = v.get("reg") {
        let i = u8_of(&r["index"], "reg index");
        let reg = match r["class"].as_str().unwrap() {
            "x" => Reg::x(i),
            "y" => Reg::y(i),
            "z" => Reg::z(i),
            "k" => Reg::k(i),
            other => panic!("unknown register class {other}"),
        };
        return Some(Operand::Reg(reg.unwrap()));
    }
    if let Some(m) = v.get("mem") {
        let base = match m["base"]["kind"].as_str().unwrap() {
            "none" => Base::None,
            "rip" => Base::Rip,
            "gpr" => Base::Gpr(u8_of(&m["base"]["index"], "base index")),
            other => panic!("unknown base kind {other}"),
        };
        let index = if m["index"].is_null() {
            None
        } else {
            Some(u8_of(&m["index"], "index"))
        };
        let disp = i32::try_from(m["disp"].as_i64().unwrap()).unwrap();
        return Some(Operand::Mem(
            Mem::new(
                base,
                index,
                u8_of(&m["scale"], "scale"),
                disp,
                u8_of(&m["bytes"], "bytes"),
            )
            .unwrap(),
        ));
    }
    if let Some(i) = v.get("imm") {
        return Some(Operand::Imm(i.as_u64().unwrap()));
    }
    if let Some(r) = v.get("rel") {
        return Some(Operand::Rel(i32::try_from(r.as_i64().unwrap()).unwrap()));
    }
    panic!("unknown operand {v}");
}

fn parse_choices(v: &Value) -> Choices {
    let legacy: Vec<u8> = v["legacy"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| u8_of(b, "legacy"))
        .collect();
    let mask = if v["mask"].is_null() {
        None
    } else {
        Some(u8_of(&v["mask"], "mask"))
    };
    Choices::new(
        prefix_parse(v["prefix"].as_str().unwrap()),
        &legacy,
        v["w"].as_bool().unwrap(),
        u8_of(&v["ll"], "ll"),
        v["sib"].as_bool().unwrap(),
        u8_of(&v["sib_scale_if_no_index"], "ss"),
        width_parse(v["disp"].as_str().unwrap()),
        width_parse(v["imm"].as_str().unwrap()),
        mask,
        v["zero"].as_bool().unwrap(),
        v["b"].as_bool().unwrap(),
        u8_of(&v["ignored_ext"], "ignored_ext"),
    )
    .unwrap()
}

fn form_by_name(name: &str) -> FormId {
    FormId::ALL
        .into_iter()
        .find(|f| format!("{f:?}") == name)
        .unwrap_or_else(|| panic!("unknown form {name}"))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    assert!(s.len().is_multiple_of(2), "odd hex length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// One committed sample, parsed back into typed values.
struct Sample {
    id: String,
    form: FormId,
    canonical: bool,
    inst: Inst,
    bytes: Vec<u8>,
    json: Value,
}

fn parse_sample(v: &Value) -> Sample {
    let form = form_by_name(v["form"].as_str().unwrap());
    let ops: Vec<Option<Operand>> = v["operands"]
        .as_array()
        .unwrap()
        .iter()
        .map(parse_operand)
        .collect();
    assert_eq!(ops.len(), 4, "{}: four operand slots", v["id"]);
    let mut a = [None; 4];
    a.copy_from_slice(&ops);
    let choices = parse_choices(&v["choices"]);
    let inst = Inst::new(table::row(form), a, choices).unwrap();
    // The broadcast flag on a memory operand mirrors `choices.b`.
    for op in v["operands"].as_array().unwrap() {
        if let Some(m) = op.get("mem") {
            assert_eq!(
                m["broadcast"].as_bool().unwrap(),
                choices.b(),
                "{}",
                v["id"]
            );
        }
    }
    Sample {
        id: v["id"].as_str().unwrap().to_string(),
        form,
        canonical: v["canonical"].as_bool().unwrap(),
        inst,
        bytes: unhex(v["bytes"].as_str().unwrap()),
        json: v.clone(),
    }
}

fn load_receipt() -> Value {
    let text =
        std::fs::read_to_string(RECEIPT_PATH).unwrap_or_else(|e| panic!("{RECEIPT_PATH}: {e}"));
    serde_json::from_str(&text).unwrap()
}

fn load_samples() -> Vec<Sample> {
    load_receipt()["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(parse_sample)
        .collect()
}

// ---------------------------------------------------------------------------
// Tool resolution and invocation (the ignored regeneration only).
// ---------------------------------------------------------------------------

/// `ROCM_PATH` (default `/opt/rocm`), then `lib/llvm/bin`, else `llvm/bin`;
/// never a bare PATH lookup.
fn resolve_llvm_mc() -> PathBuf {
    let root = std::env::var_os("ROCM_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/opt/rocm"));
    let candidates = [
        root.join("lib/llvm/bin/llvm-mc"),
        root.join("llvm/bin/llvm-mc"),
    ];
    candidates
        .iter()
        .find(|p| p.is_file())
        .cloned()
        .unwrap_or_else(|| {
            panic!(
                "llvm-mc not found (tried {}); the R7 regeneration never skips",
                candidates
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
}

fn run_mc(mc: &Path, extra: &[&str], stdin: &str) -> String {
    let mut child = Command::new(mc)
        .arg("-triple=x86_64")
        .arg(MATTR)
        .args(extra)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("{}: {e}", mc.display()));
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "llvm-mc {extra:?} failed on {stdin:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // Any diagnostic (even a warning) on stderr is a failed oracle run.
    assert!(
        out.stderr.is_empty(),
        "llvm-mc {extra:?} diagnosed {stdin:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn mc_assemble(mc: &Path, line: &str) -> Vec<u8> {
    let input = format!("{INPUT_HEADER}\n{line}\n");
    let out = run_mc(mc, &["-show-encoding"], &input);
    let encodings: Vec<&str> = out
        .lines()
        .filter_map(|l| l.split_once("encoding: [").map(|(_, rest)| rest))
        .collect();
    assert_eq!(
        encodings.len(),
        1,
        "{line:?}: expected one encoding in\n{out}"
    );
    let inner = encodings[0].split_once(']').unwrap().0;
    inner
        .split(',')
        .map(|b| u8::from_str_radix(b.trim().trim_start_matches("0x"), 16).unwrap())
        .collect()
}

fn normalise(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Disassembles `bytes` with `llvm-mc --disassemble`, Intel syntax, and returns
/// the one instruction's text (comments stripped, whitespace normalised).
fn mc_disassemble(mc: &Path, bytes: &[u8]) -> String {
    let input = bytes
        .iter()
        .map(|b| format!("0x{b:02x}"))
        .collect::<Vec<_>>()
        .join(",");
    let out = run_mc(mc, &["--disassemble", "--output-asm-variant=1"], &input);
    let lines: Vec<String> = out
        .lines()
        .map(|l| l.split('#').next().unwrap().to_string())
        .map(|l| normalise(&l))
        .filter(|l| !l.is_empty() && !l.starts_with(".text"))
        .collect();
    assert_eq!(
        lines.len(),
        1,
        "{}: expected one instruction in\n{out}",
        hex(bytes)
    );
    lines.into_iter().next().unwrap()
}

fn tool_block(mc: &Path) -> Value {
    let version = run_mc_version(mc);
    let binary = std::fs::read(mc).unwrap();
    json!({
        "name": "llvm-mc",
        "path": mc.display().to_string(),
        "realpath": std::fs::canonicalize(mc).unwrap().display().to_string(),
        "version": version,
        "sha256": hex(&Sha256::digest(&binary)),
    })
}

fn run_mc_version(mc: &Path) -> Vec<String> {
    let out = Command::new(mc).arg("--version").output().unwrap();
    assert!(out.status.success(), "llvm-mc --version failed");
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| l.trim_end().to_string())
        .collect()
}

fn generated_commit() -> String {
    let out = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(out.status.success(), "git rev-parse HEAD failed");
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

/// Builds the full receipt from the typed [`samples`] by running MC.
fn generate_receipt(mc: &Path) -> Value {
    let mut out = Vec::new();
    for spec in samples() {
        let line = asm_line(&spec.asm_inst);
        let mut bytes = mc_assemble(mc, &line);
        for &(at, mask) in &spec.patch {
            bytes[at] ^= mask;
        }
        // Operand order and meaning: MC must read the final bytes back as the
        // typed instruction text (the text is derived from the typed operands).
        let wanted = disassembly_text(&spec.inst);
        let got = mc_disassemble(mc, &bytes);
        assert_eq!(
            got,
            wanted,
            "{}: MC decoded {} as {got:?}, typed order says {wanted:?}",
            spec.id,
            hex(&bytes)
        );
        let inst = &spec.inst;
        out.push(json!({
            "id": spec.id,
            "form": format!("{:?}", inst.id()),
            "canonical": spec.canonical,
            "operands": inst
                .args()
                .iter()
                .map(|op| operand_json(op, inst.choices().b()))
                .collect::<Vec<_>>(),
            "choices": choices_json(inst.choices()),
            "pins": pins(&spec.asm_inst),
            "asm": line,
            "patch": spec.patch.iter().map(|&(i, m)| json!([i, m])).collect::<Vec<_>>(),
            "bytes": hex(&bytes),
        }));
    }
    json!({
        "schema": SCHEMA,
        "tool": tool_block(mc),
        "triple": "x86_64",
        "flags": ["-triple=x86_64", MATTR, "-show-encoding"],
        "disassemble_flags": ["-triple=x86_64", MATTR, "--disassemble", "--output-asm-variant=1"],
        "input_header": INPUT_HEADER,
        "source_revision": SOURCE_REVISION,
        "generated_at": {"pm_x86_commit": generated_commit()},
        "samples": out,
    })
}

/// Drops the fields that legitimately differ between hosts and commits (the
/// install path and the commit the receipt was written at).
fn comparable(mut v: Value) -> Value {
    let obj = v.as_object_mut().unwrap();
    obj.remove("generated_at");
    let tool = obj.get_mut("tool").unwrap().as_object_mut().unwrap();
    tool.remove("path");
    tool.remove("realpath");
    v
}

fn pretty(v: &Value) -> String {
    let mut s = serde_json::to_string_pretty(v).unwrap();
    s.push('\n');
    s
}

/// Mandatory live R7 regeneration. Ignored by default because it needs ROCm's
/// `llvm-mc`; it fails (never skips) when the tool is absent. With
/// `PM_X86_WRITE_MC_RECEIPT=1` it writes the receipt instead of diffing.
#[test]
#[ignore = "needs ROCm llvm-mc; fails, never skips, when absent"]
fn mc_receipt_regenerates_identically() {
    let mc = resolve_llvm_mc();
    let fresh = generate_receipt(&mc);
    if std::env::var_os("PM_X86_WRITE_MC_RECEIPT").is_some_and(|v| v == "1") {
        std::fs::write(RECEIPT_PATH, pretty(&fresh)).unwrap();
        println!(
            "wrote {RECEIPT_PATH}: {} samples, llvm-mc sha256 {}",
            fresh["samples"].as_array().unwrap().len(),
            fresh["tool"]["sha256"].as_str().unwrap()
        );
        return;
    }
    let committed = load_receipt();
    let (a, b) = (comparable(committed), comparable(fresh));
    assert_eq!(
        a["tool"]["sha256"], b["tool"]["sha256"],
        "llvm-mc binary changed"
    );
    assert_eq!(
        a["tool"]["version"], b["tool"]["version"],
        "llvm-mc version changed"
    );
    let (sa, sb) = (
        a["samples"].as_array().unwrap(),
        b["samples"].as_array().unwrap(),
    );
    assert_eq!(sa.len(), sb.len(), "sample count differs");
    for (old, new) in sa.iter().zip(sb) {
        assert_eq!(old, new, "sample {} differs from live MC", old["id"]);
    }
    assert_eq!(a, b, "receipt differs from live regeneration");
    println!(
        "R7 regeneration: {} samples identical, llvm-mc {} sha256 {}",
        sa.len(),
        mc.display(),
        b["tool"]["sha256"].as_str().unwrap()
    );
}

// ---------------------------------------------------------------------------
// Default tests: the committed receipt, no tool needed.
// ---------------------------------------------------------------------------

#[test]
fn receipt_records_tool_flags_and_provenance() {
    let r = load_receipt();
    assert_eq!(r["schema"], SCHEMA);
    assert_eq!(r["triple"], "x86_64");
    assert_eq!(r["input_header"], INPUT_HEADER);
    assert_eq!(r["source_revision"], SOURCE_REVISION);
    assert_eq!(
        r["flags"],
        json!(["-triple=x86_64", MATTR, "-show-encoding"]),
        "the exact flags of the design's oracle command"
    );
    let tool = &r["tool"];
    assert_eq!(tool["name"], "llvm-mc");
    assert!(tool["path"].as_str().unwrap().ends_with("/llvm-mc"));
    let sha = tool["sha256"].as_str().unwrap();
    assert_eq!(sha.len(), 64);
    assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(tool["version"][0]
        .as_str()
        .unwrap()
        .contains("LLVM version"));
    let commit = r["generated_at"]["pm_x86_commit"].as_str().unwrap();
    assert_eq!(commit.len(), 40);
}

#[test]
fn receipt_samples_are_typed_and_cover_every_a_form() {
    let samples = load_samples();
    let ids: BTreeSet<&str> = samples.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids.len(), samples.len(), "sample ids are unique");
    let forms: BTreeSet<FormId> = samples.iter().map(|s| s.form).collect();
    let all: BTreeSet<FormId> = FormId::ALL.into_iter().collect();
    assert_eq!(forms, all, "every A form has a sample");
    for f in FormId::ALL {
        assert!(
            samples.iter().any(|s| s.form == f && s.canonical),
            "{f:?} lacks a canonical sample"
        );
    }
    for s in &samples {
        assert!(!s.bytes.is_empty() && s.bytes.len() <= 15, "{}", s.id);
        assert_eq!(s.inst.id(), s.form, "{}", s.id);
        if s.canonical {
            let again = table::canonical(s.form, *s.inst.args()).unwrap();
            assert_eq!(again, s.inst, "{}: canonical choices", s.id);
        }
        // Every operand slot and class of the form is honoured by Inst::new;
        // ordered operands are the Intel order of FormId::classes().
        for (i, class) in s.form.classes().iter().enumerate() {
            assert!(class.admits(s.inst.args()[i]), "{} slot {i}", s.id);
        }
        // The pins in the assembler line agree with the typed choices.
        let line = s.json["asm"].as_str().unwrap();
        let c = s.inst.choices();
        let patched = !s.json["patch"].as_array().unwrap().is_empty();
        if !patched {
            assert_eq!(
                line.contains("{vex3}"),
                s.json["pins"].to_string().contains("vex3")
            );
            if line.contains("{vex3}") {
                assert_eq!(c.prefix(), Prefix::Vex3, "{}", s.id);
            }
            if line.contains("{disp32}") {
                assert_eq!(c.disp(), Width::B32, "{}", s.id);
            }
        }
    }
}

/// Facts about the committed bytes that need no codec: they check that the
/// receipt actually exercises the boundaries the wave gate names.
#[test]
fn receipt_exercises_the_gate_boundaries() {
    let samples = load_samples();
    let by_id = |id: &str| -> &Sample {
        samples
            .iter()
            .find(|s| s.id == id)
            .unwrap_or_else(|| panic!("missing sample {id}"))
    };
    // VEX2 vs VEX3 for identical operands: different first byte and length.
    let v2 = by_id("VaddpsYYY/vex2");
    let v3 = by_id("VaddpsYYY/vex3-pin");
    assert_eq!((v2.bytes[0], v3.bytes[0]), (0xc5, 0xc4));
    assert_eq!(v2.inst.args(), v3.inst.args());
    assert_eq!(v2.bytes.len() + 1, v3.bytes.len());
    // An extended rm forces VEX3 and keeps the requested operand order.
    let ext = by_id("VaddpsYYY/r7-7-8");
    assert_eq!(ext.bytes[0], 0xc4);
    // EVEX register extremes are present for reg, vvvv and rm.
    for id in [
        "VpxordZZZ/r31-0-0",
        "VpxordZZZ/r0-31-0",
        "VpxordZZZ/r0-0-31",
        "VpxordZZZ/r16-0-0",
        "VpxordZZZ/r0-16-0",
        "VpxordZZZ/r0-0-16",
    ] {
        assert_eq!(by_id(id).bytes[0], 0x62, "{id}");
    }
    // disp8*N boundaries: the compressed byte is -128 / +127 exactly.
    let neg = by_id("Vfmadd231psZZm/rsi-d-128n");
    assert_eq!(*neg.bytes.last().unwrap(), 0x80);
    let pos = by_id("Vfmadd231psZZm/rsi-d127n");
    assert_eq!(*pos.bytes.last().unwrap(), 0x7f);
    assert_eq!(
        by_id("Vfmadd231psZZm/rsi-d128n").bytes.len(),
        neg.bytes.len() + 3
    );
    assert_eq!(
        by_id("Vfmadd231psZZm/rsi-off1").bytes.len(),
        neg.bytes.len() + 3
    );
    // `{disp32}` where disp8 would fit is longer than the canonical form.
    assert_eq!(
        by_id("Vfmadd231psZZm/rsi-d1n-disp32pin").bytes.len(),
        by_id("Vfmadd231psZZm/rsi-d1n").bytes.len() + 3
    );
    // RIP-relative: ModRM mod=00 rm=101, i.e. low 6 bits are 0b000101.
    let rip = by_id("Vfmadd231psZZm/rip64");
    assert_eq!(rip.bytes[5] & 0xc7, 0x05);
    // RSP/R12 need a SIB; RBP/R13 with no displacement need an explicit disp8.
    assert_eq!(by_id("Vfmadd231psZZm/rsp-d0").bytes[5] & 7, 4);
    assert_eq!(by_id("Vfmadd231psZZm/r12-d0").bytes[5] & 7, 4);
    assert_eq!(by_id("Vfmadd231psZZm/rbp-d0").bytes[5] >> 6, 1);
    assert_eq!(by_id("Vfmadd231psZZm/r13-d0").bytes[5] >> 6, 1);
    // No-base absolute address: mod=00, SIB.base=101.
    let abs = by_id("Vfmadd231psZZm/abs4096");
    assert_eq!(abs.bytes[5] & 0xc7, 0x04);
    assert_eq!(abs.bytes[6] & 7, 5);
    // Scales 1, 2, 4 and 8 all appear with an index.
    let scales: BTreeSet<u8> = samples
        .iter()
        .flat_map(|s| s.inst.args().iter().flatten())
        .filter_map(|op| match op {
            Operand::Mem(m) if m.index().is_some() => Some(m.scale()),
            _ => None,
        })
        .collect();
    assert_eq!(scales, BTreeSet::from([1, 2, 4, 8]));
    // The broadcast row always carries EVEX.b; no other A row does.
    for s in &samples {
        assert_eq!(
            s.inst.choices().b(),
            s.form == FormId::VpmultishiftqbZZmb,
            "{}",
            s.id
        );
    }
}

#[test]
fn receipt_matches_the_typed_sample_list() {
    // The committed ids are exactly the ids of the typed sample list, in order:
    // the receipt cannot silently drop or reorder a sample.
    let committed: Vec<String> = load_samples().into_iter().map(|s| s.id).collect();
    let typed: Vec<String> = samples().into_iter().map(|s| s.id).collect();
    assert_eq!(committed, typed);
    // The committed typed values are the typed list's values.
    let from_json: Vec<Inst> = load_samples().into_iter().map(|s| s.inst).collect();
    let from_rust: Vec<Inst> = samples().into_iter().map(|s| s.inst).collect();
    assert_eq!(from_json, from_rust);
}
