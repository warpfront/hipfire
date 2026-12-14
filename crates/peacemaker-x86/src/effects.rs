// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Per-instruction effects of the authored (A) forms and the leaf verifier
//! (design §3 "Exact arithmetic and ABI", private-ABI paragraph, and §4
//! "Effects, scheduling and oracle").
//!
//! [`effects`] computes, for one typed instruction, the byte sets it reads,
//! writes and leaves undefined in every register, its memory reads, its MXCSR
//! dependency and its control transfer. It models XMM/YMM/ZMM aliasing, VEX/EVEX
//! zeroing of the destination up to bit 511, scalar merge lanes, the `vpxord`
//! zero idiom, the FMA old destination and `vzeroupper` (bytes 16..64 of ZMM0-15
//! only). Byte masks are exact where the architecture is exact: `vmovshdup`
//! consumes only bytes 4..8 and 12..16 of its source, and the `vextract*` read
//! mask depends on `imm8[0]`.
//!
//! [`verify_leaf`] proves the private SysV leaf contract
//! ([`Abi::qt53_k640`]) on the *decoded* stream of a [`Lifted`], not on builder
//! intent, and returns the [`LeafFacts`] the report quotes.
//!
//! Forms outside the A set (the R track, ids `>= FormId::A_COUNT`) have no
//! model and return [`Stage::Unsupported`]: the final arm of the match in
//! [`effects`] is where they are appended.

use crate::{
    table, Base, Edge, EdgeKind, Error, Features, FormId, Inst, Lifted, Mem, Operand, Reg, Result,
    Stage,
};

const ALL: u64 = u64::MAX;

/// Mask of the low `n` bytes of a 64-byte register.
const fn low(n: u32) -> u64 {
    if n >= 64 {
        ALL
    } else {
        (1u64 << n) - 1
    }
}

/// Byte offsets set in `mask`.
fn bytes_of(mask: u64) -> impl Iterator<Item = usize> {
    (0..64).filter(move |b| mask >> b & 1 != 0)
}

/// Byte masks per register: bit `b` of `zmm(i)` is byte `b` of ZMM`i` (XMM`i`
/// and YMM`i` are its low 16 and 32 bytes); bit `b` of `gpr(i)` is byte `b` of
/// the 64-bit general-purpose register `i` (architectural number, RSP is 4).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegSet {
    vec: [u64; 32],
    gpr: [u8; 16],
}

impl RegSet {
    /// Byte mask of ZMM`i` (`0` for `i >= 32`).
    pub fn zmm(&self, i: u8) -> u64 {
        self.vec.get(usize::from(i)).copied().unwrap_or(0)
    }

    /// Byte mask of general-purpose register `i` (`0` for `i >= 16`).
    pub fn gpr(&self, i: u8) -> u8 {
        self.gpr.get(usize::from(i)).copied().unwrap_or(0)
    }

    /// Whether no register byte is in the set.
    pub fn is_empty(&self) -> bool {
        self.vec.iter().all(|m| *m == 0) && self.gpr.iter().all(|m| *m == 0)
    }

    fn vec_nonempty(&self) -> bool {
        self.vec.iter().any(|m| *m != 0)
    }
}

/// How an instruction leaves the straight line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Fallthrough,
    Return,
}

/// The effects of one instruction. All A forms define every byte they write, so
/// [`Effects::undefined`] is empty for them; it exists for forms with
/// architecturally undefined results.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Effects {
    reads: RegSet,
    writes: RegSet,
    undefined: RegSet,
    mem_read: Option<Mem>,
    mem_write: Option<Mem>,
    mxcsr_control_read: bool,
    mxcsr_status_write: bool,
    control: Control,
}

impl Effects {
    fn new(control: Control) -> Effects {
        Effects {
            reads: RegSet::default(),
            writes: RegSet::default(),
            undefined: RegSet::default(),
            mem_read: None,
            mem_write: None,
            mxcsr_control_read: false,
            mxcsr_status_write: false,
            control,
        }
    }

    /// Register bytes read, including the base and index of a memory operand.
    pub fn reads(&self) -> &RegSet {
        &self.reads
    }
    /// Register bytes written (defined by the instruction).
    pub fn writes(&self) -> &RegSet {
        &self.writes
    }
    /// Register bytes left architecturally undefined.
    pub fn undefined(&self) -> &RegSet {
        &self.undefined
    }
    /// Memory reads: the operand carries the address and the access width in
    /// bytes (a broadcast reads one element). `ret` reads 8 stack bytes at
    /// `[rsp]`.
    pub fn mem_reads(&self) -> &[Mem] {
        self.mem_read.as_slice()
    }
    /// Memory writes. No A form writes memory.
    pub fn mem_writes(&self) -> &[Mem] {
        self.mem_write.as_slice()
    }
    /// Whether the instruction depends on the MXCSR control bits (rounding
    /// mode, DAZ/FTZ, exception masks).
    pub fn mxcsr_control_read(&self) -> bool {
        self.mxcsr_control_read
    }
    /// Whether the instruction may set sticky MXCSR status flags.
    pub fn mxcsr_status_write(&self) -> bool {
        self.mxcsr_status_write
    }
    pub fn control(&self) -> Control {
        self.control
    }

    fn read_vec(&mut self, i: u8, mask: u64) {
        self.reads.vec[usize::from(i)] |= mask;
    }
    /// A VEX/EVEX write: the destination is defined up to bit 511.
    fn write_vec(&mut self, i: u8) {
        self.writes.vec[usize::from(i)] |= ALL;
    }
    fn read_mem(&mut self, m: Mem) {
        let base = match m.base() {
            Base::Gpr(b) => Some(b),
            Base::Rip | Base::None => None,
        };
        for g in [base, m.index()].into_iter().flatten() {
            self.reads.gpr[usize::from(g)] |= 0xff;
        }
        self.mem_read = Some(m);
    }
    /// An FP operation: depends on MXCSR control and may set status flags.
    fn fp(&mut self) {
        self.mxcsr_control_read = true;
        self.mxcsr_status_write = true;
    }
}

fn bad(inst: &Inst, why: &str) -> Error {
    Error::new(Stage::Model, 0, 0, format!("{:?}: {why}", inst.id()))
}

/// The vector register number of operand `n` (XMM, YMM or ZMM).
fn vreg(inst: &Inst, n: usize) -> Result<u8> {
    match inst.args()[n] {
        Some(Operand::Reg(Reg::X(i) | Reg::Y(i) | Reg::Z(i))) => Ok(i),
        _ => Err(bad(inst, &format!("operand {n} is not a vector register"))),
    }
}

fn mem(inst: &Inst, n: usize) -> Result<Mem> {
    match inst.args()[n] {
        Some(Operand::Mem(m)) => Ok(m),
        _ => Err(bad(inst, &format!("operand {n} is not a memory operand"))),
    }
}

/// `imm8[0]`: the half selected by `vextractf128` / `vextractf64x4`.
fn upper_half(inst: &Inst) -> Result<bool> {
    match inst.args()[2] {
        Some(Operand::Imm(v)) => Ok(v & 1 != 0),
        _ => Err(bad(inst, "operand 2 is not an immediate")),
    }
}

/// The effects of `inst`. Forms outside the A set return
/// [`Stage::Unsupported`].
pub fn effects(inst: &Inst) -> Result<Effects> {
    let mut e = Effects::new(Control::Fallthrough);
    match inst.id() {
        FormId::Vmovdqu64Zm | FormId::VpbroadcastdZm => {
            e.read_mem(mem(inst, 1)?);
            e.write_vec(vreg(inst, 0)?);
        }
        FormId::VpmultishiftqbZZmb => {
            e.read_vec(vreg(inst, 1)?, ALL);
            e.read_mem(mem(inst, 2)?);
            e.write_vec(vreg(inst, 0)?);
        }
        FormId::VpanddZZZ => {
            e.read_vec(vreg(inst, 1)?, ALL);
            e.read_vec(vreg(inst, 2)?, ALL);
            e.write_vec(vreg(inst, 0)?);
        }
        FormId::VpxordZZZ => {
            let (a, b) = (vreg(inst, 1)?, vreg(inst, 2)?);
            // `vpxord z, a, a` is the zero idiom: no dependency on `a`.
            if a != b {
                e.read_vec(a, ALL);
                e.read_vec(b, ALL);
            }
            e.write_vec(vreg(inst, 0)?);
        }
        FormId::Vcvtdq2psZZ => {
            e.read_vec(vreg(inst, 1)?, ALL);
            e.write_vec(vreg(inst, 0)?);
            e.fp();
        }
        FormId::Vfmadd231psZZm => {
            let d = vreg(inst, 0)?;
            e.read_vec(d, ALL);
            e.read_vec(vreg(inst, 1)?, ALL);
            e.read_mem(mem(inst, 2)?);
            e.write_vec(d);
            e.fp();
        }
        FormId::Vextractf64x4YZi => {
            let off = if upper_half(inst)? { 32 } else { 0 };
            e.read_vec(vreg(inst, 1)?, low(32) << off);
            e.write_vec(vreg(inst, 0)?);
        }
        FormId::Vextractf128XYi => {
            let off = if upper_half(inst)? { 16 } else { 0 };
            e.read_vec(vreg(inst, 1)?, low(16) << off);
            e.write_vec(vreg(inst, 0)?);
        }
        FormId::VaddpsYYY => {
            e.read_vec(vreg(inst, 1)?, low(32));
            e.read_vec(vreg(inst, 2)?, low(32));
            e.write_vec(vreg(inst, 0)?);
            e.fp();
        }
        FormId::VaddpsXXX | FormId::VhaddpsXXX => {
            e.read_vec(vreg(inst, 1)?, low(16));
            e.read_vec(vreg(inst, 2)?, low(16));
            e.write_vec(vreg(inst, 0)?);
            e.fp();
        }
        FormId::Vcvtph2psXm => {
            e.read_mem(mem(inst, 1)?);
            e.write_vec(vreg(inst, 0)?);
            e.fp();
        }
        FormId::VmovshdupXX => {
            // dst = [s1, s1, s3, s3]: only the odd dwords are consumed.
            e.read_vec(vreg(inst, 1)?, 0xf0f0);
            e.write_vec(vreg(inst, 0)?);
        }
        FormId::VmulssXXX | FormId::VaddssXXX => {
            // Scalar: dst[0..4] = op(s1[0..4], s2[0..4]); dst[4..16] = s1[4..16].
            e.read_vec(vreg(inst, 1)?, low(16));
            e.read_vec(vreg(inst, 2)?, low(4));
            e.write_vec(vreg(inst, 0)?);
            e.fp();
        }
        FormId::VmulssXXm => {
            e.read_vec(vreg(inst, 1)?, low(16));
            e.read_mem(mem(inst, 2)?);
            e.write_vec(vreg(inst, 0)?);
            e.fp();
        }
        FormId::Vzeroupper => {
            for w in &mut e.writes.vec[..16] {
                *w |= !low(16);
            }
        }
        FormId::Ret => {
            e.control = Control::Return;
            e.read_mem(Mem::new(Base::Gpr(RSP), None, 1, 0, 8)?);
            e.writes.gpr[usize::from(RSP)] = 0xff;
        }
        #[allow(unreachable_patterns)]
        other => {
            return Err(Error::new(
                Stage::Unsupported,
                0,
                0,
                format!("{other:?} has no effects model"),
            ))
        }
    }
    Ok(e)
}

const RSP: u8 = 4;

/// One pointer argument: its SysV register and the bytes readable through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArgRegion {
    reg: u8,
    bytes: u32,
}

impl ArgRegion {
    /// General-purpose register number carrying the pointer.
    pub fn reg(&self) -> u8 {
        self.reg
    }
    /// Readable bytes at `[ptr, ptr + bytes)`.
    pub fn bytes(&self) -> u32 {
        self.bytes
    }
}

/// The calling contract a leaf is verified against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Abi {
    args: [ArgRegion; 3],
    result_vec: u8,
    result_bytes: u8,
    vector_regs: u8,
    callee_saved: u16,
}

impl Abi {
    /// The private leaf
    /// `unsafe extern "C" fn pm_qt53_k640_cached_v1(row: *const u8, x: *const f32,
    /// sums: *const f32) -> f32`: RDI reads 340 bytes, RSI 2560, RDX 20; the
    /// result is XMM0 bytes 0..4; only ZMM0-15 are used; RBX, RBP, R12-R15 and
    /// RSP (except for `ret`) are preserved. No instruction of the A set can
    /// alter DF, the x87 state or the MXCSR controls.
    pub fn qt53_k640() -> Abi {
        Abi {
            args: [
                ArgRegion { reg: 7, bytes: 340 },
                ArgRegion {
                    reg: 6,
                    bytes: 2560,
                },
                ArgRegion { reg: 2, bytes: 20 },
            ],
            result_vec: 0,
            result_bytes: 4,
            vector_regs: 16,
            callee_saved: 1 << 3 | 1 << 5 | 1 << 12 | 1 << 13 | 1 << 14 | 1 << 15,
        }
    }

    /// Pointer arguments in declaration order.
    pub fn args(&self) -> &[ArgRegion; 3] {
        &self.args
    }
    /// Vector register carrying the result.
    pub fn result_vec(&self) -> u8 {
        self.result_vec
    }
    /// Defined bytes of the result at `ret`.
    pub fn result_bytes(&self) -> u8 {
        self.result_bytes
    }
    /// Vector registers `0..vector_regs()` may be used.
    pub fn vector_regs(&self) -> u8 {
        self.vector_regs
    }
    /// Bit `i` set when general-purpose register `i` is callee-saved.
    pub fn callee_saved(&self) -> u16 {
        self.callee_saved
    }
}

/// What [`verify_leaf`] proved and measured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafFacts {
    code_bytes: u64,
    inst_count: usize,
    form_counts: [u32; FormId::A_COUNT as usize],
    fma_count: u32,
    load_folds: u32,
    spill_bytes: u32,
    vector_live_high_water: u32,
    longest_raw_chain: u32,
    arg_intervals: [Option<(u32, u32)>; 3],
    constant_bytes_read: u32,
    features: Features,
}

impl LeafFacts {
    /// Size of the function extent in bytes.
    pub fn code_bytes(&self) -> u64 {
        self.code_bytes
    }
    pub fn inst_count(&self) -> usize {
        self.inst_count
    }
    /// Occurrences of `id`.
    pub fn form_count(&self, id: FormId) -> u32 {
        self.form_counts[usize::from(id.id())]
    }
    /// Occurrences of every A form, indexed by [`FormId::id`].
    pub fn form_counts(&self) -> &[u32; FormId::A_COUNT as usize] {
        &self.form_counts
    }
    /// Number of `vfmadd231ps`.
    pub fn fma_count(&self) -> u32 {
        self.fma_count
    }
    /// Instructions that fold a memory source into a computation: every
    /// memory-reading instruction except the pure loads `vmovdqu64` and
    /// `vpbroadcastd`.
    pub fn load_folds(&self) -> u32 {
        self.load_folds
    }
    /// Stack bytes written: always 0, because memory writes are rejected.
    pub fn spill_bytes(&self) -> u32 {
        self.spill_bytes
    }
    /// The most vector registers occupied at any instruction: registers with
    /// live bytes before or after it, plus its destinations (`vzeroupper`'s
    /// upper-lane clobber does not occupy a register). The result register is
    /// live out of the function.
    pub fn vector_live_high_water(&self) -> u32 {
        self.vector_live_high_water
    }
    /// Longest chain of instructions linked by read-after-write register
    /// dependencies, in instructions. Zero idioms and loads start a chain.
    pub fn longest_raw_chain(&self) -> u32 {
        self.longest_raw_chain
    }
    /// `(min byte, max byte)`, both inclusive, read through argument `i`, or
    /// `None` if it is never read.
    pub fn arg_interval(&self, i: usize) -> Option<(u32, u32)> {
        self.arg_intervals.get(i).copied().flatten()
    }
    /// Distinct constant-section bytes read.
    pub fn constant_bytes_read(&self) -> u32 {
        self.constant_bytes_read
    }
    /// Union of the CPUID requirements of every row used.
    pub fn features(&self) -> Features {
        self.features
    }
}

/// Edges of function 0 must be fallthrough edges that follow the stream, and
/// one final return edge from the last instruction.
fn check_edges(lifted: &Lifted, section: usize, pcs: &[(u64, u64)]) -> Result<()> {
    let err = |pc: u64, why: &str| Err(Error::new(Stage::Abi, section, pc, why.to_string()));
    let last_pc = pcs.last().map_or(0, |p| p.0);
    let mut returns = 0;
    for e in lifted.edges().iter().filter(|e: &&Edge| e.function() == 0) {
        match e.kind() {
            EdgeKind::Fallthrough => {
                let ok = pcs
                    .binary_search_by_key(&e.from(), |p| p.0)
                    .is_ok_and(|k| e.to() == Some(pcs[k].1) && e.from() != last_pc);
                if !ok {
                    return err(e.from(), "fallthrough edge does not follow the stream");
                }
            }
            EdgeKind::Return => {
                if e.from() != last_pc || e.to().is_some() {
                    return err(e.from(), "return edge is not from the last instruction");
                }
                returns += 1;
            }
            EdgeKind::Branch => return err(e.from(), "branch edge: the leaf is straight-line"),
            EdgeKind::Call => return err(e.from(), "call edge: the leaf is straight-line"),
        }
    }
    if returns != 1 {
        return err(last_pc, &format!("{returns} return edges, expected 1"));
    }
    Ok(())
}

/// Proves the leaf contract `abi` on the decoded stream of `lifted` and returns
/// its facts. Errors carry [`Stage::Abi`] and the PC.
pub fn verify_leaf(lifted: &Lifted, abi: Abi) -> Result<LeafFacts> {
    let abi_err = |section: usize, pc: u64, why: String| Error::new(Stage::Abi, section, pc, why);
    if lifted.functions().len() != 1 {
        return Err(abi_err(
            0,
            0,
            format!("{} functions, expected exactly 1", lifted.functions().len()),
        ));
    }
    let f = &lifted.functions()[0];
    let section = f.section();
    let insts = f.insts();
    let Some(last) = insts.last() else {
        return Err(abi_err(section, f.start(), "empty function".into()));
    };
    let pcs: Vec<(u64, u64)> = insts.iter().map(|i| (i.pc(), i.next_pc())).collect();
    check_edges(lifted, section, &pcs)?;

    let mut facts = LeafFacts {
        code_bytes: f.size(),
        inst_count: insts.len(),
        form_counts: [0; FormId::A_COUNT as usize],
        fma_count: 0,
        load_folds: 0,
        spill_bytes: 0,
        vector_live_high_water: 0,
        longest_raw_chain: 0,
        arg_intervals: [None; 3],
        constant_bytes_read: 0,
        features: Features::NONE,
    };

    // Entry state: RDI/RSI/RDX/RSP defined, every vector byte undefined.
    let mut def_vec = [0u64; 32];
    let mut def_gpr = [0u8; 16];
    def_gpr[usize::from(RSP)] = 0xff;
    for a in abi.args() {
        def_gpr[usize::from(a.reg())] = 0xff;
    }
    let mut const_seen: Vec<Vec<bool>> = lifted
        .data()
        .iter()
        .map(|d| vec![false; d.bytes().len()])
        .collect();
    let mut vec_depth = [[0u32; 64]; 32];
    let mut gpr_depth = [[0u32; 8]; 16];
    let mut vzeroupper_clean = false;
    let mut effs = Vec::with_capacity(insts.len());

    for (k, li) in insts.iter().enumerate() {
        let pc = li.pc();
        let inst = li.inst();
        let id = inst.id();
        if id.id() >= FormId::A_COUNT {
            return Err(abi_err(section, pc, format!("{id:?} is not an A form")));
        }
        let e = effects(inst).map_err(|e| Error::new(e.stage, section, pc, e.reason))?;
        let is_last = k + 1 == insts.len();
        match (e.control(), is_last) {
            (Control::Return, false) => {
                return Err(abi_err(
                    section,
                    pc,
                    "ret is not the last instruction".into(),
                ))
            }
            (Control::Fallthrough, true) => {
                return Err(abi_err(section, pc, "last instruction is not ret".into()))
            }
            _ => {}
        }

        // Registers: vectors limited to ZMM0..vector_regs, no GPR write but
        // the RSP update of the final ret, no memory write.
        for r in abi.vector_regs()..32 {
            if e.reads().zmm(r) | e.writes().zmm(r) | e.undefined().zmm(r) != 0 {
                return Err(abi_err(
                    section,
                    pc,
                    format!("{id:?} uses ZMM{r}, outside ZMM0-{}", abi.vector_regs() - 1),
                ));
            }
        }
        for g in 0..16u8 {
            if e.writes().gpr(g) != 0 && !(id == FormId::Ret && g == RSP) {
                let kind = if abi.callee_saved() >> g & 1 != 0 {
                    "callee-saved "
                } else {
                    ""
                };
                return Err(abi_err(
                    section,
                    pc,
                    format!("{id:?} writes {kind}general-purpose register {g}"),
                ));
            }
        }
        if !e.mem_writes().is_empty() {
            return Err(abi_err(section, pc, format!("{id:?} writes memory")));
        }

        // Memory reads: argument-relative or a resolved constant. The stack
        // read of `ret` is the return address, outside the argument contract.
        if id != FormId::Ret {
            for m in e.mem_reads() {
                let bytes = u32::from(m.bytes());
                match (m.base(), m.index()) {
                    (Base::Gpr(b), None) => {
                        let Some(a) = abi.args().iter().position(|a| a.reg() == b) else {
                            return Err(abi_err(
                                section,
                                pc,
                                format!("{id:?} reads through register {b}, not an argument"),
                            ));
                        };
                        let start = i64::from(m.disp());
                        let end = start + i64::from(bytes);
                        if start < 0 || end > i64::from(abi.args()[a].bytes()) {
                            return Err(abi_err(
                                section,
                                pc,
                                format!(
                                    "{id:?} reads [{start}, {end}) of argument {a}, \
                                     which has {} bytes",
                                    abi.args()[a].bytes()
                                ),
                            ));
                        }
                        let (lo, hi) = (start as u32, end as u32 - 1);
                        let iv = &mut facts.arg_intervals[a];
                        *iv = Some(iv.map_or((lo, hi), |(l, h)| (l.min(lo), h.max(hi))));
                    }
                    (Base::Rip, None) => {
                        let (d, off) = lifted.rip_target(0, k)?;
                        for seen in &mut const_seen[d][off as usize..][..bytes as usize] {
                            if !*seen {
                                *seen = true;
                                facts.constant_bytes_read += 1;
                            }
                        }
                    }
                    _ => {
                        return Err(abi_err(
                            section,
                            pc,
                            format!("{id:?} has an indexed or base-less memory operand"),
                        ))
                    }
                }
            }
        }

        // No read of an undefined byte.
        for (r, (rd, df)) in e.reads().vec.iter().zip(&def_vec).enumerate() {
            if rd & !df != 0 {
                return Err(abi_err(
                    section,
                    pc,
                    format!("{id:?} reads undefined bytes {:#x} of ZMM{r}", rd & !df),
                ));
            }
        }
        for (r, (rd, df)) in e.reads().gpr.iter().zip(&def_gpr).enumerate() {
            if rd & !df != 0 {
                return Err(abi_err(
                    section,
                    pc,
                    format!("{id:?} reads undefined general-purpose register {r}"),
                ));
            }
        }

        // RAW depth over registers (memory is read-only, so it never links).
        let mut depth = 0;
        for (r, rd) in e.reads().vec.iter().enumerate() {
            for b in bytes_of(*rd) {
                depth = depth.max(vec_depth[r][b]);
            }
        }
        for (r, rd) in e.reads().gpr.iter().enumerate() {
            for b in bytes_of(u64::from(*rd)) {
                depth = depth.max(gpr_depth[r][b]);
            }
        }
        depth += 1;
        facts.longest_raw_chain = facts.longest_raw_chain.max(depth);
        for (r, w) in e.writes().vec.iter().enumerate() {
            for b in bytes_of(*w) {
                vec_depth[r][b] = depth;
            }
            def_vec[r] |= w;
            def_vec[r] &= !e.undefined().vec[r];
        }
        for (r, w) in e.writes().gpr.iter().enumerate() {
            for b in bytes_of(u64::from(*w)) {
                gpr_depth[r][b] = depth;
            }
            def_gpr[r] |= w;
        }

        // `vzeroupper` must be the last vector write.
        if id == FormId::Vzeroupper {
            vzeroupper_clean = true;
        } else if e.writes().vec_nonempty() {
            vzeroupper_clean = false;
        }

        facts.form_counts[usize::from(id.id())] += 1;
        facts.features = facts.features.union(table::row(id).cpuid());
        if id == FormId::Vfmadd231psZZm {
            facts.fma_count += 1;
        }
        if !matches!(
            id,
            FormId::Vmovdqu64Zm | FormId::VpbroadcastdZm | FormId::Ret
        ) && !e.mem_reads().is_empty()
        {
            facts.load_folds += 1;
        }
        effs.push(e);
    }

    if !vzeroupper_clean {
        return Err(abi_err(
            section,
            last.pc(),
            "ret is not preceded by a vzeroupper with no later vector write".into(),
        ));
    }
    let result = low(u32::from(abi.result_bytes()));
    if def_vec[usize::from(abi.result_vec())] & result != result {
        return Err(abi_err(
            section,
            last.pc(),
            format!(
                "XMM{} bytes 0..{} are not all defined at ret",
                abi.result_vec(),
                abi.result_bytes()
            ),
        ));
    }

    // Backward byte liveness; the result bytes are live out of the leaf.
    let mut live = [0u64; 32];
    live[usize::from(abi.result_vec())] = result;
    for (li, e) in insts.iter().zip(&effs).rev() {
        let out = live;
        let zu = li.inst().id() == FormId::Vzeroupper;
        let mut occupied = 0;
        for (r, l) in live.iter_mut().enumerate() {
            *l = (out[r] & !e.writes().vec[r]) | e.reads().vec[r];
            let written = !zu && e.writes().vec[r] != 0;
            occupied += u32::from(*l | out[r] != 0 || written);
        }
        facts.vector_live_high_water = facts.vector_live_high_water.max(occupied);
    }
    Ok(facts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DataSection, Fixup, Function, LiftedInst, RelocKind};

    const RDI: u8 = 7;
    const RSI: u8 = 6;
    const RDX: u8 = 2;

    fn z(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::Z(i)))
    }
    fn y(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::Y(i)))
    }
    fn x(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::X(i)))
    }
    fn imm(v: u64) -> Option<Operand> {
        Some(Operand::Imm(v))
    }
    fn m(base: Base, disp: i32, bytes: u8) -> Option<Operand> {
        Some(Operand::Mem(Mem::new(base, None, 1, disp, bytes).unwrap()))
    }
    fn g(r: u8, disp: i32, bytes: u8) -> Option<Operand> {
        m(Base::Gpr(r), disp, bytes)
    }
    fn c(id: FormId, a: [Option<Operand>; 4]) -> Inst {
        table::canonical(id, a).unwrap()
    }
    fn n(id: FormId, a: [Option<Operand>; 3]) -> Inst {
        c(id, [a[0], a[1], a[2], None])
    }
    fn fx(id: FormId, a: [Option<Operand>; 3]) -> Effects {
        effects(&n(id, a)).unwrap()
    }
    fn mask(from: u32, to: u32) -> u64 {
        low(to) & !low(from)
    }

    // ---- effects ----

    #[test]
    fn loads_write_the_whole_zmm_and_read_the_address_registers() {
        let e = fx(FormId::Vmovdqu64Zm, [z(3), g(RSI, 128, 64), None]);
        assert_eq!(e.writes().zmm(3), ALL);
        assert!(e.reads().vec.iter().all(|m| *m == 0));
        assert_eq!(e.reads().gpr(RSI), 0xff);
        assert_eq!(e.mem_reads().len(), 1);
        assert_eq!(e.mem_reads()[0].bytes(), 64);
        assert!(e.mem_writes().is_empty() && e.undefined().is_empty());
        assert!(!e.mxcsr_control_read() && !e.mxcsr_status_write());
        assert_eq!(e.control(), Control::Fallthrough);

        let e = fx(FormId::VpbroadcastdZm, [z(1), m(Base::Rip, 0, 4), None]);
        assert_eq!(e.writes().zmm(1), ALL);
        assert_eq!(e.mem_reads()[0].bytes(), 4);
        assert!(e.reads().gpr.iter().all(|m| *m == 0));
    }

    #[test]
    fn multishift_reads_control_register_and_one_broadcast_element() {
        let e = fx(FormId::VpmultishiftqbZZmb, [z(8), z(6), g(RDI, 4, 8)]);
        assert_eq!(e.reads().zmm(6), ALL);
        assert_eq!(e.reads().zmm(8), 0);
        assert_eq!(e.writes().zmm(8), ALL);
        assert_eq!(e.mem_reads()[0].bytes(), 8);
        assert_eq!(e.reads().gpr(RDI), 0xff);
    }

    #[test]
    fn logic_and_convert() {
        let e = fx(FormId::VpanddZZZ, [z(1), z(2), z(3)]);
        assert_eq!((e.reads().zmm(2), e.reads().zmm(3)), (ALL, ALL));
        assert_eq!((e.reads().zmm(1), e.writes().zmm(1)), (0, ALL));
        assert!(!e.mxcsr_control_read());
        // `vpandd z, a, a` is not special.
        let e = fx(FormId::VpanddZZZ, [z(1), z(2), z(2)]);
        assert_eq!(e.reads().zmm(2), ALL);

        let e = fx(FormId::Vcvtdq2psZZ, [z(4), z(5), None]);
        assert_eq!((e.reads().zmm(5), e.writes().zmm(4)), (ALL, ALL));
        assert!(e.mxcsr_control_read() && e.mxcsr_status_write());
    }

    #[test]
    fn xor_with_equal_sources_is_the_zero_idiom() {
        let e = fx(FormId::VpxordZZZ, [z(4), z(2), z(2)]);
        assert!(e.reads().is_empty());
        assert_eq!(e.writes().zmm(4), ALL);
        let e = fx(FormId::VpxordZZZ, [z(4), z(4), z(4)]);
        assert!(e.reads().is_empty());
        assert_eq!(e.writes().zmm(4), ALL);
        let e = fx(FormId::VpxordZZZ, [z(4), z(2), z(3)]);
        assert_eq!((e.reads().zmm(2), e.reads().zmm(3)), (ALL, ALL));
        assert_eq!(e.reads().zmm(4), 0);
        assert!(!e.mxcsr_control_read());
    }

    #[test]
    fn fma_reads_its_old_destination() {
        let e = fx(FormId::Vfmadd231psZZm, [z(1), z(8), g(RSI, 64, 64)]);
        assert_eq!(e.reads().zmm(1), ALL);
        assert_eq!(e.reads().zmm(8), ALL);
        assert_eq!(e.writes().zmm(1), ALL);
        assert_eq!(e.mem_reads()[0].bytes(), 64);
        assert_eq!(e.reads().gpr(RSI), 0xff);
        assert!(e.mxcsr_control_read() && e.mxcsr_status_write());
    }

    #[test]
    fn extract_read_mask_follows_imm() {
        let lo = fx(FormId::Vextractf64x4YZi, [y(5), z(4), imm(0)]);
        let hi = fx(FormId::Vextractf64x4YZi, [y(5), z(4), imm(1)]);
        assert_eq!(lo.reads().zmm(4), mask(0, 32));
        assert_eq!(hi.reads().zmm(4), mask(32, 64));
        // Only imm8[0] selects.
        let hi3 = fx(FormId::Vextractf64x4YZi, [y(5), z(4), imm(3)]);
        assert_eq!(hi3, hi);
        // The destination is zeroed to bit 511.
        assert_eq!((lo.writes().zmm(5), hi.writes().zmm(5)), (ALL, ALL));
        assert!(!lo.mxcsr_control_read());

        let lo = fx(FormId::Vextractf128XYi, [x(7), y(6), imm(0)]);
        let hi = fx(FormId::Vextractf128XYi, [x(7), y(6), imm(1)]);
        assert_eq!(lo.reads().zmm(6), mask(0, 16));
        assert_eq!(hi.reads().zmm(6), mask(16, 32));
        assert_eq!((lo.writes().zmm(7), hi.writes().zmm(7)), (ALL, ALL));
        assert_eq!(hi.reads().zmm(7), 0);
    }

    #[test]
    fn packed_adds_read_their_width_and_zero_the_rest() {
        let e = fx(FormId::VaddpsYYY, [y(6), y(6), y(5)]);
        assert_eq!(e.reads().zmm(6), mask(0, 32));
        assert_eq!(e.reads().zmm(5), mask(0, 32));
        assert_eq!(e.writes().zmm(6), ALL);
        assert!(e.mxcsr_control_read() && e.mxcsr_status_write());

        let e = fx(FormId::VaddpsXXX, [x(7), x(7), x(6)]);
        assert_eq!(e.reads().zmm(7), mask(0, 16));
        assert_eq!(e.reads().zmm(6), mask(0, 16));
        assert_eq!(e.writes().zmm(7), ALL);
        assert!(e.mxcsr_control_read());

        let e = fx(FormId::VhaddpsXXX, [x(7), x(7), x(7)]);
        assert_eq!(e.reads().zmm(7), mask(0, 16));
        assert_eq!(e.writes().zmm(7), ALL);
        assert!(e.mxcsr_control_read() && e.mxcsr_status_write());
    }

    #[test]
    fn half_convert_and_shdup() {
        let e = fx(FormId::Vcvtph2psXm, [x(9), g(RDX, 0, 8), None]);
        assert_eq!(e.mem_reads()[0].bytes(), 8);
        assert_eq!(e.writes().zmm(9), ALL);
        assert_eq!(e.reads().gpr(RDX), 0xff);
        assert!(e.mxcsr_control_read() && e.mxcsr_status_write());

        // vmovshdup consumes only the odd dwords.
        let e = fx(FormId::VmovshdupXX, [x(8), x(7), None]);
        assert_eq!(e.reads().zmm(7), 0xf0f0);
        assert_eq!(e.writes().zmm(8), ALL);
        assert!(!e.mxcsr_control_read() && !e.mxcsr_status_write());
    }

    #[test]
    fn scalar_ops_merge_the_upper_bytes_from_the_first_source() {
        for id in [FormId::VmulssXXX, FormId::VaddssXXX] {
            let e = fx(id, [x(0), x(1), x(2)]);
            assert_eq!(e.reads().zmm(1), mask(0, 16), "{id:?}");
            assert_eq!(e.reads().zmm(2), mask(0, 4), "{id:?}");
            assert_eq!(e.reads().zmm(0), 0);
            assert_eq!(e.writes().zmm(0), ALL);
            assert!(e.mxcsr_control_read() && e.mxcsr_status_write());
        }
        let e = fx(FormId::VmulssXXm, [x(0), x(1), g(RDX, 16, 4)]);
        assert_eq!(e.reads().zmm(1), mask(0, 16));
        assert_eq!(e.mem_reads()[0].bytes(), 4);
        assert_eq!(e.reads().gpr(RDX), 0xff);
        assert_eq!(e.writes().zmm(0), ALL);
        assert!(e.mxcsr_control_read() && e.mxcsr_status_write());
    }

    #[test]
    fn vzeroupper_clears_the_upper_bytes_of_zmm0_to_15_only() {
        let e = effects(&c(FormId::Vzeroupper, [None; 4])).unwrap();
        for r in 0..16 {
            assert_eq!(e.writes().zmm(r), mask(16, 64), "ZMM{r}");
        }
        for r in 16..32 {
            assert_eq!(e.writes().zmm(r), 0, "ZMM{r}");
        }
        assert!(e.reads().is_empty());
        assert!(e.writes().gpr.iter().all(|m| *m == 0));
        assert!(!e.mxcsr_control_read() && e.mem_reads().is_empty());
    }

    #[test]
    fn ret_reads_rsp_and_the_return_address_and_writes_rsp() {
        let e = effects(&c(FormId::Ret, [None; 4])).unwrap();
        assert_eq!(e.control(), Control::Return);
        assert_eq!(e.reads().gpr(RSP), 0xff);
        assert_eq!(e.writes().gpr(RSP), 0xff);
        assert_eq!(e.mem_reads().len(), 1);
        assert_eq!(e.mem_reads()[0].base(), Base::Gpr(RSP));
        assert_eq!(e.mem_reads()[0].disp(), 0);
        assert_eq!(e.mem_reads()[0].bytes(), 8);
        assert!(e.mem_writes().is_empty());
        assert!(e.writes().vec.iter().all(|m| *m == 0));
    }

    #[test]
    fn every_a_form_has_an_effects_model() {
        // One representative operand set per form; the match in `effects` is
        // exhaustive over FormId, so a new form fails to compile until modelled
        // (R forms are Stage::Unsupported there).
        let cases: [(FormId, [Option<Operand>; 3]); 19] = [
            (FormId::Vmovdqu64Zm, [z(0), g(RDI, 0, 64), None]),
            (FormId::VpbroadcastdZm, [z(0), g(RDI, 0, 4), None]),
            (FormId::VpmultishiftqbZZmb, [z(0), z(1), g(RDI, 0, 8)]),
            (FormId::VpanddZZZ, [z(0), z(1), z(2)]),
            (FormId::Vcvtdq2psZZ, [z(0), z(1), None]),
            (FormId::Vfmadd231psZZm, [z(0), z(1), g(RDI, 0, 64)]),
            (FormId::Vextractf64x4YZi, [y(0), z(1), imm(1)]),
            (FormId::VpxordZZZ, [z(0), z(1), z(2)]),
            (FormId::VaddpsYYY, [y(0), y(1), y(2)]),
            (FormId::Vextractf128XYi, [x(0), y(1), imm(1)]),
            (FormId::VaddpsXXX, [x(0), x(1), x(2)]),
            (FormId::VhaddpsXXX, [x(0), x(1), x(2)]),
            (FormId::Vcvtph2psXm, [x(0), g(RDI, 0, 8), None]),
            (FormId::VmovshdupXX, [x(0), x(1), None]),
            (FormId::VmulssXXX, [x(0), x(1), x(2)]),
            (FormId::VmulssXXm, [x(0), x(1), g(RDI, 0, 4)]),
            (FormId::VaddssXXX, [x(0), x(1), x(2)]),
            (FormId::Vzeroupper, [None; 3]),
            (FormId::Ret, [None; 3]),
        ];
        for (id, a) in cases {
            let e = effects(&n(id, a)).unwrap_or_else(|e| panic!("{id:?}: {e}"));
            assert!(
                !e.writes().is_empty(),
                "{id:?} must write a register: {e:?}"
            );
            assert!(e.undefined().is_empty());
            assert!(e.mem_writes().is_empty());
        }
    }

    // ---- verify_leaf ----

    struct Item {
        inst: Inst,
        len: u8,
        /// Constant-section offset of a RIP-relative operand.
        rip: Option<i64>,
    }

    fn it(inst: Inst, len: u8) -> Item {
        Item {
            inst,
            len,
            rip: None,
        }
    }
    fn rip(inst: Inst, off: i64) -> Item {
        Item {
            inst,
            len: 10,
            rip: Some(off),
        }
    }

    /// A small valid leaf: control + mask constants, one multishift/FMA stage,
    /// the 512 -> 4 lane reduction, scale multiplies and the vzeroupper/ret
    /// epilogue.
    fn leaf() -> Vec<Item> {
        use FormId::*;
        let rip = Base::Rip;
        vec![
            // 0
            self::rip(c(Vmovdqu64Zm, [z(2), m(rip, 0, 64), None, None]), 0),
            // 1
            self::rip(c(VpbroadcastdZm, [z(1), m(rip, 0, 4), None, None]), 64),
            // 2
            it(n(VpxordZZZ, [z(4), z(4), z(4)]), 6),
            // 3
            it(n(VpmultishiftqbZZmb, [z(3), z(2), g(RDI, 8, 8)]), 7),
            // 4
            it(n(VpanddZZZ, [z(3), z(3), z(1)]), 6),
            // 5
            it(n(Vcvtdq2psZZ, [z(3), z(3), None]), 6),
            // 6
            it(n(Vfmadd231psZZm, [z(4), z(3), g(RSI, 64, 64)]), 7),
            // 7
            it(n(Vextractf64x4YZi, [y(5), z(4), imm(1)]), 7),
            // 8
            it(n(Vextractf64x4YZi, [y(6), z(4), imm(0)]), 7),
            // 9
            it(n(VaddpsYYY, [y(6), y(6), y(5)]), 4),
            // 10
            it(n(Vextractf128XYi, [x(7), y(6), imm(1)]), 6),
            // 11
            it(n(VaddpsXXX, [x(7), x(7), x(6)]), 4),
            // 12
            it(n(VhaddpsXXX, [x(7), x(7), x(7)]), 4),
            // 13
            it(n(VmovshdupXX, [x(8), x(7), None]), 4),
            // 14
            it(n(VaddssXXX, [x(0), x(7), x(8)]), 4),
            // 15
            it(n(Vcvtph2psXm, [x(9), g(RDX, 0, 8), None]), 5),
            // 16
            it(n(VmulssXXX, [x(0), x(0), x(9)]), 4),
            // 17
            it(n(VmulssXXm, [x(0), x(0), g(RDX, 16, 4)]), 5),
            // 18
            it(c(Vzeroupper, [None; 4]), 3),
            // 19
            it(c(Ret, [None; 4]), 1),
        ]
    }

    fn build(items: &[Item], edges: Option<Vec<Edge>>) -> Lifted {
        let mut pc = 0u64;
        let mut insts = Vec::new();
        let mut fixups = Vec::new();
        let mut auto = Vec::new();
        for (k, item) in items.iter().enumerate() {
            let mut fixup = None;
            if let Some(off) = item.rip {
                // The disp32 field ends the instruction: S + A + 4 = off.
                fixup = Some(fixups.len());
                fixups.push(Fixup::new(
                    1,
                    pc + u64::from(item.len) - 4,
                    RelocKind::Pc32,
                    ".rodata",
                    Some((2, 0)),
                    off - 4,
                ));
            }
            let li = LiftedInst::new(pc, item.len, item.inst, fixup).unwrap();
            if item.inst.id() == FormId::Ret {
                auto.push(Edge::new(0, pc, None, EdgeKind::Return));
            } else if k + 1 < items.len() {
                auto.push(Edge::new(0, pc, Some(li.next_pc()), EdgeKind::Fallthrough));
            }
            pc = li.next_pc();
            insts.push(li);
        }
        let f = Function::new("pm_qt53_k640_cached_v1", 1, 0, pc, insts, [0; 32]).unwrap();
        let data = DataSection::new(2, ".rodata", 64, vec![0u8; 68]);
        Lifted::new(vec![f], edges.unwrap_or(auto), fixups, vec![data], [0; 32]).unwrap()
    }

    fn verify(items: &[Item]) -> Result<LeafFacts> {
        verify_leaf(&build(items, None), Abi::qt53_k640())
    }

    fn reject(items: &[Item], needle: &str) -> Error {
        let e = verify(items).expect_err(needle);
        assert_eq!(e.stage, Stage::Abi, "{e}");
        assert!(e.reason.contains(needle), "{e} lacks {needle:?}");
        e
    }

    #[test]
    fn abi_describes_the_private_leaf() {
        let a = Abi::qt53_k640();
        let regs: Vec<_> = a.args().iter().map(|r| (r.reg(), r.bytes())).collect();
        assert_eq!(regs, [(7, 340), (6, 2560), (2, 20)]);
        assert_eq!(
            (a.result_vec(), a.result_bytes(), a.vector_regs()),
            (0, 4, 16)
        );
        for r in [3, 5, 12, 13, 14, 15] {
            assert_ne!(a.callee_saved() >> r & 1, 0, "register {r}");
        }
        assert_eq!(a.callee_saved() >> RSP & 1, 0);
    }

    #[test]
    fn a_small_valid_leaf_verifies_with_facts() {
        let items = leaf();
        let lifted = build(&items, None);
        let f = verify_leaf(&lifted, Abi::qt53_k640()).unwrap();
        assert_eq!(f.inst_count(), 20);
        assert_eq!(f.code_bytes(), lifted.functions()[0].size());
        let code: u64 = items.iter().map(|i| u64::from(i.len)).sum();
        assert_eq!(f.code_bytes(), code);
        assert_eq!(f.fma_count(), 1);
        assert_eq!(f.form_count(FormId::Vfmadd231psZZm), 1);
        assert_eq!(f.form_count(FormId::Vextractf64x4YZi), 2);
        assert_eq!(f.form_count(FormId::VmulssXXX), 1);
        assert_eq!(f.form_count(FormId::Ret), 1);
        assert_eq!(f.form_counts().iter().sum::<u32>(), 20);
        // multishift, fma, cvtph2ps, vmulss m32; pure loads do not count.
        assert_eq!(f.load_folds(), 4);
        assert_eq!(f.spill_bytes(), 0);
        assert_eq!(f.vector_live_high_water(), 4);
        assert_eq!(f.longest_raw_chain(), 14);
        assert_eq!(f.arg_interval(0), Some((8, 15)));
        assert_eq!(f.arg_interval(1), Some((64, 127)));
        assert_eq!(f.arg_interval(2), Some((0, 19)));
        assert_eq!(f.arg_interval(3), None);
        assert_eq!(f.constant_bytes_read(), 68);
        let want = Features::AVX512F
            .union(Features::AVX512VBMI)
            .union(Features::AVX)
            .union(Features::F16C);
        assert_eq!(f.features(), want);
    }

    #[test]
    fn rereading_the_same_constant_counts_once() {
        let mut items = leaf();
        let again = rip(
            c(
                FormId::VpbroadcastdZm,
                [z(10), m(Base::Rip, 0, 4), None, None],
            ),
            64,
        );
        items.insert(2, again);
        let f = verify(&items).unwrap();
        assert_eq!(f.constant_bytes_read(), 68);
        assert_eq!(f.inst_count(), 21);
    }

    #[test]
    fn rejects_a_read_of_an_undefined_vector_byte() {
        let mut items = leaf();
        items.remove(0); // the control load: multishift now reads undefined ZMM2
        let e = reject(&items, "undefined bytes");
        assert!(e.reason.contains("ZMM2"), "{e}");
        // ZMM1 broadcast (10 bytes) and the zero idiom (6) precede the multishift.
        assert_eq!(e.pc, 16);
    }

    #[test]
    fn rejects_a_read_of_a_never_written_register() {
        // XMM10 is never written.
        let mut items = leaf();
        items[16] = it(n(FormId::VmulssXXX, [x(0), x(0), x(10)]), 4);
        reject(&items, "undefined bytes");
    }

    #[test]
    fn rejects_zmm16_and_above() {
        let mut items = leaf();
        items.insert(18, it(n(FormId::VpxordZZZ, [z(16), z(16), z(16)]), 6));
        reject(&items, "ZMM16");
        let mut items = leaf();
        items[2] = it(n(FormId::VpxordZZZ, [z(31), z(2), z(2)]), 6);
        reject(&items, "ZMM31");
    }

    #[test]
    fn rejects_missing_or_misplaced_vzeroupper() {
        let mut items = leaf();
        items.remove(18);
        reject(&items, "vzeroupper");
        // A vector write between vzeroupper and ret.
        let mut items = leaf();
        items.insert(19, it(n(FormId::VpxordZZZ, [z(9), z(9), z(9)]), 6));
        reject(&items, "vzeroupper");
        // vzeroupper before the last computation, not before ret.
        let mut items = leaf();
        let zu = items.remove(18);
        items.insert(17, zu);
        reject(&items, "vzeroupper");
    }

    #[test]
    fn rejects_ret_not_last_or_twice() {
        // As built, the lifter's own edges already expose a mid-stream ret.
        let mut items = leaf();
        items.insert(18, it(c(FormId::Ret, [None; 4]), 1));
        let e = reject(&items, "return edge is not from the last");
        assert!(e.pc > 0);
        // With a consistent edge set (one Return, from the last instruction)
        // the instruction stream itself still rejects the early ret.
        for extra in [18, 20] {
            let mut items = leaf();
            items.insert(extra, it(c(FormId::Ret, [None; 4]), 1));
            let all = build(&items, None);
            let last = all.functions()[0].insts().last().unwrap().pc();
            let mut edges = all.edges().to_vec();
            edges.retain(|e| e.kind() != EdgeKind::Return || e.from() == last);
            let lifted = build(&items, Some(edges));
            let e = verify_leaf(&lifted, Abi::qt53_k640()).unwrap_err();
            assert_eq!(e.stage, Stage::Abi);
            assert!(e.reason.contains("ret is not the last"), "{e}");
        }
        // The last instruction is not a ret at all: no return edge exists...
        let mut items = leaf();
        items.pop();
        let e = reject(&items, "0 return edges");
        assert_eq!(e.section, 1);
        // ...and even with a return edge claimed, the stream is what is proved.
        let all = build(&items, None);
        let last = all.functions()[0].insts().last().unwrap().pc();
        let mut edges = all.edges().to_vec();
        edges.push(Edge::new(0, last, None, EdgeKind::Return));
        let e = verify_leaf(&build(&items, Some(edges)), Abi::qt53_k640()).unwrap_err();
        assert!(e.reason.contains("last instruction is not ret"), "{e}");
        // Extra return edge only.
        let lifted = build(&leaf(), None);
        let mut edges = lifted.edges().to_vec();
        let last = edges.last().unwrap().from();
        edges.push(Edge::new(0, last, None, EdgeKind::Return));
        let l = Lifted::new(
            lifted.functions().to_vec(),
            edges,
            lifted.fixups().to_vec(),
            lifted.data().to_vec(),
            [0; 32],
        )
        .unwrap();
        let e = verify_leaf(&l, Abi::qt53_k640()).unwrap_err();
        assert_eq!(e.stage, Stage::Abi);
        assert!(e.reason.contains("return edges"), "{e}");
    }

    #[test]
    fn rejects_branch_and_call_edges() {
        for kind in [EdgeKind::Branch, EdgeKind::Call] {
            let lifted = build(&leaf(), None);
            let mut edges = lifted.edges().to_vec();
            edges.insert(3, Edge::new(0, 0, Some(0), kind));
            let l = Lifted::new(
                lifted.functions().to_vec(),
                edges,
                lifted.fixups().to_vec(),
                lifted.data().to_vec(),
                [0; 32],
            )
            .unwrap();
            let e = verify_leaf(&l, Abi::qt53_k640()).unwrap_err();
            assert_eq!(e.stage, Stage::Abi);
            assert!(e.reason.contains("straight-line"), "{e}");
        }
        // A fallthrough that skips an instruction is not the stream.
        let lifted = build(&leaf(), None);
        let mut edges = lifted.edges().to_vec();
        edges[0] = Edge::new(0, 0, Some(0x1000), EdgeKind::Fallthrough);
        let l = Lifted::new(
            lifted.functions().to_vec(),
            edges,
            lifted.fixups().to_vec(),
            lifted.data().to_vec(),
            [0; 32],
        )
        .unwrap();
        assert!(verify_leaf(&l, Abi::qt53_k640()).is_err());
    }

    #[test]
    fn rejects_argument_reads_out_of_bounds() {
        // RSI: 2560 bytes; the last full line is [2496, 2560).
        let mut items = leaf();
        items[6] = it(n(FormId::Vfmadd231psZZm, [z(4), z(3), g(RSI, 2496, 64)]), 8);
        let f = verify(&items).unwrap();
        assert_eq!(f.arg_interval(1), Some((2496, 2559)));
        items[6] = it(n(FormId::Vfmadd231psZZm, [z(4), z(3), g(RSI, 2497, 64)]), 8);
        let e = reject(&items, "argument 1");
        assert!(e.reason.contains("2560"), "{e}");
        items[6] = it(n(FormId::Vfmadd231psZZm, [z(4), z(3), g(RSI, -4, 64)]), 8);
        reject(&items, "argument 1");
        // RDX: 20 bytes.
        let mut items = leaf();
        items[17] = it(n(FormId::VmulssXXm, [x(0), x(0), g(RDX, 17, 4)]), 5);
        reject(&items, "argument 2");
        // RDI: 340 bytes.
        let mut items = leaf();
        items[3] = it(
            n(FormId::VpmultishiftqbZZmb, [z(3), z(2), g(RDI, 336, 8)]),
            7,
        );
        reject(&items, "argument 0");
    }

    #[test]
    fn rejects_reads_past_the_constant_section() {
        let mut items = leaf();
        items[0] = rip(
            c(FormId::Vmovdqu64Zm, [z(2), m(Base::Rip, 0, 64), None, None]),
            8,
        );
        let e = reject(&items, "outside its constant section");
        assert_eq!(e.pc, 0);
        let mut items = leaf();
        items[1] = rip(
            c(
                FormId::VpbroadcastdZm,
                [z(1), m(Base::Rip, 0, 4), None, None],
            ),
            65,
        );
        reject(&items, "outside its constant section");
        // A RIP operand without a fixup cannot be resolved.
        let mut items = leaf();
        items[1].rip = None;
        reject(&items, "no fixup");
    }

    #[test]
    fn rejects_reads_through_a_non_argument_base() {
        // RSP is defined at entry but is not an argument.
        let mut items = leaf();
        items[17] = it(n(FormId::VmulssXXm, [x(0), x(0), g(RSP, 8, 4)]), 5);
        reject(&items, "not an argument");
        // RCX is neither defined nor an argument.
        let mut items = leaf();
        items[17] = it(n(FormId::VmulssXXm, [x(0), x(0), g(1, 0, 4)]), 5);
        reject(&items, "not an argument");
        // An indexed operand is not an argument interval.
        let mut items = leaf();
        let idx = Mem::new(Base::Gpr(RDX), Some(RSI), 4, 0, 4).unwrap();
        items[17] = it(
            n(FormId::VmulssXXm, [x(0), x(0), Some(Operand::Mem(idx))]),
            6,
        );
        reject(&items, "indexed or base-less");
        // A base-less absolute operand.
        let mut items = leaf();
        items[17] = it(n(FormId::VmulssXXm, [x(0), x(0), m(Base::None, 16, 4)]), 9);
        reject(&items, "indexed or base-less");
    }

    #[test]
    fn rejects_the_wrong_function_count() {
        let items = leaf();
        let one = build(&items, None);
        let f = one.functions()[0].clone();
        let two = Lifted::new(
            vec![f.clone(), f],
            one.edges().to_vec(),
            one.fixups().to_vec(),
            one.data().to_vec(),
            [0; 32],
        )
        .unwrap();
        let e = verify_leaf(&two, Abi::qt53_k640()).unwrap_err();
        assert_eq!(e.stage, Stage::Abi);
        assert!(e.reason.contains("2 functions"), "{e}");
    }

    #[test]
    fn rejects_an_undefined_result() {
        let items = vec![
            it(c(FormId::Vzeroupper, [None; 4]), 3),
            it(c(FormId::Ret, [None; 4]), 1),
        ];
        let e = reject(&items, "not all defined at ret");
        assert_eq!(e.pc, 3);
        // A result computed in XMM1 leaves XMM0 untouched.
        let mut items = leaf();
        items[14] = it(n(FormId::VaddssXXX, [x(1), x(7), x(8)]), 4);
        items[16] = it(n(FormId::VmulssXXX, [x(1), x(1), x(9)]), 4);
        items[17] = it(n(FormId::VmulssXXm, [x(1), x(1), g(RDX, 16, 4)]), 5);
        reject(&items, "not all defined at ret");
    }

    #[test]
    fn a_bare_leaf_with_a_defined_result_is_enough() {
        // The minimum: define XMM0 from the third argument, clean, return.
        let items = vec![
            it(n(FormId::Vcvtph2psXm, [x(0), g(RDX, 0, 8), None]), 5),
            it(c(FormId::Vzeroupper, [None; 4]), 3),
            it(c(FormId::Ret, [None; 4]), 1),
        ];
        let f = verify(&items).unwrap();
        assert_eq!(f.inst_count(), 3);
        assert_eq!(f.longest_raw_chain(), 1);
        assert_eq!(f.vector_live_high_water(), 1);
        assert_eq!(f.load_folds(), 1);
        assert_eq!(f.arg_interval(2), Some((0, 7)));
        assert_eq!(f.arg_interval(0), None);
        assert_eq!(f.constant_bytes_read(), 0);
    }

    #[test]
    fn effects_errors_are_relocated_to_the_pc() {
        // An undefined read in the middle carries that instruction's PC.
        let mut items = leaf();
        items[4] = it(n(FormId::VpanddZZZ, [z(3), z(3), z(12)]), 6);
        let lifted = build(&items, None);
        let pc = lifted.functions()[0].insts()[4].pc();
        let e = verify_leaf(&lifted, Abi::qt53_k640()).unwrap_err();
        assert_eq!((e.stage, e.pc, e.section), (Stage::Abi, pc, 1));
    }
}
