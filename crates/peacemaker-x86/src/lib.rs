// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! PeaceMaker for x86-64: a small offline typed emitter (design
//! `PM-CPU-DESIGN.md`, Amendment 1, §4 "D0 → M1").
//!
//! This file owns the wire-independent types every other seat builds on. The
//! spelling of the types is the seat contract. Values are built through
//! validating constructors; fields are not public, so a validated value cannot be
//! mutated into an invalid one from outside the crate. No type embeds opcode
//! bytes.
//!
//! * [`FormId`] ids `0..=18` are the nineteen **authored** forms (A), frozen in
//!   declaration order. Forms witnessed only in the rustc object (R) are appended
//!   with ids `>= 19` after M0 evidence, preserving every A id and signature.
//! * [`Reg`] indices are architectural numbers; `Gpr(_, High8)` denotes AH..BH
//!   (numbers 4..=7). [`Mem::disp`] is the effective byte displacement;
//!   [`Operand::Rel`] is the signed encoded displacement.
//! * This crate is a build-time compiler. It must never be a normal dependency of
//!   a runtime crate (see the leak test in `peacemaker-ir`).

#![forbid(unsafe_code)]

use core::fmt;

pub mod decode;
pub mod effects;
pub mod elf;
pub mod emit;
pub mod encode;
pub mod lift;
pub mod model;
pub mod qt53;
pub mod table;

/// Form ids. `repr(u16)` and the declaration order are frozen (R4): ids
/// `0..=18` are the authored (A) forms; ids `19..=37` are the R-only forms
/// witnessed in the M0 rustc object (`tests/fixtures/qt53-forms.json`),
/// appended after M0 in order of first appearance; id 38, `call rel32`, is the
/// one R form the M0 pin does not contain (it fully inlines) but R6 requires
/// for its local-call closure fixture. R forms are identity-only: `effects`
/// and `model` return `Stage::Unsupported` for them.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FormId {
    Vmovdqu64Zm = 0,
    VpbroadcastdZm,
    VpmultishiftqbZZmb,
    VpanddZZZ,
    Vcvtdq2psZZ,
    Vfmadd231psZZm,
    Vextractf64x4YZi,
    VpxordZZZ,
    VaddpsYYY,
    Vextractf128XYi,
    VaddpsXXX,
    VhaddpsXXX,
    Vcvtph2psXm,
    VmovshdupXX,
    VmulssXXX,
    VmulssXXm,
    VaddssXXX,
    Vzeroupper,
    Ret,
    // R-only forms, M0 witnesses (first PC in the fixture function).
    /// `mov r/m64, r64` — REX.W 89 /r (pc 0).
    MovRm64R64,
    /// `shr r/m64, imm8` — REX.W C1 /5 ib (pc 3).
    ShrRm64I8,
    /// `cmp r/m64, imm32` — REX.W 81 /7 id, sign-extended (pc 7).
    CmpRm64I32,
    /// `jb rel32` — 0F 82 cd (pc 14).
    JbRel32,
    /// `lea r64, m` — REX.W 8D /r (pc 20).
    LeaR64M,
    /// `vxorps xmm, xmm, xmm` — VEX.128.0F.WIG 57 /r (pc 34).
    VxorpsXXX,
    /// `xor r/m32, r32` — 31 /r (pc 38).
    XorRm32R32,
    /// `vmovdqa64 zmm, m512` — EVEX.512.66.0F.W1 6F /r (pc 41).
    Vmovdqa64Zm,
    /// `nop r/m16` — 66 0F 1F /0, operand never accessed (pc 65).
    NopRm16,
    /// `vfmadd132ps zmm, zmm, m512` — EVEX.512.66.0F38.W0 98 /r (pc 162).
    Vfmadd132psZZm,
    /// `vinsertps xmm, xmm, xmm, imm8` — VEX.128.66.0F3A.WIG 21 /r ib (pc 580).
    VinsertpsXXXi,
    /// `vmovsd xmm, m64` — VEX.LIG.F2.0F.WIG 10 /r (pc 586).
    VmovsdXm,
    /// `vmulps xmm, xmm, xmm` — VEX.128.0F.WIG 59 /r (pc 592).
    VmulpsXXX,
    /// `add r/m64, imm32` — REX.W 81 /0 id, sign-extended (pc 626).
    AddRm64I32,
    /// `add r/m64, imm8` — REX.W 83 /0 ib, sign-extended (pc 640).
    AddRm64I8,
    /// `cmp r/m64, r64` — REX.W 39 /r (pc 644).
    CmpRm64R64,
    /// `jae rel32` — 0F 83 cd (pc 659).
    JaeRel32,
    /// `shl r/m64, imm8` — REX.W C1 /4 ib (pc 668).
    ShlRm64I8,
    /// `jmp rel8` — EB cb (pc 1035).
    JmpRel8,
    /// `call rel32` — E8 cd, to a local non-interposable function (R6;
    /// exercised by a synthetic fixture, absent from the M0 pin).
    CallRel32,
}

impl FormId {
    /// Number of authored (A) forms; the first R id.
    pub const A_COUNT: u16 = 19;

    /// Number of R-only forms.
    pub const R_COUNT: u16 = 20;

    /// Every A form in id order.
    pub const ALL: [FormId; 19] = [
        FormId::Vmovdqu64Zm,
        FormId::VpbroadcastdZm,
        FormId::VpmultishiftqbZZmb,
        FormId::VpanddZZZ,
        FormId::Vcvtdq2psZZ,
        FormId::Vfmadd231psZZm,
        FormId::Vextractf64x4YZi,
        FormId::VpxordZZZ,
        FormId::VaddpsYYY,
        FormId::Vextractf128XYi,
        FormId::VaddpsXXX,
        FormId::VhaddpsXXX,
        FormId::Vcvtph2psXm,
        FormId::VmovshdupXX,
        FormId::VmulssXXX,
        FormId::VmulssXXm,
        FormId::VaddssXXX,
        FormId::Vzeroupper,
        FormId::Ret,
    ];

    /// Every R-only form in id order.
    pub const R: [FormId; 20] = [
        FormId::MovRm64R64,
        FormId::ShrRm64I8,
        FormId::CmpRm64I32,
        FormId::JbRel32,
        FormId::LeaR64M,
        FormId::VxorpsXXX,
        FormId::XorRm32R32,
        FormId::Vmovdqa64Zm,
        FormId::NopRm16,
        FormId::Vfmadd132psZZm,
        FormId::VinsertpsXXXi,
        FormId::VmovsdXm,
        FormId::VmulpsXXX,
        FormId::AddRm64I32,
        FormId::AddRm64I8,
        FormId::CmpRm64R64,
        FormId::JaeRel32,
        FormId::ShlRm64I8,
        FormId::JmpRel8,
        FormId::CallRel32,
    ];

    /// The wire id.
    pub const fn id(self) -> u16 {
        self as u16
    }

    /// Whether this is an authored (A) form.
    pub const fn is_authored(self) -> bool {
        self.id() < Self::A_COUNT
    }

    /// The form with wire id `id` (A or R), if any.
    pub fn from_id(id: u16) -> Option<FormId> {
        let i = usize::from(id);
        Self::ALL
            .get(i)
            .or_else(|| Self::R.get(i.checked_sub(Self::ALL.len())?))
            .copied()
    }

    /// Every form, A then R, in id order.
    pub fn every() -> impl Iterator<Item = FormId> {
        Self::ALL.into_iter().chain(Self::R)
    }

    /// The operand class/width signature of the form, in Intel operand order
    /// (the same order as the row's slots and [`Inst::args`]). The table
    /// supplies encodings; this supplies meaning.
    pub const fn classes(self) -> [OperandClass; 4] {
        use OperandClass::{Agen, Gpr, Imm, Mem, None as N, Rel, X, Y, Z};
        const Q: OperandClass = Gpr(GprWidth::W64);
        const D: OperandClass = Gpr(GprWidth::W32);
        match self {
            FormId::Vmovdqu64Zm => [Z, Mem(64), N, N],
            FormId::VpbroadcastdZm => [Z, Mem(4), N, N],
            FormId::VpmultishiftqbZZmb => [Z, Z, Mem(8), N],
            FormId::VpanddZZZ | FormId::VpxordZZZ => [Z, Z, Z, N],
            FormId::Vcvtdq2psZZ => [Z, Z, N, N],
            FormId::Vfmadd231psZZm => [Z, Z, Mem(64), N],
            FormId::Vextractf64x4YZi => [Y, Z, Imm(Width::B8), N],
            FormId::VaddpsYYY => [Y, Y, Y, N],
            FormId::Vextractf128XYi => [X, Y, Imm(Width::B8), N],
            FormId::VaddpsXXX | FormId::VhaddpsXXX | FormId::VmulssXXX | FormId::VaddssXXX => {
                [X, X, X, N]
            }
            FormId::Vcvtph2psXm => [X, Mem(8), N, N],
            FormId::VmovshdupXX => [X, X, N, N],
            FormId::VmulssXXm => [X, X, Mem(4), N],
            FormId::Vzeroupper | FormId::Ret => [N, N, N, N],
            FormId::MovRm64R64 | FormId::CmpRm64R64 => [Q, Q, N, N],
            FormId::ShrRm64I8 | FormId::ShlRm64I8 | FormId::AddRm64I8 => [Q, Imm(Width::B8), N, N],
            FormId::CmpRm64I32 | FormId::AddRm64I32 => [Q, Imm(Width::B32), N, N],
            FormId::JbRel32 | FormId::JaeRel32 | FormId::CallRel32 => [Rel(Width::B32), N, N, N],
            FormId::JmpRel8 => [Rel(Width::B8), N, N, N],
            FormId::LeaR64M => [Q, Agen, N, N],
            FormId::XorRm32R32 => [D, D, N, N],
            FormId::NopRm16 => [Agen, N, N, N],
            FormId::VxorpsXXX | FormId::VmulpsXXX => [X, X, X, N],
            FormId::Vmovdqa64Zm => [Z, Mem(64), N, N],
            FormId::Vfmadd132psZZm => [Z, Z, Mem(64), N],
            FormId::VinsertpsXXXi => [X, X, X, Imm(Width::B8)],
            FormId::VmovsdXm => [X, Mem(8), N, N],
        }
    }
}

/// Width of a general-purpose register view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GprWidth {
    Low8,
    High8,
    W16,
    W32,
    W64,
}

/// An architectural register. Indices are architectural numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reg {
    Gpr(u8, GprWidth),
    X(u8),
    Y(u8),
    Z(u8),
    K(u8),
}

impl Reg {
    /// Checked constructor for a general-purpose register view. `High8`
    /// (AH, CH, DH, BH) is architectural numbers 4..=7; all others `0..=15`.
    pub fn gpr(index: u8, width: GprWidth) -> Result<Reg> {
        Reg::Gpr(index, width).validated()
    }

    /// Checked XMM (`0..=31`).
    pub fn x(index: u8) -> Result<Reg> {
        Reg::X(index).validated()
    }

    /// Checked YMM (`0..=31`).
    pub fn y(index: u8) -> Result<Reg> {
        Reg::Y(index).validated()
    }

    /// Checked ZMM (`0..=31`).
    pub fn z(index: u8) -> Result<Reg> {
        Reg::Z(index).validated()
    }

    /// Checked opmask register (`0..=7`).
    pub fn k(index: u8) -> Result<Reg> {
        Reg::K(index).validated()
    }

    /// Returns `self` if its index is architecturally valid.
    pub fn validated(self) -> Result<Reg> {
        let ok = match self {
            Reg::Gpr(i, GprWidth::High8) => (4..=7).contains(&i),
            Reg::Gpr(i, _) => i < 16,
            Reg::X(i) | Reg::Y(i) | Reg::Z(i) => i < 32,
            Reg::K(i) => i < 8,
        };
        if ok {
            Ok(self)
        } else {
            Err(Error::table(format!(
                "register index out of range: {self:?}"
            )))
        }
    }
}

/// Memory addressing base.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Base {
    None,
    Rip,
    Gpr(u8),
}

/// A memory operand. `disp` is the effective byte displacement; `bytes` is the
/// access width in bytes, or `0` for an address that is generated but never
/// accessed (`lea`, multi-byte `nop`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mem {
    base: Base,
    index: Option<u8>,
    scale: u8,
    disp: i32,
    bytes: u8,
}

impl Mem {
    /// Validated constructor. Rejects a base or index `>= 16`, RSP (4) as an
    /// index, a scale outside `{1,2,4,8}`, an index with a RIP base, a scale other
    /// than 1 without an index, and an access width outside
    /// `{0,1,2,4,8,16,32,64}` (`0`: address generation only).
    pub fn new(base: Base, index: Option<u8>, scale: u8, disp: i32, bytes: u8) -> Result<Mem> {
        let bad = |why: &str| Err(Error::table(format!("invalid memory operand: {why}")));
        if matches!(base, Base::Gpr(b) if b >= 16) {
            return bad("base register >= 16");
        }
        if !matches!(scale, 1 | 2 | 4 | 8) {
            return bad("scale not in {1,2,4,8}");
        }
        match index {
            Some(i) if i >= 16 => return bad("index register >= 16"),
            Some(4) => return bad("RSP cannot be an index"),
            Some(_) if base == Base::Rip => return bad("RIP-relative has no index"),
            None if scale != 1 => return bad("scale without an index"),
            _ => {}
        }
        if !matches!(bytes, 0 | 1 | 2 | 4 | 8 | 16 | 32 | 64) {
            return bad("access width not in {0,1,2,4,8,16,32,64}");
        }
        Ok(Mem {
            base,
            index,
            scale,
            disp,
            bytes,
        })
    }

    pub fn base(&self) -> Base {
        self.base
    }
    pub fn index(&self) -> Option<u8> {
        self.index
    }
    pub fn scale(&self) -> u8 {
        self.scale
    }
    pub fn disp(&self) -> i32 {
        self.disp
    }
    pub fn bytes(&self) -> u8 {
        self.bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operand {
    Reg(Reg),
    Mem(Mem),
    /// Immediate bits at `Choices::imm` width, interpreted by the row.
    Imm(u64),
    /// Signed encoded branch displacement from the end of the instruction.
    Rel(i32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    Legacy,
    Vex,
    Evex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Prefix {
    Legacy,
    Rex,
    Vex2,
    Vex3,
    Evex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Map {
    Primary,
    M0f,
    M0f38,
    M0f3a,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pp {
    None,
    P66,
    F3,
    F2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Width {
    None,
    B8,
    B16,
    B32,
    B64,
}

impl Width {
    /// Size in bytes.
    pub const fn bytes(self) -> u8 {
        match self {
            Width::None => 0,
            Width::B8 => 1,
            Width::B16 => 2,
            Width::B32 => 4,
            Width::B64 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModRm {
    None,
    RegRm,
    /// `/digit` opcode extension, `0..=7`.
    Digit(u8),
    OpcodeReg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    None,
    Reg,
    Rm,
    Vvvv,
    OpcodeReg,
    Imm,
    Rel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    None,
    Read,
    Write,
    ReadWrite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Field {
    Fixed(u8),
    Ignored,
}

/// CPUID and OS requirements of one row, as a bit set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Features(u32);

impl Features {
    pub const NONE: Features = Features(0);
    pub const AVX: Features = Features(1 << 0);
    pub const AVX2: Features = Features(1 << 1);
    pub const FMA: Features = Features(1 << 2);
    pub const F16C: Features = Features(1 << 3);
    pub const AVX512F: Features = Features(1 << 4);
    pub const AVX512VBMI: Features = Features(1 << 5);
    /// Reserved for the dispatch check (OS vector-state eligibility, not CPUID).
    pub const OS_VECTOR_STATE: Features = Features(1 << 6);

    /// Mask of the defined bits. Additional observed requirements get new bits,
    /// never an alias.
    pub const DEFINED: u32 = 0x7f;

    /// Validated construction from raw bits.
    pub fn from_bits(bits: u32) -> Result<Features> {
        if bits & !Self::DEFINED != 0 {
            return Err(Error::table(format!("undefined feature bits {bits:#x}")));
        }
        Ok(Features(bits))
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn union(self, other: Features) -> Features {
        Features(self.0 | other.0)
    }

    pub const fn contains(self, other: Features) -> bool {
        self.0 & other.0 == other.0
    }
}

/// One physical encoding form. Built by `table.rs` through [`Row::new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    id: FormId,
    family: Family,
    map: Map,
    opcode: u8,
    pp: Pp,
    w: Field,
    ll: Field,
    modrm: ModRm,
    slots: [Slot; 4],
    access: [Access; 4],
    imm: Width,
    signed: bool,
    mem_bytes: u8,
    tuple_n: u8,
    broadcast: bool,
    cpuid: Features,
}

impl Row {
    /// Validated constructor. Checks: a slot is `None` exactly when its access
    /// is `None`; slots are packed from the front and not repeated; a `/digit`
    /// is `0..=7`; a fixed `W` is `<= 1` and a fixed `L'L` is `<= 3`; `tuple_n`
    /// and `mem_bytes` are `0` or a power of two `<= 64`; an immediate or
    /// relative slot has a non-`None` `imm` width (and vice versa); a `Vvvv`
    /// slot is not in a legacy row; `tuple_n` and `broadcast` appear only in an
    /// EVEX row.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: FormId,
        family: Family,
        map: Map,
        opcode: u8,
        pp: Pp,
        w: Field,
        ll: Field,
        modrm: ModRm,
        slots: [Slot; 4],
        access: [Access; 4],
        imm: Width,
        signed: bool,
        mem_bytes: u8,
        tuple_n: u8,
        broadcast: bool,
        cpuid: Features,
    ) -> Result<Row> {
        let bad = |why: &str| Err(Error::table(format!("row {id:?}: {why}")));
        if let ModRm::Digit(d) = modrm {
            if d > 7 {
                return bad("/digit > 7");
            }
        }
        if matches!(w, Field::Fixed(v) if v > 1) {
            return bad("fixed W > 1");
        }
        if matches!(ll, Field::Fixed(v) if v > 3) {
            return bad("fixed L'L > 3");
        }
        if tuple_n != 0 && !(tuple_n.is_power_of_two() && tuple_n <= 64) {
            return bad("tuple_n not 0 or a power of two <= 64");
        }
        if mem_bytes != 0 && !(mem_bytes.is_power_of_two() && mem_bytes <= 64) {
            return bad("mem_bytes not 0 or a power of two <= 64");
        }
        if (tuple_n != 0 || broadcast) && family != Family::Evex {
            return bad("tuple_n / broadcast outside EVEX");
        }
        let mut seen_none = false;
        let mut has_imm = false;
        for (i, (s, a)) in slots.iter().zip(access.iter()).enumerate() {
            if (*s == Slot::None) != (*a == Access::None) {
                return bad("slot and access disagree about presence");
            }
            if *s == Slot::None {
                seen_none = true;
                continue;
            }
            if seen_none {
                return bad("slots not packed from the front");
            }
            if slots[..i].contains(s) {
                return bad("duplicate slot");
            }
            if *s == Slot::Vvvv && family == Family::Legacy {
                return bad("vvvv slot in a legacy row");
            }
            has_imm |= matches!(s, Slot::Imm | Slot::Rel);
        }
        if has_imm != (imm != Width::None) {
            return bad("imm width and imm/rel slot disagree");
        }
        Ok(Row {
            id,
            family,
            map,
            opcode,
            pp,
            w,
            ll,
            modrm,
            slots,
            access,
            imm,
            signed,
            mem_bytes,
            tuple_n,
            broadcast,
            cpuid,
        })
    }

    pub fn id(&self) -> FormId {
        self.id
    }
    pub fn family(&self) -> Family {
        self.family
    }
    pub fn map(&self) -> Map {
        self.map
    }
    pub fn opcode(&self) -> u8 {
        self.opcode
    }
    pub fn pp(&self) -> Pp {
        self.pp
    }
    pub fn w(&self) -> Field {
        self.w
    }
    pub fn ll(&self) -> Field {
        self.ll
    }
    pub fn modrm(&self) -> ModRm {
        self.modrm
    }
    pub fn slots(&self) -> &[Slot; 4] {
        &self.slots
    }
    pub fn access(&self) -> &[Access; 4] {
        &self.access
    }
    pub fn imm(&self) -> Width {
        self.imm
    }
    pub fn signed(&self) -> bool {
        self.signed
    }
    pub fn mem_bytes(&self) -> u8 {
        self.mem_bytes
    }
    pub fn tuple_n(&self) -> u8 {
        self.tuple_n
    }
    pub fn broadcast(&self) -> bool {
        self.broadcast
    }
    pub fn cpuid(&self) -> Features {
        self.cpuid
    }
}

/// Validated encoding choices, kept separate from operand meaning. Construct
/// with [`Choices::canonical`] or [`Choices::new`]. Field meanings, shared by
/// `decode` and `encode`:
///
/// * `prefix`: the prefix kind actually used (`Vex2` vs `Vex3` is preserved).
/// * `legacy`: the ordered legacy prefix bytes before REX/VEX/EVEX.
/// * `w`: the encoded W bit (REX.W, VEX.W, EVEX.W); always `false` for `Vex2`.
///   For a `W`-ignored row it is whatever the encoding carried.
/// * `ll`: the encoded VEX.L (`0..=1`) or EVEX.L'L (`0..=3`), also for an
///   `L`-ignored row.
/// * `sib`: a SIB byte is present; `sib_scale_if_no_index`: its `ss` bits when
///   it carries no index (otherwise `0`).
/// * `disp`: the encoded displacement width; an EVEX `B8` is the compressed
///   `disp8*N`. `imm`: the encoded immediate width (equal to the row's).
/// * `mask`/`zero`/`b`: EVEX `aaa` (`None` for `aaa=0`), `z` and `b`.
/// * `ignored_ext`: extension bits the encoding carries but the operands do
///   not consume and the manual marks ignored (never reserved), in
///   architectural (un-inverted) polarity: bit 0 R, bit 1 X, bit 2 B, bit 3
///   EVEX R', bit 4 EVEX V'. Reserved values are rejected, never stored.
///   Canonical new code stores `0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Choices {
    prefix: Prefix,
    legacy: [u8; 14],
    legacy_len: u8,
    w: bool,
    ll: u8,
    sib: bool,
    sib_scale_if_no_index: u8,
    disp: Width,
    imm: Width,
    mask: Option<u8>,
    zero: bool,
    b: bool,
    ignored_ext: u8,
}

impl Choices {
    /// Canonical choices for `prefix`: no legacy bytes, `W=0`, `L'L=0`, no SIB, no
    /// displacement or immediate, no mask, `b` clear.
    pub const fn canonical(prefix: Prefix) -> Choices {
        Choices {
            prefix,
            legacy: [0; 14],
            legacy_len: 0,
            w: false,
            ll: 0,
            sib: false,
            sib_scale_if_no_index: 0,
            disp: Width::None,
            imm: Width::None,
            mask: None,
            zero: false,
            b: false,
            ignored_ext: 0,
        }
    }

    /// Validated constructor. Checks: at most 14 legacy bytes; `ll <= 3`;
    /// `sib_scale_if_no_index <= 3`; a displacement width of `None`, `B8` or
    /// `B32`; a mask register `<= 7`; and that masking, zeroing and `b` appear
    /// only with an EVEX prefix (zeroing only with a mask).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        prefix: Prefix,
        legacy: &[u8],
        w: bool,
        ll: u8,
        sib: bool,
        sib_scale_if_no_index: u8,
        disp: Width,
        imm: Width,
        mask: Option<u8>,
        zero: bool,
        b: bool,
        ignored_ext: u8,
    ) -> Result<Choices> {
        let bad = |why: &str| Err(Error::table(format!("invalid encoding choices: {why}")));
        if legacy.len() > 14 {
            return bad("more than 14 legacy prefix bytes");
        }
        if ll > 3 {
            return bad("L'L > 3");
        }
        if sib_scale_if_no_index > 3 {
            return bad("SIB scale field > 3");
        }
        if !matches!(disp, Width::None | Width::B8 | Width::B32) {
            return bad("displacement width not none/8/32");
        }
        if matches!(mask, Some(m) if m > 7) {
            return bad("mask register > 7");
        }
        if (mask.is_some() || zero || b) && prefix != Prefix::Evex {
            return bad("mask, zeroing or b outside EVEX");
        }
        if zero && mask.is_none() {
            return bad("zeroing without a mask");
        }
        let mut buf = [0u8; 14];
        buf[..legacy.len()].copy_from_slice(legacy);
        Ok(Choices {
            prefix,
            legacy: buf,
            legacy_len: legacy.len() as u8,
            w,
            ll,
            sib,
            sib_scale_if_no_index,
            disp,
            imm,
            mask,
            zero,
            b,
            ignored_ext,
        })
    }

    pub fn prefix(&self) -> Prefix {
        self.prefix
    }
    /// The ordered legacy prefix bytes in use.
    pub fn legacy(&self) -> &[u8] {
        &self.legacy[..usize::from(self.legacy_len)]
    }
    pub fn w(&self) -> bool {
        self.w
    }
    pub fn ll(&self) -> u8 {
        self.ll
    }
    pub fn sib(&self) -> bool {
        self.sib
    }
    pub fn sib_scale_if_no_index(&self) -> u8 {
        self.sib_scale_if_no_index
    }
    pub fn disp(&self) -> Width {
        self.disp
    }
    pub fn imm(&self) -> Width {
        self.imm
    }
    pub fn mask(&self) -> Option<u8> {
        self.mask
    }
    pub fn zero(&self) -> bool {
        self.zero
    }
    pub fn b(&self) -> bool {
        self.b
    }
    pub fn ignored_ext(&self) -> u8 {
        self.ignored_ext
    }
}

/// A typed instruction: a form id, up to four operands in the row's slot order
/// and validated encoding choices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Inst {
    id: FormId,
    args: [Option<Operand>; 4],
    choices: Choices,
}

/// The class and width of one operand position of a [`FormId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OperandClass {
    None,
    Gpr(GprWidth),
    X,
    Y,
    Z,
    K,
    /// A memory operand accessing this many bytes, `>= 1` (for a broadcast
    /// form, one element).
    Mem(u8),
    /// An address that is generated but never accessed (memory operand with
    /// `bytes == 0`).
    Agen,
    /// An immediate encoded at this width.
    Imm(Width),
    /// A relative branch displacement encoded at this width.
    Rel(Width),
}

impl OperandClass {
    /// Whether `op` belongs to this class. Immediates must fit the width as
    /// unsigned bits; relative displacements must fit it as signed values.
    pub fn admits(self, op: Option<Operand>) -> bool {
        let fits_unsigned =
            |v: u64, w: Width| w.bytes() >= 8 || v >> (8 * u32::from(w.bytes())) == 0;
        let fits_signed = |v: i32, w: Width| match w {
            Width::B8 => i8::try_from(v).is_ok(),
            Width::B16 => i16::try_from(v).is_ok(),
            Width::B32 | Width::B64 => true,
            Width::None => false,
        };
        match (self, op) {
            (OperandClass::None, None) => true,
            (OperandClass::Gpr(w), Some(Operand::Reg(Reg::Gpr(_, rw)))) => w == rw,
            (OperandClass::X, Some(Operand::Reg(Reg::X(_))))
            | (OperandClass::Y, Some(Operand::Reg(Reg::Y(_))))
            | (OperandClass::Z, Some(Operand::Reg(Reg::Z(_))))
            | (OperandClass::K, Some(Operand::Reg(Reg::K(_)))) => true,
            (OperandClass::Mem(n), Some(Operand::Mem(m))) => n != 0 && m.bytes == n,
            (OperandClass::Agen, Some(Operand::Mem(m))) => m.bytes == 0,
            (OperandClass::Imm(w), Some(Operand::Imm(v))) => {
                w != Width::None && fits_unsigned(v, w)
            }
            (OperandClass::Rel(w), Some(Operand::Rel(v))) => fits_signed(v, w),
            _ => false,
        }
    }
}

impl Inst {
    /// Builds an instruction for `row`. Checks that an argument is present
    /// exactly where the row has a slot, that each operand's kind fits its slot
    /// (`Reg`/`Vvvv`/`OpcodeReg` take registers, `Rm` a register or memory,
    /// `Imm` an immediate, `Rel` a relative displacement), that every register
    /// is valid, that each operand belongs to the form's [`FormId::classes`],
    /// that the immediate width choice equals the row's and that the prefix
    /// agrees with the row's family.
    pub fn new(row: &Row, args: [Option<Operand>; 4], choices: Choices) -> Result<Inst> {
        let bad = |why: String| Err(Error::table(format!("inst {:?}: {why}", row.id)));
        let family_ok = match row.family {
            Family::Legacy => matches!(choices.prefix, Prefix::Legacy | Prefix::Rex),
            Family::Vex => matches!(choices.prefix, Prefix::Vex2 | Prefix::Vex3),
            Family::Evex => choices.prefix == Prefix::Evex,
        };
        if !family_ok {
            return bad(format!(
                "prefix {:?} does not fit family {:?}",
                choices.prefix, row.family
            ));
        }
        for (i, slot) in row.slots.iter().enumerate() {
            let arg = args[i];
            let ok = match (slot, arg) {
                (Slot::None, None) => true,
                (Slot::Reg | Slot::Vvvv | Slot::OpcodeReg | Slot::Rm, Some(Operand::Reg(r))) => {
                    r.validated()?;
                    true
                }
                (Slot::Rm, Some(Operand::Mem(_))) => true,
                (Slot::Imm, Some(Operand::Imm(_))) => true,
                (Slot::Rel, Some(Operand::Rel(_))) => true,
                _ => false,
            };
            if !ok {
                return bad(format!("operand {i} ({arg:?}) does not fit slot {slot:?}"));
            }
            let class = row.id.classes()[i];
            if !class.admits(arg) {
                return bad(format!("operand {i} ({arg:?}) is not of class {class:?}"));
            }
        }
        if choices.imm != row.imm {
            return bad(format!(
                "immediate width {:?} differs from the row's {:?}",
                choices.imm, row.imm
            ));
        }
        Ok(Inst {
            id: row.id,
            args,
            choices,
        })
    }

    pub fn id(&self) -> FormId {
        self.id
    }
    pub fn args(&self) -> &[Option<Operand>; 4] {
        &self.args
    }
    pub fn choices(&self) -> &Choices {
        &self.choices
    }
}

/// One encoded instruction, at most 15 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Encoded {
    bytes: [u8; 15],
    len: u8,
}

impl Encoded {
    /// Copies `bytes` (`1..=15`).
    pub fn new(bytes: &[u8]) -> Result<Encoded> {
        if bytes.is_empty() || bytes.len() > 15 {
            return Err(Error::new(
                Stage::Encode,
                0,
                0,
                format!("encoded length {} not in 1..=15", bytes.len()),
            ));
        }
        let mut buf = [0u8; 15];
        buf[..bytes.len()].copy_from_slice(bytes);
        Ok(Encoded {
            bytes: buf,
            len: bytes.len() as u8,
        })
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }

    pub fn len(&self) -> usize {
        usize::from(self.len)
    }

    /// Always `false`: an encoded instruction has at least one byte.
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// The stage that produced an [`Error`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Table,
    Decode,
    Encode,
    Elf,
    Cfg,
    Abi,
    Model,
    Unsupported,
}

/// A located failure: the stage, section index, byte PC and a reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub stage: Stage,
    pub section: usize,
    pub pc: u64,
    pub reason: String,
}

impl Error {
    pub fn new(stage: Stage, section: usize, pc: u64, reason: impl Into<String>) -> Error {
        Error {
            stage,
            section,
            pc,
            reason: reason.into(),
        }
    }

    fn table(reason: String) -> Error {
        Error::new(Stage::Table, 0, 0, reason)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?}: section {} pc {:#x}: {}",
            self.stage, self.section, self.pc, self.reason
        )
    }
}

impl std::error::Error for Error {}

pub type Result<T, E = Error> = core::result::Result<T, E>;

/// How a lift names its function: by symbol, or by the anchor data symbol that
/// points at it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selector<'a> {
    Symbol(&'a str),
    Anchor(&'a str),
}

/// A relocation kind admitted inside a selected extent, its constants or an
/// anchor. Every other ELF relocation type is rejected where it matters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RelocKind {
    /// `R_X86_64_PC32`: a 4-byte field holding `S + A - P`.
    Pc32,
    /// `R_X86_64_PLT32`: as `Pc32` for a local, non-interposable callee.
    Plt32,
    /// `R_X86_64_64`: an 8-byte field holding `S + A`.
    Abs64,
}

impl RelocKind {
    /// Field width in bytes.
    pub const fn width(self) -> u8 {
        match self {
            RelocKind::Pc32 | RelocKind::Plt32 => 4,
            RelocKind::Abs64 => 8,
        }
    }
}

/// One relocation of an ELF64 `ET_REL` object, kept as read: the section that
/// holds the field, the section-relative field start `P`, the kind, the symbol
/// name (a section symbol carries its section's name), the symbol's defining
/// section index and section-relative value when it is defined, and the signed
/// addend. The prelink field bytes stay in the object.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Fixup {
    section: usize,
    offset: u64,
    kind: RelocKind,
    symbol: String,
    target: Option<(usize, u64)>,
    addend: i64,
}

impl Fixup {
    pub fn new(
        section: usize,
        offset: u64,
        kind: RelocKind,
        symbol: impl Into<String>,
        target: Option<(usize, u64)>,
        addend: i64,
    ) -> Fixup {
        Fixup {
            section,
            offset,
            kind,
            symbol: symbol.into(),
            target,
            addend,
        }
    }
    pub fn section(&self) -> usize {
        self.section
    }
    /// Section-relative start of the relocated field (`P`).
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn kind(&self) -> RelocKind {
        self.kind
    }
    pub fn symbol(&self) -> &str {
        &self.symbol
    }
    /// `(defining section index, section-relative st_value)` of `S`, or `None`
    /// for an undefined symbol.
    pub fn target(&self) -> Option<(usize, u64)> {
        self.target
    }
    pub fn addend(&self) -> i64 {
        self.addend
    }
}

/// The bytes of one non-executable section that a selected extent references
/// through a fixup (a constant pool). `section` is the ELF section index.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DataSection {
    section: usize,
    name: String,
    align: u64,
    bytes: Vec<u8>,
}

impl DataSection {
    pub fn new(section: usize, name: impl Into<String>, align: u64, bytes: Vec<u8>) -> DataSection {
        DataSection {
            section,
            name: name.into(),
            align,
            bytes,
        }
    }
    pub fn section(&self) -> usize {
        self.section
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn align(&self) -> u64 {
        self.align
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// One decoded instruction at its section-relative byte PC. `fixup` indexes
/// [`Lifted::fixups`] when a relocated field lies inside the instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LiftedInst {
    pc: u64,
    len: u8,
    inst: Inst,
    fixup: Option<usize>,
}

impl LiftedInst {
    pub fn new(pc: u64, len: u8, inst: Inst, fixup: Option<usize>) -> Result<LiftedInst> {
        if !(1..=15).contains(&len) {
            return Err(Error::new(
                Stage::Cfg,
                0,
                pc,
                format!("instruction length {len} not in 1..=15"),
            ));
        }
        Ok(LiftedInst {
            pc,
            len,
            inst,
            fixup,
        })
    }
    pub fn pc(&self) -> u64 {
        self.pc
    }
    pub fn len(&self) -> u8 {
        self.len
    }
    /// Always `false`: an instruction has at least one byte.
    pub fn is_empty(&self) -> bool {
        false
    }
    /// PC of the next instruction (`pc + len`).
    pub fn next_pc(&self) -> u64 {
        self.pc + u64::from(self.len)
    }
    pub fn inst(&self) -> &Inst {
        &self.inst
    }
    pub fn fixup(&self) -> Option<usize> {
        self.fixup
    }
}

/// The kind of a control edge leaving an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    Fallthrough,
    Branch,
    Call,
    Return,
}

/// A control edge: `function` indexes [`Lifted::functions`]; `from` is the
/// section-relative PC of the transferring instruction; `to` the resolved
/// target PC in the same section (`None` for a return). A call edge's target
/// is the callee's entry in its own section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Edge {
    function: usize,
    from: u64,
    to: Option<u64>,
    kind: EdgeKind,
}

impl Edge {
    pub fn new(function: usize, from: u64, to: Option<u64>, kind: EdgeKind) -> Edge {
        Edge {
            function,
            from,
            to,
            kind,
        }
    }
    pub fn function(&self) -> usize {
        self.function
    }
    pub fn from(&self) -> u64 {
        self.from
    }
    pub fn to(&self) -> Option<u64> {
        self.to
    }
    pub fn kind(&self) -> EdgeKind {
        self.kind
    }
}

/// One lifted function extent: symbol, ELF section index, section-relative
/// start (`st_value`) and size (`st_size`), every instruction in PC order and
/// the SHA-256 of the extent's bytes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Function {
    symbol: String,
    section: usize,
    start: u64,
    size: u64,
    insts: Vec<LiftedInst>,
    sha256: [u8; 32],
}

impl Function {
    /// Validated constructor: the instructions tile `[start, start + size)`
    /// exactly, in order, with no gap or overlap.
    pub fn new(
        symbol: impl Into<String>,
        section: usize,
        start: u64,
        size: u64,
        insts: Vec<LiftedInst>,
        sha256: [u8; 32],
    ) -> Result<Function> {
        let end = start
            .checked_add(size)
            .ok_or_else(|| Error::new(Stage::Cfg, section, start, "extent overflows"))?;
        let mut pc = start;
        for i in &insts {
            if i.pc != pc {
                return Err(Error::new(
                    Stage::Cfg,
                    section,
                    i.pc,
                    format!("instruction at {:#x} does not follow {pc:#x}", i.pc),
                ));
            }
            pc = i.next_pc();
        }
        if pc != end {
            return Err(Error::new(
                Stage::Cfg,
                section,
                pc,
                format!("instructions end at {pc:#x}, extent at {end:#x}"),
            ));
        }
        Ok(Function {
            symbol: symbol.into(),
            section,
            start,
            size,
            insts,
            sha256,
        })
    }
    pub fn symbol(&self) -> &str {
        &self.symbol
    }
    pub fn section(&self) -> usize {
        self.section
    }
    pub fn start(&self) -> u64 {
        self.start
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    pub fn insts(&self) -> &[LiftedInst] {
        &self.insts
    }
    pub fn sha256(&self) -> &[u8; 32] {
        &self.sha256
    }
}

/// A checked lift: the selected functions (A has exactly one; R may own a
/// call closure), control edges, every fixup inside a selected extent (plus,
/// for R, the anchor's), the constant sections those fixups reference and the
/// SHA-256 of the whole input object. Produced by `lift::checked`; consumed by
/// `effects::verify_leaf` and `model::run`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Lifted {
    functions: Vec<Function>,
    edges: Vec<Edge>,
    fixups: Vec<Fixup>,
    data: Vec<DataSection>,
    sha256: [u8; 32],
}

impl Lifted {
    /// Validated constructor: at least one function; every edge names a
    /// function; every instruction fixup index is in range, lies in the
    /// instruction's section and its field lies wholly inside the instruction.
    pub fn new(
        functions: Vec<Function>,
        edges: Vec<Edge>,
        fixups: Vec<Fixup>,
        data: Vec<DataSection>,
        sha256: [u8; 32],
    ) -> Result<Lifted> {
        if functions.is_empty() {
            return Err(Error::new(Stage::Cfg, 0, 0, "no function selected"));
        }
        for e in &edges {
            if e.function >= functions.len() {
                return Err(Error::new(Stage::Cfg, 0, e.from, "edge names no function"));
            }
        }
        for f in &functions {
            for i in &f.insts {
                let Some(x) = i.fixup else { continue };
                let bad = |why: &str| Err(Error::new(Stage::Elf, f.section, i.pc, why.to_string()));
                let Some(fx) = fixups.get(x) else {
                    return bad("instruction fixup index out of range");
                };
                let field_end = fx.offset.checked_add(u64::from(fx.kind.width()));
                if fx.section != f.section
                    || fx.offset < i.pc
                    || field_end.is_none_or(|e| e > i.next_pc())
                {
                    return bad("fixup field is not inside its instruction");
                }
            }
        }
        Ok(Lifted {
            functions,
            edges,
            fixups,
            data,
            sha256,
        })
    }
    pub fn functions(&self) -> &[Function] {
        &self.functions
    }
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }
    pub fn fixups(&self) -> &[Fixup] {
        &self.fixups
    }
    pub fn data(&self) -> &[DataSection] {
        &self.data
    }
    /// SHA-256 of the whole input object.
    pub fn sha256(&self) -> &[u8; 32] {
        &self.sha256
    }

    /// Resolves the RIP-relative memory operand of instruction `inst` of
    /// function `function` to `(index into data(), byte offset in it)`. The
    /// instruction must carry a `Pc32` fixup to a defined symbol in one of
    /// [`Lifted::data`]'s sections, with a zero prelink displacement. The
    /// target is `S + A + (next_pc - P)`; the whole access must lie inside the
    /// section's bytes.
    pub fn rip_target(&self, function: usize, inst: usize) -> Result<(usize, u64)> {
        let f = self
            .functions
            .get(function)
            .ok_or_else(|| Error::new(Stage::Abi, 0, 0, "no such function"))?;
        let i = f
            .insts
            .get(inst)
            .ok_or_else(|| Error::new(Stage::Abi, f.section, f.start, "no such instruction"))?;
        let bad = |why: &str| Err(Error::new(Stage::Abi, f.section, i.pc, why.to_string()));
        let Some(mem) = i.inst.args.iter().find_map(|a| match a {
            Some(Operand::Mem(m)) if m.base == Base::Rip => Some(*m),
            _ => None,
        }) else {
            return bad("no RIP-relative operand");
        };
        if mem.disp != 0 {
            return bad("RIP-relative prelink displacement is not zero");
        }
        let Some(fx) = i.fixup.and_then(|x| self.fixups.get(x)) else {
            return bad("RIP-relative operand has no fixup");
        };
        if fx.kind != RelocKind::Pc32 {
            return bad("RIP-relative fixup is not R_X86_64_PC32");
        }
        let Some((sec, value)) = fx.target else {
            return bad("RIP-relative fixup targets an undefined symbol");
        };
        let Some(d) = self.data.iter().position(|d| d.section == sec) else {
            return bad("RIP-relative fixup targets a section outside the constants");
        };
        let target = i128::from(value) + i128::from(fx.addend) + i128::from(i.next_pc())
            - i128::from(fx.offset);
        let end = target + i128::from(mem.bytes);
        if target < 0 || end > self.data[d].bytes.len() as i128 {
            return bad("RIP-relative access is outside its constant section");
        }
        Ok((d, target as u64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_form_ids_are_frozen_in_declaration_order() {
        let names = [
            "Vmovdqu64Zm",
            "VpbroadcastdZm",
            "VpmultishiftqbZZmb",
            "VpanddZZZ",
            "Vcvtdq2psZZ",
            "Vfmadd231psZZm",
            "Vextractf64x4YZi",
            "VpxordZZZ",
            "VaddpsYYY",
            "Vextractf128XYi",
            "VaddpsXXX",
            "VhaddpsXXX",
            "Vcvtph2psXm",
            "VmovshdupXX",
            "VmulssXXX",
            "VmulssXXm",
            "VaddssXXX",
            "Vzeroupper",
            "Ret",
        ];
        assert_eq!(names.len(), usize::from(FormId::A_COUNT));
        for (i, (f, n)) in FormId::ALL.iter().zip(names).enumerate() {
            assert_eq!(usize::from(f.id()), i);
            assert_eq!(format!("{f:?}"), n);
            assert_eq!(FormId::from_id(i as u16), Some(*f));
            assert!(f.is_authored());
        }
        for (i, f) in FormId::R.iter().enumerate() {
            let id = FormId::A_COUNT + i as u16;
            assert_eq!(f.id(), id);
            assert_eq!(FormId::from_id(id), Some(*f));
            assert!(!f.is_authored());
        }
        assert_eq!(FormId::from_id(FormId::A_COUNT + FormId::R_COUNT), None);
        assert_eq!(FormId::every().count(), 39);
        assert_eq!(core::mem::size_of::<FormId>(), 2);
    }

    #[test]
    fn registers_validate_architectural_numbers() {
        assert!(Reg::gpr(15, GprWidth::W64).is_ok());
        assert!(Reg::gpr(16, GprWidth::W64).is_err());
        assert!(Reg::gpr(4, GprWidth::High8).is_ok());
        assert!(Reg::gpr(3, GprWidth::High8).is_err());
        assert!(Reg::gpr(8, GprWidth::High8).is_err());
        assert!(Reg::z(31).is_ok() && Reg::z(32).is_err());
        assert!(Reg::x(31).is_ok() && Reg::y(32).is_err());
        assert!(Reg::k(7).is_ok() && Reg::k(8).is_err());
    }

    #[test]
    fn memory_operands_are_checked() {
        assert!(Mem::new(Base::Rip, None, 1, 0x40, 64).is_ok());
        assert!(Mem::new(Base::Gpr(3), Some(5), 8, -4, 4).is_ok());
        assert!(Mem::new(Base::Gpr(16), None, 1, 0, 4).is_err());
        assert!(Mem::new(Base::Gpr(3), Some(4), 1, 0, 4).is_err());
        assert!(Mem::new(Base::Rip, Some(1), 1, 0, 4).is_err());
        assert!(Mem::new(Base::Gpr(3), None, 2, 0, 4).is_err());
        assert!(Mem::new(Base::Gpr(3), Some(1), 3, 0, 4).is_err());
        assert!(Mem::new(Base::Gpr(3), None, 1, 0, 3).is_err());
        assert!(Mem::new(Base::Gpr(3), None, 1, 0, 0).is_ok());
    }

    #[test]
    fn feature_bits_are_defined_and_closed() {
        assert_eq!(Features::AVX.bits(), 1);
        assert_eq!(Features::AVX512VBMI.bits(), 1 << 5);
        assert_eq!(Features::OS_VECTOR_STATE.bits(), 1 << 6);
        let need = Features::AVX512F.union(Features::AVX512VBMI);
        assert!(need.contains(Features::AVX512F) && !need.contains(Features::FMA));
        assert!(Features::from_bits(0x7f).is_ok());
        assert!(Features::from_bits(0x80).is_err());
    }

    fn row(slots: [Slot; 4], access: [Access; 4], imm: Width, family: Family) -> Result<Row> {
        Row::new(
            FormId::VaddpsYYY,
            family,
            Map::M0f,
            0x58,
            Pp::None,
            Field::Ignored,
            Field::Fixed(1),
            ModRm::RegRm,
            slots,
            access,
            imm,
            false,
            0,
            0,
            false,
            Features::AVX,
        )
    }

    const REG3: [Slot; 4] = [Slot::Reg, Slot::Vvvv, Slot::Rm, Slot::None];
    const ACC3: [Access; 4] = [Access::Write, Access::Read, Access::Read, Access::None];

    #[test]
    fn rows_reject_incoherent_shapes() {
        assert!(row(REG3, ACC3, Width::None, Family::Vex).is_ok());
        assert!(row(REG3, ACC3, Width::None, Family::Legacy).is_err());
        let gap = [Slot::Reg, Slot::None, Slot::Rm, Slot::None];
        let gap_acc = [Access::Write, Access::None, Access::Read, Access::None];
        assert!(row(gap, gap_acc, Width::None, Family::Vex).is_err());
        let mismatch = [Access::Write, Access::None, Access::Read, Access::None];
        assert!(row(REG3, mismatch, Width::None, Family::Vex).is_err());
        assert!(row(REG3, ACC3, Width::B8, Family::Vex).is_err());
        let dup = [Slot::Reg, Slot::Reg, Slot::Rm, Slot::None];
        assert!(row(dup, ACC3, Width::None, Family::Vex).is_err());
    }

    #[test]
    fn instructions_check_operand_kinds_and_prefix_family() {
        let r = row(REG3, ACC3, Width::None, Family::Vex).unwrap();
        let y = |i| Some(Operand::Reg(Reg::y(i).unwrap()));
        let vex = Choices::canonical(Prefix::Vex2);
        assert!(Inst::new(&r, [y(1), y(2), y(3), None], vex).is_ok());
        assert!(Inst::new(&r, [y(1), y(2), None, None], vex).is_err());
        assert!(Inst::new(&r, [y(1), y(2), y(3), y(4)], vex).is_err());
        assert!(Inst::new(&r, [y(1), Some(Operand::Imm(1)), y(3), None], vex).is_err());
        assert!(Inst::new(&r, [y(1), y(2), Some(Operand::Reg(Reg::Y(40))), None], vex).is_err());
        let evex = Choices::canonical(Prefix::Evex);
        assert!(Inst::new(&r, [y(1), y(2), y(3), None], evex).is_err());
        let mem = Mem::new(Base::Rip, None, 1, 0, 32).unwrap();
        // VaddpsYYY is register-only: its signature rejects a memory operand
        // even though the Rm slot could encode one.
        assert!(Inst::new(&r, [y(1), y(2), Some(Operand::Mem(mem)), None], vex).is_err());
        assert!(Inst::new(&r, [y(1), Some(Operand::Reg(Reg::X(2))), y(3), None], vex).is_err());
    }

    #[test]
    fn classes_follow_intel_operand_order() {
        for id in FormId::every() {
            let c = id.classes();
            let n = c.iter().take_while(|c| **c != OperandClass::None).count();
            assert!(c[n..].iter().all(|c| *c == OperandClass::None), "{id:?}");
        }
        assert_eq!(
            FormId::Vextractf64x4YZi.classes()[..3],
            [
                OperandClass::Y,
                OperandClass::Z,
                OperandClass::Imm(Width::B8)
            ]
        );
        assert!(OperandClass::Imm(Width::B8).admits(Some(Operand::Imm(0xff))));
        assert!(!OperandClass::Imm(Width::B8).admits(Some(Operand::Imm(0x100))));
        assert!(OperandClass::Rel(Width::B8).admits(Some(Operand::Rel(-128))));
        assert!(!OperandClass::Rel(Width::B8).admits(Some(Operand::Rel(128))));
        let m8 = Mem::new(Base::Gpr(7), None, 1, 4, 8).unwrap();
        assert!(OperandClass::Mem(8).admits(Some(Operand::Mem(m8))));
        assert!(!OperandClass::Mem(64).admits(Some(Operand::Mem(m8))));
        let agen = Mem::new(Base::Gpr(2), None, 1, 0x3c0, 0).unwrap();
        assert!(OperandClass::Agen.admits(Some(Operand::Mem(agen))));
        assert!(!OperandClass::Agen.admits(Some(Operand::Mem(m8))));
        assert!(!OperandClass::Mem(8).admits(Some(Operand::Mem(agen))));
    }

    #[test]
    fn choices_enforce_evex_only_fields() {
        let mk = |p, mask, zero, b| {
            Choices::new(
                p,
                &[],
                false,
                0,
                false,
                0,
                Width::None,
                Width::None,
                mask,
                zero,
                b,
                0,
            )
        };
        assert!(mk(Prefix::Evex, None, false, true).is_ok());
        assert!(mk(Prefix::Evex, Some(1), true, false).is_ok());
        assert!(mk(Prefix::Vex3, None, false, true).is_err());
        assert!(mk(Prefix::Evex, None, true, false).is_err());
        assert!(mk(Prefix::Evex, Some(8), false, false).is_err());
        let legacy = |bytes: &[u8]| {
            Choices::new(
                Prefix::Legacy,
                bytes,
                false,
                0,
                false,
                0,
                Width::None,
                Width::None,
                None,
                false,
                false,
                0,
            )
        };
        assert!(legacy(&[0x66; 15]).is_err());
        assert_eq!(legacy(&[0x66, 0x2e]).unwrap().legacy(), &[0x66, 0x2e]);
    }

    #[test]
    fn encoded_is_bounded_to_fifteen_bytes() {
        assert_eq!(Encoded::new(&[0xc3]).unwrap().as_bytes(), &[0xc3]);
        assert_eq!(Encoded::new(&[0x90; 15]).unwrap().len(), 15);
        assert!(Encoded::new(&[]).is_err());
        assert!(Encoded::new(&[0x90; 16]).is_err());
    }
}
