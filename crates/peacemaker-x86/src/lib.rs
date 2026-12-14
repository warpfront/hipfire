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

/// Authored form ids. `repr(u16)` and the declaration order are frozen (R4):
/// ids `0..=18` are the A forms; R-only ids are appended after M0 evidence.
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
}

impl FormId {
    /// Number of authored (A) forms; the first unassigned id for R forms.
    pub const A_COUNT: u16 = 19;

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

    /// The wire id.
    pub const fn id(self) -> u16 {
        self as u16
    }

    /// The form with wire id `id`, if it is an authored form.
    pub fn from_id(id: u16) -> Option<FormId> {
        Self::ALL.get(usize::from(id)).copied()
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
/// access width in bytes.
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
    /// `{1,2,4,8,16,32,64}`.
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
        if !matches!(bytes, 1 | 2 | 4 | 8 | 16 | 32 | 64) {
            return bad("access width not in {1,2,4,8,16,32,64}");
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
/// with [`Choices::canonical`] or [`Choices::new`].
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

impl Inst {
    /// Builds an instruction for `row`. Checks that an argument is present
    /// exactly where the row has a slot, that each operand's kind fits its slot
    /// (`Reg`/`Vvvv`/`OpcodeReg` take registers, `Rm` a register or memory,
    /// `Imm` an immediate, `Rel` a relative displacement), that every register
    /// is valid and that the prefix agrees with the row's family.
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
        }
        assert_eq!(FormId::from_id(FormId::A_COUNT), None);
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
        assert!(Inst::new(&r, [y(1), y(2), Some(Operand::Mem(mem)), None], vex).is_ok());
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
