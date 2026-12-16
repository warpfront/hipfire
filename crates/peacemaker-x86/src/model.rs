// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Independent model of the `pm_qt53_k640_cached_v1` leaf (design §3 lane
//! program, §4 "Three independent checks" (1), verdict R10).
//!
//! [`run`] interprets the **re-lifted** A instruction stream with SDM
//! semantics: ZMM0–31 as 64 little-endian bytes plus a defined-byte mask, three
//! region pointers in RDI/RSI/RDX, checked memory only, a return sentinel and a
//! step bound. [`scalar`] is the §3 lane program as plain Rust. Both use the
//! same explicit x86 NaN rules and never rely on the host's NaN choice.
//!
//! Arithmetic assumes MXCSR = RN, DAZ/FTZ off, exceptions masked.
//!
//! NaN rules (all results are bit patterns):
//! * an invalid operation (∞−∞, 0×∞, FMA invalid) with no NaN operand gives
//!   the default NaN `0xFFC00000`;
//! * for two-source operations a NaN `src1` wins, else a NaN `src2`; the winner
//!   is quieted (SDM Vol. 1 Table 4-7);
//! * for `vfmadd231ps dst, a, b` (`dst = a*b + dst`) the priority is operand
//!   position: `dst`, `a`, `b`. [INFERENCE] The SDM's per-form FMA table was not
//!   available offline; operand-position priority is the Intel hardware
//!   behaviour as recalled. The leaf's finite domain never reaches it.

use crate::{Base, Error, FormId, Inst, Lifted, Mem, Operand, Reg, Result, Stage};

const DEFAULT_NAN: u32 = 0xFFC0_0000;
const SENTINEL: u64 = u64::MAX;

/// Bytes of the row for the K=640 leaf: five groups of 68 bytes.
const ROW_BYTES: usize = 340;
const K: usize = 640;
const GROUPS: usize = 5;

/// The three ABI regions: RDI → row, RSI → x, RDX → sums.
#[derive(Clone, Copy, Debug)]
pub struct Inputs<'a> {
    row: &'a [u8],
    x: &'a [f32],
    sums: &'a [f32],
}

impl<'a> Inputs<'a> {
    /// Bind the regions. Lengths are checked by the run's memory model, not here.
    pub fn new(row: &'a [u8], x: &'a [f32], sums: &'a [f32]) -> Inputs<'a> {
        Inputs { row, x, sums }
    }

    /// R10 finite domain: the ten F16 header values (scale and zero of each of
    /// five groups at `row[68g..68g+4]`), the 640 activations and the five sums
    /// are all finite. Payload nibbles and the dead widened half lanes do not
    /// count. Returns `false` when a region is too short to hold them.
    pub fn finite_domain(&self) -> bool {
        if self.row.len() < ROW_BYTES || self.x.len() < K || self.sums.len() < GROUPS {
            return false;
        }
        let headers = (0..GROUPS).all(|g| {
            let h = &self.row[68 * g..68 * g + 4];
            [h[0..2].to_vec(), h[2..4].to_vec()]
                .iter()
                .all(|p| (u16::from_le_bytes([p[0], p[1]]) >> 10) & 0x1f != 0x1f)
        });
        headers
            && self.x[..K].iter().all(|v| v.is_finite())
            && self.sums[..GROUPS].iter().all(|v| v.is_finite())
    }
}

/// Region a read came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Region {
    Row,
    X,
    Sums,
    /// Index into [`Lifted::data`].
    Const(usize),
}

/// One executed instruction and its destination after the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pc: u64,
    form: FormId,
    dest: Option<Reg>,
    bytes: [u8; 64],
}

impl Step {
    pub fn pc(&self) -> u64 {
        self.pc
    }
    pub fn form(&self) -> FormId {
        self.form
    }
    /// Destination register as written in the instruction, if any.
    pub fn dest(&self) -> Option<Reg> {
        self.dest
    }
    /// The 64 bytes of the destination's ZMM register after the step (zero
    /// when there is no destination).
    pub fn bytes(&self) -> &[u8; 64] {
        &self.bytes
    }
}

/// One checked memory read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Read {
    pc: u64,
    region: Region,
    offset: u64,
    width: u8,
}

impl Read {
    pub fn pc(&self) -> u64 {
        self.pc
    }
    pub fn region(&self) -> Region {
        self.region
    }
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn width(&self) -> u8 {
        self.width
    }
}

/// Result of [`run`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trace {
    result: u32,
    steps: Vec<Step>,
    reads: Vec<Read>,
}

impl Trace {
    /// XMM0 bytes 0..4 at return, as `f32` bits.
    pub fn result_bits(&self) -> u32 {
        self.result
    }
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }
    pub fn reads(&self) -> &[Read] {
        &self.reads
    }
}

// ---------------------------------------------------------------- arithmetic

fn is_nan(b: u32) -> bool {
    b & 0x7fff_ffff > 0x7f80_0000
}

fn quiet(b: u32) -> u32 {
    b | 0x0040_0000
}

fn fix(r: f32) -> u32 {
    if r.is_nan() {
        DEFAULT_NAN
    } else {
        r.to_bits()
    }
}

/// `src1 + src2` with x86 NaN rules.
fn add32(a: u32, b: u32) -> u32 {
    if is_nan(a) {
        quiet(a)
    } else if is_nan(b) {
        quiet(b)
    } else {
        fix(f32::from_bits(a) + f32::from_bits(b))
    }
}

/// `src1 * src2` with x86 NaN rules.
fn mul32(a: u32, b: u32) -> u32 {
    if is_nan(a) {
        quiet(a)
    } else if is_nan(b) {
        quiet(b)
    } else {
        fix(f32::from_bits(a) * f32::from_bits(b))
    }
}

/// `vfmadd231ps`: `a*b + dst`, single rounding; priority `dst`, `a`, `b`.
fn fma231(dst: u32, a: u32, b: u32) -> u32 {
    for v in [dst, a, b] {
        if is_nan(v) {
            return quiet(v);
        }
    }
    fix(f32::from_bits(a).mul_add(f32::from_bits(b), f32::from_bits(dst)))
}

/// Exact F16 → F32 widening (SDM VCVTPH2PS, DAZ off): subnormals exact,
/// ±Inf kept, NaNs quieted with the payload shifted up.
fn widen_f16(h: u16) -> u32 {
    let sign = u32::from(h >> 15) << 31;
    let e = u32::from((h >> 10) & 0x1f);
    let m = u32::from(h & 0x3ff);
    if e == 0x1f {
        if m == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7f80_0000 | (m << 13) | 0x0040_0000
        }
    } else if e == 0 {
        if m == 0 {
            sign
        } else {
            // m * 2^-24, exact in f32.
            sign | ((m as f32) * f32::from_bits(0x3380_0000)).to_bits()
        }
    } else {
        sign | ((e + 112) << 23) | (m << 13)
    }
}

// -------------------------------------------------------------------- scalar

/// The §3 lane program as plain Rust. `row` must be 340 bytes, `x` 640 and
/// `sums` 5 entries.
pub fn scalar(row: &[u8], x: &[f32], sums: &[f32]) -> Result<u32> {
    if row.len() != ROW_BYTES || x.len() != K || sums.len() != GROUPS {
        return Err(Error::new(
            Stage::Model,
            0,
            0,
            format!(
                "scalar needs lengths 340/640/5, got {}/{}/{}",
                row.len(),
                x.len(),
                sums.len()
            ),
        ));
    }
    let mut acc = 0u32;
    let mut z = [[0u32; 16]; GROUPS];
    for j in 0..8 {
        for (g, zg) in z.iter_mut().enumerate() {
            let at = 68 * g + 4 + 8 * j;
            let w = u64::from_le_bytes(row[at..at + 8].try_into().expect("8 bytes"));
            for (i, lane) in zg.iter_mut().enumerate() {
                let c = ((w >> (4 * i)) & 15) as u32 as f32;
                *lane = fma231(*lane, c.to_bits(), x[128 * g + 16 * j + i].to_bits());
            }
        }
    }
    for (g, zg) in z.iter().enumerate() {
        let mut a = [0u32; 8];
        for i in 0..8 {
            a[i] = add32(zg[i], zg[i + 8]);
        }
        let mut b = [0u32; 4];
        for i in 0..4 {
            b[i] = add32(a[i], a[i + 4]);
        }
        let dot = add32(add32(b[0], b[1]), add32(b[2], b[3]));
        let s = widen_f16(u16::from_le_bytes([row[68 * g], row[68 * g + 1]]));
        let t = widen_f16(u16::from_le_bytes([row[68 * g + 2], row[68 * g + 3]]));
        acc = add32(acc, add32(mul32(s, dot), mul32(t, sums[g].to_bits())));
    }
    Ok(acc)
}

// ----------------------------------------------------------------- interpreter

struct Machine<'a> {
    lifted: &'a Lifted,
    section: usize,
    pc: u64,
    regs: [[u8; 64]; 32],
    defined: [u64; 32],
    row: &'a [u8],
    x: Vec<u8>,
    sums: Vec<u8>,
    reads: Vec<Read>,
}

fn u32_at(b: &[u8], lane: usize) -> u32 {
    u32::from_le_bytes(b[4 * lane..4 * lane + 4].try_into().expect("4 bytes"))
}

fn put_u32(b: &mut [u8], lane: usize, v: u32) {
    b[4 * lane..4 * lane + 4].copy_from_slice(&v.to_le_bytes());
}

impl Machine<'_> {
    fn err(&self, why: impl Into<String>) -> Error {
        Error::new(Stage::Model, self.section, self.pc, why)
    }

    fn vreg(&self, op: Option<Operand>) -> Result<u8> {
        match op {
            Some(Operand::Reg(Reg::X(i) | Reg::Y(i) | Reg::Z(i))) => Ok(i),
            other => Err(self.err(format!("expected a vector register, got {other:?}"))),
        }
    }

    fn imm(&self, op: Option<Operand>) -> Result<u64> {
        match op {
            Some(Operand::Imm(v)) => Ok(v),
            other => Err(self.err(format!("expected an immediate, got {other:?}"))),
        }
    }

    fn mem(&self, op: Option<Operand>) -> Result<Mem> {
        match op {
            Some(Operand::Mem(m)) => Ok(m),
            other => Err(self.err(format!("expected a memory operand, got {other:?}"))),
        }
    }

    /// Read `len` bytes of register `r` starting at byte `lo`; every byte must
    /// be defined.
    fn read_reg(&self, r: u8, lo: usize, len: usize) -> Result<[u8; 64]> {
        let want = if len == 64 {
            u64::MAX
        } else {
            ((1u64 << len) - 1) << lo
        };
        if self.defined[usize::from(r)] & want != want {
            return Err(self.err(format!(
                "read of undefined bytes of zmm{r} (bytes {lo}..{})",
                lo + len
            )));
        }
        Ok(self.regs[usize::from(r)])
    }

    /// Write `bytes` into the low end of register `r`; everything above is
    /// zeroed (VEX/EVEX upper zeroing) and the whole register becomes defined.
    fn write_reg(&mut self, r: u8, bytes: &[u8]) {
        let mut v = [0u8; 64];
        v[..bytes.len()].copy_from_slice(bytes);
        self.regs[usize::from(r)] = v;
        self.defined[usize::from(r)] = u64::MAX;
    }

    fn load(&mut self, idx: usize, mem: Mem) -> Result<Vec<u8>> {
        let width = usize::from(mem.bytes());
        let (region, base, bytes): (Region, u64, &[u8]) = match mem.base() {
            Base::Rip => {
                let (d, off) = self.lifted.rip_target(0, idx)?;
                (Region::Const(d), off, self.lifted.data()[d].bytes())
            }
            Base::Gpr(b) => {
                if mem.index().is_some() {
                    return Err(self.err("indexed addressing is not modelled"));
                }
                let (region, bytes) = match b {
                    7 => (Region::Row, self.row),
                    6 => (Region::X, self.x.as_slice()),
                    2 => (Region::Sums, self.sums.as_slice()),
                    other => return Err(self.err(format!("unknown base register {other}"))),
                };
                let off = i64::from(mem.disp());
                if off < 0 {
                    return Err(self.err(format!("negative offset {off} into {region:?}")));
                }
                (region, off as u64, bytes)
            }
            Base::None => return Err(self.err("base-less memory operand")),
        };
        let end = base + width as u64;
        if end > bytes.len() as u64 {
            return Err(self.err(format!(
                "out-of-bounds read {base}..{end} of {region:?} (length {})",
                bytes.len()
            )));
        }
        self.reads.push(Read {
            pc: self.pc,
            region,
            offset: base,
            width: mem.bytes(),
        });
        Ok(bytes[base as usize..end as usize].to_vec())
    }
}

/// Interpret the re-lifted A stream of `lifted.functions()[0]`.
pub fn run(lifted: &Lifted, inputs: Inputs<'_>) -> Result<Trace> {
    let f = &lifted.functions()[0];
    let insts = f.insts();
    let mut m = Machine {
        lifted,
        section: f.section(),
        pc: f.start(),
        regs: [[0; 64]; 32],
        defined: [0; 32],
        row: inputs.row,
        x: inputs
            .x
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect(),
        sums: inputs
            .sums
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect(),
        reads: Vec::new(),
    };
    let mut stack = vec![SENTINEL];
    let mut steps = Vec::new();
    let bound = insts.len() + 1;
    loop {
        if steps.len() >= bound {
            return Err(m.err("step bound exceeded"));
        }
        let Ok(idx) = insts.binary_search_by_key(&m.pc, |i| i.pc()) else {
            return Err(m.err("pc is not at an instruction (missing return?)"));
        };
        let li = &insts[idx];
        let inst = li.inst();
        let dest = exec(&mut m, idx, inst, &mut stack)?;
        let (dreg, dbytes) = match dest {
            Some(r) => (Some(r.0), r.1),
            None => (None, [0; 64]),
        };
        steps.push(Step {
            pc: m.pc,
            form: inst.id(),
            dest: dreg,
            bytes: dbytes,
        });
        if inst.id() == FormId::Ret {
            break;
        }
        m.pc = li.next_pc();
    }
    let r = m
        .read_reg(0, 0, 4)
        .map_err(|_| m.err("result xmm0[0..4] is undefined at return"))?;
    Ok(Trace {
        result: u32_at(&r[0..4], 0),
        steps,
        reads: m.reads,
    })
}

type Done = Option<(Reg, [u8; 64])>;

fn exec(m: &mut Machine<'_>, idx: usize, inst: &Inst, stack: &mut Vec<u64>) -> Result<Done> {
    let c = inst.choices();
    if c.mask().is_some() || c.zero() {
        return Err(Error::new(
            Stage::Unsupported,
            m.section,
            m.pc,
            "masked forms are not modelled",
        ));
    }
    let a = *inst.args();
    let done = |m: &Machine<'_>, r: Reg, n: u8| -> Done { Some((r, m.regs[usize::from(n)])) };
    let dst_reg = |a0: Option<Operand>| match a0 {
        Some(Operand::Reg(r)) => Ok(r),
        other => Err(Error::new(
            Stage::Model,
            0,
            0,
            format!("bad destination {other:?}"),
        )),
    };
    let out = match inst.id() {
        FormId::Vmovdqu64Zm => {
            let d = m.vreg(a[0])?;
            let v = m.load(idx, m.mem(a[1])?)?;
            m.write_reg(d, &v);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::VpbroadcastdZm => {
            let d = m.vreg(a[0])?;
            let v = m.load(idx, m.mem(a[1])?)?;
            let out: Vec<u8> = v.iter().copied().cycle().take(64).collect();
            m.write_reg(d, &out);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::VpmultishiftqbZZmb => {
            let d = m.vreg(a[0])?;
            let ctrl = m.read_reg(m.vreg(a[1])?, 0, 64)?;
            let data = m.load(idx, m.mem(a[2])?)?;
            let q = u64::from_le_bytes(data[..8].try_into().expect("8 bytes"));
            let mut out = [0u8; 64];
            for (i, o) in out.iter_mut().enumerate() {
                *o = q.rotate_right(u32::from(ctrl[i] & 63)) as u8;
            }
            m.write_reg(d, &out);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::VpanddZZZ | FormId::VpxordZZZ => {
            let d = m.vreg(a[0])?;
            let (s1, s2) = (m.vreg(a[1])?, m.vreg(a[2])?);
            let mut out = [0u8; 64];
            let xor = inst.id() == FormId::VpxordZZZ;
            if !(xor && s1 == s2) {
                let v1 = m.read_reg(s1, 0, 64)?;
                let v2 = m.read_reg(s2, 0, 64)?;
                for i in 0..64 {
                    out[i] = if xor { v1[i] ^ v2[i] } else { v1[i] & v2[i] };
                }
            }
            m.write_reg(d, &out);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::Vcvtdq2psZZ => {
            let d = m.vreg(a[0])?;
            let v = m.read_reg(m.vreg(a[1])?, 0, 64)?;
            let mut out = [0u8; 64];
            for l in 0..16 {
                put_u32(&mut out, l, (u32_at(&v, l) as i32 as f32).to_bits());
            }
            m.write_reg(d, &out);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::Vfmadd231psZZm => {
            let d = m.vreg(a[0])?;
            let dv = m.read_reg(d, 0, 64)?;
            let s1 = m.read_reg(m.vreg(a[1])?, 0, 64)?;
            let mv = m.load(idx, m.mem(a[2])?)?;
            let mut out = [0u8; 64];
            for l in 0..16 {
                put_u32(
                    &mut out,
                    l,
                    fma231(u32_at(&dv, l), u32_at(&s1, l), u32_at(&mv, l)),
                );
            }
            m.write_reg(d, &out);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::Vextractf64x4YZi | FormId::Vextractf128XYi => {
            let d = m.vreg(a[0])?;
            let half = (m.imm(a[2])? & 1) as usize;
            let n = if inst.id() == FormId::Vextractf64x4YZi {
                32
            } else {
                16
            };
            let v = m.read_reg(m.vreg(a[1])?, half * n, n)?;
            m.write_reg(d, &v[half * n..half * n + n]);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::VaddpsYYY | FormId::VaddpsXXX => {
            let n = if inst.id() == FormId::VaddpsYYY {
                32
            } else {
                16
            };
            let d = m.vreg(a[0])?;
            let v1 = m.read_reg(m.vreg(a[1])?, 0, n)?;
            let v2 = m.read_reg(m.vreg(a[2])?, 0, n)?;
            let mut out = [0u8; 64];
            for l in 0..n / 4 {
                put_u32(&mut out, l, add32(u32_at(&v1, l), u32_at(&v2, l)));
            }
            m.write_reg(d, &out[..n]);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::VhaddpsXXX => {
            let d = m.vreg(a[0])?;
            let v1 = m.read_reg(m.vreg(a[1])?, 0, 16)?;
            let v2 = m.read_reg(m.vreg(a[2])?, 0, 16)?;
            let mut out = [0u8; 16];
            put_u32(&mut out, 0, add32(u32_at(&v1, 0), u32_at(&v1, 1)));
            put_u32(&mut out, 1, add32(u32_at(&v1, 2), u32_at(&v1, 3)));
            put_u32(&mut out, 2, add32(u32_at(&v2, 0), u32_at(&v2, 1)));
            put_u32(&mut out, 3, add32(u32_at(&v2, 2), u32_at(&v2, 3)));
            m.write_reg(d, &out);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::Vcvtph2psXm => {
            let d = m.vreg(a[0])?;
            let v = m.load(idx, m.mem(a[1])?)?;
            let mut out = [0u8; 16];
            for l in 0..4 {
                put_u32(
                    &mut out,
                    l,
                    widen_f16(u16::from_le_bytes([v[2 * l], v[2 * l + 1]])),
                );
            }
            m.write_reg(d, &out);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::VmovshdupXX => {
            let d = m.vreg(a[0])?;
            let v = m.read_reg(m.vreg(a[1])?, 0, 16)?;
            let mut out = [0u8; 16];
            put_u32(&mut out, 0, u32_at(&v, 1));
            put_u32(&mut out, 1, u32_at(&v, 1));
            put_u32(&mut out, 2, u32_at(&v, 3));
            put_u32(&mut out, 3, u32_at(&v, 3));
            m.write_reg(d, &out);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::VmulssXXX | FormId::VmulssXXm | FormId::VaddssXXX => {
            let d = m.vreg(a[0])?;
            let v1 = m.read_reg(m.vreg(a[1])?, 0, 16)?;
            let s2 = if let Some(Operand::Mem(mem)) = a[2] {
                let b = m.load(idx, mem)?;
                u32_at(&b, 0)
            } else {
                let v2 = m.read_reg(m.vreg(a[2])?, 0, 4)?;
                u32_at(&v2, 0)
            };
            let s1 = u32_at(&v1, 0);
            let r = if inst.id() == FormId::VaddssXXX {
                add32(s1, s2)
            } else {
                mul32(s1, s2)
            };
            let mut out = [0u8; 16];
            out.copy_from_slice(&v1[..16]);
            put_u32(&mut out, 0, r);
            m.write_reg(d, &out);
            done(m, dst_reg(a[0])?, d)
        }
        FormId::Vzeroupper => {
            for r in 0..16 {
                for b in 16..64 {
                    m.regs[r][b] = 0;
                }
                m.defined[r] |= !0xffff;
            }
            None
        }
        FormId::Ret => match stack.pop() {
            Some(SENTINEL) => None,
            other => return Err(m.err(format!("ret popped {other:?}, not the return sentinel"))),
        },
        r_only => {
            return Err(Error::new(
                Stage::Unsupported,
                m.section,
                m.pc,
                format!("{r_only:?} is an R-only form: identity only, not modelled"),
            ))
        }
    };
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{table, DataSection, Fixup, Function, LiftedInst, RelocKind};

    fn zr(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::Z(i)))
    }
    fn yr(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::Y(i)))
    }
    fn xr(i: u8) -> Option<Operand> {
        Some(Operand::Reg(Reg::X(i)))
    }
    fn imm(v: u64) -> Option<Operand> {
        Some(Operand::Imm(v))
    }
    fn mem(base: Base, disp: i32, bytes: u8) -> Option<Operand> {
        Some(Operand::Mem(Mem::new(base, None, 1, disp, bytes).unwrap()))
    }
    fn rdi(d: i32, n: u8) -> Option<Operand> {
        mem(Base::Gpr(7), d, n)
    }
    fn rsi(d: i32, n: u8) -> Option<Operand> {
        mem(Base::Gpr(6), d, n)
    }
    fn rdx(d: i32, n: u8) -> Option<Operand> {
        mem(Base::Gpr(2), d, n)
    }
    fn rip(n: u8) -> Option<Operand> {
        mem(Base::Rip, 0, n)
    }
    const N: Option<Operand> = None;

    fn ins(id: FormId, a: [Option<Operand>; 4]) -> Inst {
        table::canonical(id, a).unwrap()
    }

    /// Each item: instruction and, for RIP forms, the constant offset (data 0).
    fn lift(items: &[(Inst, Option<u64>)], consts: &[u8]) -> Lifted {
        let mut pc = 0u64;
        let mut insts = Vec::new();
        let mut fixups = Vec::new();
        for (inst, c) in items {
            let fx = c.map(|off| {
                fixups.push(Fixup::new(
                    0,
                    pc + 3,
                    RelocKind::Pc32,
                    "c",
                    Some((1, off)),
                    -4,
                ));
                fixups.len() - 1
            });
            insts.push(LiftedInst::new(pc, 7, *inst, fx).unwrap());
            pc += 7;
        }
        let f = Function::new("f", 0, 0, pc, insts, [0; 32]).unwrap();
        let data = vec![DataSection::new(1, ".rodata", 64, consts.to_vec())];
        Lifted::new(vec![f], vec![], fixups, data, [0; 32]).unwrap()
    }

    /// Program prologue defines zmm0 by the zero idiom; `ret` is appended.
    fn prog(body: &[(Inst, Option<u64>)], consts: &[u8]) -> Lifted {
        let mut v = vec![(ins(FormId::VpxordZZZ, [zr(0), zr(0), zr(0), N]), None)];
        v.extend_from_slice(body);
        v.push((ins(FormId::Ret, [N; 4]), None));
        lift(&v, consts)
    }

    fn bytes_of(vals: &[u32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn lanes(step: &Step, n: usize) -> Vec<u32> {
        (0..n).map(|i| u32_at(step.bytes(), i)).collect()
    }

    fn f(v: f32) -> u32 {
        v.to_bits()
    }

    fn run1(l: &Lifted, row: &[u8], x: &[f32], s: &[f32]) -> Result<Trace> {
        run(l, Inputs::new(row, x, s))
    }

    #[test]
    fn zero_idiom_defines_without_reading_and_ret_returns() {
        let l = prog(&[], &[]);
        let t = run1(&l, &[], &[], &[]).unwrap();
        assert_eq!(t.result_bits(), 0);
        assert_eq!(t.steps().len(), 2);
        assert_eq!(t.steps()[0].form(), FormId::VpxordZZZ);
        assert_eq!(t.steps()[0].dest(), Some(Reg::Z(0)));
        assert_eq!(t.steps()[1].form(), FormId::Ret);
        assert!(t.reads().is_empty());
    }

    #[test]
    fn xor_of_distinct_undefined_registers_is_rejected() {
        let l = prog(
            &[(ins(FormId::VpxordZZZ, [zr(1), zr(2), zr(3), N]), None)],
            &[],
        );
        let e = run1(&l, &[], &[], &[]).unwrap_err();
        assert_eq!(e.stage, Stage::Model);
        assert!(e.reason.contains("undefined"));
    }

    #[test]
    fn multishift_selects_rotating_bit_windows() {
        // control bytes 0,4,60,63 then repeated; data qword from the row.
        let mut ctrl = vec![0u8; 64];
        for q in 0..8 {
            ctrl[8 * q..8 * q + 4].copy_from_slice(&[0, 4, 60, 63]);
            ctrl[8 * q + 4..8 * q + 8].copy_from_slice(&[8, 0x40, 0x44, 0xff]);
        }
        let l = prog(
            &[
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (
                    ins(FormId::VpmultishiftqbZZmb, [zr(2), zr(1), rdi(0, 8), N]),
                    None,
                ),
            ],
            &ctrl,
        );
        let data: u64 = 0x0123_4567_89ab_cdef;
        let t = run1(&l, &data.to_le_bytes(), &[], &[]).unwrap();
        let s = &t.steps()[2];
        assert_eq!(s.form(), FormId::VpmultishiftqbZZmb);
        let expect = |c: u32| data.rotate_right(c) as u8;
        for q in 0..8 {
            let got = &s.bytes()[8 * q..8 * q + 8];
            let cs = [0u32, 4, 60, 63, 8, 0, 4, 63];
            for k in 0..8 {
                assert_eq!(got[k], expect(cs[k]), "q{q} k{k}");
            }
        }
        // bit-window semantics: ctrl 4 -> bits 4..12 of data.
        assert_eq!(s.bytes()[1], ((data >> 4) & 0xff) as u8);
        // ctrl 60 wraps: bits 60..63 then 0..3.
        assert_eq!(s.bytes()[2], data.rotate_left(4) as u8);
        assert_eq!(t.reads().len(), 2);
        assert_eq!(t.reads()[0].region(), Region::Const(0));
        assert_eq!(t.reads()[1].region(), Region::Row);
        assert_eq!(t.reads()[1].width(), 8);
    }

    #[test]
    fn and_xor_cvt_fma_lanes() {
        let ints: Vec<u32> = (0..16u32).map(|i| i * 3).collect();
        let mask = vec![0x0000_000f_u32; 16];
        let mut consts = bytes_of(&ints);
        consts.extend(bytes_of(&mask));
        let x: Vec<f32> = (0..16).map(|i| i as f32 + 0.5).collect();
        let l = prog(
            &[
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (ins(FormId::Vmovdqu64Zm, [zr(2), rip(64), N, N]), Some(64)),
                (ins(FormId::VpanddZZZ, [zr(3), zr(1), zr(2), N]), None),
                (ins(FormId::Vcvtdq2psZZ, [zr(4), zr(3), N, N]), None),
                (
                    ins(FormId::Vfmadd231psZZm, [zr(0), zr(4), rsi(0, 64), N]),
                    None,
                ),
                (ins(FormId::VpxordZZZ, [zr(5), zr(1), zr(2), N]), None),
            ],
            &consts,
        );
        let t = run1(&l, &[], &x, &[]).unwrap();
        let st = t.steps();
        let and: Vec<u32> = ints.iter().map(|v| v & 15).collect();
        assert_eq!(lanes(&st[3], 16), and);
        let cvt: Vec<u32> = and.iter().map(|v| f(*v as f32)).collect();
        assert_eq!(lanes(&st[4], 16), cvt);
        let fma: Vec<u32> = (0..16)
            .map(|i| f((and[i] as f32).mul_add(x[i], 0.0)))
            .collect();
        assert_eq!(lanes(&st[5], 16), fma);
        assert_eq!(t.result_bits(), 0); // zmm0 lane0 = 0*0.5+0
        let xo: Vec<u32> = ints.iter().map(|v| v ^ 15).collect();
        assert_eq!(lanes(&st[6], 16), xo);
    }

    #[test]
    fn fma_is_single_rounded() {
        // a*b + c where the product's low bits only matter without rounding.
        let a = 1.0 + 2f32.powi(-12);
        let b = a;
        let c = -(1.0 + 2f32.powi(-11));
        let consts = bytes_of(&[f(a); 16]);
        let l = prog(
            &[
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (ins(FormId::VpxordZZZ, [zr(2), zr(2), zr(2), N]), None),
                (
                    ins(FormId::Vfmadd231psZZm, [zr(2), zr(1), rsi(0, 64), N]),
                    None,
                ),
            ],
            &consts,
        );
        let t = run1(&l, &[], &[b; 16], &[]).unwrap();
        // from +0 addend: exactly rn(a*b)
        assert_eq!(u32_at(t.steps()[3].bytes(), 0), f(a * b));
        // with a -1 addend: fused result differs from the unfused one.
        let l = prog(
            &[
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (ins(FormId::Vmovdqu64Zm, [zr(2), rip(64), N, N]), Some(64)),
                (
                    ins(FormId::Vfmadd231psZZm, [zr(2), zr(1), rsi(0, 64), N]),
                    None,
                ),
            ],
            &[bytes_of(&[f(a); 16]), bytes_of(&[f(c); 16])].concat(),
        );
        let t = run1(&l, &[], &[b; 16], &[]).unwrap();
        let fused = u32_at(t.steps()[3].bytes(), 0);
        assert_eq!(fused, f(a.mul_add(b, c)));
        assert_ne!(fused, f(a * b + c));
    }

    #[test]
    fn extracts_adds_and_haddps_lane_order() {
        let v: Vec<u32> = (0..16).map(|i| f(i as f32)).collect();
        let l = prog(
            &[
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (
                    ins(FormId::Vextractf64x4YZi, [yr(2), zr(1), imm(1), N]),
                    None,
                ),
                (ins(FormId::VaddpsYYY, [yr(3), yr(1), yr(2), N]), None),
                (
                    ins(FormId::Vextractf128XYi, [xr(4), yr(3), imm(1), N]),
                    None,
                ),
                (ins(FormId::VaddpsXXX, [xr(5), xr(4), xr(3), N]), None),
                (ins(FormId::VhaddpsXXX, [xr(6), xr(5), xr(4), N]), None),
            ],
            &bytes_of(&v),
        );
        let t = run1(&l, &[], &[], &[]).unwrap();
        let st = t.steps();
        assert_eq!(
            lanes(&st[2], 8),
            (8..16).map(|i| f(i as f32)).collect::<Vec<_>>()
        );
        assert!(st[2].bytes()[32..].iter().all(|b| *b == 0));
        let y: Vec<u32> = (0..8).map(|i| f((i + 8 + i) as f32)).collect();
        assert_eq!(lanes(&st[3], 8), y);
        // extract high half of y: lanes 4..8 = 16,18,20,22
        assert_eq!(lanes(&st[4], 4), [16, 18, 20, 22].map(|v| f(v as f32)));
        // x5 = x4 + x3 (low half of y = 8,10,12,14) = 24,28,32,36
        assert_eq!(lanes(&st[5], 4), [24, 28, 32, 36].map(|v| f(v as f32)));
        // hadd(x5, x4): [24+28, 32+36, 16+18, 20+22]
        assert_eq!(lanes(&st[6], 4), [52, 68, 34, 42].map(|v| f(v as f32)));
        assert!(st[6].bytes()[16..].iter().all(|b| *b == 0));
    }

    #[test]
    fn scalar_ops_merge_upper_lanes_from_src1_and_zero_above() {
        let consts = bytes_of(&[f(2.0), f(3.0), f(4.0), f(5.0)]);
        let l = prog(
            &[
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (ins(FormId::VmovshdupXX, [xr(2), xr(1), N, N]), None),
                (ins(FormId::VmulssXXm, [xr(3), xr(1), rsi(4, 4), N]), None),
                (ins(FormId::VaddssXXX, [xr(4), xr(3), xr(2), N]), None),
                (ins(FormId::VmulssXXX, [xr(0), xr(4), xr(4), N]), None),
            ],
            &[consts, vec![0xff; 48]].concat(),
        );
        let t = run1(&l, &[], &[0.0, 10.0], &[]).unwrap();
        let st = t.steps();
        assert_eq!(lanes(&st[2], 4), [f(3.0), f(3.0), f(5.0), f(5.0)]);
        // mulss: lane0 = 2*10, lanes 1..3 from src1 (3,4,5)
        assert_eq!(lanes(&st[3], 4), [f(20.0), f(3.0), f(4.0), f(5.0)]);
        // addss: 20 + 3, upper from src1 (= st[3])
        assert_eq!(lanes(&st[4], 4), [f(23.0), f(3.0), f(4.0), f(5.0)]);
        assert_eq!(t.result_bits(), f(23.0 * 23.0));
        assert!(st[3].bytes()[16..].iter().all(|b| *b == 0));
        assert_eq!(t.reads().last().unwrap().region(), Region::X);
        assert_eq!(t.reads().last().unwrap().offset(), 4);
    }

    #[test]
    fn vex_write_zeroes_upper_bits_and_vzeroupper_defines_them() {
        let l = prog(
            &[
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (ins(FormId::VaddpsXXX, [xr(1), xr(1), xr(1), N]), None),
                (
                    ins(FormId::Vextractf64x4YZi, [yr(2), zr(1), imm(1), N]),
                    None,
                ),
            ],
            &[0x01; 64],
        );
        // after the 128-bit add zmm1[16..] is zero, so extracting the high
        // 256 bits reads defined zeros.
        let t = run1(&l, &[], &[], &[]).unwrap();
        assert!(t.steps()[3].bytes().iter().all(|b| *b == 0));
        // vzeroupper on partially defined state: low part must stay defined.
        let l = prog(
            &[
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (ins(FormId::Vzeroupper, [N; 4]), None),
                (
                    ins(FormId::Vextractf64x4YZi, [yr(2), zr(1), imm(1), N]),
                    None,
                ),
            ],
            &[0x07; 64],
        );
        let t = run1(&l, &[], &[], &[]).unwrap();
        assert!(t.steps()[3].bytes().iter().all(|b| *b == 0));
        assert_eq!(t.steps()[2].dest(), None);
    }

    #[test]
    fn f16_widening_edge_cases() {
        let halves: [u16; 4] = [0x0001, 0x8200, 0x7c00, 0xfc00];
        let nan: [u16; 4] = [0x7c01, 0xfe55, 0x7e00, 0x03ff];
        let mut row = Vec::new();
        for h in halves.iter().chain(nan.iter()) {
            row.extend(h.to_le_bytes());
        }
        let l = prog(
            &[
                (ins(FormId::Vcvtph2psXm, [xr(1), rdi(0, 8), N, N]), None),
                (ins(FormId::Vcvtph2psXm, [xr(2), rdi(8, 8), N, N]), None),
            ],
            &[],
        );
        let t = run1(&l, &row, &[], &[]).unwrap();
        let st = t.steps();
        assert_eq!(
            lanes(&st[1], 4),
            [
                f(2f32.powi(-24)),
                (-(2f32.powi(-24) * 512.0)).to_bits(),
                0x7f80_0000,
                0xff80_0000
            ]
        );
        assert_eq!(
            lanes(&st[2], 4),
            [
                0x7fc0_2000,
                0xffca_a000,
                0x7fc0_0000,
                f(1023.0 * 2f32.powi(-24))
            ]
        );
        assert_eq!(widen_f16(0x0000), 0);
        assert_eq!(widen_f16(0x8000), 0x8000_0000);
        assert_eq!(widen_f16(0x3c00), f(1.0));
        // every half widens to the value f32 conversion of its decoding.
        for h in 0..=u16::MAX {
            let w = widen_f16(h);
            let e = (h >> 10) & 0x1f;
            if e != 0x1f {
                let m = f32::from(h & 0x3ff);
                let mag = if e == 0 {
                    m * 2f32.powi(-24)
                } else {
                    (1.0 + m / 1024.0) * 2f32.powi(i32::from(e) - 15)
                };
                let v = if h >> 15 == 1 { -mag } else { mag };
                assert_eq!(w, v.to_bits(), "{h:#06x}");
            } else {
                assert_eq!(w & 0x7f80_0000, 0x7f80_0000);
            }
        }
    }

    #[test]
    fn invalid_operations_give_the_default_nan_and_nans_propagate_quieted() {
        // 0 * inf: src1 from the constant (0), src2 = x[0].
        let l = prog(
            &[
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (ins(FormId::VmulssXXm, [xr(0), xr(1), rsi(0, 4), N]), None),
            ],
            &[0u8; 64],
        );
        let t = run1(&l, &[], &[f32::INFINITY], &[]).unwrap();
        assert_eq!(t.result_bits(), DEFAULT_NAN);
        // inf - inf through addss: src1 = +inf (const), src2 = -inf (row).
        let mut c = vec![0u8; 64];
        c[..4].copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
        let l = lift(
            &[
                (ins(FormId::VpxordZZZ, [zr(0), zr(0), zr(0), N]), None),
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (ins(FormId::Vmovdqu64Zm, [zr(2), rdi(0, 64), N, N]), None),
                (ins(FormId::VaddssXXX, [xr(0), xr(1), xr(2), N]), None),
                (ins(FormId::Ret, [N; 4]), None),
            ],
            &c,
        );
        let mut row = vec![0u8; 64];
        row[..4].copy_from_slice(&f32::NEG_INFINITY.to_bits().to_le_bytes());
        assert_eq!(run1(&l, &row, &[], &[]).unwrap().result_bits(), DEFAULT_NAN);
        // NaN propagation: src1 SNaN wins over src2 QNaN and is quieted.
        let mut c = vec![0u8; 64];
        c[..4].copy_from_slice(&0x7f80_0001u32.to_le_bytes());
        let l = lift(
            &[
                (ins(FormId::VpxordZZZ, [zr(0), zr(0), zr(0), N]), None),
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (ins(FormId::Vmovdqu64Zm, [zr(2), rdi(0, 64), N, N]), None),
                (ins(FormId::VaddssXXX, [xr(0), xr(1), xr(2), N]), None),
                (ins(FormId::Ret, [N; 4]), None),
            ],
            &c,
        );
        let mut row = vec![0u8; 64];
        row[..4].copy_from_slice(&0x7fc0_1234u32.to_le_bytes());
        assert_eq!(run1(&l, &row, &[], &[]).unwrap().result_bits(), 0x7fc0_0001);
        // src1 finite, src2 SNaN -> quieted src2.
        let mut c = vec![0u8; 64];
        c[..4].copy_from_slice(&f(1.0).to_le_bytes());
        let l = lift(
            &[
                (ins(FormId::VpxordZZZ, [zr(0), zr(0), zr(0), N]), None),
                (ins(FormId::Vmovdqu64Zm, [zr(1), rip(64), N, N]), Some(0)),
                (ins(FormId::Vmovdqu64Zm, [zr(2), rdi(0, 64), N, N]), None),
                (ins(FormId::VaddssXXX, [xr(0), xr(1), xr(2), N]), None),
                (ins(FormId::Ret, [N; 4]), None),
            ],
            &c,
        );
        row[..4].copy_from_slice(&0xff80_0007u32.to_le_bytes());
        assert_eq!(run1(&l, &row, &[], &[]).unwrap().result_bits(), 0xffc0_0007);
    }

    #[test]
    fn nan_rules_helpers() {
        assert_eq!(add32(f(f32::INFINITY), f(f32::NEG_INFINITY)), DEFAULT_NAN);
        assert_eq!(mul32(0, f(f32::INFINITY)), DEFAULT_NAN);
        assert_eq!(fma231(0, 0, f(f32::INFINITY)), DEFAULT_NAN);
        assert_eq!(fma231(f(1.0), 0, f(f32::INFINITY)), DEFAULT_NAN);
        assert_eq!(
            fma231(f(f32::NEG_INFINITY), f(f32::INFINITY), f(2.0)),
            DEFAULT_NAN
        );
        // priority dst, a, b
        assert_eq!(fma231(0x7fc0_0001, 0x7fc0_0002, 0x7fc0_0003), 0x7fc0_0001);
        assert_eq!(fma231(f(1.0), 0x7f80_0002, 0x7fc0_0003), 0x7fc0_0002);
        assert_eq!(add32(0x7fc0_0001, 0x7fc0_0002), 0x7fc0_0001);
        assert_eq!(mul32(f(1.0), 0xff80_0001), 0xffc0_0001);
    }

    #[test]
    fn rejects_oob_undefined_missing_return_and_bad_returns() {
        let mk =
            |a: Option<Operand>| prog(&[(ins(FormId::Vmovdqu64Zm, [zr(1), a, N, N]), None)], &[]);
        // one byte past the end of the row
        let e = run1(&mk(rdi(1, 64)), &[0; 64], &[], &[]).unwrap_err();
        assert_eq!(e.stage, Stage::Model);
        assert!(e.reason.contains("out-of-bounds"));
        assert!(run1(&mk(rdi(0, 64)), &[0; 64], &[], &[]).is_ok());
        assert!(run1(&mk(rsi(0, 64)), &[], &[0.0; 15], &[]).is_err());
        assert!(run1(&mk(rdx(0, 64)), &[], &[], &[0.0; 16]).is_ok());
        assert!(run1(&mk(rdi(-8, 64)), &[0; 64], &[], &[]).is_err());
        // unknown base register (RAX)
        let e = run1(&mk(mem(Base::Gpr(0), 0, 64)), &[0; 64], &[], &[]).unwrap_err();
        assert!(e.reason.contains("unknown base"));
        // base-less
        assert!(run1(&mk(mem(Base::None, 0, 64)), &[], &[], &[]).is_err());
        // RIP target outside the constant section is a lift error.
        assert!(run1(&mk(rip(64)), &[], &[], &[]).is_err());
        // index registers are not modelled
        let idx = Some(Operand::Mem(
            Mem::new(Base::Gpr(7), Some(1), 1, 0, 64).unwrap(),
        ));
        assert!(run1(&mk(idx), &[0; 64], &[], &[]).is_err());
        // undefined register read
        let l = prog(
            &[(ins(FormId::Vcvtdq2psZZ, [zr(1), zr(2), N, N]), None)],
            &[],
        );
        assert!(run1(&l, &[], &[], &[])
            .unwrap_err()
            .reason
            .contains("undefined"));
        // missing return
        let l = lift(
            &[(ins(FormId::VpxordZZZ, [zr(0), zr(0), zr(0), N]), None)],
            &[],
        );
        let e = run1(&l, &[], &[], &[]).unwrap_err();
        assert_eq!(e.stage, Stage::Model);
        // undefined result register at return
        let l = lift(&[(ins(FormId::Ret, [N; 4]), None)], &[]);
        assert!(run1(&l, &[], &[], &[])
            .unwrap_err()
            .reason
            .contains("undefined"));
        // partially defined: a 128-bit write cannot feed a 256-bit read
        let l = prog(
            &[
                (ins(FormId::Vcvtph2psXm, [xr(1), rdi(0, 8), N, N]), None),
                (ins(FormId::VaddpsYYY, [yr(2), yr(1), yr(1), N]), None),
            ],
            &[],
        );
        // upper bytes of a VEX write are zeroed and defined, so this is fine.
        assert!(run1(&l, &[0; 8], &[], &[]).is_ok());
    }

    #[test]
    fn finite_domain_classification() {
        let mut row = vec![0u8; 340];
        let x = vec![1.0f32; 640];
        let s = vec![0.0f32; 5];
        assert!(Inputs::new(&row, &x, &s).finite_domain());
        // payload nibbles and dead half lanes do not count
        row[4] = 0xff;
        row[67] = 0xff;
        row[2 + 2] = 0xff; // payload start of group 0
        let mut dead = row.clone();
        // payload bytes of group 1 (dead widened lanes / nibbles): never counted
        dead[68 + 4..68 + 8].copy_from_slice(&[0x01, 0x7c, 0x01, 0xfc]);
        assert!(Inputs::new(&dead, &x, &s).finite_domain());
        // Inf scale in group 3
        let mut bad = row.clone();
        bad[68 * 3 + 1] = 0x7c;
        assert!(!Inputs::new(&bad, &x, &s).finite_domain());
        // NaN zero in group 4
        let mut bad = row.clone();
        bad[68 * 4 + 3] = 0xfe;
        assert!(!Inputs::new(&bad, &x, &s).finite_domain());
        let mut xb = x.clone();
        xb[639] = f32::NAN;
        assert!(!Inputs::new(&row, &xb, &s).finite_domain());
        let mut sb = s.clone();
        sb[4] = f32::NEG_INFINITY;
        assert!(!Inputs::new(&row, &x, &sb).finite_domain());
        assert!(!Inputs::new(&row[..339], &x, &s).finite_domain());
    }

    fn row_with(scales: [u16; 5], zeros: [u16; 5]) -> Vec<u8> {
        let mut row = vec![0u8; 340];
        for g in 0..5 {
            row[68 * g..68 * g + 2].copy_from_slice(&scales[g].to_le_bytes());
            row[68 * g + 2..68 * g + 4].copy_from_slice(&zeros[g].to_le_bytes());
        }
        row
    }

    #[test]
    fn scalar_hand_computed_cases() {
        let x = vec![0.0f32; 640];
        let s = vec![0.0f32; 5];
        assert_eq!(scalar(&row_with([0x3c00; 5], [0; 5]), &x, &s).unwrap(), 0);
        // single nibble 3 at g0,j0,i0 times x=2, scale 1.0 -> 6.0
        let mut row = row_with([0x3c00, 0, 0, 0, 0], [0; 5]);
        row[4] = 0x03;
        let mut x1 = x.clone();
        x1[0] = 2.0;
        assert_eq!(scalar(&row, &x1, &s).unwrap(), f(6.0));
        // zero term t*sum adds: zero = 0x4000 (2.0), sums[0] = 0.25 -> 6.5
        let mut row2 = row.clone();
        row2[2..4].copy_from_slice(&0x4000u16.to_le_bytes());
        let mut s2 = s.clone();
        s2[0] = 0.25;
        assert_eq!(scalar(&row2, &x1, &s2).unwrap(), f(6.5));
        // negative zero contributions still sum to +0 from the +0 accumulator
        let mut xn = x.clone();
        xn[0] = -0.0;
        let mut r = row.clone();
        r[4] = 0x05;
        assert_eq!(scalar(&r, &xn, &s).unwrap(), 0);
        // second-group nibble lands in lane 1 of j=1: x index 128+16+1
        let mut r3 = row_with([0, 0x3c00, 0, 0, 0], [0; 5]);
        r3[68 + 4 + 8] = 0x70; // i=1 of j=1
        let mut x3 = x.clone();
        x3[128 + 16 + 1] = 0.5;
        assert_eq!(scalar(&r3, &x3, &s).unwrap(), f(3.5));
        // overflow to +Inf
        let mut ro = row_with([0x7bff, 0, 0, 0, 0], [0; 5]);
        ro[4] = 0x0f;
        let mut xo = x.clone();
        xo[0] = 3.0e38;
        assert_eq!(scalar(&ro, &xo, &s).unwrap(), 0x7f80_0000);
        // inf + -inf -> default NaN
        let mut ri = row_with([0x7bff, 0x7bff, 0, 0, 0], [0; 5]);
        ri[4] = 0x0f;
        ri[68 + 4] = 0x0f;
        let mut xi = x.clone();
        xi[0] = 3.0e38;
        xi[128] = -3.0e38;
        assert_eq!(scalar(&ri, &xi, &s).unwrap(), DEFAULT_NAN);
        // scale 0 times inf dot -> default NaN
        let mut rz = row_with([0, 0, 0, 0, 0], [0; 5]);
        rz[4] = 0x0f;
        assert_eq!(scalar(&rz, &xo, &s).unwrap(), DEFAULT_NAN);
        // length checks
        assert!(scalar(&row[..339], &x, &s).is_err());
        assert!(scalar(&row, &x[..639], &s).is_err());
        assert!(scalar(&row, &x, &s[..4]).is_err());
    }

    #[test]
    fn scalar_lane_tree_rounds_in_the_stated_order() {
        // lane0 = 2^24, lane8 = 1, lane3 = 1: a0 = rn(2^24 + 1) = 2^24, so the
        // dot is 2^24 (an exact sum, 2^24 + 2, would be representable).
        let mut row = row_with([0x3c00, 0, 0, 0, 0], [0; 5]);
        row[4] = 0x01; // i = 0
        row[4 + 4] = 0x01; // i = 8
        row[4 + 1] = 0x10; // i = 3
        let s = vec![0.0f32; 5];
        let mut x = vec![0.0f32; 640];
        x[0] = 16_777_216.0;
        x[8] = 1.0;
        x[3] = 1.0;
        assert_eq!(scalar(&row, &x, &s).unwrap(), f(16_777_216.0));
    }
}
