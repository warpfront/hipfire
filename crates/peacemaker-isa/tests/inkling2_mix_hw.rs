// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M1 hardware oracle of the PeaceMaker family `inkling2_fz_mix_norm_rot_<mode>_pm_<shape>_<arch>`
//! (`peacemaker_isa::kernels::inkling2_mix`, one object per launch shape) against the hipcc kernels
//! `inkling2_fz_mix_norm_rot_f32` / `inkling2_fz_mix_norm_rot_split_f32` (`rdna-compute/src/inkling2_fuse.rs`,
//! `INKLING2_FUSE_HIP_SRC`) and, for the Q8 sidecar mode, `inkling2_fz_mix_norm_rot_q8_f32`
//! (`inkling2_fuse_q8.rs`, `INKLING2_FUSE_Q8_HIP_SRC`).
//!
//! The hipcc kernel gets the 1632-byte kernarg blob (built exactly like the host launcher) over identical inputs; the
//! PM object of the case's shape gets its own flat kernarg image (<= 512 B). **One PM launch replaces the hipcc launch**
//! (every query row of the case in one grid); only an oracle config whose rows do not fit one 512-byte image is split
//! into the fewest row groups (counted as `pm_multi_launch_cases`; none of the 23 decode cells is one). Every output
//! buffer is poisoned (0xA5) with 256 guard bytes on both sides and unwritten stride gaps, and every output byte
//! (guards and gaps included) must be bit-identical between the two runs.
//!
//! ```text
//! INK_MIX_ARCH=gfx1201 INK_MIX_WORKDIR=<dir, not /tmp> \
//!   cargo test --release -p peacemaker-isa --test inkling2_mix_hw -- --ignored --nocapture
//! ```
//!
//! Environment:
//!  * `INK_MIX_ARCH` (required): `gfx1201` | `gfx1100` | `gfx1151`. The device is chosen by the environment
//!    (the fabric exports `ROCR_VISIBLE_DEVICES`).
//!  * `INK_MIX_WORKDIR` (required): directory for the generated `.hip`/`.co`/`.s`/`.elf` files (never `/tmp`).
//!  * `INK_MIX_SEED` (optional, decimal or `0x` hex): master seed of the case generator (printed).
//!  * `INK_MIX_RANDOM_CASES` (optional, default 240): number of random config groups (each also runs at rows=1).
//!  * `INK_MIX_ALLOW_NAN_PAYLOAD=1` (optional): mismatches where both words are NaN (payload only) are reported
//!    but do not fail the test. Default: every bit must match.
//!  * `INK_MIX_HIPCC` (optional, default `hipcc`), `INK_MIX_HIPCC_FLAGS` (optional extra flags, whitespace split).
//!  * `INK_MIX_FIXTURE_DIR` (fixtures / family tests): `receipts/i0/fixtures/<arch>`.
//!  * family test: `INK_MIX_ARM_FIRST=hip|pm`, `INK_MIX_FAMILY_TOKENS` (timed tokens per pass, default 200),
//!    `INK_MIX_FAMILY_WARM` (default 30).

use hip_bridge::{DeviceBuffer, Event, Function, HipRuntime, KernargBlob};
use peacemaker_isa::kernels::inkling2_mix as pm;
use peacemaker_isa::{native, Arch};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;
use std::sync::OnceLock;

// ───────────────────────── ABI of the kernels (from the C structs in `INKLING2_FUSE_HIP_SRC`) ─────────────────────────

/// Production row width of the PM twin (`n == 2304` only).
const N: usize = 2304;
const BLOCK_THREADS: u32 = 256;
const FZ_STATES: usize = 6;
const FZ_QROWS: usize = 4;
const FZ_TARGETS: usize = 3;
const FZ_ROTS: usize = 5;

// FzStates { const float* p[6] }                       @0   (48 B)
// int n_states                                         @48  (+ pad to 8)
// const float* query                                   @56
// FzQRows qs { FzQRow q[4] }                           @64  (4 x 384 B)
//   FzQRow { float* raw; ll raw_ld; ll n_t; FzTarget t[3] }      24 + 3 x 120 = 384 B
//   FzTarget { gamma; out; ll out_ld; float eps; int pad; ll n_rot; awq[5]; rot[5] }  8*3 + 8 + 8 + 80 = 120 B
// signs1 @1600, signs2 @1608, int rows @1616, int n @1620, float inv_sqrt_n @1624, float mix_eps @1628 -> 1632.
const OFF_N_STATES: usize = 48;
const OFF_QUERY: usize = OFF_N_STATES + 8;
const OFF_QROWS: usize = 64;
const SZ_QROW: usize = 24 + FZ_TARGETS * SZ_TARGET;
const SZ_TARGET: usize = 3 * 8 + 8 + 8 + 2 * FZ_ROTS * 8;
const OFF_SIGNS1: usize = OFF_QROWS + FZ_QROWS * SZ_QROW;
const KERNARG_BYTES: usize = OFF_SIGNS1 + 2 * 8 + 4 * 4;
const _: () = assert!(OFF_N_STATES == FZ_STATES * 8);
const _: () = assert!(SZ_TARGET == 120 && SZ_QROW == 384);
const _: () = assert!(OFF_SIGNS1 == 1600 && KERNARG_BYTES == 1632);

const SYM_HIP: &str = "inkling2_fz_mix_norm_rot_f32";
const SYM_HIP_SPLIT: &str = "inkling2_fz_mix_norm_rot_split_f32";
const SYM_HIP_Q8: &str = "inkling2_fz_mix_norm_rot_q8_f32";

// ───────────────────────── Guarded buffers ─────────────────────────

const GUARD: usize = 256;
const POISON_BYTE: u8 = 0xA5;
const POISON_WORD: u32 = 0xA5A5_A5A5;
/// Input guard words: a NaN pattern, so a PM kernel that consumed an out-of-row input would diverge.
const IN_GUARD_WORD: u32 = 0xFFC0_0001;

fn is_nan_w(w: u32) -> bool {
    (w & 0x7fff_ffff) > 0x7f80_0000
}
fn is_inf_w(w: u32) -> bool {
    (w & 0x7fff_ffff) == 0x7f80_0000
}

// ───────────────────────── RNG ─────────────────────────

fn splitmix(z: u64) -> u64 {
    let mut z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic xorshift64* generator.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let s = splitmix(seed);
        Rng(if s == 0 { 0x1234_5678_9ABC_DEF1 } else { s })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16_777_216.0
    }
    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }
    fn pick<T: Copy>(&mut self, s: &[T]) -> T {
        s[self.below(s.len() as u64) as usize]
    }
    /// A random sign bit (bit 31).
    fn sign(&mut self) -> u32 {
        ((self.next_u64() >> 63) as u32) << 31
    }
}

fn pow10(e: f32) -> f32 {
    10f64.powf(e as f64) as f32
}

/// Approximately standard normal (Irwin–Hall of 12 uniforms).
fn normalish(rng: &mut Rng) -> f32 {
    let mut s = 0.0f32;
    for _ in 0..12 {
        s += rng.unit();
    }
    s - 6.0
}

// ───────────────────────── Data distributions ─────────────────────────

#[derive(Clone, Copy, Debug, PartialEq)]
enum Dist {
    Normal,
    Tiny,
    Large,
    Denormal,
    Zeros,
    NanInf,
    AllZero,
    /// Each buffer draws one of the concrete distributions.
    Mixed,
}

const DISTS: [Dist; 8] = [
    Dist::Normal,
    Dist::Tiny,
    Dist::Large,
    Dist::Denormal,
    Dist::Zeros,
    Dist::NanInf,
    Dist::AllZero,
    Dist::Mixed,
];
const CONCRETE: [Dist; 7] = [
    Dist::Normal,
    Dist::Tiny,
    Dist::Large,
    Dist::Denormal,
    Dist::Zeros,
    Dist::NanInf,
    Dist::AllZero,
];

impl Dist {
    fn name(self) -> &'static str {
        match self {
            Dist::Normal => "normal",
            Dist::Tiny => "tiny",
            Dist::Large => "large",
            Dist::Denormal => "denormal",
            Dist::Zeros => "zeros",
            Dist::NanInf => "naninf",
            Dist::AllZero => "allzero",
            Dist::Mixed => "mixed",
        }
    }
}

const SPECIALS: [u32; 7] = [
    0x7FC0_0000,
    0xFFC0_0000,
    0x7FC0_1234,
    0xFF80_0001,
    0x7FFF_FFFF,
    0x7F80_0000,
    0xFF80_0000,
];

/// `len` f32 bit patterns of distribution `d`.
fn gen_bits(d: Dist, rng: &mut Rng, len: usize) -> Vec<u32> {
    let d = if d == Dist::Mixed {
        rng.pick(&CONCRETE)
    } else {
        d
    };
    let scale = rng.pick(&[0.5f32, 1.0, 3.0]);
    let mut v = Vec::with_capacity(len);
    for _ in 0..len {
        let w = match d {
            Dist::Normal | Dist::Mixed => (normalish(rng) * scale).to_bits(),
            Dist::Tiny => rng.sign() | pow10(-30.0 + 6.0 * rng.unit()).to_bits(),
            Dist::Large => rng.sign() | pow10(15.0 + 4.0 * rng.unit()).to_bits(),
            Dist::Denormal => {
                if rng.chance(4, 5) {
                    rng.sign() | (1 + rng.below(0x007F_FFFF) as u32)
                } else {
                    (normalish(rng) * 1e-3).to_bits()
                }
            }
            Dist::Zeros => {
                if rng.chance(11, 20) {
                    rng.sign()
                } else {
                    (normalish(rng) * scale).to_bits()
                }
            }
            Dist::NanInf => {
                if rng.chance(1, 150) {
                    rng.pick(&SPECIALS)
                } else {
                    (normalish(rng) * scale).to_bits()
                }
            }
            Dist::AllZero => rng.sign(),
        };
        v.push(w);
    }
    if d == Dist::NanInf && len > 0 {
        let i = rng.below(len as u64) as usize;
        v[i] = rng.pick(&SPECIALS);
    }
    v
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum AwqKind {
    Positive,
    WithZeros,
    Negative,
    Denormal,
    Huge,
}
const AWQ_ALL: [AwqKind; 6] = [
    AwqKind::Positive,
    AwqKind::Positive,
    AwqKind::WithZeros,
    AwqKind::Negative,
    AwqKind::Denormal,
    AwqKind::Huge,
];

fn gen_awq(k: AwqKind, rng: &mut Rng, len: usize) -> Vec<u32> {
    (0..len)
        .map(|_| match k {
            AwqKind::Positive => (0.25 + 3.75 * rng.unit()).to_bits(),
            AwqKind::WithZeros => {
                if rng.chance(2, 25) {
                    rng.sign()
                } else {
                    (0.25 + 3.75 * rng.unit()).to_bits()
                }
            }
            AwqKind::Negative => (-(0.25 + 3.75 * rng.unit())).to_bits(),
            AwqKind::Denormal => {
                if rng.chance(7, 10) {
                    1 + rng.below(0x007F_FFFF) as u32
                } else {
                    (0.25 + 3.75 * rng.unit()).to_bits()
                }
            }
            AwqKind::Huge => pow10(30.0 + 8.0 * rng.unit()).to_bits(),
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum GammaKind {
    PosNormal,
    Normal,
    Zeros,
    Denormal,
    Large,
    NanInf,
}
const GAMMAS: [GammaKind; 10] = [
    GammaKind::PosNormal,
    GammaKind::PosNormal,
    GammaKind::PosNormal,
    GammaKind::PosNormal,
    GammaKind::Normal,
    GammaKind::Normal,
    GammaKind::Zeros,
    GammaKind::Denormal,
    GammaKind::Large,
    GammaKind::NanInf,
];

fn gen_gamma(k: GammaKind, rng: &mut Rng, len: usize) -> Vec<u32> {
    match k {
        GammaKind::PosNormal => (0..len)
            .map(|_| (0.5 + 1.5 * rng.unit()).to_bits())
            .collect(),
        GammaKind::Normal => gen_bits(Dist::Normal, rng, len),
        GammaKind::Zeros => gen_bits(Dist::Zeros, rng, len),
        GammaKind::Denormal => gen_bits(Dist::Denormal, rng, len),
        GammaKind::Large => gen_bits(Dist::Large, rng, len),
        GammaKind::NanInf => gen_bits(Dist::NanInf, rng, len),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SignsKind {
    /// Production: exact ±1.
    Pm1,
    /// Arbitrary floats (zeros, denormals, huge values included).
    Arbitrary,
}

fn gen_signs(k: SignsKind, rng: &mut Rng, len: usize) -> Vec<u32> {
    (0..len)
        .map(|_| match k {
            SignsKind::Pm1 => rng.sign() | 1.0f32.to_bits(),
            SignsKind::Arbitrary => match rng.below(25) {
                0..=19 => (normalish(rng) * 3.0).to_bits(),
                20 | 21 => rng.sign(),
                22 | 23 => rng.sign() | (1 + rng.below(0x007F_FFFF) as u32),
                _ => rng.sign() | pow10(30.0).to_bits(),
            },
        })
        .collect()
}

// ───────────────────────── Case configuration ─────────────────────────

#[derive(Clone, Copy, Debug, PartialEq)]
enum LdKind {
    N,
    TwoN,
    NPlus256,
}
impl LdKind {
    fn ld(self, n: usize) -> usize {
        match self {
            LdKind::N => n,
            LdKind::TwoN => 2 * n,
            LdKind::NPlus256 => n + 256,
        }
    }
}

#[derive(Clone, Debug)]
struct TargetCfg {
    gamma: Option<GammaKind>,
    eps: f32,
    out: Option<LdKind>,
    rots: Vec<AwqKind>,
}

#[derive(Clone, Debug)]
struct QCfg {
    raw: Option<LdKind>,
    targets: Vec<TargetCfg>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ZChoice {
    One,
    Two,
    Three,
    Full,
}

#[derive(Clone, Debug)]
struct Cfg {
    n: usize,
    /// 0 = plain-input mode (`st.p[q]` row b), 1..=6 = AttnRes mix.
    n_states: usize,
    qr: usize,
    mix_eps: f32,
    state_dist: Dist,
    query_dist: Dist,
    signs1: SignsKind,
    signs2: SignsKind,
    /// With no rotation anywhere, production passes null sign tables; this picks null vs allocated.
    signs_null_when_no_rot: bool,
    q: Vec<QCfg>,
    z_choice: ZChoice,
}

impl Cfg {
    fn max_tasks(&self) -> usize {
        self.q
            .iter()
            .flat_map(|q| q.targets.iter())
            .map(|t| t.rots.len() * (self.n / 256))
            .max()
            .unwrap_or(0)
    }
    /// hipcc `grid.z`: the production formula `ceil(max_tasks / 8)` at one row, else 1 (rows > 1 never splits).
    fn z_for(&self, rows: usize) -> u32 {
        if rows != 1 {
            return 1;
        }
        let full = self.max_tasks().div_ceil(8).max(1) as u32;
        match self.z_choice {
            ZChoice::One => 1,
            ZChoice::Two => 2,
            ZChoice::Three => 3,
            ZChoice::Full => full,
        }
    }
}

const EPS_ALL: [f32; 8] = [
    1e-6,
    1e-6,
    1e-5,
    0.0,
    f32::from_bits(1),
    f32::from_bits(0x0000_1234),
    1e-20,
    1e-3,
];
const EPS_SWEEP: [f32; 6] = [1e-6, 1e-5, 0.0, f32::from_bits(1), 1e-20, 1e-3];
const MIX_EPS_ALL: [f32; 6] = [1e-6, 1e-6, 1e-5, 0.0, f32::from_bits(0x0000_0100), 1e-3];
const MIX_EPS_SWEEP: [f32; 5] = [1e-6, 1e-5, 0.0, f32::from_bits(0x0000_0100), 1e-3];

fn sample_cfg(rng: &mut Rng, n_states: usize, qr: usize, dist: Dist) -> Cfg {
    let mut q = Vec::new();
    for _ in 0..qr {
        let raw = if rng.chance(13, 20) {
            Some(rng.pick(&[LdKind::N, LdKind::TwoN]))
        } else {
            None
        };
        let nt = rng.below(4) as usize;
        let mut targets = Vec::new();
        for _ in 0..nt {
            let gamma = if rng.chance(3, 5) {
                Some(rng.pick(&GAMMAS))
            } else {
                None
            };
            let eps = rng.pick(&EPS_ALL);
            let out = if rng.chance(13, 20) {
                Some(rng.pick(&[LdKind::N, LdKind::TwoN, LdKind::NPlus256]))
            } else {
                None
            };
            let nr = if rng.chance(3, 10) {
                0
            } else {
                1 + rng.below(FZ_ROTS as u64) as usize
            };
            let rots = (0..nr).map(|_| rng.pick(&AWQ_ALL)).collect();
            targets.push(TargetCfg {
                gamma,
                eps,
                out,
                rots,
            });
        }
        q.push(QCfg { raw, targets });
    }
    let signs = |rng: &mut Rng| {
        if rng.chance(7, 10) {
            SignsKind::Pm1
        } else {
            SignsKind::Arbitrary
        }
    };
    Cfg {
        n: N,
        n_states,
        qr,
        mix_eps: rng.pick(&MIX_EPS_ALL),
        state_dist: dist,
        query_dist: if rng.chance(1, 2) { Dist::Normal } else { dist },
        signs1: signs(rng),
        signs2: signs(rng),
        signs_null_when_no_rot: rng.chance(1, 2),
        q,
        z_choice: rng.pick(&[
            ZChoice::One,
            ZChoice::Two,
            ZChoice::Three,
            ZChoice::Full,
            ZChoice::Full,
        ]),
    }
}

/// Fixed-shape config: normal data, ±1 signs, allocated sign tables, `grid.z` = the production formula.
fn simple_cfg(n_states: usize, qr: usize, mix_eps: f32, q: Vec<QCfg>) -> Cfg {
    Cfg {
        n: N,
        n_states,
        qr,
        mix_eps,
        state_dist: Dist::Normal,
        query_dist: Dist::Normal,
        signs1: SignsKind::Pm1,
        signs2: SignsKind::Pm1,
        signs_null_when_no_rot: false,
        q,
        z_choice: ZChoice::Full,
    }
}

fn full_target(gamma: bool, out: Option<LdKind>, nrots: usize) -> TargetCfg {
    TargetCfg {
        gamma: if gamma {
            Some(GammaKind::PosNormal)
        } else {
            None
        },
        eps: 1e-6,
        out,
        rots: vec![AwqKind::Positive; nrots],
    }
}

/// Everything present: 4 query rows x 3 targets x 5 rots, raw + gamma + out each.
fn corner_cfg(n_states: usize) -> Cfg {
    let q = (0..FZ_QROWS)
        .map(|_| QCfg {
            raw: Some(LdKind::N),
            targets: (0..FZ_TARGETS)
                .map(|_| full_target(true, Some(LdKind::N), FZ_ROTS))
                .collect(),
        })
        .collect();
    simple_cfg(n_states, FZ_QROWS, 1e-6, q)
}

// ───────────────────────── Case (host data) ─────────────────────────

struct Spec {
    id: String,
    cfg: Cfg,
    rows: usize,
    data_seed: u64,
    mode: pm::Mode,
}

#[derive(Clone)]
struct TCase {
    gamma: Option<Vec<u32>>,
    eps: f32,
    out_ld: Option<usize>,
    awq: Vec<Vec<u32>>,
}
#[derive(Clone)]
struct QCase {
    raw_ld: Option<usize>,
    targets: Vec<TCase>,
}

#[derive(Clone)]
struct Case {
    id: String,
    n: usize,
    rows: usize,
    qr: usize,
    n_states: usize,
    mix_eps: f32,
    /// Mix: `n_states` banks `[rows, n]`; plain: `qr` inputs `[rows, n]`.
    states: Vec<Vec<u32>>,
    query: Vec<u32>,
    signs: Option<(Vec<u32>, Vec<u32>)>,
    q: Vec<QCase>,
    /// hipcc `grid.z` (> 1 selects the split symbol; the Q8 hipcc kernel has no split: 1).
    z: u32,
    /// The production `grid.z` of the PM twin (the split twin's formula), whichever hipcc symbol runs.
    z_pm: u32,
    mode: pm::Mode,
}

impl Case {
    fn build(spec: &Spec) -> Case {
        let c = &spec.cfg;
        let (n, rows) = (c.n, spec.rows);
        let mut rng = Rng::new(spec.data_seed);
        let n_in = if c.n_states == 0 { c.qr } else { c.n_states };
        let states: Vec<Vec<u32>> = (0..n_in)
            .map(|_| gen_bits(c.state_dist, &mut rng, rows * n))
            .collect();
        let query = if c.n_states > 0 {
            gen_bits(c.query_dist, &mut rng, c.qr * n)
        } else {
            Vec::new()
        };
        let any_rot =
            c.q.iter()
                .any(|q| q.targets.iter().any(|t| !t.rots.is_empty()));
        let signs = if any_rot || !c.signs_null_when_no_rot {
            let s1 = gen_signs(c.signs1, &mut rng, 256);
            let s2 = gen_signs(c.signs2, &mut rng, 256);
            Some((s1, s2))
        } else {
            None
        };
        let q =
            c.q.iter()
                .map(|qc| QCase {
                    raw_ld: qc.raw.map(|l| l.ld(n)),
                    targets: qc
                        .targets
                        .iter()
                        .map(|t| TCase {
                            gamma: t.gamma.map(|k| gen_gamma(k, &mut rng, n)),
                            eps: t.eps,
                            out_ld: t.out.map(|l| l.ld(n)),
                            awq: t.rots.iter().map(|&k| gen_awq(k, &mut rng, n)).collect(),
                        })
                        .collect(),
                })
                .collect();
        Case {
            id: spec.id.clone(),
            n,
            rows,
            qr: c.qr,
            n_states: c.n_states,
            mix_eps: c.mix_eps,
            states,
            query,
            signs,
            q,
            z: if spec.mode == pm::Mode::Q8 {
                1
            } else {
                c.z_for(rows)
            },
            z_pm: c.z_for(rows),
            mode: spec.mode,
        }
    }
}

// ───────────────────────── Spec list ─────────────────────────

struct SpecList {
    seed: u64,
    specs: Vec<Spec>,
    next: u64,
}

impl SpecList {
    fn group(&mut self, label: &str, cfg: Cfg, rows_list: &[usize]) {
        for &rows in rows_list {
            let id = format!(
                "{label}/ns{}/qr{}/rows{rows}/{}/z{}",
                cfg.n_states,
                cfg.qr,
                cfg.state_dist.name(),
                cfg.z_for(rows)
            );
            let data_seed = splitmix(self.seed ^ self.next.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            self.specs.push(Spec {
                id: format!("{id}#{}", self.next),
                cfg: cfg.clone(),
                rows,
                data_seed,
                mode: pm::Mode::F32,
            });
            self.next += 1;
        }
    }
}

fn build_specs(seed: u64, random_groups: usize) -> Vec<Spec> {
    let mut l = SpecList {
        seed,
        specs: Vec::new(),
        next: 0,
    };
    // 1. Systematic grid: plain qr 1..=4; mix n_states 1..=6 x qr {1,3,4}; rows {1,2,3} (rows 1 shares the config).
    let mut rng = Rng::new(seed ^ 0x6772_6964);
    let mut shapes = Vec::new();
    for qr in 1..=4usize {
        shapes.push((0usize, qr));
    }
    for ns in 1..=FZ_STATES {
        for qr in [1usize, 3, 4] {
            shapes.push((ns, qr));
        }
    }
    for rep in 0..4usize {
        for (si, &(ns, qr)) in shapes.iter().enumerate() {
            let dist = DISTS[(si + 3 * rep) % DISTS.len()];
            let cfg = sample_cfg(&mut rng, ns, qr, dist);
            l.group(&format!("grid{rep}"), cfg, &[1, 2, 3]);
        }
    }
    // 2. Random configs: any qr 1..=4, n_states 0..=6; every config also at rows 1.
    let mut rng = Rng::new(seed ^ 0x7261_6e64);
    for g in 0..random_groups {
        let ns = rng.below(7) as usize;
        let qr = 1 + rng.below(4) as usize;
        let dist = rng.pick(&DISTS);
        let cfg = sample_cfg(&mut rng, ns, qr, dist);
        let rows: &[usize] = match rng.below(3) {
            0 => &[1],
            1 => &[1, 2],
            _ => &[1, 3],
        };
        l.group(&format!("rand{g}"), cfg, rows);
    }
    // 3. eps sweep (gamma / gamma-less, normal / zero / tiny / denormal rows), one row.
    for &eps in &EPS_SWEEP {
        for dist in [Dist::Normal, Dist::AllZero, Dist::Tiny, Dist::Denormal] {
            for gamma in [true, false] {
                let mut t = full_target(gamma, Some(LdKind::N), 1);
                t.eps = eps;
                let mut cfg = simple_cfg(
                    2,
                    1,
                    1e-6,
                    vec![QCfg {
                        raw: Some(LdKind::N),
                        targets: vec![t],
                    }],
                );
                cfg.state_dist = dist;
                l.group(
                    &format!("eps{:#x}{}", eps.to_bits(), if gamma { "g" } else { "n" }),
                    cfg,
                    &[1],
                );
            }
        }
    }
    // 4. mix_eps sweep.
    for &me in &MIX_EPS_SWEEP {
        for dist in [Dist::Normal, Dist::AllZero, Dist::Large, Dist::Tiny] {
            let mut cfg = simple_cfg(
                3,
                1,
                me,
                vec![QCfg {
                    raw: Some(LdKind::N),
                    targets: vec![full_target(false, Some(LdKind::N), 0)],
                }],
            );
            cfg.state_dist = dist;
            l.group(&format!("meps{:#x}", me.to_bits()), cfg, &[1]);
        }
    }
    // 5. Corner: everything present at the maximum (mix and plain), normal and mixed data.
    for ns in [6usize, 0] {
        l.group("corner", corner_cfg(ns), &[1, 2, 3]);
        let mut c = corner_cfg(ns);
        c.state_dist = Dist::Mixed;
        c.signs1 = SignsKind::Arbitrary;
        c.signs2 = SignsKind::Arbitrary;
        l.group("corner_mixed", c, &[1, 2]);
    }
    // 6. Nothing to write.
    l.group(
        "empty",
        simple_cfg(
            2,
            1,
            1e-6,
            vec![QCfg {
                raw: None,
                targets: vec![],
            }],
        ),
        &[1, 2],
    );
    l.specs
}

/// The Q8-sidecar twins of the specs that have a rotation producer anywhere (the Q8 kernel is the blocked-prefill
/// producer: same operands, each rot output replaced by its `block_i8_128` sidecar).
fn q8_specs(specs: &[Spec]) -> Vec<Spec> {
    specs
        .iter()
        .filter(|s| {
            s.cfg
                .q
                .iter()
                .any(|q| q.targets.iter().any(|t| !t.rots.is_empty()))
        })
        .map(|s| Spec {
            id: format!("q8/{}", s.id),
            cfg: s.cfg.clone(),
            rows: s.rows,
            data_seed: s.data_seed ^ 0x5138_5138,
            mode: pm::Mode::Q8,
        })
        .collect()
}

// ───────────────────────── Device side ─────────────────────────

struct Card {
    rt: HipRuntime,
}

impl Card {
    fn alloc(&self, bytes: usize) -> Result<DeviceBuffer, String> {
        self.rt
            .malloc(bytes.max(4))
            .map_err(|e| format!("hipMalloc: {e}"))
    }
    fn upload(&self, bytes: &[u8]) -> Result<DeviceBuffer, String> {
        let d = self.alloc(bytes.len())?;
        self.rt
            .memcpy_htod(&d, bytes)
            .map_err(|e| format!("upload: {e}"))?;
        Ok(d)
    }
    fn read(&self, d: &DeviceBuffer, n: usize) -> Result<Vec<u8>, String> {
        let mut v = vec![0u8; n];
        self.rt
            .memcpy_dtoh(&mut v, d)
            .map_err(|e| format!("readback: {e}"))?;
        Ok(v)
    }
    fn sync(&self) -> Result<(), String> {
        self.rt
            .device_synchronize()
            .map_err(|e| format!("synchronize: {e}"))
    }
    /// Load a code object (bare ELF or clang offload bundle) and resolve `symbols`.
    fn load(&self, image: &[u8], symbols: &[&str]) -> Result<Vec<Function>, String> {
        let m = self
            .rt
            .module_load_data(image)
            .map_err(|e| format!("hipModuleLoadData: {e}"))?;
        let mut out = Vec::new();
        for s in symbols {
            out.push(
                self.rt
                    .module_get_function(&m, s)
                    .map_err(|e| format!("hipModuleGetFunction({s}): {e}"))?,
            );
        }
        std::mem::forget(m);
        Ok(out)
    }
}

fn words_to_bytes(w: &[u32]) -> Vec<u8> {
    let mut v = Vec::with_capacity(w.len() * 4);
    for x in w {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

fn push_guard(v: &mut Vec<u8>) {
    for _ in 0..GUARD / 4 {
        v.extend_from_slice(&IN_GUARD_WORD.to_le_bytes());
    }
}

struct InBuf {
    name: String,
    dev: DeviceBuffer,
    image: Vec<u8>,
}

#[derive(Clone)]
struct OutMeta {
    name: String,
    rows: usize,
    n: usize,
    /// Row stride in elements.
    ld: usize,
}

struct OutBuf {
    meta: OutMeta,
    dev: DeviceBuffer,
}

#[derive(Default)]
struct TPtrs {
    gamma: u64,
    out: u64,
    out_ld: u64,
    eps: f32,
    awq: Vec<u64>,
    rot: Vec<u64>,
}
#[derive(Default)]
struct QPtrs {
    raw: u64,
    raw_ld: u64,
    targets: Vec<TPtrs>,
}
#[derive(Default)]
struct Ptrs {
    states: Vec<u64>,
    query: u64,
    signs1: u64,
    signs2: u64,
    q: Vec<QPtrs>,
}

fn np(p: u64) -> *const c_void {
    p as usize as *const c_void
}

/// The kernarg blob exactly as `Gpu::inkling2_fz_mix_norm_rot` builds it (4 query rows always pushed).
fn build_blob(case: &Case, p: &Ptrs) -> Vec<u8> {
    let mut b = KernargBlob::with_capacity(KERNARG_BYTES);
    for i in 0..FZ_STATES {
        b.push_ptr(np(p.states.get(i).copied().unwrap_or(0)));
    }
    assert_eq!(b.len(), OFF_N_STATES);
    b.push_i32(case.n_states as i32);
    b.push_ptr(np(p.query));
    assert_eq!(b.len(), OFF_QUERY + 8);
    assert_eq!(b.len(), OFF_QROWS);
    for qi in 0..FZ_QROWS {
        let qbase = OFF_QROWS + qi * SZ_QROW;
        assert_eq!(b.len(), qbase);
        let qp = p.q.get(qi);
        let qc = case.q.get(qi);
        b.push_ptr(np(qp.map_or(0, |x| x.raw)));
        b.push_u64(qp.map_or(0, |x| x.raw_ld));
        b.push_u64(qc.map_or(0, |x| x.targets.len() as u64));
        for ti in 0..FZ_TARGETS {
            assert_eq!(b.len(), qbase + 24 + ti * SZ_TARGET);
            let tp = qp.and_then(|x| x.targets.get(ti));
            b.push_ptr(np(tp.map_or(0, |x| x.gamma)));
            b.push_ptr(np(tp.map_or(0, |x| x.out)));
            b.push_u64(tp.map_or(0, |x| x.out_ld));
            b.push_f32(tp.map_or(0.0, |x| x.eps));
            b.push_i32(0);
            b.push_u64(tp.map_or(0, |x| x.awq.len() as u64));
            for r in 0..FZ_ROTS {
                b.push_ptr(np(tp.and_then(|x| x.awq.get(r)).copied().unwrap_or(0)));
            }
            for r in 0..FZ_ROTS {
                b.push_ptr(np(tp.and_then(|x| x.rot.get(r)).copied().unwrap_or(0)));
            }
            assert_eq!(b.len(), qbase + 24 + (ti + 1) * SZ_TARGET);
        }
    }
    assert_eq!(b.len(), OFF_SIGNS1);
    b.push_ptr(np(p.signs1));
    b.push_ptr(np(p.signs2));
    b.push_i32(case.rows as i32);
    b.push_i32(case.n as i32);
    b.push_f32(1.0f32 / (case.n as f32).sqrt());
    b.push_f32(case.mix_eps);
    b.pad_to(16);
    assert_eq!(b.len(), KERNARG_BYTES);
    b.into_vec()
}

/// One kernel's private device state for a case: inputs, poisoned outputs, kernarg blob.
struct Prepared {
    ins: Vec<InBuf>,
    outs: Vec<OutBuf>,
    blob: Vec<u8>,
    rows: u32,
    qr: u32,
    ptrs: Ptrs,
}

impl Prepared {
    fn input(&mut self, card: &Card, name: String, bits: &[u32]) -> Result<u64, String> {
        let mut image = Vec::with_capacity(bits.len() * 4 + 2 * GUARD);
        push_guard(&mut image);
        image.extend_from_slice(&words_to_bytes(bits));
        push_guard(&mut image);
        let dev = card.upload(&image)?;
        let ptr = dev.as_ptr() as usize as u64 + GUARD as u64;
        self.ins.push(InBuf { name, dev, image });
        Ok(ptr)
    }

    fn output(
        &mut self,
        card: &Card,
        name: String,
        rows: usize,
        n: usize,
        ld: usize,
    ) -> Result<u64, String> {
        let total = rows * ld * 4 + 2 * GUARD;
        let dev = card.alloc(total)?;
        card.rt
            .memset(&dev, POISON_BYTE as i32, total)
            .map_err(|e| format!("poison memset: {e}"))?;
        let ptr = dev.as_ptr() as usize as u64 + GUARD as u64;
        self.outs.push(OutBuf {
            meta: OutMeta { name, rows, n, ld },
            dev,
        });
        Ok(ptr)
    }

    fn new(card: &Card, case: &Case) -> Result<Prepared, String> {
        let mut p = Prepared {
            ins: Vec::new(),
            outs: Vec::new(),
            blob: Vec::new(),
            rows: case.rows as u32,
            qr: case.qr as u32,
            ptrs: Ptrs::default(),
        };
        let (rows, n) = (case.rows, case.n);
        let mut ptrs = Ptrs::default();
        for (i, s) in case.states.iter().enumerate() {
            let ptr = p.input(card, format!("state{i}"), s)?;
            ptrs.states.push(ptr);
        }
        if case.n_states > 0 {
            ptrs.query = p.input(card, "query".into(), &case.query)?;
        }
        if let Some((s1, s2)) = &case.signs {
            ptrs.signs1 = p.input(card, "signs1".into(), s1)?;
            ptrs.signs2 = p.input(card, "signs2".into(), s2)?;
        }
        for (qi, qc) in case.q.iter().enumerate() {
            let mut qp = QPtrs::default();
            if let Some(ld) = qc.raw_ld {
                qp.raw = p.output(card, format!("q{qi}.raw"), rows, n, ld)?;
                qp.raw_ld = ld as u64;
            }
            for (ti, tc) in qc.targets.iter().enumerate() {
                let mut tp = TPtrs {
                    eps: tc.eps,
                    ..Default::default()
                };
                if let Some(g) = &tc.gamma {
                    tp.gamma = p.input(card, format!("q{qi}.t{ti}.gamma"), g)?;
                }
                if let Some(ld) = tc.out_ld {
                    tp.out = p.output(card, format!("q{qi}.t{ti}.out"), rows, n, ld)?;
                    tp.out_ld = ld as u64;
                }
                for (ri, a) in tc.awq.iter().enumerate() {
                    let awq = p.input(card, format!("q{qi}.t{ti}.awq{ri}"), a)?;
                    tp.awq.push(awq);
                    let rot = if case.mode == pm::Mode::Q8 {
                        // sidecar `[n / 128, rows]` records of 136 B = 34 words: one region of `(n/128) * rows` rows
                        p.output(
                            card,
                            format!("q{qi}.t{ti}.rot{ri}"),
                            (n / 128) * rows,
                            34,
                            34,
                        )?
                    } else {
                        p.output(card, format!("q{qi}.t{ti}.rot{ri}"), rows, n, n)?
                    };
                    tp.rot.push(rot);
                }
                qp.targets.push(tp);
            }
            ptrs.q.push(qp);
        }
        p.blob = build_blob(case, &ptrs);
        p.ptrs = ptrs;
        Ok(p)
    }

    fn launch_async(&mut self, card: &Card, f: &Function, z: u32) -> Result<(), String> {
        // SAFETY: `blob` is the hipcc kernel's full kernarg image (1632 B); every pointer in it is a live guarded
        // allocation of this `Prepared`, sized for `rows` rows of the case's `n`.
        let blob = &mut self.blob;
        unsafe {
            card.rt.launch_kernel_blob(
                f,
                [self.rows, self.qr, z],
                [BLOCK_THREADS, 1, 1],
                0,
                None,
                blob,
            )
        }
        .map_err(|e| format!("launch: {e}"))
    }

    /// The PM launches of the case at `grid.z == z`: one per row group that fits the kernarg limit (the decode
    /// family's 8 shapes are one launch each).
    fn pm_launches(&self, card: &Card, case: &Case, cache: &PmCache, z: u32) -> Vec<PmLaunch> {
        pm_groups(case)
            .into_iter()
            .map(|(r0, r1)| {
                let shape = case_shape(case, r0, r1);
                let obj = cache.get(card, &shape, case.mode);
                let img = build_pm_image(case, &self.ptrs, &obj, r0, z);
                PmLaunch {
                    grid: [self.rows, (r1 - r0) as u32, z],
                    obj,
                    img,
                }
            })
            .collect()
    }

    fn launch_pm(
        &self,
        card: &Card,
        case: &Case,
        cache: &PmCache,
        z: u32,
    ) -> Result<usize, String> {
        let mut ls = self.pm_launches(card, case, cache, z);
        for l in &mut ls {
            l.launch(card)?;
        }
        card.sync()?;
        Ok(ls.len())
    }

    fn launch(&mut self, card: &Card, f: &Function, z: u32) -> Result<(), String> {
        self.launch_async(card, f, z)?;
        card.sync()
    }

    fn metas(&self) -> Vec<OutMeta> {
        self.outs.iter().map(|o| o.meta.clone()).collect()
    }

    /// Whole output buffers (guards and gaps included).
    fn read_outputs(&self, card: &Card) -> Result<Vec<Vec<u8>>, String> {
        self.outs
            .iter()
            .map(|o| card.read(&o.dev, o.dev.size()))
            .collect()
    }

    /// Names of input buffers (guards included) that differ from the uploaded image.
    fn modified_inputs(&self, card: &Card) -> Result<Vec<String>, String> {
        let mut bad = Vec::new();
        for i in &self.ins {
            let now = card.read(&i.dev, i.image.len())?;
            if now != i.image {
                bad.push(i.name.clone());
            }
        }
        Ok(bad)
    }

    fn free(self, card: &Card) -> Result<(), String> {
        for i in self.ins {
            card.rt.free(i.dev).map_err(|e| format!("hipFree: {e}"))?;
        }
        for o in self.outs {
            card.rt.free(o.dev).map_err(|e| format!("hipFree: {e}"))?;
        }
        Ok(())
    }
}

struct Run {
    metas: Vec<OutMeta>,
    outs: Vec<Vec<u8>>,
    bad_inputs: Vec<String>,
}

fn execute(card: &Card, case: &Case, f: &Function, z: u32) -> Result<Run, String> {
    let mut p = Prepared::new(card, case)?;
    p.launch(card, f, z)?;
    let outs = p.read_outputs(card)?;
    let bad_inputs = p.modified_inputs(card)?;
    let metas = p.metas();
    p.free(card)?;
    Ok(Run {
        metas,
        outs,
        bad_inputs,
    })
}

struct Kernels {
    hip: Function,
    hip_split: Function,
    hip_q8: Function,
    pm: PmCache,
}

impl Kernels {
    fn hip_for(&self, case: &Case) -> &Function {
        if case.mode == pm::Mode::Q8 {
            &self.hip_q8
        } else if case.z > 1 {
            &self.hip_split
        } else {
            &self.hip
        }
    }
}

// ───────────────────────── PM objects: one per (shape, mode) ─────────────────────────

struct PmObj {
    func: Function,
    shape: pm::Shape,
    lay: pm::Layout,
    symbol: String,
    sha: String,
}

/// PM objects emitted + assembled in-process, loaded on first use (the shape is the object).
struct PmCache {
    arch: Arch,
    workdir: PathBuf,
    objs: RefCell<BTreeMap<(pm::Mode, String), Rc<PmObj>>>,
}

impl PmCache {
    fn get(&self, card: &Card, shape: &pm::Shape, mode: pm::Mode) -> Rc<PmObj> {
        let key = (mode, shape.code());
        if let Some(o) = self.objs.borrow().get(&key) {
            return o.clone();
        }
        let sym = pm::symbol(self.arch, shape, mode);
        let e = pm::emit(self.arch, shape, mode).unwrap_or_else(|e| panic!("pm::emit {sym}: {e}"));
        let elf = native::assemble(&e.s_text, self.arch)
            .unwrap_or_else(|e| panic!("native::assemble {sym}: {e}"));
        let base = self.workdir.join(&sym);
        let _ = std::fs::write(base.with_extension("s"), &e.s_text);
        let _ = std::fs::write(base.with_extension("elf"), &elf);
        let func = card
            .load(&elf, &[sym.as_str()])
            .unwrap_or_else(|e| panic!("load PM ELF {sym}: {e}"))
            .into_iter()
            .next()
            .unwrap();
        let obj = Rc::new(PmObj {
            func,
            shape: shape.clone(),
            lay: shape.layout(),
            symbol: sym,
            sha: format!("{:x}", Sha256::digest(&elf)),
        });
        self.objs.borrow_mut().insert(key, obj.clone());
        obj
    }

    /// `(symbol, elf sha256)` of every object used so far.
    fn report(&self) -> Vec<Value> {
        self.objs
            .borrow()
            .values()
            .map(|o| json!({"symbol": o.symbol, "elf_sha256": o.sha, "kernarg_bytes": o.lay.segment}))
            .collect()
    }
}

struct PmLaunch {
    obj: Rc<PmObj>,
    img: Vec<u8>,
    grid: [u32; 3],
}

impl PmLaunch {
    fn launch(&mut self, card: &Card) -> Result<(), String> {
        // SAFETY: `img` is the object's kernarg image; every pointer in it is a live guarded allocation of the
        // `Prepared` it was built from.
        unsafe {
            card.rt.launch_kernel_blob(
                &self.obj.func,
                self.grid,
                [BLOCK_THREADS, 1, 1],
                0,
                None,
                &mut self.img,
            )
        }
        .map_err(|e| format!("launch: {e}"))
    }
}

/// The shape of query rows `r0..r1` of the case.
fn case_shape(case: &Case, r0: usize, r1: usize) -> pm::Shape {
    pm::Shape {
        rows: case.q[r0..r1]
            .iter()
            .map(|qc| pm::RowShape {
                raw: qc.raw_ld.is_some(),
                targets: qc
                    .targets
                    .iter()
                    .map(|t| pm::TgtShape {
                        gamma: t.gamma.is_some(),
                        out: t.out_ld.is_some(),
                        n_rot: t.awq.len() as u8,
                    })
                    .collect(),
            })
            .collect(),
    }
}

/// Row groups of one PM launch each: all rows when the shape fits the kernarg limit (always for the 23 decode
/// cells), else the greedy fewest groups.
fn pm_groups(case: &Case) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut r0 = 0;
    while r0 < case.qr {
        case_shape(case, r0, r0 + 1)
            .validate()
            .unwrap_or_else(|e| panic!("{}: one query row does not fit: {e}", case.id));
        let mut r1 = r0 + 1;
        while r1 < case.qr && case_shape(case, r0, r1 + 1).validate().is_ok() {
            r1 += 1;
        }
        v.push((r0, r1));
        r0 = r1;
    }
    v
}

fn put32(img: &mut [u8], off: u32, v: u32) {
    img[off as usize..off as usize + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(img: &mut [u8], off: u32, v: u64) {
    img[off as usize..off as usize + 8].copy_from_slice(&v.to_le_bytes());
}

/// The kernarg image of a PM object for query rows `r0..` of the case at `grid.z == z`.
fn build_pm_image(case: &Case, p: &Ptrs, obj: &PmObj, r0: usize, z: u32) -> Vec<u8> {
    let lay = &obj.lay;
    let mut img = vec![0u8; lay.segment as usize];
    let len = obj.shape.rows.len();
    if case.n_states == 0 {
        for k in 0..len {
            put64(&mut img, 8 * k as u32, p.states[r0 + k]);
        }
    } else {
        for (i, &s) in p.states.iter().enumerate().take(pm::MAX_STATES) {
            put64(&mut img, 8 * i as u32, s);
        }
    }
    put32(&mut img, pm::KA_NSTATES, case.n_states as u32);
    put32(&mut img, pm::KA_BLOCKS_Z, z);
    let query = if p.query == 0 {
        0
    } else {
        p.query + (r0 * case.n * 4) as u64
    };
    put64(&mut img, pm::KA_QUERY, query);
    put64(&mut img, pm::KA_SIGNS1, p.signs1);
    put64(&mut img, pm::KA_SIGNS2, p.signs2);
    put32(&mut img, pm::KA_ROWS, case.rows as u32);
    put32(&mut img, pm::KA_ROWS + 4, case.n as u32);
    put32(
        &mut img,
        pm::KA_ROWS + 8,
        (1.0f32 / (case.n as f32).sqrt()).to_bits(),
    );
    put32(&mut img, pm::KA_ROWS + 12, case.mix_eps.to_bits());
    for k in 0..len {
        let qp = &p.q[r0 + k];
        let rl = &lay.rows[k];
        if rl.raw != pm::NO_OFF {
            put64(&mut img, rl.raw, qp.raw);
            put32(&mut img, rl.raw_ld, qp.raw_ld as u32);
        }
        for (ti, tl) in rl.targets.iter().enumerate() {
            let tp = &qp.targets[ti];
            if tl.gamma != pm::NO_OFF {
                put64(&mut img, tl.gamma, tp.gamma);
            }
            if tl.out != pm::NO_OFF {
                put64(&mut img, tl.out, tp.out);
                put32(&mut img, tl.out_ld, tp.out_ld as u32);
            }
            put32(&mut img, tl.eps, tp.eps.to_bits());
            for (r, &o) in tl.awq.iter().enumerate() {
                put64(&mut img, o, tp.awq[r]);
            }
            for (r, &o) in tl.rot.iter().enumerate() {
                put64(&mut img, o, tp.rot[r]);
            }
        }
    }
    img
}

// ───────────────────────── Environment, hipcc reference, PM emit ─────────────────────────

struct Env {
    arch: Arch,
    workdir: PathBuf,
    seed: u64,
    random_groups: usize,
    allow_nan_payload: bool,
}

fn parse_u64(s: &str) -> u64 {
    let t = s.trim();
    match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(&h.replace('_', ""), 16),
        None => t.replace('_', "").parse(),
    }
    .unwrap_or_else(|_| panic!("cannot parse integer {s:?}"))
}

impl Env {
    fn read() -> Env {
        let arch = match std::env::var("INK_MIX_ARCH").as_deref() {
            Ok("gfx1201") => Arch::Gfx1201,
            Ok("gfx1100") => Arch::Gfx1100,
            Ok("gfx1151") => Arch::Gfx1151,
            other => panic!("INK_MIX_ARCH must be gfx1201|gfx1100|gfx1151, got {other:?}"),
        };
        let workdir = PathBuf::from(
            std::env::var("INK_MIX_WORKDIR").expect("INK_MIX_WORKDIR (not /tmp) is required"),
        );
        assert!(
            !workdir.starts_with("/tmp"),
            "INK_MIX_WORKDIR must not be under /tmp"
        );
        std::fs::create_dir_all(&workdir).expect("create INK_MIX_WORKDIR");
        Env {
            arch,
            workdir,
            seed: std::env::var("INK_MIX_SEED").map_or(0x1AC1_2304_5EED, |s| parse_u64(&s)),
            random_groups: std::env::var("INK_MIX_RANDOM_CASES")
                .map_or(240, |s| parse_u64(&s) as usize),
            allow_nan_payload: std::env::var("INK_MIX_ALLOW_NAN_PAYLOAD").as_deref() == Ok("1"),
        }
    }
}

/// `INKLING2_FUSE_HIP_SRC` = struct part + `fz_awq_fwht_hip!()` + kernel part, taken from the three raw string
/// literals of `inkling2_fuse.rs` in order of appearance (macro text, struct part, kernel part).
fn hip_source() -> String {
    const SRC: &str = include_str!("../../rdna-compute/src/inkling2_fuse.rs");
    let mut blocks: Vec<&str> = Vec::new();
    let mut rest = SRC;
    while let Some(i) = rest.find("r#\"") {
        let after = &rest[i + 3..];
        let j = after.find("\"#").expect("unterminated raw string literal");
        blocks.push(&after[..j]);
        rest = &after[j + 2..];
    }
    assert!(
        blocks.len() >= 3,
        "inkling2_fuse.rs: expected >= 3 raw string literals, found {}",
        blocks.len()
    );
    assert!(blocks[0].contains("fz_awq_fwht"), "macro block not first");
    assert!(
        blocks[1].contains("struct FzQRows"),
        "struct block not second"
    );
    assert!(
        blocks[2].contains("inkling2_fz_mix_norm_rot_split_f32"),
        "kernel block not third"
    );
    let src = format!("{}{}{}", blocks[1], blocks[0], blocks[2]);
    assert!(src.contains("inkling2_fz_mix_norm_rot_split_f32") && src.contains("fz_awq_fwht"));
    assert!(src.contains(SYM_HIP) && src.contains("#include <hip/hip_runtime.h>"));
    src
}

/// `INKLING2_FUSE_Q8_HIP_SRC`: the first raw string literal of `inkling2_fuse_q8.rs`.
fn hip_source_q8() -> String {
    const SRC: &str = include_str!("../../rdna-compute/src/inkling2_fuse_q8.rs");
    let i = SRC
        .find("r#\"")
        .expect("inkling2_fuse_q8.rs: no raw string literal");
    let after = &SRC[i + 3..];
    let j = after.find("\"#").expect("unterminated raw string literal");
    let src = after[..j].to_string();
    assert!(src.contains(SYM_HIP_Q8) && src.contains("#include <hip/hip_runtime.h>"));
    src
}

fn compile_hipcc_src(env: &Env, tag: &str, src: &str) -> Result<Vec<u8>, String> {
    let stem = format!("{tag}.{}.{}", env.arch.name(), std::process::id());
    let hip = env.workdir.join(format!("{stem}.hip"));
    let co = env.workdir.join(format!("{stem}.co"));
    std::fs::write(&hip, src).map_err(|e| format!("{}: {e}", hip.display()))?;
    let hipcc = std::env::var("INK_MIX_HIPCC").unwrap_or_else(|_| "hipcc".into());
    let mut cmd = Command::new(&hipcc);
    cmd.args([
        "--genco",
        &format!("--offload-arch={}", env.arch.name()),
        "-O3",
        "--no-offload-compress",
        "-fuse-cuid=none",
        "-mcode-object-version=6",
    ]);
    if let Ok(extra) = std::env::var("INK_MIX_HIPCC_FLAGS") {
        cmd.args(extra.split_whitespace());
    }
    cmd.arg("-o").arg(&co).arg(&hip);
    let out = cmd.output().map_err(|e| format!("run {hipcc}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{hipcc} failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    std::fs::read(&co).map_err(|e| format!("{}: {e}", co.display()))
}

/// The hipcc code objects, built once per process (the oracle, fixtures and family tests share them).
fn hipcc_co(env: &Env) -> &'static Vec<u8> {
    static CO: OnceLock<Vec<u8>> = OnceLock::new();
    CO.get_or_init(|| {
        compile_hipcc_src(env, "inkling2_fz_mix_norm_rot_ref", &hip_source())
            .unwrap_or_else(|e| panic!("hipcc reference build failed: {e}"))
    })
}
fn hipcc_q8_co(env: &Env) -> &'static Vec<u8> {
    static CO: OnceLock<Vec<u8>> = OnceLock::new();
    CO.get_or_init(|| {
        compile_hipcc_src(env, "inkling2_fz_mix_norm_rot_q8_ref", &hip_source_q8())
            .unwrap_or_else(|e| panic!("hipcc q8 reference build failed: {e}"))
    })
}

struct Loaded {
    kernels: Kernels,
    hip_sha: String,
    hip_q8_sha: String,
}

fn load_kernels(card: &Card, env: &Env) -> Loaded {
    assert_eq!(pm::BLOCK, BLOCK_THREADS, "PM BLOCK");
    let co = hipcc_co(env);
    let hip = card
        .load(co, &[SYM_HIP, SYM_HIP_SPLIT])
        .unwrap_or_else(|e| panic!("load hipcc reference: {e}"));
    let mut it = hip.into_iter();
    let (h, hs) = (it.next().unwrap(), it.next().unwrap());
    let coq = hipcc_q8_co(env);
    let hq = card
        .load(coq, &[SYM_HIP_Q8])
        .unwrap_or_else(|e| panic!("load hipcc q8 reference: {e}"))
        .into_iter()
        .next()
        .unwrap();
    Loaded {
        kernels: Kernels {
            hip: h,
            hip_split: hs,
            hip_q8: hq,
            pm: PmCache {
                arch: env.arch,
                workdir: env.workdir.clone(),
                objs: RefCell::new(BTreeMap::new()),
            },
        },
        hip_sha: format!("{:x}", Sha256::digest(co)),
        hip_q8_sha: format!("{:x}", Sha256::digest(coq)),
    }
}

// ───────────────────────── Comparison ─────────────────────────

#[derive(Default, Clone)]
struct Cmp {
    regions: u64,
    /// Logical output elements compared (row x n; gaps and guards excluded).
    elems: u64,
    /// Every 32-bit word compared, guards and gaps included.
    words: u64,
    mism_finite: u64,
    /// Both words NaN, bits differ (payload / sign only).
    mism_nan_payload: u64,
    /// Exactly one of the two words is NaN.
    mism_nan_class: u64,
    /// Differences in guard bytes or unwritten stride gaps.
    mism_guard: u64,
    guard_viol_hip: u64,
    guard_viol_pm: u64,
    hip_nan: u64,
    hip_inf: u64,
    first: Option<String>,
    /// First mismatch that is not a NaN-payload-only difference.
    first_hard: Option<String>,
    /// Mismatching words by output kind (`raw`, `out`, `rot`, and `rot.q8.d` / `.s` / `.qs` for sidecar records).
    by_kind: BTreeMap<String, u64>,
}

impl Cmp {
    fn mismatches(&self) -> u64 {
        self.mism_finite + self.mism_nan_payload + self.mism_nan_class + self.mism_guard
    }
    fn add(&mut self, o: &Cmp) {
        self.regions += o.regions;
        self.elems += o.elems;
        self.words += o.words;
        self.mism_finite += o.mism_finite;
        self.mism_nan_payload += o.mism_nan_payload;
        self.mism_nan_class += o.mism_nan_class;
        self.mism_guard += o.mism_guard;
        self.guard_viol_hip += o.guard_viol_hip;
        self.guard_viol_pm += o.guard_viol_pm;
        self.hip_nan += o.hip_nan;
        self.hip_inf += o.hip_inf;
        if self.first_hard.is_none() {
            self.first_hard = o.first_hard.clone();
        }
        if self.first.is_none() {
            self.first = o.first.clone();
        }
        for (k, v) in &o.by_kind {
            *self.by_kind.entry(k.clone()).or_insert(0) += v;
        }
    }
}

enum Loc {
    GuardLo,
    GuardHi,
    Elem(usize, usize),
    Gap(usize, usize),
}

fn locate(m: &OutMeta, byte: usize) -> Loc {
    if byte < GUARD {
        return Loc::GuardLo;
    }
    let b = byte - GUARD;
    if b >= m.rows * m.ld * 4 {
        return Loc::GuardHi;
    }
    let e = b / 4;
    let (row, col) = (e / m.ld, e % m.ld);
    if col < m.n {
        Loc::Elem(row, col)
    } else {
        Loc::Gap(row, col)
    }
}

fn word_at(b: &[u8], w: usize) -> u32 {
    u32::from_le_bytes([b[4 * w], b[4 * w + 1], b[4 * w + 2], b[4 * w + 3]])
}

fn compare(id: &str, metas: &[OutMeta], hip: &[Vec<u8>], pmo: &[Vec<u8>]) -> Cmp {
    let mut c = Cmp::default();
    assert_eq!(metas.len(), hip.len());
    assert_eq!(metas.len(), pmo.len());
    for (i, m) in metas.iter().enumerate() {
        let (h, p) = (&hip[i], &pmo[i]);
        assert_eq!(h.len(), p.len(), "{id}: {} readback sizes", m.name);
        c.regions += 1;
        for w in 0..h.len() / 4 {
            let (hb, pb) = (word_at(h, w), word_at(p, w));
            let loc = locate(m, 4 * w);
            c.words += 1;
            let is_elem = matches!(loc, Loc::Elem(..));
            if is_elem {
                c.elems += 1;
                if is_nan_w(hb) {
                    c.hip_nan += 1;
                } else if is_inf_w(hb) {
                    c.hip_inf += 1;
                }
            } else {
                if hb != POISON_WORD {
                    c.guard_viol_hip += 1;
                }
                if pb != POISON_WORD {
                    c.guard_viol_pm += 1;
                }
            }
            if hb == pb {
                continue;
            }
            if !is_elem {
                c.mism_guard += 1;
            } else if is_nan_w(hb) && is_nan_w(pb) {
                c.mism_nan_payload += 1;
            } else if is_nan_w(hb) || is_nan_w(pb) {
                c.mism_nan_class += 1;
            } else {
                c.mism_finite += 1;
            }
            {
                let mut kind: String = m.name.chars().filter(|ch| !ch.is_ascii_digit()).collect();
                if let Loc::Elem(_, col) = loc {
                    if m.n == 34 && m.ld == 34 {
                        kind.push_str(match col {
                            0 => ".q8.d",
                            1 => ".q8.s",
                            _ => ".q8.qs",
                        });
                    }
                }
                *c.by_kind.entry(kind).or_insert(0) += 1;
            }
            if c.first.is_none() || (c.first_hard.is_none() && !(is_nan_w(hb) && is_nan_w(pb))) {
                let place = match loc {
                    Loc::GuardLo => format!("guard-before byte {}", 4 * w),
                    Loc::GuardHi => {
                        format!("guard-after byte {}", 4 * w - GUARD - m.rows * m.ld * 4)
                    }
                    Loc::Elem(r, col) => {
                        format!("element {} (row {r} col {col})", r * m.n + col)
                    }
                    Loc::Gap(r, col) => format!("stride-gap row {r} col {col}"),
                };
                let s = format!(
                    "case '{id}' output {} {place}: hipcc {hb:#010x} pm {pb:#010x}",
                    m.name
                );
                if c.first.is_none() {
                    c.first = Some(s.clone());
                }
                if !(is_nan_w(hb) && is_nan_w(pb)) && c.first_hard.is_none() {
                    c.first_hard = Some(s);
                }
            }
        }
    }
    c
}

// ───────────────────────── Totals and drivers ─────────────────────────

#[derive(Default)]
struct Totals {
    cases: u64,
    pm_runs: u64,
    /// PM launches issued (one per hipcc launch unless a config's rows do not fit one 512-byte image).
    pm_launches: u64,
    pm_multi: u64,
    cmp: Cmp,
    input_modified: u64,
    fixture_oracle_ok: u64,
    fixture_oracle_bad: u64,
    reported: u64,
    cov: BTreeMap<String, u64>,
}

impl Totals {
    fn bump(&mut self, key: String) {
        *self.cov.entry(key).or_insert(0) += 1;
    }
    fn coverage(&mut self, spec: &Spec, case: &Case) {
        let c = &spec.cfg;
        self.bump(if c.n_states == 0 {
            "plain".into()
        } else {
            "mix".into()
        });
        self.bump(format!("ns{}", c.n_states));
        self.bump(format!("qr{}", c.qr));
        self.bump(format!("rows{}", case.rows));
        self.bump(format!("dist_{}", c.state_dist.name()));
        self.bump(format!("hipcc_z{}", case.z.min(4)));
        if case.z > 1 {
            self.bump("hipcc_split_symbol".into());
        }
        for q in &c.q {
            self.bump(format!("targets{}", q.targets.len()));
            self.bump(if q.raw.is_some() {
                "raw_present".into()
            } else {
                "raw_absent".into()
            });
            for t in &q.targets {
                self.bump(format!("rots{}", t.rots.len()));
                self.bump(if t.gamma.is_some() {
                    "gamma".into()
                } else {
                    "gammaless".into()
                });
                self.bump(if t.out.is_some() {
                    "out_present".into()
                } else {
                    "out_absent".into()
                });
            }
        }
    }
    fn report(&mut self, strict_only_payload_ok: bool, cmp: &Cmp, extra: &str) {
        let bad = cmp.mismatches() > 0
            && !(strict_only_payload_ok && cmp.mismatches() == cmp.mism_nan_payload);
        let hard = cmp.mism_finite + cmp.mism_nan_class + cmp.mism_guard > 0;
        if (bad || cmp.guard_viol_hip > 0) && self.reported < 40 && (hard || self.reported < 6) {
            self.reported += 1;
            println!(
                "M1A_MISMATCH {} | finite {} nan_payload {} nan_class {} guard {} | guard_viol hip {} pm {} {extra}",
                cmp.first_hard.clone().or(cmp.first.clone()).unwrap_or_default(),
                cmp.mism_finite,
                cmp.mism_nan_payload,
                cmp.mism_nan_class,
                cmp.mism_guard,
                cmp.guard_viol_hip,
                cmp.guard_viol_pm
            );
        }
    }
}

/// `grid.z` of the PM runs: the production formula (`z_pm`), the hipcc `z`, 1 and 7.
fn pm_zs(z_hip: u32, z_pm: u32) -> Vec<u32> {
    let mut v = vec![z_pm];
    for z in [z_hip, 1u32, 7] {
        if !v.contains(&z) {
            v.push(z);
        }
    }
    v
}

/// One PM run of the case (every query row in one launch when the shape fits).
fn execute_pm(card: &Card, case: &Case, cache: &PmCache, z: u32) -> Result<(Run, usize), String> {
    let p = Prepared::new(card, case)?;
    let launches = p.launch_pm(card, case, cache, z)?;
    let outs = p.read_outputs(card)?;
    let bad_inputs = p.modified_inputs(card)?;
    let metas = p.metas();
    p.free(card)?;
    Ok((
        Run {
            metas,
            outs,
            bad_inputs,
        },
        launches,
    ))
}

fn run_spec(
    card: &Card,
    k: &Kernels,
    spec: &Spec,
    t: &mut Totals,
    allow_payload: bool,
) -> Result<(), String> {
    let case = Case::build(spec);
    if let Ok(f) = std::env::var("INK_MIX_FILTER") {
        if !case.id.contains(&f) {
            return Ok(());
        }
    }
    t.coverage(spec, &case);
    t.bump(format!("mode_{}", spec.mode.name()));
    run_case(card, k, &case, t, allow_payload, None)
}

/// One case: hipcc once, the PM twin at every `pm_zs`, bitwise comparison of every output byte. `oracle` (captured
/// product-kernel output bytes by output name) is additionally checked against the hipcc outputs' data region.
fn run_case(
    card: &Card,
    k: &Kernels,
    case: &Case,
    t: &mut Totals,
    allow_payload: bool,
    oracle: Option<&[(String, Vec<u8>)]>,
) -> Result<(), String> {
    let hip = execute(card, case, k.hip_for(case), case.z)?;
    if !hip.bad_inputs.is_empty() {
        println!(
            "M1A_HARNESS hipcc modified inputs {:?} in {}",
            hip.bad_inputs, case.id
        );
        t.input_modified += 1;
    }
    if let Some(orc) = oracle {
        for (name, bytes) in orc {
            match hip.metas.iter().position(|m| &m.name == name) {
                Some(i) if hip.outs[i][GUARD..GUARD + bytes.len()] == bytes[..] => {
                    t.fixture_oracle_ok += 1
                }
                Some(_) => {
                    t.fixture_oracle_bad += 1;
                    println!(
                        "M1A_FIXTURE_ORACLE hipcc output {name} differs from the captured product bytes in {}",
                        case.id
                    );
                }
                None => {
                    t.fixture_oracle_bad += 1;
                    println!("M1A_FIXTURE_ORACLE no output {name} in {}", case.id);
                }
            }
        }
    }
    t.cases += 1;
    for pz in pm_zs(case.z, case.z_pm) {
        let (r, launches) = execute_pm(card, case, &k.pm, pz)?;
        t.pm_runs += 1;
        t.pm_launches += launches as u64;
        if launches > 1 {
            t.pm_multi += 1;
        }
        if !r.bad_inputs.is_empty() {
            println!(
                "M1A_MISMATCH pm modified inputs {:?} in {} pm_z{pz}",
                r.bad_inputs, case.id
            );
            t.input_modified += 1;
        }
        let cmp = compare(
            &format!("{} pm_z{pz}", case.id),
            &hip.metas,
            &hip.outs,
            &r.outs,
        );
        if std::env::var("INK_MIX_DBG").is_ok() && cmp.mismatches() > 0 {
            for (i, m) in hip.metas.iter().enumerate() {
                // per 256-element group: '.' equal, 'P' pm poison, 'n' nan-only diff, 'X' other mismatch
                let mut line = String::new();
                for rr in 0..m.rows {
                    for g in 0..m.n / 256 {
                        let (mut eq, mut poison, mut nan, mut other) = (0, 0, 0, 0);
                        for c in 0..256 {
                            let w = (GUARD + (rr * m.ld + g * 256 + c) * 4) / 4;
                            let (hb, pb) = (word_at(&hip.outs[i], w), word_at(&r.outs[i], w));
                            if hb == pb {
                                eq += 1;
                            } else if pb == POISON_WORD {
                                poison += 1;
                            } else if is_nan_w(hb) && is_nan_w(pb) {
                                nan += 1;
                            } else {
                                other += 1;
                            }
                        }
                        line.push(if eq == 256 {
                            '.'
                        } else if poison > 0 && other == 0 {
                            'P'
                        } else if other == 0 && nan > 0 {
                            'n'
                        } else {
                            'X'
                        });
                    }
                    line.push('|');
                }
                if i == 0 && std::env::var("INK_MIX_DEBUG").is_ok() {
                    for g in 0..9usize {
                        let w: Vec<u32> = (0..6)
                            .map(|k| word_at(&r.outs[i], (GUARD + g * 1024) / 4 + k))
                            .collect();
                        println!("M1A_WORDS pm_z{pz} group {g}: {w:?}");
                    }
                }
                if line.chars().any(|c| c != '.' && c != '|') {
                    println!("M1A_DBG {} pm_z{pz} {} {line}", case.id, m.name);
                }
            }
        }
        t.report(
            allow_payload,
            &cmp,
            &format!("(hipcc z{} pm z{pz})", case.z),
        );
        t.cmp.add(&cmp);
    }
    Ok(())
}

/// Harness self-tests: every one must detect the planted difference; plus the control case itself is a real
/// hipcc-vs-PM comparison folded into the totals.
fn run_controls(card: &Card, k: &Kernels, t: &mut Totals, allow_payload: bool) -> Value {
    let cfg = simple_cfg(
        3,
        1,
        1e-6,
        vec![QCfg {
            raw: Some(LdKind::TwoN),
            targets: vec![TargetCfg {
                gamma: Some(GammaKind::PosNormal),
                eps: 1e-6,
                out: Some(LdKind::NPlus256),
                rots: vec![AwqKind::Positive],
            }],
        }],
    );
    let spec = Spec {
        id: "control".into(),
        cfg: cfg.clone(),
        rows: 2,
        data_seed: 0xC0_FFEE,
        mode: pm::Mode::F32,
    };
    run_spec(card, k, &spec, t, allow_payload).expect("control case");

    let case = Case::build(&spec);
    let hip = execute(card, &case, &k.hip, 1).expect("control hipcc");
    let metas = &hip.metas;
    assert!(
        metas.iter().any(|m| m.ld > m.n),
        "control needs a strided region"
    );
    let identity = compare("control-identity", metas, &hip.outs, &hip.outs);
    assert_eq!(identity.mismatches(), 0, "identity compare must be clean");

    let flip = |region: usize, byte: usize, bit: u8| -> Cmp {
        let mut pm_out = hip.outs.clone();
        pm_out[region][byte] ^= 1 << bit;
        compare("control-flip", metas, &hip.outs, &pm_out)
    };
    let gap_region = metas.iter().position(|m| m.ld > m.n).unwrap();
    let gap_byte = GUARD + (metas[gap_region].n + 3) * 4;
    let last = metas.len() - 1;
    let last_total = hip.outs[last].len();
    let body = flip(0, GUARD + 5 * 4 + 1, 3);
    let glo = flip(1, 7, 1);
    let ghi = flip(last, last_total - 1, 6);
    let gap = flip(gap_region, gap_byte, 0);
    assert_eq!(body.mismatches(), 1, "harness missed a flipped output bit");
    assert_eq!(
        glo.mism_guard, 1,
        "harness missed a flipped guard-before bit"
    );
    assert_eq!(
        ghi.mism_guard, 1,
        "harness missed a flipped guard-after bit"
    );
    assert_eq!(gap.mism_guard, 1, "harness missed a flipped stride-gap bit");
    assert_eq!(glo.guard_viol_pm, 1);

    // Cross-data: PM on different inputs must differ from the hipcc outputs of this case.
    let other = Case::build(&Spec {
        id: "control-other".into(),
        cfg: cfg.clone(),
        rows: 2,
        data_seed: 0xBAD5_EED,
        mode: pm::Mode::F32,
    });
    let pm_other = execute_pm(card, &other, &k.pm, 1)
        .expect("control PM on other data")
        .0;
    let cross = compare("control-cross", metas, &hip.outs, &pm_other.outs);
    assert!(
        cross.mismatches() > 0,
        "harness failed to see PM outputs computed from different inputs"
    );

    // Q8 sidecar controls: the same control case through the Q8 pair (a real hipcc-vs-PM comparison folded into the
    // totals), a planted flip inside a sidecar record must be seen, and PM on other data must differ.
    let qspec = Spec {
        id: "control_q8".into(),
        cfg: cfg.clone(),
        rows: 2,
        data_seed: 0xC0_FFEE,
        mode: pm::Mode::Q8,
    };
    run_spec(card, k, &qspec, t, allow_payload).expect("q8 control case");
    let qcase = Case::build(&qspec);
    let qhip = execute(card, &qcase, &k.hip_q8, 1).expect("q8 control hipcc");
    let qrot = qhip
        .metas
        .iter()
        .position(|m| m.name.contains("rot"))
        .expect("q8 control needs a rot region");
    assert!(
        qhip.outs[qrot][GUARD..GUARD + 136]
            .iter()
            .any(|&b| b != POISON_BYTE),
        "q8 control: hipcc wrote no sidecar record"
    );
    let mut qflipped = qhip.outs.clone();
    qflipped[qrot][GUARD + 8 * 4 + 2] ^= 0x10;
    let qflip = compare("control-q8-flip", &qhip.metas, &qhip.outs, &qflipped);
    assert_eq!(
        qflip.mismatches(),
        1,
        "harness missed a flipped sidecar bit"
    );
    let qother = Case::build(&Spec {
        id: "control_q8_other".into(),
        cfg: cfg.clone(),
        rows: 2,
        data_seed: 0xBAD5_EED,
        mode: pm::Mode::Q8,
    });
    let qpm_other = execute_pm(card, &qother, &k.pm, 1)
        .expect("q8 control PM on other data")
        .0;
    let qcross = compare("control-q8-cross", &qhip.metas, &qhip.outs, &qpm_other.outs);
    assert!(
        qcross.mismatches() > 0,
        "harness failed to see Q8 PM outputs computed from different inputs"
    );
    json!({
        "flip_body_detected": body.mismatches() == 1,
        "flip_guard_before_detected": glo.mism_guard == 1,
        "flip_guard_after_detected": ghi.mism_guard == 1,
        "flip_gap_detected": gap.mism_guard == 1,
        "cross_data_mismatches": cross.mismatches(),
        "q8_flip_detected": qflip.mismatches() == 1,
        "q8_cross_data_mismatches": qcross.mismatches(),
    })
}

/// n != 2304: the PM kernel must return without writing anything.
fn run_domain(card: &Card, k: &Kernels) -> (u64, u64) {
    let mut cases = 0u64;
    let mut violations = 0u64;
    for &n in &[2048usize, 1024, 256, 2560, 2303, 4608] {
        for ns in [0usize, 3] {
            for rows in [1usize, 2] {
                let rot = if n % 256 == 0 { 1 } else { 0 };
                let q: Vec<QCfg> = (0..2)
                    .map(|_| QCfg {
                        raw: Some(LdKind::N),
                        targets: vec![
                            full_target(true, Some(LdKind::TwoN), rot),
                            full_target(false, Some(LdKind::N), 0),
                        ],
                    })
                    .collect();
                let mut cfg = simple_cfg(ns, 2, 1e-6, q);
                cfg.n = n;
                let spec = Spec {
                    id: format!("domain/n{n}/ns{ns}/rows{rows}"),
                    cfg,
                    rows,
                    data_seed: splitmix(n as u64 * 131 + ns as u64 * 7 + rows as u64),
                    mode: pm::Mode::F32,
                };
                let case = Case::build(&spec);
                if matches!(n, 2048 | 1024 | 256) {
                    // Non-vacuity: hipcc does write at these widths.
                    let h = execute(card, &case, &k.hip, 1).expect("domain hipcc");
                    assert!(
                        h.outs.iter().any(|o| o.iter().any(|&b| b != POISON_BYTE)),
                        "{}: hipcc wrote nothing, domain case is vacuous",
                        spec.id
                    );
                }
                for pz in [1u32, 3] {
                    let r = execute_pm(card, &case, &k.pm, pz).expect("domain PM").0;
                    cases += 1;
                    let touched = r
                        .outs
                        .iter()
                        .zip(&r.metas)
                        .filter(|(o, _)| o.iter().any(|&b| b != POISON_BYTE))
                        .map(|(_, m)| m.name.clone())
                        .collect::<Vec<_>>();
                    if !touched.is_empty() || !r.bad_inputs.is_empty() {
                        violations += 1;
                        println!(
                            "M1A_MISMATCH domain {} pm_z{pz}: PM touched outputs {touched:?} inputs {:?}",
                            spec.id, r.bad_inputs
                        );
                    }
                }
            }
        }
    }
    (cases, violations)
}

#[test]
#[ignore]
fn inkling2_mix_oracle() {
    let env = Env::read();
    let card = Card {
        rt: HipRuntime::load().expect("HipRuntime::load"),
    };
    let loaded = load_kernels(&card, &env);
    let k = &loaded.kernels;
    println!(
        "M1A_SETUP arch {} seed {:#x} random_groups {} pm_static_lds {} kernarg_limit {} hipcc_co_sha256 {} hipcc_q8_co_sha256 {}",
        env.arch.name(),
        env.seed,
        env.random_groups,
        pm::STATIC_LDS,
        pm::KERNARG_LIMIT,
        loaded.hip_sha,
        loaded.hip_q8_sha
    );
    let mut t = Totals::default();
    let controls = run_controls(&card, k, &mut t, env.allow_nan_payload);
    let specs = build_specs(env.seed, env.random_groups);
    let q8 = q8_specs(&specs);
    let total = specs.len() + q8.len();
    for (i, spec) in specs.iter().chain(q8.iter()).enumerate() {
        run_spec(&card, k, spec, &mut t, env.allow_nan_payload)
            .unwrap_or_else(|e| panic!("case '{}': {e}", spec.id));
        if (i + 1) % 100 == 0 {
            println!(
                "M1A_PROGRESS {}/{} mismatches so far {} pm objects {}",
                i + 1,
                total,
                t.cmp.mismatches(),
                k.pm.objs.borrow().len()
            );
        }
    }
    let (domain_cases, domain_violations) = run_domain(&card, k);

    let c = &t.cmp;
    let strict = c.mism_finite
        + c.mism_nan_class
        + c.mism_guard
        + if env.allow_nan_payload {
            0
        } else {
            c.mism_nan_payload
        };
    let result = json!({
        "arch": env.arch.name(),
        "seed": format!("{:#x}", env.seed),
        "cases": t.cases,
        "pm_runs": t.pm_runs,
        "pm_launches": t.pm_launches,
        "pm_multi_launch_cases": t.pm_multi,
        "outputs_compared": c.regions,
        "elements_compared": c.elems,
        "words_compared": c.words,
        "mismatches": c.mismatches(),
        "mismatch_finite": c.mism_finite,
        "mismatch_nan_payload": c.mism_nan_payload,
        "mismatch_nan_class": c.mism_nan_class,
        "mismatch_guard_or_gap": c.mism_guard,
        "mismatch_by_kind": c.by_kind,
        "guard_violations_hipcc": c.guard_viol_hip,
        "guard_violations_pm": c.guard_viol_pm,
        "inputs_modified": t.input_modified,
        "hipcc_output_nan_words": c.hip_nan,
        "hipcc_output_inf_words": c.hip_inf,
        "allow_nan_payload": env.allow_nan_payload,
        "controls": controls,
        "domain_cases": domain_cases,
        "domain_violations": domain_violations,
        "coverage": t.cov,
        "hipcc_co_sha256": loaded.hip_sha,
        "hipcc_q8_co_sha256": loaded.hip_q8_sha,
        "pm_objects": k.pm.report(),
    });
    println!("M1A_RESULT {result}");

    let mut failures = Vec::new();
    if strict > 0 {
        failures.push(format!(
            "{strict} output mismatches; first: {}",
            c.first.clone().unwrap_or_default()
        ));
    }
    if c.guard_viol_hip > 0 {
        failures.push(format!(
            "hipcc violated guard/gap poison {} times (harness invalid)",
            c.guard_viol_hip
        ));
    }
    if c.guard_viol_pm > 0 {
        failures.push(format!(
            "PM wrote guard/gap bytes {} times",
            c.guard_viol_pm
        ));
    }
    if t.input_modified > 0 {
        failures.push(format!("{} runs modified inputs", t.input_modified));
    }
    if domain_violations > 0 {
        failures.push(format!(
            "{domain_violations} domain runs (n != 2304) wrote outputs"
        ));
    }
    assert!(failures.is_empty(), "M1A FAILED: {}", failures.join("; "));
}

// ───────────────────────── I0 captured fixtures ─────────────────────────

fn fixture_blob<'a>(bin: &'a [u8], files: &[(String, usize, usize)], name: &str) -> &'a [u8] {
    let (_, off, len) = files
        .iter()
        .find(|f| f.0 == name)
        .unwrap_or_else(|| panic!("fixture file {name} missing"));
    &bin[*off..*off + *len]
}

fn le_words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// One I0 manifest (`*/freeze-ctx*.json`): its ordered mix launches as cases, each with the captured product bytes of
/// every output (by the harness output names).
struct FixtureSet {
    tag: String,
    bin_sha: String,
    cases: Vec<(Case, Vec<(String, Vec<u8>)>)>,
}

fn load_fixtures(env: &Env, dir: &PathBuf) -> Vec<FixtureSet> {
    let mut sets = Vec::new();
    let mut subs: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read fixture dir")
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir())
        .collect();
    subs.sort();
    for sub in subs {
        let mut jsons: Vec<PathBuf> = std::fs::read_dir(&sub)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("freeze-ctx") && n.ends_with(".json"))
            })
            .collect();
        jsons.sort();
        for jp in jsons {
            let m: Value = serde_json::from_slice(&std::fs::read(&jp).unwrap()).unwrap();
            assert_eq!(m["arch"].as_str(), Some(env.arch.name()), "fixture arch");
            let bin = std::fs::read(sub.join(m["bin"].as_str().unwrap())).unwrap();
            let bin_sha = format!("{:x}", Sha256::digest(&bin));
            assert_eq!(
                Some(bin_sha.as_str()),
                m["bin_sha256"].as_str(),
                "fixture bin sha256"
            );
            let tag = format!(
                "{}/{}",
                sub.file_name().unwrap().to_string_lossy(),
                jp.file_stem().unwrap().to_string_lossy()
            );
            let statics: Vec<(String, usize, usize)> = m["static"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| {
                    (
                        f["name"].as_str().unwrap().to_string(),
                        f["off"].as_u64().unwrap() as usize,
                        f["len"].as_u64().unwrap() as usize,
                    )
                })
                .collect();
            let s1 = le_words(fixture_blob(&bin, &statics, "static.mq_signs1"));
            let s2 = le_words(fixture_blob(&bin, &statics, "static.mq_signs2"));
            let mix = m["mix"].as_array().unwrap();
            let mut cases = Vec::new();
            for e in mix {
                let files: Vec<(String, usize, usize)> = e["files"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|f| {
                        (
                            f["name"].as_str().unwrap().to_string(),
                            f["off"].as_u64().unwrap() as usize,
                            f["len"].as_u64().unwrap() as usize,
                        )
                    })
                    .collect();
                let (n, rows) = (
                    e["n"].as_u64().unwrap() as usize,
                    e["rows"].as_u64().unwrap() as usize,
                );
                assert_eq!((n, rows), (N, 1), "fixture rows are one-row decode cells");
                let n_states = e["n_states"].as_u64().unwrap() as usize;
                let qr = e["qr"].as_u64().unwrap() as usize;
                let z = e["z"].as_u64().unwrap() as u32;
                let n_in = if n_states == 0 { qr } else { n_states };
                let states: Vec<Vec<u32>> = (0..n_in)
                    .map(|i| le_words(fixture_blob(&bin, &files, &format!("in.state{i}"))))
                    .collect();
                let query = if n_states > 0 {
                    le_words(fixture_blob(&bin, &files, "in.query"))
                } else {
                    Vec::new()
                };
                let mut oracle: Vec<(String, Vec<u8>)> = Vec::new();
                let mut any_rot = false;
                let mut q = Vec::new();
                for (qi, qe) in e["q"].as_array().unwrap().iter().enumerate() {
                    let raw_ld = qe["raw"]
                        .as_bool()
                        .unwrap()
                        .then(|| qe["raw_ld"].as_u64().unwrap() as usize);
                    if raw_ld.is_some() {
                        oracle.push((
                            format!("q{qi}.raw"),
                            fixture_blob(&bin, &files, &format!("out.q{qi}.raw")).to_vec(),
                        ));
                    }
                    let mut targets = Vec::new();
                    for (ti, te) in qe["targets"].as_array().unwrap().iter().enumerate() {
                        let gamma = te["gamma"].as_bool().unwrap().then(|| {
                            le_words(fixture_blob(&bin, &files, &format!("in.q{qi}.t{ti}.gamma")))
                        });
                        let out_ld = te["out"]
                            .as_bool()
                            .unwrap()
                            .then(|| te["out_ld"].as_u64().unwrap() as usize);
                        if out_ld.is_some() {
                            oracle.push((
                                format!("q{qi}.t{ti}.out"),
                                fixture_blob(&bin, &files, &format!("out.q{qi}.t{ti}.norm"))
                                    .to_vec(),
                            ));
                        }
                        let nrot = te["rots"].as_u64().unwrap() as usize;
                        any_rot |= nrot > 0;
                        let mut awq = Vec::new();
                        for r in 0..nrot {
                            awq.push(le_words(fixture_blob(
                                &bin,
                                &files,
                                &format!("in.q{qi}.t{ti}.r{r}.awq"),
                            )));
                            oracle.push((
                                format!("q{qi}.t{ti}.rot{r}"),
                                fixture_blob(&bin, &files, &format!("out.q{qi}.t{ti}.r{r}.xrot"))
                                    .to_vec(),
                            ));
                        }
                        targets.push(TCase {
                            gamma,
                            eps: te["eps"].as_f64().unwrap() as f32,
                            out_ld,
                            awq,
                        });
                    }
                    q.push(QCase { raw_ld, targets });
                }
                let case = Case {
                    id: format!("{tag}/launch{}", e["launch_idx"].as_u64().unwrap()),
                    n,
                    rows,
                    qr,
                    n_states,
                    mix_eps: e["mix_eps"].as_f64().unwrap() as f32,
                    states,
                    query,
                    signs: any_rot.then(|| (s1.clone(), s2.clone())),
                    q,
                    z,
                    z_pm: z,
                    mode: pm::Mode::F32,
                };
                if let Ok(f) = std::env::var("INK_MIX_FILTER") {
                    if !case.id.contains(&f) {
                        continue;
                    }
                }
                cases.push((case, oracle));
            }
            sets.push(FixtureSet {
                tag,
                bin_sha,
                cases,
            });
        }
    }
    sets
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("INK_MIX_FIXTURE_DIR")
            .expect("INK_MIX_FIXTURE_DIR (receipts/i0/fixtures/<arch>)"),
    )
}

/// Replays the I0 captured launches (`INK_MIX_FIXTURE_DIR` = `receipts/i0/fixtures/<arch>`; every `*/freeze-ctx*.json`
/// manifest with its `.bin`, 169 ordered launches each): the captured inputs through the hipcc kernel (its output must
/// equal the captured product bytes) and through ONE PM launch per hipcc launch (every output byte bit-identical to
/// hipcc, guards and gaps included). Every launch with a rotation producer is also run through the Q8 sidecar pair
/// (hipcc `_q8` vs the PM Q8 object): the packed bytes must be identical.
#[test]
#[ignore]
fn inkling2_mix_fixtures() {
    let env = Env::read();
    let dir = fixture_dir();
    let card = Card {
        rt: HipRuntime::load().expect("HipRuntime::load"),
    };
    let loaded = load_kernels(&card, &env);
    let k = &loaded.kernels;
    println!(
        "M1A_SETUP fixtures arch {} dir {} hipcc_co_sha256 {} hipcc_q8_co_sha256 {}",
        env.arch.name(),
        dir.display(),
        loaded.hip_sha,
        loaded.hip_q8_sha
    );
    let sets = load_fixtures(&env, &dir);
    let mut t = Totals::default();
    let mut tq = Totals::default();
    let mut manifests = Vec::new();
    for set in &sets {
        manifests.push(
            json!({"manifest": set.tag, "bin_sha256": set.bin_sha, "launches": set.cases.len()}),
        );
        for (case, oracle) in &set.cases {
            run_case(&card, k, case, &mut t, env.allow_nan_payload, Some(oracle))
                .unwrap_or_else(|er| panic!("case '{}': {er}", case.id));
            if case
                .q
                .iter()
                .any(|q| q.targets.iter().any(|t| !t.awq.is_empty()))
            {
                let mut qc = case.clone();
                qc.mode = pm::Mode::Q8;
                qc.z = 1;
                qc.id = format!("q8/{}", case.id);
                run_case(&card, k, &qc, &mut tq, env.allow_nan_payload, None)
                    .unwrap_or_else(|er| panic!("case '{}': {er}", qc.id));
            }
        }
    }
    let strict = |c: &Cmp| {
        c.mism_finite
            + c.mism_nan_class
            + c.mism_guard
            + if env.allow_nan_payload {
                0
            } else {
                c.mism_nan_payload
            }
    };
    let summary = |t: &Totals| {
        json!({
            "cases": t.cases,
            "pm_runs": t.pm_runs,
            "pm_launches": t.pm_launches,
            "pm_multi_launch_cases": t.pm_multi,
            "outputs_compared": t.cmp.regions,
            "words_compared": t.cmp.words,
            "mismatches": t.cmp.mismatches(),
            "mismatch_finite": t.cmp.mism_finite,
            "mismatch_nan_payload": t.cmp.mism_nan_payload,
            "mismatch_nan_class": t.cmp.mism_nan_class,
            "mismatch_guard_or_gap": t.cmp.mism_guard,
            "mismatch_by_kind": t.cmp.by_kind,
            "guard_violations_hipcc": t.cmp.guard_viol_hip,
            "guard_violations_pm": t.cmp.guard_viol_pm,
            "inputs_modified": t.input_modified,
            "hipcc_vs_captured_ok": t.fixture_oracle_ok,
            "hipcc_vs_captured_bad": t.fixture_oracle_bad,
        })
    };
    let result = json!({
        "arch": env.arch.name(),
        "manifests": manifests,
        "f32": summary(&t),
        "q8": summary(&tq),
        "hipcc_co_sha256": loaded.hip_sha,
        "hipcc_q8_co_sha256": loaded.hip_q8_sha,
        "pm_objects": k.pm.report(),
    });
    println!("M1A_FIXTURE_RESULT {result}");
    assert!(t.cases > 0, "no fixture case ran");
    for (name, tt) in [("f32", &t), ("q8", &tq)] {
        let c = &tt.cmp;
        assert!(
            strict(c) == 0
                && c.guard_viol_hip == 0
                && c.guard_viol_pm == 0
                && tt.input_modified == 0
                && tt.fixture_oracle_bad == 0
                && tt.pm_multi == 0,
            "M1A fixtures FAILED ({name}): {} output mismatches, {} captured-oracle mismatches, {} multi-launch cases; first: {}",
            strict(c),
            tt.fixture_oracle_bad,
            tt.pm_multi,
            c.first.clone().unwrap_or_default()
        );
    }
}

// ───────────────────────── Whole-family speed gate ─────────────────────────

/// `tokens` timed passes (after `warm` untimed ones) of the ordered launches; the wall time between two events over
/// the timed passes, in microseconds per token (a launch-throughput view; the kernel durations come from the
/// `rocprofv3 --kernel-trace` of the same process, which the receipts script aggregates).
fn family_pass(
    card: &Card,
    start: &Event,
    stop: &Event,
    n: usize,
    warm: usize,
    tokens: usize,
    launch: &mut dyn FnMut(usize) -> Result<(), String>,
) -> Result<f64, String> {
    for _ in 0..warm {
        for i in 0..n {
            launch(i)?;
        }
    }
    card.sync()?;
    card.rt
        .event_record(start, None)
        .map_err(|e| format!("event_record: {e}"))?;
    for _ in 0..tokens {
        for i in 0..n {
            launch(i)?;
        }
    }
    card.rt
        .event_record(stop, None)
        .map_err(|e| format!("event_record: {e}"))?;
    card.rt
        .event_synchronize(stop)
        .map_err(|e| format!("event_synchronize: {e}"))?;
    let ms = card
        .rt
        .event_elapsed_ms(start, stop)
        .map_err(|e| format!("event_elapsed_ms: {e}"))?;
    Ok(ms as f64 * 1000.0 / tokens as f64)
}

/// The registered M1 family timing process: for every I0 manifest (one decode token = its 169 ordered mix launches),
/// verify the PM launches against hipcc bit for bit, then run `warm + tokens` tokens of the hipcc arm and of the PM
/// arm (order `INK_MIX_ARM_FIRST=hip|pm`) and print one `M1A_FAM_PASS` line per pass plus the per-launch symbol order.
/// Run under `rocprofv3 --kernel-trace` for the per-launch kernel durations.
#[test]
#[ignore]
fn inkling2_mix_family() {
    let env = Env::read();
    let dir = fixture_dir();
    let first_pm = std::env::var("INK_MIX_ARM_FIRST").as_deref() == Ok("pm");
    let tokens: usize =
        std::env::var("INK_MIX_FAMILY_TOKENS").map_or(200, |s| parse_u64(&s) as usize);
    let warm: usize = std::env::var("INK_MIX_FAMILY_WARM").map_or(30, |s| parse_u64(&s) as usize);
    let card = Card {
        rt: HipRuntime::load().expect("HipRuntime::load"),
    };
    let loaded = load_kernels(&card, &env);
    let k = &loaded.kernels;
    let start = card.rt.event_create().expect("event_create");
    let stop = card.rt.event_create().expect("event_create");
    println!(
        "M1A_FAM_SETUP {}",
        json!({
            "arch": env.arch.name(), "first_arm": if first_pm { "pm" } else { "hip" },
            "tokens": tokens, "warm": warm, "pid": std::process::id(),
            "hipcc_co_sha256": loaded.hip_sha,
        })
    );
    let sets = load_fixtures(&env, &dir);
    for set in &sets {
        let n = set.cases.len();
        let mut hip: Vec<Prepared> = Vec::new();
        let mut pmp: Vec<Prepared> = Vec::new();
        let mut pml: Vec<PmLaunch> = Vec::new();
        for (case, _) in &set.cases {
            hip.push(Prepared::new(&card, case).expect("prepare hipcc"));
            let p = Prepared::new(&card, case).expect("prepare PM");
            let mut ls = p.pm_launches(&card, case, &k.pm, case.z_pm);
            assert_eq!(ls.len(), 1, "{}: one PM launch per hipcc launch", case.id);
            pml.push(ls.pop().unwrap());
            pmp.push(p);
        }
        // exactness of this very pairing before any timing
        for i in 0..n {
            let case = &set.cases[i].0;
            hip[i]
                .launch_async(&card, k.hip_for(case), case.z)
                .expect("hipcc launch");
            pml[i].launch(&card).expect("PM launch");
        }
        card.sync().expect("sync");
        let mut mism = 0u64;
        let mut viol = 0u64;
        for i in 0..n {
            let cmp = compare(
                &set.cases[i].0.id,
                &hip[i].metas(),
                &hip[i].read_outputs(&card).expect("read hipcc"),
                &pmp[i].read_outputs(&card).expect("read PM"),
            );
            mism += cmp.mismatches();
            viol += cmp.guard_viol_hip + cmp.guard_viol_pm;
        }
        assert_eq!(
            mism + viol,
            0,
            "{}: PM differs from hipcc before timing",
            set.tag
        );
        let order: Vec<Value> = set
            .cases
            .iter()
            .enumerate()
            .map(|(i, (c, _))| {
                json!({
                    "idx": i,
                    "launch_idx": c.id.rsplit("launch").next(),
                    "hipcc_symbol": if c.z > 1 { SYM_HIP_SPLIT } else { SYM_HIP },
                    "pm_symbol": pml[i].obj.symbol,
                    "qr": c.qr, "n_states": c.n_states, "z": c.z,
                })
            })
            .collect();
        println!(
            "M1A_FAM_ORDER {}",
            json!({"manifest": set.tag, "launches": n, "order": order})
        );
        let arms: [&str; 2] = if first_pm {
            ["pm", "hip"]
        } else {
            ["hip", "pm"]
        };
        for arm in arms {
            let us = if arm == "hip" {
                let fs: Vec<&Function> = set.cases.iter().map(|(c, _)| k.hip_for(c)).collect();
                let zs: Vec<u32> = set.cases.iter().map(|(c, _)| c.z).collect();
                let mut launch = |i: usize| hip[i].launch_async(&card, fs[i], zs[i]);
                family_pass(&card, &start, &stop, n, warm, tokens, &mut launch)
            } else {
                let mut launch = |i: usize| pml[i].launch(&card);
                family_pass(&card, &start, &stop, n, warm, tokens, &mut launch)
            }
            .unwrap_or_else(|e| panic!("{arm} pass: {e}"));
            println!(
                "M1A_FAM_PASS {}",
                json!({
                    "arch": env.arch.name(), "manifest": set.tag, "arm": arm,
                    "launches_per_token": n, "warm_tokens": warm, "timed_tokens": tokens,
                    "dispatches": n * (warm + tokens), "event_us_per_token": us,
                    "verified_equal": true,
                })
            );
        }
        for p in hip {
            p.free(&card).expect("free hipcc buffers");
        }
        for p in pmp {
            p.free(&card).expect("free PM buffers");
        }
    }
    println!("M1A_FAM_OBJECTS {}", json!(k.pm.report()));
    card.rt.event_destroy(start).expect("event_destroy");
    card.rt.event_destroy(stop).expect("event_destroy");
}
