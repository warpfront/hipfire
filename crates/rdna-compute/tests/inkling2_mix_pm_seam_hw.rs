// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (exact gfx1151, `lab` feature): the mix/norm/rotate PM family bound behind the existing seams
//! `Gpu::inkling2_fz_mix_norm_rot` and `_q8`.
//!
//! * every certified shape (8 F32 + 3 Q8) x {plain rows, 1/3/6 bank states} x {dense, padded strides}: the bound
//!   seam (PM) and the same call with the binding suspended (hipcc) leave byte-identical outputs, whole buffers
//!   including guard words and stride gaps; the PM launch counters move, the hipcc ones do not;
//! * calls outside the domain (`n != 2304`, two rows, a shape without an object): the seam runs hipcc and counts
//!   the reason; the typed launcher refuses with an error and writes nothing (poison untouched);
//! * ledger: one row per occurrence with its disposition and an output digest; the planted control (one
//!   corrupted output word of a PM occurrence) is detected by the same comparison.
//!
//! ```sh
//! HIPFIRE_INKLING2_MIX_PM=1 cargo test --release --features lab -p rdna-compute \
//!   --test inkling2_mix_pm_seam_hw -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(feature = "lab")]

use peacemaker_isa::kernels::inkling2_mix as pm;
use rdna_compute::inkling2_fuse::{FzRow, FzTarget, Inkling2FzMixNormRot};
use rdna_compute::inkling2_fuse_q8::fz_q8_bytes;
use rdna_compute::inkling2_mix_pm::HipccWhy;
use rdna_compute::{Gpu, GpuTensor};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / 4294967296.0) * 2.0 - 1.0
    }
    /// Roughly normal, with occasional zeros and large values.
    fn val(&mut self) -> f32 {
        let b = self.next() % 64;
        if b == 0 {
            return 0.0;
        }
        if b == 1 {
            return self.unit() * 1.0e4;
        }
        (self.unit() + self.unit() + self.unit()) * 1.3
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.val()).collect()
    }
    fn pos(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| 0.5 + (self.unit() * 0.5 + 0.5) * 1.5)
            .collect()
    }
}

const POISON: u32 = 0xa5a5_a5a5;

struct TgtT {
    gamma: Option<GpuTensor>,
    eps: f32,
    out: Option<(GpuTensor, usize)>,
    awq: Vec<GpuTensor>,
    rot: Vec<GpuTensor>,
}
struct RowT {
    raw: Option<(GpuTensor, usize)>,
    targets: Vec<TgtT>,
}
struct Case {
    label: String,
    n: usize,
    rows: usize,
    q8: bool,
    states: Vec<GpuTensor>,
    query: Option<GpuTensor>,
    mix_eps: f32,
    out: Vec<RowT>,
}

fn f32t(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    gpu.upload_f32(v, &[v.len()]).expect("upload f32")
}
fn poisoned(gpu: &Gpu, words: usize) -> GpuTensor {
    let bytes: Vec<u8> = (0..words).flat_map(|_| POISON.to_le_bytes()).collect();
    gpu.upload_raw(&bytes, &[bytes.len()]).expect("upload raw")
}

impl Case {
    /// `n_states == 0`: plain rows (state k feeds query row k); else a mix over `n_states` banks.
    fn new(
        gpu: &mut Gpu,
        shape: &pm::Shape,
        n_states: usize,
        n: usize,
        rows: usize,
        q8: bool,
        ld_extra: usize,
        rng: &mut Lcg,
    ) -> Case {
        let qr = shape.rows.len();
        let ns = if n_states == 0 { qr } else { n_states };
        let states = (0..ns).map(|_| f32t(gpu, &rng.vec(rows * n))).collect();
        let query = (n_states != 0).then(|| f32t(gpu, &rng.vec(qr * n)));
        let ld = n + ld_extra;
        let span = (rows - 1) * ld + n + 64;
        let mut out = Vec::new();
        for r in &shape.rows {
            let raw = r.raw.then(|| (poisoned(gpu, span), ld));
            let mut targets = Vec::new();
            for t in &r.targets {
                let gamma = t.gamma.then(|| f32t(gpu, &rng.pos(n)));
                let o = t.out.then(|| (poisoned(gpu, span), ld));
                let awq: Vec<_> = (0..t.n_rot).map(|_| f32t(gpu, &rng.pos(n))).collect();
                let rot: Vec<_> = (0..t.n_rot)
                    .map(|_| {
                        if q8 {
                            poisoned(gpu, fz_q8_bytes(rows, n) / 4 + 16)
                        } else {
                            poisoned(gpu, rows * n + 64)
                        }
                    })
                    .collect();
                targets.push(TgtT {
                    gamma,
                    eps: [1e-6, 1e-5, 0.0, 1e-3][rng.next() as usize % 4],
                    out: o,
                    awq,
                    rot,
                });
            }
            out.push(RowT { raw, targets });
        }
        Case {
            label: format!(
                "{}{} ns {n_states} n {n} rows {rows} ld+{ld_extra}",
                if q8 { "q8:" } else { "f32:" },
                shape.code()
            ),
            n,
            rows,
            q8,
            states,
            query,
            mix_eps: [1e-6, 1e-5, 1e-3][rng.next() as usize % 3],
            out,
        }
    }

    fn outputs(&self) -> Vec<&GpuTensor> {
        let mut v = Vec::new();
        for r in &self.out {
            if let Some((t, _)) = &r.raw {
                v.push(t);
            }
            for t in &r.targets {
                if let Some((x, _)) = &t.out {
                    v.push(x);
                }
                v.extend(t.rot.iter());
            }
        }
        v
    }

    fn repoison(&self, gpu: &Gpu) {
        for t in self.outputs() {
            let bytes: Vec<u8> = (0..t.buf.size() / 4)
                .flat_map(|_| POISON.to_le_bytes())
                .collect();
            gpu.hip.memcpy_htod(&t.buf, &bytes).expect("repoison");
        }
    }

    fn read(&self, gpu: &Gpu) -> Vec<Vec<u8>> {
        self.outputs()
            .into_iter()
            .map(|t| gpu.download_raw_bytes(t).expect("download"))
            .collect()
    }

    /// Run `f` with the call the seam sees.
    fn with<R>(&self, f: impl FnOnce(&Inkling2FzMixNormRot<'_>) -> R) -> R {
        let states: Vec<&GpuTensor> = self.states.iter().collect();
        let rows: Vec<FzRow<'_>> = self
            .out
            .iter()
            .map(|r| FzRow {
                raw: r.raw.as_ref().map(|(t, ld)| (t, *ld)),
                targets: r
                    .targets
                    .iter()
                    .map(|t| FzTarget {
                        gamma: t.gamma.as_ref(),
                        eps: t.eps,
                        out: t.out.as_ref().map(|(x, ld)| (x, *ld)),
                        rots: t.awq.iter().zip(&t.rot).collect(),
                    })
                    .collect(),
            })
            .collect();
        let call = Inkling2FzMixNormRot {
            states: &states,
            query: self.query.as_ref(),
            out: &rows,
            rows: self.rows,
            n: self.n,
            mix_eps: self.mix_eps,
        };
        f(&call)
    }

    fn seam(&self, gpu: &mut Gpu) -> Result<(), String> {
        let r = self.with(|a| {
            if self.q8 {
                gpu.inkling2_fz_mix_norm_rot_q8(a)
            } else {
                gpu.inkling2_fz_mix_norm_rot(a)
            }
        });
        r.map_err(|e| format!("{e:?}"))?;
        gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))
    }
}

fn first_diff(a: &[Vec<u8>], b: &[Vec<u8>]) -> Option<String> {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x.len() != y.len() {
            return Some(format!("output {i}: length {} vs {}", x.len(), y.len()));
        }
        if let Some(p) = x.iter().zip(y).position(|(p, q)| p != q) {
            let w = p / 4 * 4;
            let word = |s: &[u8]| u32::from_le_bytes(s[w..w + 4].try_into().unwrap());
            return Some(format!(
                "output {i} byte {p} (word {}): hipcc {:#010x} vs pm {:#010x}",
                w / 4,
                word(x),
                word(y)
            ));
        }
    }
    None
}

fn gpu() -> Gpu {
    let mut gpu = Gpu::init().expect("GPU required");
    assert_eq!(gpu.arch, "gfx1151", "this gate is exact gfx1151");
    gpu.inkling2_mix_pm_bind().expect("bind");
    gpu
}

const ALL_F32: [&str; 8] = pm::FAMILY_SHAPES;
const ALL_Q8: [&str; 3] = ["go3", "go1_go1_go1", "go1_gx1_gx1"];

/// Seam run in both arms; returns whether outputs were identical and the PM counter moved.
fn paired(gpu: &mut Gpu, c: &Case, want_pm: bool) -> Result<(), String> {
    let before = gpu.inkling2_mix_pm_stats().unwrap();
    c.repoison(gpu);
    gpu.lab_inkling2_mix_pm_suspend(true)?;
    c.seam(gpu)?;
    let hip = c.read(gpu);
    gpu.lab_inkling2_mix_pm_suspend(false)?;
    c.repoison(gpu);
    let mid = gpu.inkling2_mix_pm_stats().unwrap();
    c.seam(gpu)?;
    let pmo = c.read(gpu);
    let after = gpu.inkling2_mix_pm_stats().unwrap();
    if mid.pm_total() != before.pm_total() {
        return Err(format!("{}: the suspended arm launched PM", c.label));
    }
    let moved = after.pm_total() - mid.pm_total();
    if (moved == 1) != want_pm || moved > 1 {
        return Err(format!(
            "{}: PM launches {moved}, wanted {want_pm}",
            c.label
        ));
    }
    // The call must have written something (the poison is gone from at least one output word).
    let poison = POISON.to_le_bytes();
    if hip.iter().all(|o| o.chunks(4).all(|w| w == poison)) {
        return Err(format!("{}: hipcc wrote nothing", c.label));
    }
    match first_diff(&hip, &pmo) {
        None => Ok(()),
        Some(d) => Err(format!("{}: {d}", c.label)),
    }
}

#[test]
#[ignore = "needs an exact gfx1151 card"]
fn bound_seams_match_hipcc_on_every_certified_shape() {
    let mut gpu = gpu();
    let mut rng = Lcg(0x1151_a11c_e5);
    let mut n_cases = 0usize;
    for (q8, codes) in [(false, &ALL_F32[..]), (true, &ALL_Q8[..])] {
        for code in codes {
            let shape = pm::Shape::parse(code).unwrap();
            for n_states in [0usize, 1, 3, 6] {
                for ld_extra in [0usize, 8] {
                    let c = Case::new(&mut gpu, &shape, n_states, 2304, 1, q8, ld_extra, &mut rng);
                    paired(&mut gpu, &c, true).unwrap_or_else(|e| panic!("{e}"));
                    n_cases += 1;
                }
            }
        }
    }
    let s = gpu.inkling2_mix_pm_stats().unwrap();
    eprintln!(
        "bound seams: {n_cases} cases byte-identical; PM by object {:?}",
        s.pm_by_object
    );
    assert!(
        s.pm_by_object.iter().all(|&n| n > 0),
        "an object was never launched"
    );
    assert_eq!(
        s.hipcc_total(),
        0 + s.hipcc[0][3] + s.hipcc[1][3],
        "only suspended calls may be hipcc here"
    );
}

#[test]
#[ignore = "needs an exact gfx1151 card"]
fn out_of_domain_calls_stay_on_hipcc_and_the_typed_launcher_refuses() {
    let mut gpu = gpu();
    let mut rng = Lcg(0xdead_beef_1151);
    let go3 = pm::Shape::parse("go3").unwrap();
    let go3x2 = pm::Shape::parse("go3_go3").unwrap();
    let go2 = pm::Shape::parse("go2").unwrap();
    // (case, expected hipcc reason)
    let cases = vec![
        (
            Case::new(&mut gpu, &go3, 3, 2048, 1, false, 0, &mut rng),
            HipccWhy::WidthNot2304,
        ),
        (
            Case::new(&mut gpu, &go3, 0, 1536, 1, true, 0, &mut rng),
            HipccWhy::WidthNot2304,
        ),
        (
            Case::new(&mut gpu, &go3, 3, 2304, 2, false, 0, &mut rng),
            HipccWhy::NotOneRow,
        ),
        (
            Case::new(&mut gpu, &go3, 3, 2304, 3, true, 8, &mut rng),
            HipccWhy::NotOneRow,
        ),
        (
            Case::new(&mut gpu, &go3x2, 2, 2304, 1, false, 0, &mut rng),
            HipccWhy::ShapeNotCertified,
        ),
        (
            Case::new(&mut gpu, &go2, 3, 2304, 1, false, 0, &mut rng),
            HipccWhy::ShapeNotCertified,
        ),
        (
            Case::new(&mut gpu, &go2, 3, 2304, 1, true, 0, &mut rng),
            HipccWhy::ShapeNotCertified,
        ),
    ];
    for (c, why) in &cases {
        let before = gpu.inkling2_mix_pm_stats().unwrap();
        c.repoison(&gpu);
        // 1. The seam: hipcc, counted under its reason, PM untouched, bytes equal to the suspended arm.
        c.seam(&mut gpu)
            .unwrap_or_else(|e| panic!("{}: seam {e}", c.label));
        let seam_out = c.read(&gpu);
        let after = gpu.inkling2_mix_pm_stats().unwrap();
        assert_eq!(
            after.pm_total(),
            before.pm_total(),
            "{}: PM launched",
            c.label
        );
        let m = if c.q8 { 1 } else { 0 };
        assert_eq!(
            after.hipcc[m][*why as usize],
            before.hipcc[m][*why as usize] + 1,
            "{}: hipcc reason {}",
            c.label,
            why.name()
        );
        assert_eq!(after.hipcc_total(), before.hipcc_total() + 1, "{}", c.label);
        c.repoison(&gpu);
        gpu.lab_inkling2_mix_pm_suspend(true).unwrap();
        c.seam(&mut gpu).unwrap();
        gpu.lab_inkling2_mix_pm_suspend(false).unwrap();
        assert!(
            first_diff(&c.read(&gpu), &seam_out).is_none(),
            "{}: seam != hipcc",
            c.label
        );
        // 2. The typed launcher: an error, and nothing written.
        c.repoison(&gpu);
        let r = c.with(|a| gpu.lab_inkling2_mix_pm_launch_exact(c.q8, a));
        let e = r.expect_err(&format!("{}: the typed launcher must refuse", c.label));
        gpu.hip.device_synchronize().unwrap();
        let poison = POISON.to_le_bytes();
        assert!(
            c.read(&gpu)
                .iter()
                .all(|o| o.chunks(4).all(|w| w == poison)),
            "{}: the refused launch wrote",
            c.label
        );
        eprintln!("refused [{}]: {e:?}", c.label);
    }
    // An in-domain call through the typed launcher succeeds and equals hipcc (the positive side of the control).
    let c = Case::new(&mut gpu, &go3, 3, 2304, 1, false, 0, &mut rng);
    paired(&mut gpu, &c, true).unwrap_or_else(|e| panic!("{e}"));
    c.repoison(&gpu);
    c.with(|a| gpu.lab_inkling2_mix_pm_launch_exact(false, a))
        .expect("exact launch");
    gpu.hip.device_synchronize().unwrap();
    // Wrong mode for the shape: a Q8 call on a shape whose Q8 object does not exist is refused too.
    let rno0 = pm::Shape::parse("Rno0").unwrap();
    let c = Case::new(&mut gpu, &rno0, 3, 2304, 1, false, 0, &mut rng);
    let r = c.with(|a| gpu.lab_inkling2_mix_pm_launch_exact(true, a));
    assert!(
        r.is_err(),
        "q8 launch of a shape without a Q8 object must refuse"
    );
}

#[test]
#[ignore = "needs an exact gfx1151 card"]
fn ledger_records_every_occurrence_and_the_planted_word_is_caught() {
    let mut gpu = gpu();
    let mut rng = Lcg(0x1ed6e4);
    let shapes = ["go3", "Rno0_Rno0_Rno0", "go1_gx1_gx1"];
    let cases: Vec<Case> = shapes
        .iter()
        .map(|s| {
            Case::new(
                &mut gpu,
                &pm::Shape::parse(s).unwrap(),
                3,
                2304,
                1,
                false,
                0,
                &mut rng,
            )
        })
        .collect();
    let oob = Case::new(
        &mut gpu,
        &pm::Shape::parse("go3").unwrap(),
        3,
        2048,
        1,
        false,
        0,
        &mut rng,
    );
    let run = |gpu: &mut Gpu, suspended: bool, plant: Option<usize>| {
        gpu.lab_inkling2_mix_pm_suspend(suspended).unwrap();
        gpu.lab_inkling2_mix_pm_ledger_start(true, plant).unwrap();
        for c in cases.iter().chain(std::iter::once(&oob)) {
            c.repoison(gpu);
            c.seam(gpu).unwrap();
        }
        gpu.lab_inkling2_mix_pm_suspend(false).unwrap();
        gpu.lab_inkling2_mix_pm_ledger_take()
    };
    let hip = run(&mut gpu, true, None);
    let pmr = run(&mut gpu, false, None);
    assert_eq!(hip.len(), 4);
    assert_eq!(pmr.len(), 4);
    for (h, p) in hip.iter().zip(&pmr) {
        assert_eq!(
            (h.mode, &h.code, h.rows, h.n),
            (p.mode, &p.code, p.rows, p.n)
        );
        assert_eq!(
            h.digest, p.digest,
            "occurrence {}: output digests differ",
            h.code
        );
        assert!(h.digest.is_some());
    }
    assert!(hip.iter().all(|r| r.disposition == "hipcc:lab_suspended"));
    assert!(pmr[..3].iter().all(|r| r
        .disposition
        .starts_with("pm:inkling2_fz_mix_norm_rot_f32_pm_")));
    assert_eq!(pmr[3].disposition, "hipcc:n_not_2304");
    for r in &pmr {
        eprintln!(
            "ledger: {} {} rows {} n {} -> {}",
            r.mode, r.code, r.rows, r.n, r.disposition
        );
    }
    // Planted control: one corrupted output word of the k-th PM occurrence must change that occurrence's digest.
    for k in 0..3 {
        let bad = run(&mut gpu, false, Some(k));
        assert_ne!(bad[k].digest, hip[k].digest, "plant {k}: not detected");
        for j in 0..4 {
            if j != k {
                assert_eq!(
                    bad[j].digest, hip[j].digest,
                    "plant {k}: occurrence {j} must be clean"
                );
            }
        }
        eprintln!(
            "planted word in occurrence {k} ({}): detected by the digest comparison",
            bad[k].code
        );
    }
}
