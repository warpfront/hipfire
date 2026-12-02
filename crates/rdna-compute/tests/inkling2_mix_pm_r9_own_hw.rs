// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (exact gfx1201, `lab` feature): the mix/norm/rotate PM family inside the R9700 owned scope
//! (`OwnedSubstSet::R9`, `Gpu::owned_subst_register` + `owned_subst_enter`), behind the existing seams
//! `Gpu::inkling2_fz_mix_norm_rot` and `_q8`. WRITTEN, NOT RUN: it needs an exact gfx1201 card.
//!
//! * every certified shape (8 F32 + 3 Q8) x {plain rows, 1/3/6 bank states} x {dense, padded strides}: the call
//!   inside the scope (PM object) and the same call outside it (hipcc, no binding) leave byte-identical outputs,
//!   whole buffers including guard words and stride gaps;
//! * calls outside the domain (`n != 2304`, two rows, a shape without an object) run hipcc inside the scope too
//!   and are byte-identical to the unscoped call;
//! * planted control: one corrupted output word of a PM occurrence is detected by the same comparison.
//!
//! ```sh
//! cargo test --release --features lab -p rdna-compute --test inkling2_mix_pm_r9_own_hw -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(feature = "lab")]

use peacemaker_isa::kernels::inkling2_mix as pm;
use rdna_compute::inkling2_fuse::{FzRow, FzTarget, Inkling2FzMixNormRot};
use rdna_compute::inkling2_fuse_q8::fz_q8_bytes;
use rdna_compute::owned_subst::OwnedSubstSet;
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
    let gpu = Gpu::init().expect("GPU required");
    assert_eq!(gpu.arch, "gfx1201", "this gate is exact gfx1201");
    gpu
}

const ALL_F32: [&str; 8] = pm::FAMILY_SHAPES;
const ALL_Q8: [&str; 3] = ["go3", "go1_go1_go1", "go1_gx1_gx1"];

/// Run the call outside any scope (hipcc), then inside the R9 scope; both from a poisoned output state. Returns
/// `(hipcc outputs, scoped outputs)`.
fn both(
    gpu: &mut Gpu,
    tables: &std::sync::Arc<rdna_compute::owned_subst::OwnedTables>,
    c: &Case,
) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>), String> {
    c.repoison(gpu);
    c.seam(gpu)?;
    let hip = c.read(gpu);
    c.repoison(gpu);
    {
        let _scope = gpu.owned_subst_enter(OwnedSubstSet::R9, tables.clone())?;
        c.seam(gpu)?;
    }
    let scoped = c.read(gpu);
    let poison = POISON.to_le_bytes();
    if hip.iter().all(|o| o.chunks(4).all(|w| w == poison)) {
        return Err(format!("{}: hipcc wrote nothing", c.label));
    }
    Ok((hip, scoped))
}

#[test]
#[ignore = "needs an exact gfx1201 card"]
fn scoped_mix_matches_hipcc_on_every_certified_shape() {
    let mut gpu = gpu();
    let tables = gpu.owned_subst_register().expect("register R9 tables");
    let mut rng = Lcg(0x1201_a11c_e5);
    let mut n_cases = 0usize;
    for (q8, codes) in [(false, &ALL_F32[..]), (true, &ALL_Q8[..])] {
        for code in codes {
            let shape = pm::Shape::parse(code).unwrap();
            for n_states in [0usize, 1, 3, 6] {
                for ld_extra in [0usize, 8] {
                    let c = Case::new(&mut gpu, &shape, n_states, 2304, 1, q8, ld_extra, &mut rng);
                    let (hip, scoped) =
                        both(&mut gpu, &tables, &c).unwrap_or_else(|e| panic!("{e}"));
                    if let Some(d) = first_diff(&hip, &scoped) {
                        panic!("{}: {d}", c.label);
                    }
                    n_cases += 1;
                }
            }
        }
    }
    eprintln!("R9 scoped mix: {n_cases} cases byte-identical to hipcc");
}

#[test]
#[ignore = "needs an exact gfx1201 card"]
fn out_of_domain_calls_stay_on_hipcc_inside_the_scope() {
    let mut gpu = gpu();
    let tables = gpu.owned_subst_register().expect("register R9 tables");
    let mut rng = Lcg(0xdead_beef_1201);
    let go3 = pm::Shape::parse("go3").unwrap();
    let go3x2 = pm::Shape::parse("go3_go3").unwrap();
    let go2 = pm::Shape::parse("go2").unwrap();
    let cases = [
        Case::new(&mut gpu, &go3, 3, 2048, 1, false, 0, &mut rng),
        Case::new(&mut gpu, &go3, 0, 1536, 1, true, 0, &mut rng),
        Case::new(&mut gpu, &go3, 3, 2304, 2, false, 0, &mut rng),
        Case::new(&mut gpu, &go3, 3, 2304, 3, true, 8, &mut rng),
        Case::new(&mut gpu, &go3x2, 2, 2304, 1, false, 0, &mut rng),
        Case::new(&mut gpu, &go2, 3, 2304, 1, false, 0, &mut rng),
        Case::new(&mut gpu, &go2, 3, 2304, 1, true, 0, &mut rng),
    ];
    for c in &cases {
        let (hip, scoped) = both(&mut gpu, &tables, c).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            first_diff(&hip, &scoped).is_none(),
            "{}: scoped != hipcc",
            c.label
        );
    }
}

#[test]
#[ignore = "needs an exact gfx1201 card"]
fn planted_corruption_of_a_pm_output_is_detected() {
    let mut gpu = gpu();
    let tables = gpu.owned_subst_register().expect("register R9 tables");
    let mut rng = Lcg(0x91a2_7e57);
    let shape = pm::Shape::parse("go3").unwrap();
    let c = Case::new(&mut gpu, &shape, 3, 2304, 1, false, 0, &mut rng);
    let (hip, mut scoped) = both(&mut gpu, &tables, &c).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        first_diff(&hip, &scoped).is_none(),
        "{}: clean run must match",
        c.label
    );
    scoped[0][0] ^= 0x01;
    assert!(
        first_diff(&hip, &scoped).is_some(),
        "a planted one-bit output corruption must be detected"
    );
}
