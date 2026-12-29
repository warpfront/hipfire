// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Dispatch oracle of the RDA lane steps (HIPF-942 K2) against the one-lane
//! route they generalize, on synthetic Raon-shaped data (head_dim 128, conv
//! K = 4, BF16 model rounding). Every lane owns one slab with the same layer
//! layout: per layer the `[H, V, K]` state, then the q, k, v `[3, P]` raw
//! conv histories.
//!
//! * `scan`: per step and layer, the reference runs `execute_rda` (`RdaOp`)
//!   once per lane over that lane's rows and its slab views; the candidate
//!   runs ONE `execute_rda_lanes` (`RdaLanesOp`) over the packed rows of all
//!   lanes. It checks in-place and out-of-place scans. The out-of-place scan
//!   checks that source slabs stay unchanged and destination slabs match the
//!   serial output. A shifted-row control must differ. Armed (tape) and
//!   unarmed. Compared as bytes: gated output rows, prepare planes (tape or
//!   scratch) and every slab.
//! * `rollback`: the reference is the one-lane rollback the step replaces
//!   (Raon before HIPF-942): per lane restore the snapshot slab, then per
//!   layer `execute_gated_delta` over the first `keep` taped rows in place
//!   and the two pitched history copies. The candidate is ONE
//!   `execute_rda_rollback` (`RdaRollbackOp`) over every lane and layer from
//!   the snapshot slabs. Round `t` gives lane `i` `keep = 1 + (t + i) %
//!   rows_i`, so every keep in `1..=rows` runs, mixed across lanes. Compared
//!   as bytes: every live slab, and the snapshots stay unchanged. Negative
//!   controls (a lane one keep longer, a lane one row late) must differ.
//! * `--time`: gfx1151 timing of both, lanes x (rows, keep).
//! * refusal arch (no wave32 lane path): before printing `REFUSED`, both
//!   execute wrappers are called once on small valid ops and must return the
//!   typed `lanes_wave32_only` refusal (HIPF-1914, HIPF-1644 S1), pinning
//!   the `validate_for_gpu -> validate_for_arch` link on the real device.
//!
//! `cargo run --release -p hipfire-dispatch --features test-utils,deltanet --example rda_lanes_oracle --
//!    [--time] [--seed U64]`
//!
//! Exit 0 = PASS or a probed REFUSED, 1 = a mismatch, an undetected control,
//! or a refusal-probe failure.

use hipfire_dispatch::ops::delta_net::{
    execute_gated_delta, DecayAxis, GatedDeltaOp, GatedDeltaStrides,
};
use hipfire_dispatch::pipeline::rda::{
    execute_rda, execute_rda_lanes, execute_rda_rollback, rda_lanes_supported, RdaGeometry,
    RdaLanesOp, RdaLayer, RdaLayerState, RdaOp, RdaProjected, RdaRollbackLayer, RdaRollbackOp,
    RdaScratch, RdaSlabLayer, RdaTape, RecLane,
};
use hipfire_dispatch::types::DispatchError;
use rdna_compute::{Gpu, GpuTensor};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u32 << 24) as f32)
    }
    /// BF16-rounded values: the model's activation boundary.
    fn bf16(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let u = self.range(lo, hi).to_bits();
                f32::from_bits((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF_0000)
            })
            .collect()
    }
}

fn upload(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    gpu.upload_f32(v, &[v.len()]).expect("upload")
}

fn fill(gpu: &Gpu, t: &GpuTensor, v: &[f32]) {
    assert_eq!(t.numel(), v.len());
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    gpu.bind_thread().expect("bind");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod");
}

fn bits(gpu: &Gpu, t: &GpuTensor, elems: usize) -> Vec<u32> {
    gpu.hip.device_synchronize().expect("sync");
    let v = gpu.download_f32(t).expect("dtoh");
    v[..elems].iter().map(|x| x.to_bits()).collect()
}

/// Words that differ in the first `elems` elements of `a` and `b`.
fn diff(gpu: &Gpu, a: &GpuTensor, b: &GpuTensor, elems: usize) -> usize {
    let (a, b) = (bits(gpu, a, elems), bits(gpu, b, elems));
    a.iter().zip(&b).filter(|(x, y)| x != y).count()
}

/// The model geometry and slab layout.
struct Shape {
    geom: RdaGeometry,
    layers: usize,
}

impl Shape {
    fn p(&self) -> usize {
        self.geom.proj()
    }
    fn hist_elems(&self) -> usize {
        (self.geom.conv_kernel - 1) * self.p()
    }
    fn layer_elems(&self) -> usize {
        self.geom.state_elems() + 3 * self.hist_elems()
    }
    fn slab_elems(&self) -> usize {
        self.layers * self.layer_elems()
    }
    /// Byte offsets of layer `l` in a slab.
    fn slab_layer(&self, l: usize) -> RdaSlabLayer {
        let base = 4 * l * self.layer_elems();
        let (state, hist) = (4 * self.geom.state_elems(), 4 * self.hist_elems());
        RdaSlabLayer {
            state: base,
            hist_q: base + state,
            hist_k: base + state + hist,
            hist_v: base + state + 2 * hist,
        }
    }
    /// A random slab: small states, BF16 raw histories.
    fn slab_values(&self, rng: &mut Rng) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.slab_elems());
        for _ in 0..self.layers {
            v.extend(rng.bf16(self.geom.state_elems(), -0.1, 0.1));
            v.extend(rng.bf16(3 * self.hist_elems(), -1.0, 1.0));
        }
        v
    }
}

/// Views of one slab layer as the one-lane route binds them.
fn layer_state<'a>(views: &'a [GpuTensor; 4], s: &Shape) -> RdaLayerState<'a> {
    RdaLayerState {
        state: &views[0],
        hist_q: &views[1],
        hist_k: &views[2],
        hist_v: &views[3],
        slot: 0,
        state_slot_stride: s.geom.state_elems(),
    }
}

fn slab_views(slab: &GpuTensor, l: &RdaSlabLayer, s: &Shape) -> [GpuTensor; 4] {
    let h = s.hist_elems();
    [
        slab.sub_offset(l.state / 4, s.geom.state_elems()),
        slab.sub_offset(l.hist_q / 4, h),
        slab.sub_offset(l.hist_k / 4, h),
        slab.sub_offset(l.hist_v / 4, h),
    ]
}

/// One layer's tape as Raon's ring lays it out: one tensor, the eight planes
/// at `i * M * P` elements (`beta` `[M, H]`).
fn tape_of(t: &GpuTensor, m: usize, s: &Shape) -> RdaTape {
    let (mp, mh) = (m * s.p(), m * s.geom.n_heads);
    RdaTape {
        q_raw: t.sub_offset(0, mp),
        k_raw: t.sub_offset(mp, mp),
        v_raw: t.sub_offset(2 * mp, mp),
        q: t.sub_offset(3 * mp, mp),
        k: t.sub_offset(4 * mp, mp),
        vprime: t.sub_offset(5 * mp, mp),
        log_alpha: t.sub_offset(6 * mp, mp),
        beta: t.sub_offset(7 * mp, mh),
    }
}

fn tape_elems(m: usize, s: &Shape) -> usize {
    m * (7 * s.p() + s.geom.n_heads)
}

/// Rows `row0 .. row0 + n` of a tape.
fn tape_rows(t: &RdaTape, row0: usize, n: usize, s: &Shape) -> RdaTape {
    let (p, h) = (s.p(), s.geom.n_heads);
    let rows = |x: &GpuTensor, w: usize| x.sub_offset(row0 * w, n * w);
    RdaTape {
        q_raw: rows(&t.q_raw, p),
        k_raw: rows(&t.k_raw, p),
        v_raw: rows(&t.v_raw, p),
        q: rows(&t.q, p),
        k: rows(&t.k, p),
        vprime: rows(&t.vprime, p),
        log_alpha: rows(&t.log_alpha, p),
        beta: rows(&t.beta, h),
    }
}

struct Weights {
    conv: [GpuTensor; 3],
    a_log: GpuTensor,
    dt_bias: GpuTensor,
    gamma: GpuTensor,
}

impl Weights {
    fn new(gpu: &mut Gpu, rng: &mut Rng, s: &Shape) -> Self {
        let (p, k) = (s.p(), s.geom.conv_kernel);
        let mut conv = || upload(gpu, &rng.bf16(p * k, -0.5, 0.5));
        let conv = [conv(), conv(), conv()];
        Self {
            conv,
            a_log: upload(gpu, &rng.bf16(s.geom.n_heads, -1.0, 1.0)),
            dt_bias: upload(gpu, &rng.bf16(p, -1.0, 1.0)),
            gamma: upload(gpu, &rng.bf16(s.geom.head_dim, 0.5, 1.5)),
        }
    }
    fn layer(&self) -> RdaLayer<'_> {
        RdaLayer {
            conv_w_q: &self.conv[0],
            conv_w_k: &self.conv[1],
            conv_w_v: &self.conv[2],
            a_log: &self.a_log,
            dt_bias: &self.dt_bias,
            o_norm_gamma: &self.gamma,
        }
    }
}

/// The projected planes other than q/k/v raw (`z, b, delta, f`), all rows.
struct Rows {
    z: GpuTensor,
    b: GpuTensor,
    delta: GpuTensor,
    f: GpuTensor,
}

fn x_of<'a>(raw: [&'a GpuTensor; 3], r: &'a Rows) -> RdaProjected<'a> {
    RdaProjected {
        q_raw: raw[0],
        k_raw: raw[1],
        v_raw: raw[2],
        z: &r.z,
        b: &r.b,
        delta: &r.delta,
        f: &r.f,
    }
}

/// Lane `i` owns rows `row0[i] .. row0[i] + rows[i]`, packed in lane order.
fn row0s(rows: &[usize]) -> Vec<usize> {
    rows.iter()
        .scan(0, |acc, &r| {
            let at = *acc;
            *acc += r;
            Some(at)
        })
        .collect()
}

struct Report {
    fails: usize,
}

impl Report {
    fn check(&mut self, what: &str, words: usize) {
        if words != 0 {
            self.fails += 1;
            println!("FAIL {what}: {words} words differ");
        }
    }
}

/// `steps` lane epochs of `s.layers` layers; lane rows per step from `rows`.
fn scan_case(
    gpu: &mut Gpu,
    rng: &mut Rng,
    s: &Shape,
    rows: &[Vec<usize>],
    armed: bool,
    out_of_place: bool,
    rep: &mut Report,
) {
    let lanes = rows[0].len();
    let n_max = rows.iter().map(|r| r.iter().sum::<usize>()).max().unwrap();
    let (p, h) = (s.p(), s.geom.n_heads);
    let init: Vec<Vec<f32>> = (0..lanes).map(|_| s.slab_values(rng)).collect();
    let ref_slabs: Vec<_> = init.iter().map(|v| upload(gpu, v)).collect();
    let cand_src: Vec<_> = if out_of_place {
        init.iter().map(|v| upload(gpu, v)).collect()
    } else {
        Vec::new()
    };
    let mut cand_dst: Vec<_> = init.iter().map(|v| upload(gpu, v)).collect();
    if out_of_place {
        // Distinct contents catch a kernel that reads its destination instead of its source.
        cand_dst.rotate_left(1);
    }
    let weights: Vec<_> = (0..s.layers).map(|_| Weights::new(gpu, rng, s)).collect();
    let ref_scratch = RdaScratch::new(gpu, &s.geom, n_max).expect("scratch");
    let cand_scratch = RdaScratch::new(gpu, &s.geom, n_max).expect("scratch");
    let ref_tape_buf = upload(gpu, &vec![0.0; tape_elems(n_max, s)]);
    let cand_tape_buf = upload(gpu, &vec![0.0; tape_elems(n_max, s)]);
    let (ref_tape, cand_tape) = (
        tape_of(&ref_tape_buf, n_max, s),
        tape_of(&cand_tape_buf, n_max, s),
    );
    let raw_free: Vec<_> = (0..3).map(|_| upload(gpu, &vec![0.0; n_max * p])).collect();
    let ref_gated = upload(gpu, &vec![0.0; n_max * p]);
    let cand_gated = upload(gpu, &vec![0.0; n_max * p]);
    let label = format!(
        "scan lanes {lanes} armed {armed}{}",
        if out_of_place { " out-of-place" } else { "" }
    );
    for (step, step_rows) in rows.iter().enumerate() {
        let n: usize = step_rows.iter().sum();
        let r0 = row0s(step_rows);
        for (l, w) in weights.iter().enumerate() {
            let raw = rng.bf16(3 * n_max * p, -2.0, 2.0);
            let planes = Rows {
                z: upload(gpu, &rng.bf16(n_max * p, -2.0, 2.0)),
                b: upload(gpu, &rng.bf16(n_max * h, -2.0, 2.0)),
                delta: upload(gpu, &rng.bf16(n_max * h, -2.0, 2.0)),
                f: upload(gpu, &rng.bf16(n_max * p, -2.0, 2.0)),
            };
            let mut raws = Vec::new();
            for (tape, free) in [(&ref_tape, false), (&cand_tape, false), (&ref_tape, true)] {
                let dst = if armed && !free {
                    [&tape.q_raw, &tape.k_raw, &tape.v_raw]
                } else {
                    [&raw_free[0], &raw_free[1], &raw_free[2]]
                };
                for (i, d) in dst.iter().enumerate() {
                    fill(gpu, d, &raw[i * n_max * p..(i + 1) * n_max * p]);
                }
                raws.push(dst);
            }
            let slab = s.slab_layer(l);
            // Reference: one RdaOp per lane over its rows and its slab views.
            let serial = |gpu: &mut Gpu, state: &GpuTensor, row0: usize, nr: usize| {
                let rows_of = |t: &GpuTensor, w: usize| t.sub_offset(row0 * w, nr * w);
                let views = slab_views(state, &slab, s);
                let raw_src = if armed { raws[0] } else { raws[2] };
                let raw = [
                    rows_of(raw_src[0], p),
                    rows_of(raw_src[1], p),
                    rows_of(raw_src[2], p),
                ];
                let lane_rows = Rows {
                    z: rows_of(&planes.z, p),
                    b: rows_of(&planes.b, h),
                    delta: rows_of(&planes.delta, h),
                    f: rows_of(&planes.f, p),
                };
                let tape = tape_rows(&ref_tape, row0, nr, s);
                let gated = rows_of(&ref_gated, p);
                execute_rda(
                    gpu,
                    &RdaOp {
                        geom: s.geom,
                        layer: w.layer(),
                        state: layer_state(&views, s),
                        x: x_of([&raw[0], &raw[1], &raw[2]], &lane_rows),
                        scratch: &ref_scratch,
                        gated: &gated,
                        rows: nr,
                        tape: armed.then_some(&tape),
                    },
                )
                .expect("reference RdaOp");
            };
            for lane in 0..lanes {
                let (row0, nr) = (r0[lane], step_rows[lane]);
                serial(gpu, &ref_slabs[lane], row0, nr);
                if !armed {
                    // The next lane reuses the scratch planes: keep this lane's rows.
                    for (src, dst) in [
                        (&ref_scratch.q, &ref_tape.q),
                        (&ref_scratch.k, &ref_tape.k),
                        (&ref_scratch.vprime, &ref_tape.vprime),
                        (&ref_scratch.log_alpha, &ref_tape.log_alpha),
                    ] {
                        gpu.memcpy_dtod_at_ordered_async(
                            &dst.buf,
                            row0 * p * 4,
                            &src.buf,
                            0,
                            nr * p * 4,
                        )
                        .expect("copy");
                    }
                    gpu.memcpy_dtod_at_ordered_async(
                        &ref_tape.beta.buf,
                        row0 * h * 4,
                        &ref_scratch.beta.buf,
                        0,
                        nr * h * 4,
                    )
                    .expect("copy");
                }
            }
            // Candidate: one RdaLanesOp over the packed rows.
            let lane_list: Vec<_> = (0..lanes)
                .map(|i| RecLane {
                    src: if out_of_place {
                        &cand_src[i]
                    } else {
                        &cand_dst[i]
                    },
                    dst: &cand_dst[i],
                    row0: r0[i],
                    rows: step_rows[i],
                })
                .collect();
            let raw_src = if armed { raws[1] } else { raws[2] };
            execute_rda_lanes(
                gpu,
                &RdaLanesOp {
                    geom: s.geom,
                    layer: w.layer(),
                    slab,
                    lanes: &lane_list,
                    x: x_of(raw_src, &planes),
                    scratch: &cand_scratch,
                    gated: &cand_gated,
                    rows: n,
                    tape: armed.then_some(&cand_tape),
                },
            )
            .expect("candidate RdaLanesOp");
            let at = format!("{label} step {step} layer {l}");
            rep.check(
                &format!("{at} gated"),
                diff(gpu, &ref_gated, &cand_gated, n * p),
            );
            let cand_planes = if armed {
                [
                    &cand_tape.q,
                    &cand_tape.k,
                    &cand_tape.vprime,
                    &cand_tape.log_alpha,
                ]
            } else {
                [
                    &cand_scratch.q,
                    &cand_scratch.k,
                    &cand_scratch.vprime,
                    &cand_scratch.log_alpha,
                ]
            };
            let ref_planes = [
                &ref_tape.q,
                &ref_tape.k,
                &ref_tape.vprime,
                &ref_tape.log_alpha,
            ];
            for (name, (a, b)) in ["q", "k", "vprime", "log_alpha"]
                .iter()
                .zip(ref_planes.iter().zip(cand_planes))
            {
                rep.check(&format!("{at} {name}"), diff(gpu, a, b, n * p));
            }
            let cand_beta = if armed {
                &cand_tape.beta
            } else {
                &cand_scratch.beta
            };
            rep.check(
                &format!("{at} beta"),
                diff(gpu, &ref_tape.beta, cand_beta, n * h),
            );
            let written = if out_of_place {
                (l + 1) * s.layer_elems()
            } else {
                s.slab_elems()
            };
            let tail = s.slab_elems() - written;
            for lane in 0..lanes {
                let mismatches = diff(gpu, &ref_slabs[lane], &cand_dst[lane], written);
                rep.check(&format!("{at} lane {lane} slab"), mismatches);
                if tail != 0 {
                    // The destination started with the next lane's initial slab.
                    let initial = &init[(lane + 1) % lanes][written..];
                    let untouched = cand_dst[lane].sub_offset(written, tail);
                    let stray = bits(gpu, &untouched, tail)
                        .iter()
                        .zip(initial)
                        .filter(|(got, expected)| **got != expected.to_bits())
                        .count();
                    rep.check(&format!("{at} lane {lane} untouched layers"), stray);
                    println!("{at} lane {lane}: written diff={mismatches}, untouched diff={stray}");
                }
            }
            if out_of_place && step == 0 && l == 0 {
                let nr = step_rows[0];
                assert!(nr < n, "scan control row range");
                let shifted = upload(gpu, &init[0]);
                let probe = upload(gpu, &init[0]);
                let active = probe.sub_offset(0, s.layer_elems());
                let poison = vec![f32::NAN; nr * p];
                for (row0, expected) in [(0, &ref_slabs[0]), (1, &shifted)] {
                    if row0 == 1 {
                        // Only now may the shifted reference overwrite the row-0 gated output.
                        serial(gpu, &shifted, row0, nr);
                        fill(gpu, &probe, &init[0]);
                    }
                    // A read from dst instead of src must not reproduce the serial state.
                    fill(gpu, &active, &init[1][..s.layer_elems()]);
                    let gated = cand_gated.sub_offset(row0 * p, nr * p);
                    fill(gpu, &gated, &poison);
                    let lane = [RecLane {
                        src: &cand_src[0],
                        dst: &probe,
                        row0,
                        rows: nr,
                    }];
                    execute_rda_lanes(
                        gpu,
                        &RdaLanesOp {
                            geom: s.geom,
                            layer: w.layer(),
                            slab,
                            lanes: &lane,
                            x: x_of(raw_src, &planes),
                            scratch: &cand_scratch,
                            gated: &cand_gated,
                            rows: n,
                            tape: armed.then_some(&cand_tape),
                        },
                    )
                    .expect("one-lane scan control");
                    let slab_diff = diff(gpu, expected, &probe, s.slab_elems());
                    let expected_gated = ref_gated.sub_offset(row0 * p, nr * p);
                    let gated_diff = diff(gpu, &expected_gated, &gated, nr * p);
                    let end = row0 + nr;
                    println!("{label} serial [{row0},{end}): slab diff={slab_diff}, gated diff={gated_diff}");
                    rep.check("control slab", slab_diff);
                    rep.check("control gated", gated_diff);
                }
                let words = diff(gpu, &ref_slabs[0], &probe, s.slab_elems());
                println!("{label} shifted vs unshifted: {words} words differ");
                if words == 0 {
                    rep.fails += 1;
                    println!("FAIL {label} control row0 + 1: not detected");
                }
                gpu.free_tensor(probe).expect("free");
                gpu.free_tensor(shifted).expect("free");
            }
            for t in [planes.z, planes.b, planes.delta, planes.f] {
                gpu.free_tensor(t).expect("free");
            }
        }
    }
    if out_of_place {
        for lane in 0..lanes {
            let mut changed = 0;
            for (got, original) in bits(gpu, &cand_src[lane], s.slab_elems())
                .iter()
                .zip(&init[lane])
            {
                if *got != original.to_bits() {
                    changed += 1;
                }
            }
            rep.check(&format!("{label} lane {lane} source intact"), changed);
        }
    }
    println!("{label}: {} layer-steps checked", rows.len() * s.layers);
}

/// The one-lane rollback before HIPF-942: restore, then per layer the
/// recurrence over the kept rows in place and the two pitched history copies.
#[allow(clippy::too_many_arguments)]
fn rollback_reference(
    gpu: &mut Gpu,
    s: &Shape,
    tapes: &[RdaTape],
    tape_bufs: &[GpuTensor],
    m: usize,
    live: &GpuTensor,
    snap: &GpuTensor,
    row0: usize,
    keep: usize,
    discard: &GpuTensor,
) {
    let (p, h, kd) = (s.p(), s.geom.n_heads, s.geom.head_dim);
    gpu.memcpy_dtod_at_ordered_async(&live.buf, 0, &snap.buf, 0, s.slab_elems() * 4)
        .expect("restore");
    let hist = s.geom.conv_kernel - 1;
    let row = p * 4;
    let mk = keep.min(hist);
    for (l, tape) in tapes.iter().enumerate() {
        let slab = s.slab_layer(l);
        let t = tape_rows(tape, row0, keep, s);
        let state = live.sub_offset(slab.state / 4, s.geom.state_elems());
        let mut strides = GatedDeltaStrides::contiguous(h, 1, kd, kd, DecayAxis::PerKeyChannel);
        strides.state_slot = s.geom.state_elems();
        execute_gated_delta(
            gpu,
            &GatedDeltaOp {
                query: &t.q,
                key: &t.k,
                value: &t.vprime,
                log_decay: &t.log_alpha,
                beta: &t.beta,
                state: &state,
                output: discard,
                slot_idx: None,
                n_dev: None,
                n_tokens: keep,
                n_heads: h,
                qk_group: 1,
                key_dim: kd,
                value_dim: kd,
                decay_axis: DecayAxis::PerKeyChannel,
                round_output_bf16: s.geom.round_bf16,
                slot: 0,
                strides,
                chunk_scratch: None,
            },
        )
        .expect("reference recurrence");
        let pitch = slab.hist_k - slab.hist_q;
        if keep < hist {
            gpu.memcpy_dtod_2d_at_ordered_async(
                &live.buf,
                slab.hist_q,
                pitch,
                &snap.buf,
                slab.hist_q + keep * row,
                pitch,
                (hist - keep) * row,
                3,
            )
            .expect("old rows");
        }
        gpu.memcpy_dtod_2d_at_ordered_async(
            &live.buf,
            slab.hist_q + (hist - mk) * row,
            pitch,
            &tape_bufs[l].buf,
            (row0 + keep - mk) * row,
            m * row,
            mk * row,
            3,
        )
        .expect("raw rows");
    }
}

struct RollbackRig {
    tape_bufs: Vec<GpuTensor>,
    snaps: Vec<GpuTensor>,
    snap_init: Vec<Vec<u32>>,
    m: usize,
}

impl RollbackRig {
    fn new(gpu: &mut Gpu, rng: &mut Rng, s: &Shape, lanes: usize, m: usize) -> Self {
        let p = s.p();
        let tape_bufs: Vec<_> = (0..s.layers)
            .map(|_| {
                let mut v = rng.bf16(3 * m * p, -2.0, 2.0); // q_raw, k_raw, v_raw
                v.extend(rng.bf16(3 * m * p, -0.2, 0.2)); // q, k, vprime
                v.extend(rng.bf16(m * p, -1.0, -0.01)); // log_alpha
                v.extend(rng.bf16(m * s.geom.n_heads, 0.0, 1.0)); // beta
                upload(gpu, &v)
            })
            .collect();
        let snaps: Vec<_> = (0..lanes)
            .map(|_| upload(gpu, &s.slab_values(rng)))
            .collect();
        let snap_init = snaps.iter().map(|t| bits(gpu, t, s.slab_elems())).collect();
        Self {
            tape_bufs,
            snaps,
            snap_init,
            m,
        }
    }
    fn tapes(&self, s: &Shape) -> Vec<RdaTape> {
        self.tape_bufs
            .iter()
            .map(|t| tape_of(t, self.m, s))
            .collect()
    }
}

fn rollback_op<'a>(
    s: &Shape,
    layers: &'a [RdaRollbackLayer<'a>],
    lanes: &'a [RecLane<'a>],
    rows: usize,
) -> RdaRollbackOp<'a> {
    RdaRollbackOp {
        geom: s.geom,
        layers,
        lanes,
        rows,
    }
}

fn rollback_case(gpu: &mut Gpu, rng: &mut Rng, s: &Shape, rows: &[usize], rep: &mut Report) {
    let lanes = rows.len();
    let n: usize = rows.iter().sum();
    let r0 = row0s(rows);
    let rig = RollbackRig::new(gpu, rng, s, lanes, n);
    let tapes = rig.tapes(s);
    let layers: Vec<_> = tapes
        .iter()
        .enumerate()
        .map(|(l, tape)| RdaRollbackLayer {
            tape,
            slab: s.slab_layer(l),
        })
        .collect();
    let ref_live: Vec<_> = (0..lanes)
        .map(|_| upload(gpu, &vec![0.0; s.slab_elems()]))
        .collect();
    let cand_live: Vec<_> = (0..lanes)
        .map(|_| upload(gpu, &vec![0.0; s.slab_elems()]))
        .collect();
    let probe = upload(gpu, &vec![0.0; s.slab_elems()]);
    let discard = upload(gpu, &vec![0.0; n * s.p()]);
    let rounds = *rows.iter().max().unwrap();
    let label = format!("rollback lanes {lanes} layers {} rows {rows:?}", s.layers);
    for t in 0..rounds {
        let keep: Vec<usize> = (0..lanes).map(|i| 1 + (t + i) % rows[i]).collect();
        // The live slabs hold the advanced verify state: fresh garbage each round.
        for lane in 0..lanes {
            let garbage = s.slab_values(rng);
            fill(gpu, &ref_live[lane], &garbage);
            fill(gpu, &cand_live[lane], &garbage);
            rollback_reference(
                gpu,
                s,
                &tapes,
                &rig.tape_bufs,
                n,
                &ref_live[lane],
                &rig.snaps[lane],
                r0[lane],
                keep[lane],
                &discard,
            );
        }
        let lane_list: Vec<_> = (0..lanes)
            .map(|i| RecLane {
                src: &rig.snaps[i],
                dst: &cand_live[i],
                row0: r0[i],
                rows: keep[i],
            })
            .collect();
        execute_rda_rollback(gpu, &rollback_op(s, &layers, &lane_list, n))
            .expect("candidate rollback");
        for lane in 0..lanes {
            rep.check(
                &format!("{label} round {t} lane {lane} keep {}", keep[lane]),
                diff(gpu, &ref_live[lane], &cand_live[lane], s.slab_elems()),
            );
        }
        // Negative controls on lane 0: one keep longer, one row late.
        if t == 0 {
            let controls = [("keep + 1", 0, 1), ("row0 + 1", 1, 0)];
            for (name, d_row0, d_keep) in controls {
                if r0[0] + d_row0 + keep[0] + d_keep > n {
                    continue;
                }
                let lane = [RecLane {
                    src: &rig.snaps[0],
                    dst: &probe,
                    row0: r0[0] + d_row0,
                    rows: keep[0] + d_keep,
                }];
                execute_rda_rollback(gpu, &rollback_op(s, &layers, &lane, n)).expect("control");
                let words = diff(gpu, &ref_live[0], &probe, s.slab_elems());
                if words == 0 {
                    rep.fails += 1;
                    println!("FAIL {label} control {name}: not detected");
                } else {
                    println!("{label} control {name}: detected ({words} words)");
                }
            }
        }
    }
    for lane in 0..lanes {
        let now = bits(gpu, &rig.snaps[lane], s.slab_elems());
        let changed = now
            .iter()
            .zip(&rig.snap_init[lane])
            .filter(|(a, b)| a != b)
            .count();
        rep.check(&format!("{label} lane {lane} snapshot unchanged"), changed);
    }
    println!("{label}: {rounds} rounds checked");
}

fn time_us(gpu: &mut Gpu, iters: usize, mut f: impl FnMut(&mut Gpu)) -> f64 {
    f(gpu);
    gpu.hip.device_synchronize().expect("sync");
    let t = Instant::now();
    for _ in 0..iters {
        f(gpu);
    }
    gpu.hip.device_synchronize().expect("sync");
    t.elapsed().as_secs_f64() * 1e6 / iters as f64
}

fn timing(gpu: &mut Gpu, rng: &mut Rng) {
    let s = Shape {
        geom: RdaGeometry::raon(),
        layers: 18,
    };
    let (p, iters) = (s.p(), 20);
    println!(
        "timing: Raon geometry (40 heads x 128, K 4), {} RDA layers, {iters} iterations",
        s.layers
    );
    println!("rollback | lanes | rows | keep | one-lane (restore + per layer) us | lanes step us | lanes step + restore us");
    for lanes in [1usize, 2, 4, 8, 16] {
        for (rows, keep) in [(16usize, 8usize), (8, 2)] {
            let n = lanes * rows;
            let rig = RollbackRig::new(gpu, rng, &s, lanes, n);
            let tapes = rig.tapes(&s);
            let layers: Vec<_> = tapes
                .iter()
                .enumerate()
                .map(|(l, tape)| RdaRollbackLayer {
                    tape,
                    slab: s.slab_layer(l),
                })
                .collect();
            let live: Vec<_> = (0..lanes)
                .map(|_| upload(gpu, &vec![0.0; s.slab_elems()]))
                .collect();
            let discard = upload(gpu, &vec![0.0; n * p]);
            let old = time_us(gpu, iters, |g| {
                for i in 0..lanes {
                    rollback_reference(
                        g,
                        &s,
                        &tapes,
                        &rig.tape_bufs,
                        n,
                        &live[i],
                        &rig.snaps[i],
                        i * rows,
                        keep,
                        &discard,
                    );
                }
            });
            let lane_list: Vec<_> = (0..lanes)
                .map(|i| RecLane {
                    src: &rig.snaps[i],
                    dst: &live[i],
                    row0: i * rows,
                    rows: keep,
                })
                .collect();
            let op = rollback_op(&s, &layers, &lane_list, n);
            let new = time_us(gpu, iters, |g| {
                execute_rda_rollback(g, &op).expect("rollback")
            });
            let restored = time_us(gpu, iters, |g| {
                for i in 0..lanes {
                    g.memcpy_dtod_at_ordered_async(
                        &live[i].buf,
                        0,
                        &rig.snaps[i].buf,
                        0,
                        s.slab_elems() * 4,
                    )
                    .expect("restore");
                }
                execute_rda_rollback(g, &op).expect("rollback");
            });
            println!("rollback | {lanes} | {rows} | {keep} | {old:.1} | {new:.1} | {restored:.1}");
            drop(op);
            drop(lane_list);
            for t in live
                .into_iter()
                .chain([discard])
                .chain(rig.tape_bufs)
                .chain(rig.snaps)
            {
                gpu.free_tensor(t).expect("free");
            }
        }
    }
    println!("scan (one layer) | lanes | rows per lane | per-lane RdaOp us | RdaLanesOp us");
    let w = Weights::new(gpu, rng, &s);
    let one = Shape {
        geom: s.geom,
        layers: 1,
    };
    let slab = one.slab_layer(0);
    for lanes in [1usize, 2, 4, 8, 16] {
        for rows in [1usize, 4, 16] {
            let n = lanes * rows;
            let slabs: Vec<_> = (0..lanes)
                .map(|_| upload(gpu, &one.slab_values(rng)))
                .collect();
            let scratch = RdaScratch::new(gpu, &s.geom, n).expect("scratch");
            let raw: Vec<_> = (0..3)
                .map(|_| upload(gpu, &rng.bf16(n * p, -2.0, 2.0)))
                .collect();
            let planes = Rows {
                z: upload(gpu, &rng.bf16(n * p, -2.0, 2.0)),
                b: upload(gpu, &rng.bf16(n * s.geom.n_heads, -2.0, 2.0)),
                delta: upload(gpu, &rng.bf16(n * s.geom.n_heads, -2.0, 2.0)),
                f: upload(gpu, &rng.bf16(n * p, -2.0, 2.0)),
            };
            let gated = upload(gpu, &vec![0.0; n * p]);
            let h = s.geom.n_heads;
            let views: Vec<_> = slabs.iter().map(|t| slab_views(t, &slab, &one)).collect();
            let per_lane: Vec<_> = (0..lanes)
                .map(|i| {
                    let rows_of = |t: &GpuTensor, wd: usize| t.sub_offset(i * rows * wd, rows * wd);
                    (
                        [
                            rows_of(&raw[0], p),
                            rows_of(&raw[1], p),
                            rows_of(&raw[2], p),
                        ],
                        Rows {
                            z: rows_of(&planes.z, p),
                            b: rows_of(&planes.b, h),
                            delta: rows_of(&planes.delta, h),
                            f: rows_of(&planes.f, p),
                        },
                        rows_of(&gated, p),
                    )
                })
                .collect();
            let old = time_us(gpu, iters, |g| {
                for (i, (r, x, gt)) in per_lane.iter().enumerate() {
                    execute_rda(
                        g,
                        &RdaOp {
                            geom: s.geom,
                            layer: w.layer(),
                            state: layer_state(&views[i], &one),
                            x: x_of([&r[0], &r[1], &r[2]], x),
                            scratch: &scratch,
                            gated: gt,
                            rows,
                            tape: None,
                        },
                    )
                    .expect("RdaOp");
                }
            });
            let lane_list: Vec<_> = (0..lanes)
                .map(|i| RecLane {
                    src: &slabs[i],
                    dst: &slabs[i],
                    row0: i * rows,
                    rows,
                })
                .collect();
            let new = time_us(gpu, iters, |g| {
                execute_rda_lanes(
                    g,
                    &RdaLanesOp {
                        geom: s.geom,
                        layer: w.layer(),
                        slab,
                        lanes: &lane_list,
                        x: x_of([&raw[0], &raw[1], &raw[2]], &planes),
                        scratch: &scratch,
                        gated: &gated,
                        rows: n,
                        tape: None,
                    },
                )
                .expect("RdaLanesOp");
            });
            println!("scan | {lanes} | {rows} | {old:.1} | {new:.1}");
        }
    }
}

/// HIPF-1914 (HIPF-1644 S1): the refusal branch used to return after the
/// oracle's own `rda_lanes_supported` check, so neither execute wrapper's
/// arch gate ran on hardware and a wrapper that dropped the
/// `validate_for_gpu -> validate_for_arch` link (mutants M7/M8 of the
/// HIPF-1644 review) survived every gate. This probe calls both wrappers
/// once on small, geometrically valid ops and asserts the typed
/// `lanes_wave32_only` refusal, pinning the link on the real device before
/// the oracle reports REFUSED.
fn refusal_probe(gpu: &mut Gpu) -> Result<(), String> {
    let mut rng = Rng(0x5245_4655_5345_44u64);
    let s = Shape {
        geom: RdaGeometry {
            n_heads: 4,
            ..RdaGeometry::raon()
        },
        layers: 1,
    };
    let (p, h) = (s.p(), s.geom.n_heads);
    let rows = 2usize;
    // Scan op: one in-place lane over both rows of one slab.
    let slab = upload(gpu, &s.slab_values(&mut rng));
    let weights = Weights::new(gpu, &mut rng, &s);
    let scratch = RdaScratch::new(gpu, &s.geom, rows).map_err(|e| format!("scratch: {e}"))?;
    let planes = Rows {
        z: upload(gpu, &rng.bf16(rows * p, -2.0, 2.0)),
        b: upload(gpu, &rng.bf16(rows * h, -2.0, 2.0)),
        delta: upload(gpu, &rng.bf16(rows * h, -2.0, 2.0)),
        f: upload(gpu, &rng.bf16(rows * p, -2.0, 2.0)),
    };
    let raws = [
        upload(gpu, &rng.bf16(rows * p, -2.0, 2.0)),
        upload(gpu, &rng.bf16(rows * p, -2.0, 2.0)),
        upload(gpu, &rng.bf16(rows * p, -2.0, 2.0)),
    ];
    let gated = upload(gpu, &vec![0.0; rows * p]);
    let lanes = [RecLane {
        src: &slab,
        dst: &slab,
        row0: 0,
        rows,
    }];
    let lanes_op = RdaLanesOp {
        geom: s.geom,
        layer: weights.layer(),
        slab: s.slab_layer(0),
        lanes: &lanes,
        x: x_of([&raws[0], &raws[1], &raws[2]], &planes),
        scratch: &scratch,
        gated: &gated,
        rows,
        tape: None,
    };
    // Rollback op: one layer, one lane from a snapshot slab into a live slab.
    let snap = upload(gpu, &s.slab_values(&mut rng));
    let live = upload(gpu, &vec![0.0; s.slab_elems()]);
    let tape_buf = upload(gpu, &vec![0.0; tape_elems(rows, &s)]);
    let tape = tape_of(&tape_buf, rows, &s);
    let layers = [RdaRollbackLayer {
        tape: &tape,
        slab: s.slab_layer(0),
    }];
    let rlanes = [RecLane {
        src: &snap,
        dst: &live,
        row0: 0,
        rows,
    }];
    let rollback_op = RdaRollbackOp {
        geom: s.geom,
        layers: &layers,
        lanes: &rlanes,
        rows,
    };
    // Both ops are geometrically valid, so only the arch gate can refuse
    // them (the same argument as the CPU test
    // lanes_refuse_every_non_wave32_arch_before_any_launch).
    lanes_op
        .validate()
        .map_err(|e| format!("lanes op is not valid: {e}"))?;
    rollback_op
        .validate()
        .map_err(|e| format!("rollback op is not valid: {e}"))?;
    let typed = |what: &str, r: Result<(), DispatchError>| match r {
        Err(DispatchError::UnsupportedVariant {
            family: "rda",
            variant: "lanes_wave32_only",
            ..
        }) => Ok(()),
        other => Err(format!(
            "{what}: expected the typed lanes_wave32_only refusal, got {other:?}"
        )),
    };
    // A refused wrapper must not launch: the slabs and the output stay as uploaded.
    let written = [&slab, &gated, &live];
    let before: Vec<_> = written.iter().map(|t| bits(gpu, t, t.numel())).collect();
    typed("execute_rda_lanes", execute_rda_lanes(gpu, &lanes_op))?;
    typed(
        "execute_rda_rollback",
        execute_rda_rollback(gpu, &rollback_op),
    )?;
    let after: Vec<_> = written.iter().map(|t| bits(gpu, t, t.numel())).collect();
    if before != after {
        return Err(
            "a refused wrapper wrote device memory: it launched before the arch gate".into(),
        );
    }
    Ok(())
}

fn main() {
    let mut seed = 0x6b32_7264_615f_6c6eu64;
    let mut time = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--time" => time = true,
            "--seed" => seed = args.next().expect("--seed value").parse().expect("seed"),
            other => panic!("unknown argument {other}"),
        }
    }
    let mut gpu = Gpu::init().expect("Gpu::init");
    println!("rda_lanes_oracle on {} (seed {seed})", gpu.arch);
    if !rda_lanes_supported(&gpu.arch_caps) {
        // The lane steps refuse this arch before any launch (HIPF-942); the
        // oracle reports the refusal instead of panicking on the first case.
        // The probe pins both execute wrappers' arch gate on this device
        // first (HIPF-1914, HIPF-1644 S1): each must return the typed
        // lanes_wave32_only refusal for a small valid op, so a wrapper that
        // skips validate_for_arch fails the run instead of passing silently.
        if let Err(e) = refusal_probe(&mut gpu) {
            println!("FAIL rda_lanes_oracle refusal probe: {e}");
            std::process::exit(1);
        }
        println!(
            "refusal probe: execute_rda_lanes and execute_rda_rollback both returned the typed lanes_wave32_only refusal"
        );
        println!(
            "REFUSED rda_lanes_oracle: no wave32 lane path on {}",
            gpu.arch
        );
        return;
    }
    let mut rng = Rng(seed);
    let mut rep = Report { fails: 0 };
    let raon = |layers| Shape {
        geom: RdaGeometry::raon(),
        layers,
    };
    let small = |layers| Shape {
        geom: RdaGeometry {
            n_heads: 4,
            ..RdaGeometry::raon()
        },
        layers,
    };
    // Lane epochs: verify blocks, AR rows, a lane absent in between (rows 1).
    let mixed = vec![vec![16, 1, 5], vec![1, 1, 1], vec![3, 8, 2]];
    for armed in [true, false] {
        scan_case(&mut gpu, &mut rng, &raon(2), &mixed, armed, false, &mut rep);
    }
    let out_of_place = &mixed[..1];
    scan_case(
        &mut gpu,
        &mut rng,
        &raon(2),
        out_of_place,
        false,
        true,
        &mut rep,
    );
    // 17 lanes: two lane launches per step.
    let many: Vec<Vec<usize>> = (0..2)
        .map(|s| (0..17).map(|i| 1 + (i * 7 + s * 3) % 4).collect())
        .collect();
    scan_case(&mut gpu, &mut rng, &small(1), &many, true, false, &mut rep);
    // Raon's 18 RDA layers; then 26 layers x 17 lanes (split launches).
    rollback_case(&mut gpu, &mut rng, &raon(18), &[16, 1, 5, 8], &mut rep);
    let ragged: Vec<usize> = (0..17).map(|i| 1 + (i * 5) % 16).collect();
    rollback_case(&mut gpu, &mut rng, &small(26), &ragged, &mut rep);
    if time {
        timing(&mut gpu, &mut rng);
    }
    if rep.fails == 0 {
        println!("PASS rda_lanes_oracle");
    } else {
        println!("FAIL rda_lanes_oracle ({} checks)", rep.fails);
        std::process::exit(1);
    }
}
