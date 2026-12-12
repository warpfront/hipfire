// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Dispatch oracle of the GDN verify rollback over lanes (HIPF-942 K2,
//! `execute_gdn_rollback`) against the per-lane rollback it generalizes (Qwen4
//! `rollback_rows_retain` for one lane), on synthetic data of a Qwen4-scale GDN geometry (16 key heads,
//! 32 value heads, 128 x 128).
//!
//! Each lane owns, for each GDN layer: the captured recurrence input of its `rows` verify
//! rows (convolution output `[rows, qkv]`, then gate and beta `[rows, value_heads]`), a ring
//! of `rows + 2` state slots (the pre-verify state in slot `from`, the replay lands in slot
//! `1 + keep - 1`), a live convolution history `[3, qkv]` with its snapshot, and for Q8Ef a
//! live F16 residual plane with its entry mirror. Two worlds start with the same bytes.
//!
//! * reference (world A), lane by lane as Qwen4 does it: Q8Ef restores the entry residuals
//!   (`copy_regions`) and runs `gated_delta_rollback_layers_ef` (one launch per layer); F32
//!   and Q8 run `gated_delta_rollback_layers` (one launch over the layers). Then the history
//!   repair: `copy_regions` from the snapshot, `copy_regions_bf16` from the kept rows.
//! * candidate (world B): ONE `execute_gdn_rollback` over every lane.
//!
//! Round `t` gives lane `i` `keep = 1 + (t + i) % rows_i` (every keep in `1..=rows`, mixed
//! across lanes), new recurrence inputs and a Q8 frame for each lane. Compared as bytes
//! after each round: the target slot of every ring, every residual plane and history; at the
//! end, every whole ring. Negative controls (a lane one keep longer, two lanes' tables
//! swapped) must differ. `--time`: the per-lane route against the step, lanes x format.
//!
//! `cargo run --release -p hipfire-dispatch --features test-utils --example gdn_rollback_lanes_oracle --
//!    [--time] [--seed U64]`
//!
//! Exit 0 = PASS, 1 = a mismatch or an undetected control.

use hipfire_dispatch::pipeline::gdn_rollback::{
    execute_gdn_rollback, GdnRollbackLane, GdnRollbackOp,
};
use rdna_compute::tensor_ops::{
    copy_regions, copy_regions_bf16, gated_delta_rollback_layers, gated_delta_rollback_layers_ef,
    CopyRegion, GatedDeltaRollbackEf, GatedDeltaRollbackEfLayer, GatedDeltaRollbackLane,
    GatedDeltaRollbackLayers, GdnStateFormat,
};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::time::Instant;

const NK: usize = 16;
const NV: usize = 32;
const HD: usize = 128;
const QKV: usize = 2 * NK * HD + NV * HD;
const VALUE: usize = NV * HD;
/// Convolution history rows (K = 4).
const HIST: usize = 3;
/// The ring slot the replay starts at: the last kept row lands in `TO + keep - 1`.
const TO: usize = 1;
const MAX_ROWS: usize = 8;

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
    fn f32s(&mut self, n: usize, lo: f32, hi: f32) -> Vec<u8> {
        (0..n)
            .flat_map(|_| self.range(lo, hi).to_le_bytes())
            .collect()
    }
}

/// Bytes of one ring slot.
fn slot_bytes(format: GdnStateFormat) -> usize {
    format.storage().state_bytes(NV, HD, HD)
}

/// One random state slot: small F32 values, or Q8 codes with their row scales.
fn slot_values(rng: &mut Rng, format: GdnStateFormat) -> Vec<u8> {
    match format.storage() {
        GdnStateFormat::F32 => rng.f32s(NV * HD * HD, -0.1, 0.1),
        _ => {
            let mut v: Vec<u8> = (0..NV * HD * HD)
                .map(|_| ((rng.next() % 255) as i32 - 127) as i8 as u8)
                .collect();
            v.extend(rng.f32s(NV * HD, 1e-3, 5e-3));
            v
        }
    }
}

/// A random F16 residual plane of small values.
fn residual_values(rng: &mut Rng) -> Vec<u8> {
    (0..NV * HD * HD)
        .flat_map(|_| {
            let r = rng.next();
            let bits = ((r & 1) << 15) | (((r >> 1) % 10 + 1) << 10) | ((r >> 8) & 0x3FF);
            (bits as u16).to_le_bytes()
        })
        .collect()
}

/// The recurrence input of `rows` verify rows.
fn recurrence_values(rng: &mut Rng, rows: usize) -> Vec<u8> {
    let mut v = rng.f32s(rows * QKV, -1.0, 1.0);
    v.extend(rng.f32s(rows * NV, -3.0, -0.01));
    v.extend(rng.f32s(rows * NV, 0.02, 0.98));
    v
}

fn upload(gpu: &Gpu, bytes: &[u8]) -> GpuTensor {
    gpu.upload_raw(bytes, &[bytes.len()]).expect("upload")
}

/// `bytes` as a `dtype` tensor: the per-lane launchers check the dtypes Qwen4 allocates
/// (F32 recurrence input, the state format's ring dtype, F16 residual planes).
fn upload_as(gpu: &Gpu, bytes: &[u8], dtype: DType) -> GpuTensor {
    let mut t = upload(gpu, bytes);
    t.shape = vec![bytes.len() / dtype.size()];
    t.dtype = dtype;
    t
}

fn fill(gpu: &Gpu, t: &GpuTensor, bytes: &[u8]) {
    assert_eq!(t.byte_size(), bytes.len());
    gpu.bind_thread().expect("bind");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod");
}

fn bytes(gpu: &Gpu, t: &GpuTensor) -> Vec<u8> {
    gpu.hip.device_synchronize().expect("sync");
    gpu.download_raw_bytes(t).expect("dtoh")
}

/// Bytes that differ between `a` and `b`.
fn diff(gpu: &Gpu, a: &GpuTensor, b: &GpuTensor) -> usize {
    let (a, b) = (bytes(gpu, a), bytes(gpu, b));
    assert_eq!(a.len(), b.len());
    a.iter().zip(&b).filter(|(x, y)| x != y).count()
}

/// One GDN layer of one lane.
struct Layer {
    recurrence: GpuTensor,
    ring: GpuTensor,
    history: GpuTensor,
    history_saved: GpuTensor,
    residual: Option<(GpuTensor, GpuTensor)>,
}

/// One lane: its layers and device tables.
struct Lane {
    layers: Vec<Layer>,
    table: GpuTensor,
    residuals: Option<GpuTensor>,
    rows: usize,
    from: usize,
}

/// Lanes with the same bytes in each world: `worlds[w][lane]`. `fresh` false fills every ring
/// slot with one random slot (timing only).
fn build(
    gpu: &Gpu,
    rng: &mut Rng,
    format: GdnStateFormat,
    layers: usize,
    rows: &[usize],
    worlds: usize,
    fresh: bool,
) -> Vec<Vec<Lane>> {
    let slot = slot_bytes(format);
    let shared = (!fresh).then(|| slot_values(rng, format));
    let mut out: Vec<Vec<Lane>> = (0..worlds).map(|_| Vec::new()).collect();
    for (i, &r) in rows.iter().enumerate() {
        // The pre-verify state below or above the replay's target slots.
        let from = if i % 2 == 0 { 0 } else { r + 1 };
        let init: Vec<_> = (0..layers)
            .map(|_| {
                let ring: Vec<u8> = match &shared {
                    Some(s) => s.repeat(r + 2),
                    None => (0..r + 2).flat_map(|_| slot_values(rng, format)).collect(),
                };
                let history = rng.f32s(HIST * QKV, -1.0, 1.0);
                let saved = rng.f32s(HIST * QKV, -1.0, 1.0);
                let residual = format
                    .has_residual()
                    .then(|| (residual_values(rng), residual_values(rng)));
                (recurrence_values(rng, r), ring, history, saved, residual)
            })
            .collect();
        for world in out.iter_mut() {
            let layers: Vec<Layer> = init
                .iter()
                .map(|(rec, ring, history, saved, residual)| Layer {
                    recurrence: upload_as(gpu, rec, DType::F32),
                    ring: upload_as(gpu, ring, format.dtype()),
                    history: upload(gpu, history),
                    history_saved: upload(gpu, saved),
                    residual: residual.as_ref().map(|(live, entry)| {
                        (
                            upload_as(gpu, live, DType::F16),
                            upload_as(gpu, entry, DType::F16),
                        )
                    }),
                })
                .collect();
            assert_eq!(layers[0].ring.byte_size(), (r + 2) * slot);
            let table: Vec<u8> = layers
                .iter()
                .flat_map(|l| [l.recurrence.buf.as_ptr() as u64, l.ring.buf.as_ptr() as u64])
                .flat_map(u64::to_le_bytes)
                .collect();
            let residuals = format.has_residual().then(|| {
                let t: Vec<u8> = layers
                    .iter()
                    .flat_map(|l| {
                        (l.residual.as_ref().unwrap().0.buf.as_ptr() as u64).to_le_bytes()
                    })
                    .collect();
                upload(gpu, &t)
            });
            world.push(Lane {
                table: upload(gpu, &table),
                residuals,
                layers,
                rows: r,
                from,
            });
        }
    }
    out
}

/// The region copies of one lane's rollback: the entry residuals (Q8Ef), then the history
/// slots the kept rows do not replace (from the snapshot); and the BF16-rounded history
/// slots the kept rows replace (from the kept convolution-output rows).
fn lane_copies(lane: &Lane, keep: usize) -> (Vec<CopyRegion<'_>>, Vec<CopyRegion<'_>>) {
    let row = QKV * 4;
    let (mut plain, mut rounded) = (Vec::new(), Vec::new());
    for l in &lane.layers {
        if let Some((live, entry)) = &l.residual {
            plain.push(CopyRegion {
                dst: &live.buf,
                dst_offset: 0,
                src: &entry.buf,
                src_offset: 0,
                bytes: live.byte_size(),
            });
        }
    }
    let kept = keep.min(HIST);
    for l in &lane.layers {
        for s in 0..HIST {
            let region = if s < HIST - kept {
                (&mut plain, &l.history_saved.buf, (s + kept) * row)
            } else {
                (&mut rounded, &l.recurrence.buf, (keep + s - HIST) * row)
            };
            region.0.push(CopyRegion {
                dst: &l.history.buf,
                dst_offset: s * row,
                src: region.1,
                src_offset: region.2,
                bytes: row,
            });
        }
    }
    (plain, rounded)
}

/// The per-lane route (world A): Qwen4's order, recurrence first.
fn reference(
    gpu: &mut Gpu,
    format: GdnStateFormat,
    lane: &Lane,
    keep: usize,
    position: usize,
    discard: &GpuTensor,
    copies: bool,
) {
    let (plain, rounded) = lane_copies(lane, keep);
    let restores = lane.layers.iter().filter(|l| l.residual.is_some()).count();
    if format.has_residual() {
        copy_regions(gpu, &plain[..restores]).expect("residual restore");
        let layers: Vec<GatedDeltaRollbackEfLayer<'_>> = lane
            .layers
            .iter()
            .map(|l| GatedDeltaRollbackEfLayer {
                recurrence: &l.recurrence,
                ring: &l.ring,
                residual: &l.residual.as_ref().unwrap().0,
            })
            .collect();
        gated_delta_rollback_layers_ef(
            gpu,
            &GatedDeltaRollbackEf {
                layers: &layers,
                discard,
                rows: lane.rows,
                keep,
                from: lane.from,
                to: TO,
                qkv_width: QKV,
                key_heads: NK,
                value_heads: NV,
                position,
            },
        )
        .expect("per-lane EF rollback");
    } else {
        gated_delta_rollback_layers(
            gpu,
            &GatedDeltaRollbackLayers {
                table: &lane.table,
                discard,
                format,
                layers: lane.layers.len(),
                rows: lane.rows,
                keep,
                from: lane.from,
                to: TO,
                qkv_width: QKV,
                key_heads: NK,
                value_heads: NV,
                position,
            },
        )
        .expect("per-lane rollback");
    }
    if copies {
        copy_regions(gpu, &plain[restores..]).expect("history copies");
        copy_regions_bf16(gpu, &rounded).expect("rounded history copies");
    }
}

/// The step (world B) over every lane. `copies` false keeps only the residual restores.
/// `swap` names a lane with lane 0's rows that trades its tables with lane 0 (control).
#[allow(clippy::too_many_arguments)]
fn candidate(
    gpu: &mut Gpu,
    format: GdnStateFormat,
    lanes: &[Lane],
    keeps: &[usize],
    positions: &[usize],
    discard: &GpuTensor,
    copies: bool,
    swap: Option<usize>,
) {
    let regions: Vec<_> = lanes
        .iter()
        .zip(keeps)
        .map(|(lane, &keep)| {
            let (mut plain, rounded) = lane_copies(lane, keep);
            if !copies {
                plain.truncate(lane.layers.iter().filter(|l| l.residual.is_some()).count());
            }
            (plain, if copies { rounded } else { Vec::new() })
        })
        .collect();
    let mut steps: Vec<GdnRollbackLane<'_>> = lanes
        .iter()
        .zip(&regions)
        .enumerate()
        .map(|(i, (lane, (plain, rounded)))| GdnRollbackLane {
            recurrence: GatedDeltaRollbackLane {
                table: &lane.table,
                residuals: lane.residuals.as_ref(),
                rows: lane.rows,
                keep: keeps[i],
                from: lane.from,
                to: TO,
                position: positions[i],
            },
            copies: plain,
            rounded,
        })
        .collect();
    if let Some(j) = swap {
        assert_eq!(
            lanes[0].rows, lanes[j].rows,
            "the swap control needs equal rings"
        );
        let (t0, r0) = (steps[0].recurrence.table, steps[0].recurrence.residuals);
        steps[0].recurrence.table = steps[j].recurrence.table;
        steps[0].recurrence.residuals = steps[j].recurrence.residuals;
        steps[j].recurrence.table = t0;
        steps[j].recurrence.residuals = r0;
    }
    execute_gdn_rollback(
        gpu,
        &GdnRollbackOp {
            lanes: &steps,
            discard,
            format,
            layers: lanes[0].layers.len(),
            qkv_width: QKV,
            key_heads: NK,
            value_heads: NV,
        },
    )
    .expect("lanes rollback");
}

struct Report {
    fails: usize,
}

impl Report {
    fn check(&mut self, what: &str, bytes: usize) {
        if bytes != 0 {
            self.fails += 1;
            println!("FAIL {what}: {bytes} bytes differ");
        }
    }
    fn detect(&mut self, what: &str, bytes: usize) {
        if bytes == 0 {
            self.fails += 1;
            println!("FAIL {what}: control NOT detected");
        } else {
            println!("{what}: detected ({bytes} bytes)");
        }
    }
}

/// Bytes that differ between the worlds: the target slot of each lane's ring for `keep`
/// (`None`: whole rings), every residual plane and every history.
fn world_diff(gpu: &Gpu, a: &[Lane], b: &[Lane], keeps: Option<&[usize]>, slot: usize) -> usize {
    let mut total = 0;
    for (i, (la, lb)) in a.iter().zip(b).enumerate() {
        for (x, y) in la.layers.iter().zip(&lb.layers) {
            total += match keeps {
                Some(k) => {
                    // `slot` is bytes; the views count elements of the ring's dtype.
                    let unit = x.ring.dtype.size();
                    let (at, n) = ((TO + k[i] - 1) * slot / unit, slot / unit);
                    diff(gpu, &x.ring.sub_offset(at, n), &y.ring.sub_offset(at, n))
                }
                None => diff(gpu, &x.ring, &y.ring),
            };
            total += diff(gpu, &x.history, &y.history);
            if let (Some((p, _)), Some((q, _))) = (&x.residual, &y.residual) {
                total += diff(gpu, p, q);
            }
        }
    }
    total
}

/// Copies every ring, history and live residual plane of world `a` onto world `b`.
fn sync_world(gpu: &mut Gpu, a: &[Lane], b: &[Lane]) {
    let mut regions = Vec::new();
    for (la, lb) in a.iter().zip(b) {
        for (x, y) in la.layers.iter().zip(&lb.layers) {
            let mut pairs = vec![(&x.ring, &y.ring), (&x.history, &y.history)];
            if let (Some((p, _)), Some((q, _))) = (&x.residual, &y.residual) {
                pairs.push((p, q));
            }
            regions.extend(pairs.into_iter().map(|(src, dst)| CopyRegion {
                dst: &dst.buf,
                dst_offset: 0,
                src: &src.buf,
                src_offset: 0,
                bytes: src.byte_size(),
            }));
        }
    }
    copy_regions(gpu, &regions).expect("world reset");
}

fn rollback_case(
    gpu: &mut Gpu,
    rng: &mut Rng,
    format: GdnStateFormat,
    layers: usize,
    rows: &[usize],
    rep: &mut Report,
) {
    let label = format!(
        "rollback {} lanes {} layers {layers} rows {rows:?}",
        format.name(),
        rows.len()
    );
    let worlds = build(gpu, rng, format, layers, rows, 2, true);
    let (a, b) = (&worlds[0], &worlds[1]);
    let slot = slot_bytes(format);
    let discard = gpu.zeros(&[MAX_ROWS * VALUE], DType::F32).expect("discard");
    let rounds = rows.iter().copied().max().unwrap();
    let (mut keeps, mut positions) = (Vec::new(), Vec::new());
    for t in 0..rounds {
        keeps = rows
            .iter()
            .enumerate()
            .map(|(i, &r)| 1 + (t + i) % r)
            .collect();
        positions = (0..rows.len())
            .map(|i| 1000 * (i + 1) + 37 * t + keeps[i] - 1)
            .collect();
        for (la, lb) in a.iter().zip(b) {
            let r = la.rows;
            for (x, y) in la.layers.iter().zip(&lb.layers) {
                let rec = recurrence_values(rng, r);
                fill(gpu, &x.recurrence, &rec);
                fill(gpu, &y.recurrence, &rec);
            }
        }
        let before = (t == 0).then(|| bytes(gpu, &a[0].layers[0].ring));
        for (i, lane) in a.iter().enumerate() {
            reference(gpu, format, lane, keeps[i], positions[i], &discard, true);
        }
        if let Some(before) = before {
            let after = bytes(gpu, &a[0].layers[0].ring);
            let moved = before.iter().zip(&after).filter(|(x, y)| x != y).count();
            if moved == 0 {
                rep.fails += 1;
                println!("FAIL {label}: the reference left the ring unchanged");
            }
        }
        candidate(gpu, format, b, &keeps, &positions, &discard, true, None);
        rep.check(
            &format!("{label} round {t} keeps {keeps:?}"),
            world_diff(gpu, a, b, Some(&keeps), slot),
        );
    }
    rep.check(
        &format!("{label} whole rings"),
        world_diff(gpu, a, b, None, slot),
    );
    // Controls on world B after the last round (A holds that round's result), the
    // recurrence alone (no history copies), B reset to A before each.
    let mut longer = keeps.clone();
    longer[0] = if longer[0] < rows[0] {
        longer[0] + 1
    } else {
        longer[0] - 1
    };
    candidate(gpu, format, b, &longer, &positions, &discard, false, None);
    rep.detect(
        &format!("{label} control lane 0 keep {} -> {}", keeps[0], longer[0]),
        world_diff(gpu, a, b, None, slot),
    );
    sync_world(gpu, a, b);
    rep.check(&format!("{label} reset"), world_diff(gpu, a, b, None, slot));
    let twin = (1..rows.len())
        .find(|&j| rows[j] == rows[0])
        .expect("a lane with lane 0's rows");
    candidate(
        gpu,
        format,
        b,
        &keeps,
        &positions,
        &discard,
        false,
        Some(twin),
    );
    rep.detect(
        &format!("{label} control tables of lanes 0 and {twin} swapped"),
        world_diff(gpu, a, b, None, slot),
    );
    println!("{label}: {rounds} rounds checked");
    for lane in worlds.into_iter().flatten() {
        for l in lane.layers {
            for t in [l.recurrence, l.ring, l.history, l.history_saved] {
                gpu.free_tensor(t).expect("free");
            }
            if let Some((p, q)) = l.residual {
                gpu.free_tensor(p).expect("free");
                gpu.free_tensor(q).expect("free");
            }
        }
        gpu.free_tensor(lane.table).expect("free");
        if let Some(t) = lane.residuals {
            gpu.free_tensor(t).expect("free");
        }
    }
    gpu.free_tensor(discard).expect("free");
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

/// gfx1151 timing of the recurrence (and the Q8Ef residual restore): 30 GDN
/// layers, rows 8, keep 4.
fn timing(gpu: &mut Gpu, rng: &mut Rng) {
    let (layers, rows, keep, iters) = (30, 8, 4, 10);
    println!("timing: GDN geometry ({NK} key heads, {NV} value heads, 128 x 128), {layers} layers, rows {rows}, keep {keep}, {iters} iterations");
    println!("rollback | format | lanes | per-lane route us | lanes step us");
    let discard = gpu.zeros(&[MAX_ROWS * VALUE], DType::F32).expect("discard");
    for format in [
        GdnStateFormat::F32,
        GdnStateFormat::Q8,
        GdnStateFormat::Q8Ef,
    ] {
        let mut world = build(gpu, rng, format, layers, &[rows; 16], 1, false);
        let lanes = world.pop().unwrap();
        for n in [1, 2, 4, 8, 16] {
            let set = &lanes[..n];
            let keeps = vec![keep; n];
            let positions: Vec<usize> = (0..n).map(|i| 1000 * (i + 1)).collect();
            let per_lane = time_us(gpu, iters, |gpu| {
                for (i, lane) in set.iter().enumerate() {
                    reference(gpu, format, lane, keep, positions[i], &discard, false);
                }
            });
            let step = time_us(gpu, iters, |gpu| {
                candidate(gpu, format, set, &keeps, &positions, &discard, false, None)
            });
            println!(
                "rollback | {} | {n} | {per_lane:.1} | {step:.1}",
                format.name()
            );
        }
        for lane in lanes {
            for l in lane.layers {
                for t in [l.recurrence, l.ring, l.history, l.history_saved] {
                    gpu.free_tensor(t).expect("free");
                }
                if let Some((p, q)) = l.residual {
                    gpu.free_tensor(p).expect("free");
                    gpu.free_tensor(q).expect("free");
                }
            }
            gpu.free_tensor(lane.table).expect("free");
            if let Some(t) = lane.residuals {
                gpu.free_tensor(t).expect("free");
            }
        }
    }
    gpu.free_tensor(discard).expect("free");
}

fn main() {
    let mut seed = 0x6764_6e5f_726f_6c6cu64;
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
    println!("gdn_rollback_lanes_oracle on {} (seed {seed})", gpu.arch);
    let mut rng = Rng(seed);
    let mut rep = Report { fails: 0 };
    // 30 GDN layers, 4 lanes; then 17 lanes (two launches), rows 2..=8.
    let ragged: Vec<usize> = (0..17).map(|i| 2 + (i * 3) % 7).collect();
    for format in [
        GdnStateFormat::F32,
        GdnStateFormat::Q8,
        GdnStateFormat::Q8Ef,
    ] {
        rollback_case(&mut gpu, &mut rng, format, 30, &[8, 3, 5, 8], &mut rep);
        rollback_case(&mut gpu, &mut rng, format, 2, &ragged, &mut rep);
    }
    if time {
        timing(&mut gpu, &mut rng);
    }
    if rep.fails == 0 {
        println!("PASS gdn_rollback_lanes_oracle");
    } else {
        println!("FAIL gdn_rollback_lanes_oracle ({} checks)", rep.fails);
        std::process::exit(1);
    }
}
