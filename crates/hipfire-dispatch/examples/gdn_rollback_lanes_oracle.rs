// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Dispatch oracle of the GDN verify rollback over lanes (HIPF-942 K2,
//! `execute_gdn_rollback`) against the per-lane rollback it generalizes (Qwen4
//! `rollback_rows_retain` for one lane), on synthetic data of a Qwen4-scale GDN geometry (16 key heads,
//! 32 value heads, 128 x 128).
//!
//! Each lane owns, for each GDN layer, captured recurrence inputs and captured convolution
//! inputs for its `rows` verify rows, a ring of `rows + 1` slots, a live convolution history
//! `[3, qkv]` with its snapshot, and for Q8Ef a live F16 residual plane with its entry mirror.
//! Two worlds start with the same bytes.
//!
//! * reference (world A), lane by lane as Qwen4 does it: Q8Ef restores the entry residuals
//!   (`copy_regions`) and runs `gated_delta_rollback_layers_ef` (one launch per layer); F32
//!   and Q8 run `gated_delta_rollback_layers` (one launch over the layers). Then it repairs
//!   convolution history from the snapshot and captured inputs.
//! * candidate (world B): ONE `execute_gdn_rollback` over every lane. Its pointer tables are
//!   scratch outputs; the probe poisons them with valid pointers from an equal-geometry lane.
//!
//! Round `t` gives lane `i` `keep = 1 + (t + i) % rows_i` (every keep in `1..=rows`, mixed
//! across lanes), new recurrence and convolution inputs, and a Q8 frame for each lane.
//! Compare bytes after each round: the target slot of every ring, every residual plane and
//! history; at the end, every whole ring. Negative controls (a lane one keep longer, two lanes'
//! swapped) must differ. `--time`: the per-lane route against the step, lanes x format.
//! Run with `HIPFIRE_NULL_STREAM_LEDGER=deny` to fail if grouped replay submits work to the
//! null stream.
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
    GatedDeltaRollbackLayer, GatedDeltaRollbackLayers, GdnStateFormat,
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
    inputs: GpuTensor,
    ring: GpuTensor,
    history: GpuTensor,
    history_saved: GpuTensor,
    residual: Option<(GpuTensor, GpuTensor)>,
}

/// One lane's typed layers and pointer tables. Grouped replay rewrites the tables from the layers.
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
        // The pre-verify state is in one capture half; replay writes the other half.
        let from = if i % 2 == 0 { r - 1 } else { r };
        let init: Vec<_> = (0..layers)
            .map(|_| {
                let ring: Vec<u8> = match &shared {
                    Some(s) => s.repeat(r + 1),
                    None => (0..r + 1).flat_map(|_| slot_values(rng, format)).collect(),
                };
                let history = rng.f32s(HIST * QKV, -1.0, 1.0);
                let saved = rng.f32s(HIST * QKV, -1.0, 1.0);
                let inputs = rng.f32s(r * QKV, -1.0, 1.0);
                let recurrence = recurrence_values(rng, r);
                let residual = format
                    .has_residual()
                    .then(|| (residual_values(rng), residual_values(rng)));
                (inputs, recurrence, ring, history, saved, residual)
            })
            .collect();
        for world in out.iter_mut() {
            let layers: Vec<Layer> = init
                .iter()
                .map(|(inputs, rec, ring, history, saved, residual)| Layer {
                    recurrence: upload_as(gpu, rec, DType::F32),
                    inputs: upload_as(gpu, inputs, DType::F32),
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
            assert_eq!(layers[0].ring.byte_size(), (r + 1) * slot);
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

/// First destination slot of the kept replay, matching Qwen4's capture ring.
fn to_offset(lane: &Lane, keep: usize) -> usize {
    let capture_slot = if lane.from < lane.rows {
        lane.rows
    } else {
        lane.rows - 1
    };
    capture_slot + 1 - keep
}

/// Candidate copy regions: restore Q8Ef residuals and repair history from the snapshot and
/// captured inputs.
fn lane_copies(
    lane: &Lane,
    start: usize,
    keep: usize,
) -> (Vec<CopyRegion<'_>>, Vec<CopyRegion<'_>>) {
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
    let end = start + keep;
    let last = end - 1;
    for l in &lane.layers {
        for slot in 0..HIST {
            // Select the latest kept input for each absolute history slot.
            let age = (last % HIST + HIST - slot) % HIST;
            let region = if age < keep {
                (&mut rounded, &l.inputs.buf, (keep - 1 - age) * row)
            } else {
                (&mut plain, &l.history_saved.buf, slot * row)
            };
            region.0.push(CopyRegion {
                dst: &l.history.buf,
                dst_offset: slot * row,
                src: region.1,
                src_offset: region.2,
                bytes: row,
            });
        }
    }
    (plain, rounded)
}

/// The per-lane Qwen4 route: restore residuals, replay, then repair history independently.
fn reference(
    gpu: &mut Gpu,
    format: GdnStateFormat,
    lane: &Lane,
    keep: usize,
    position: usize,
    discard: &GpuTensor,
    copies: bool,
) {
    let start = position + 1 - keep;
    let to = if lane.from < lane.rows {
        lane.rows + 1 - keep
    } else {
        lane.rows - keep
    };
    let restores: Vec<CopyRegion<'_>> = lane
        .layers
        .iter()
        .filter_map(|l| {
            l.residual.as_ref().map(|(live, entry)| CopyRegion {
                dst: &live.buf,
                dst_offset: 0,
                src: &entry.buf,
                src_offset: 0,
                bytes: live.byte_size(),
            })
        })
        .collect();
    if format.has_residual() {
        copy_regions(gpu, &restores).expect("residual restore");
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
                to,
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
                to,
                qkv_width: QKV,
                key_heads: NK,
                value_heads: NV,
                position,
            },
        )
        .expect("per-lane rollback");
    }
    if copies {
        let row = QKV * 4;
        let end = start + keep;
        let rows_from = end.saturating_sub(HIST).max(start);
        let mut snapshot = Vec::new();
        let mut rounded = Vec::new();
        for l in &lane.layers {
            for slot in 0..HIST {
                let kept = (rows_from..end).find(|absolute| absolute % HIST == slot);
                let (list, src, src_offset) = match kept {
                    Some(absolute) => (&mut rounded, &l.inputs.buf, (absolute - start) * row),
                    None => (&mut snapshot, &l.history_saved.buf, slot * row),
                };
                list.push(CopyRegion {
                    dst: &l.history.buf,
                    dst_offset: slot * row,
                    src,
                    src_offset,
                    bytes: row,
                });
            }
        }
        copy_regions(gpu, &snapshot).expect("snapshot history copies");
        copy_regions_bf16(gpu, &rounded).expect("captured history copies");
    }
}

/// The step (world B) over every lane. `copies` false keeps only the residual restores.
/// `swap` exchanges one equal-row lane's typed state and pointer tables with lane 0 (control).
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
        .enumerate()
        .map(|(i, (lane, &keep))| {
            let start = positions[i] + 1 - keep;
            let (mut plain, rounded) = lane_copies(lane, start, keep);
            if !copies {
                plain.truncate(lane.layers.iter().filter(|l| l.residual.is_some()).count());
            }
            (plain, if copies { rounded } else { Vec::new() })
        })
        .collect();

    let typed_layers: Vec<Vec<GatedDeltaRollbackLayer<'_>>> = lanes
        .iter()
        .map(|lane| {
            lane.layers
                .iter()
                .map(|layer| GatedDeltaRollbackLayer {
                    recurrence: &layer.recurrence,
                    ring: &layer.ring,
                    residual: layer.residual.as_ref().map(|(live, _)| live),
                })
                .collect()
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
                layers: &typed_layers[i],
                rows: lane.rows,
                keep: keeps[i],
                from: lane.from,
                to: to_offset(lane, keeps[i]),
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
        let (t0, r0, l0) = (
            steps[0].recurrence.table,
            steps[0].recurrence.residuals,
            steps[0].recurrence.layers,
        );
        steps[0].recurrence.table = steps[j].recurrence.table;
        steps[0].recurrence.residuals = steps[j].recurrence.residuals;
        steps[0].recurrence.layers = steps[j].recurrence.layers;
        steps[j].recurrence.table = t0;
        steps[j].recurrence.residuals = r0;
        steps[j].recurrence.layers = l0;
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
                    let at = (to_offset(la, k[i]) + k[i] - 1) * slot / unit;
                    diff(
                        gpu,
                        &x.ring.sub_offset(at, slot / unit),
                        &y.ring.sub_offset(at, slot / unit),
                    )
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

fn invalid_copy_is_atomic(
    gpu: &mut Gpu,
    format: GdnStateFormat,
    lane: &Lane,
    discard: &GpuTensor,
    rep: &mut Report,
    label: &str,
    bad_rounded: bool,
) {
    let layer = &lane.layers[0];
    let valid = CopyRegion {
        dst: &layer.history.buf,
        dst_offset: 0,
        src: &layer.history_saved.buf,
        src_offset: 0,
        bytes: 4,
    };
    let copies = if bad_rounded {
        vec![valid]
    } else {
        vec![
            valid,
            CopyRegion {
                dst: &layer.history.buf,
                dst_offset: layer.history.buf.size(),
                src: &layer.history_saved.buf,
                src_offset: 0,
                bytes: 4,
            },
        ]
    };
    let rounded = if bad_rounded {
        vec![CopyRegion {
            dst: &layer.history.buf,
            dst_offset: 4,
            src: &layer.history_saved.buf,
            src_offset: 2,
            bytes: 4,
        }]
    } else {
        Vec::new()
    };
    let typed_layers: Vec<_> = lane
        .layers
        .iter()
        .map(|layer| GatedDeltaRollbackLayer {
            recurrence: &layer.recurrence,
            ring: &layer.ring,
            residual: layer.residual.as_ref().map(|(live, _)| live),
        })
        .collect();
    let lanes = [GdnRollbackLane {
        recurrence: GatedDeltaRollbackLane {
            table: &lane.table,
            residuals: lane.residuals.as_ref(),
            layers: &typed_layers,
            rows: lane.rows,
            keep: 1,
            from: lane.from,
            to: to_offset(lane, 1),
            position: 0,
        },
        copies: &copies,
        rounded: &rounded,
    }];
    let before: Vec<Vec<u8>> = lane
        .layers
        .iter()
        .flat_map(|layer| {
            let mut state = vec![bytes(gpu, &layer.ring), bytes(gpu, &layer.history)];
            if let Some((residual, _)) = &layer.residual {
                state.push(bytes(gpu, residual));
            }
            state
        })
        .collect();
    let result = execute_gdn_rollback(
        gpu,
        &GdnRollbackOp {
            lanes: &lanes,
            discard,
            format,
            layers: lane.layers.len(),
            qkv_width: QKV,
            key_heads: NK,
            value_heads: NV,
        },
    );
    let expected_error = if bad_rounded {
        "not aligned F32 words"
    } else {
        "copy destination exceeds its buffer"
    };
    if !result
        .err()
        .is_some_and(|error| error.to_string().contains(expected_error))
    {
        rep.fails += 1;
        println!("FAIL {label}: invalid copy did not refuse with {expected_error}");
    }
    let after: Vec<Vec<u8>> = lane
        .layers
        .iter()
        .flat_map(|layer| {
            let mut state = vec![bytes(gpu, &layer.ring), bytes(gpu, &layer.history)];
            if let Some((residual, _)) = &layer.residual {
                state.push(bytes(gpu, residual));
            }
            state
        })
        .collect();
    let changed = before
        .iter()
        .zip(&after)
        .map(|(left, right)| left.iter().zip(right).filter(|(a, b)| a != b).count())
        .sum();
    rep.check(label, changed);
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
    let discard_guard = (!(gpu.arch_caps.is_gfx942() && format == GdnStateFormat::F32))
        .then(|| 12345.0f32.to_le_bytes().repeat(MAX_ROWS * VALUE));
    let discard = match &discard_guard {
        Some(guard) => upload_as(gpu, guard, DType::F32),
        None => gpu.zeros(&[MAX_ROWS * VALUE], DType::F32).expect("discard"),
    };
    invalid_copy_is_atomic(
        gpu,
        format,
        &b[0],
        &discard,
        rep,
        &format!("{label} invalid bounds copy"),
        false,
    );
    invalid_copy_is_atomic(
        gpu,
        format,
        &b[0],
        &discard,
        rep,
        &format!("{label} invalid BF16 copy"),
        true,
    );
    let twin = (1..rows.len())
        .find(|&j| rows[j] == rows[0])
        .expect("a lane with lane 0's rows");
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
                let inputs = rng.f32s(r * QKV, -1.0, 1.0);
                let rec = recurrence_values(rng, r);
                fill(gpu, &x.inputs, &inputs);
                fill(gpu, &y.inputs, &inputs);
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
        if let Some(guard) = discard_guard.as_deref() {
            fill(gpu, &discard, guard);
        }
        if t == 0 {
            // Swap only the scratch contents. The normal state comparison below still applies.
            let mut swapped = Vec::new();
            for i in [0, twin] {
                swapped.push((&b[i].table, bytes(gpu, &b[i].table)));
                if let Some(residuals) = &b[i].residuals {
                    swapped.push((residuals, bytes(gpu, residuals)));
                }
            }
            let (left, right) = swapped.split_at(swapped.len() / 2);
            for ((x, a), (y, b)) in left.iter().zip(right) {
                assert_ne!(a, b);
                fill(gpu, x, b);
                fill(gpu, y, a);
            }
            let stream = gpu.hip.stream_create_non_blocking().expect("probe stream");
            let previous = gpu.active_stream.replace(stream);
            {
                let _step = hip_bridge::null_stream::steady_step();
                candidate(gpu, format, b, &keeps, &positions, &discard, true, None);
            }
            let stream = std::mem::replace(&mut gpu.active_stream, previous).unwrap();
            gpu.hip.stream_synchronize(&stream).expect("sync probe");
            gpu.hip
                .stream_destroy(stream)
                .expect("destroy probe stream");
            for (table, expected) in swapped {
                assert_eq!(bytes(gpu, table), expected, "{label}: stale table");
            }
            println!("{label}: rebuilt stale tables on nonblocking stream");
        } else {
            candidate(gpu, format, b, &keeps, &positions, &discard, true, None);
        }
        if let Some(guard) = discard_guard.as_deref() {
            let changed = bytes(gpu, &discard)
                .iter()
                .zip(guard)
                .filter(|(actual, expected)| actual != expected)
                .count();
            rep.check(
                &format!("{label} round {t} lane discard unchanged"),
                changed,
            );
        }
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
            for t in [l.inputs, l.recurrence, l.ring, l.history, l.history_saved] {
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
                for t in [l.inputs, l.recurrence, l.ring, l.history, l.history_saved] {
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
