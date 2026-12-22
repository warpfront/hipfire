// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Oracle for Qwen3.5 GDN tape rollback over lane x layer rows.
//!
//! It compares the new two-launch step with sequential D8 singleton calls and
//! reports, but does not fail on, differences from the gfx1151 fallback route.
//! Set `--time` to add the 48-layer per-lane versus step table.
//!
//! Run with `cargo run --release -p hipfire-dispatch --features test-utils,deltanet
//! --example gdn_tape_rollback_oracle -- [--time] [--seed U64]`.

use hipfire_dispatch::pipeline::batched_deltanet::GdnTapeView;
use hipfire_dispatch::pipeline::gdn_tape_rollback::{
    execute_gdn_tape_rollback, GdnTapeRollbackLane, GdnTapeRollbackOp, GdnTapeRollbackState,
};
use rdna_compute::dflash_gdn_replay::{
    table_bytes, DflashReplayPreLayer, DflashReplayPreLayerFrom, GdnLayerTable, GdnLayerTableFrom,
};
use rdna_compute::gdn_tape_lanes::{DflashReplayPreTapeLaneFrom, GdnLayerTapeLaneFrom};
use rdna_compute::norm::reserve_gdn_requant_frames;
use rdna_compute::{DType, Gpu, GpuTensor};
use std::mem::{align_of, size_of};
use std::time::Instant;

const KEY_HEADS: usize = 16;
const VALUE_HEADS: usize = 48;
const HEAD_DIM: usize = 128;
const KEY_DIM: usize = KEY_HEADS * HEAD_DIM;
const VALUE_DIM: usize = VALUE_HEADS * HEAD_DIM;
const QKV_DIM: usize = 2 * KEY_DIM + VALUE_DIM;
const MAX_KEEP: usize = 16;
const CONV_HISTORY: usize = 3;
const EPS: f32 = 1.0e-6;
const Q_SCALE: f32 = 0.088388346;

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

    fn f32_bytes(&mut self, count: usize, lo: f32, hi: f32) -> Vec<u8> {
        (0..count)
            .flat_map(|_| self.range(lo, hi).to_le_bytes())
            .collect()
    }
}

#[derive(Clone)]
struct StateBytes {
    conv: Vec<Vec<u8>>,
    s_q8: Vec<Vec<u8>>,
    scales: Vec<Vec<u8>>,
    ef: Vec<Vec<u8>>,
}

struct GpuState {
    conv: Vec<GpuTensor>,
    s_q8: Vec<GpuTensor>,
    scales: Vec<GpuTensor>,
    ef: Vec<GpuTensor>,
}

struct LaneFixture {
    rows: usize,
    qkv: Vec<GpuTensor>,
    alpha: Vec<GpuTensor>,
    beta: Vec<GpuTensor>,
    snapshot_seed: StateBytes,
    initial_seed: StateBytes,
    snapshot: GpuState,
    live_a: GpuState,
    live_b: Option<GpuState>,
    live_c: GpuState,
}

struct FallbackScratch {
    q_raw: GpuTensor,
    k_raw: GpuTensor,
    v: GpuTensor,
    q: GpuTensor,
    k: GpuTensor,
    output: GpuTensor,
}

struct Fixture {
    lanes: Vec<LaneFixture>,
    conv_weights: Vec<GpuTensor>,
    scratch: GpuTensor,
    pre_table: GpuTensor,
    gdn_table: GpuTensor,
    fallback: FallbackScratch,
    reference_tables: Vec<(GpuTensor, GpuTensor)>,
    layers: usize,
    scratch_keep: usize,
}

#[derive(Clone, Copy)]
enum World {
    A,
    B,
    C,
}

#[derive(Default)]
struct Report {
    fails: usize,
    info: usize,
}

fn alloc_bytes(gpu: &mut Gpu, bytes: usize) -> GpuTensor {
    assert_eq!(bytes % size_of::<f32>(), 0);
    gpu.alloc_tensor(&[bytes / size_of::<f32>()], DType::F32)
        .expect("allocate F32 storage")
}

fn alloc_raw_bytes(gpu: &mut Gpu, bytes: usize) -> GpuTensor {
    gpu.alloc_tensor(&[bytes], DType::Raw)
        .expect("allocate raw storage")
}

fn upload(gpu: &mut Gpu, bytes: &[u8], dtype: DType) -> GpuTensor {
    let element_size = dtype.size();
    assert_eq!(bytes.len() % element_size, 0);
    let tensor = gpu
        .alloc_tensor(&[bytes.len() / element_size], dtype)
        .expect("allocate test data");
    gpu.hip
        .memcpy_htod(&tensor.buf, bytes)
        .expect("upload test data");
    tensor
}

fn borrowed_tensor_view(
    owner: &GpuTensor,
    byte_offset: usize,
    byte_len: usize,
    dtype: DType,
) -> GpuTensor {
    assert!(byte_offset
        .checked_add(byte_len)
        .is_some_and(|end| end <= owner.buf.size()));
    // SAFETY: the checked byte range stays within a valid owner allocation.
    let ptr = unsafe { (owner.buf.as_ptr() as *mut u8).add(byte_offset).cast() };
    GpuTensor {
        // SAFETY: this probe view stays within the live owner and is never freed.
        buf: unsafe { hip_bridge::DeviceBuffer::from_raw(ptr, byte_len) },
        shape: vec![byte_len / dtype.size()],
        dtype,
    }
}

fn make_state_bytes(rng: &mut Rng, layers: usize, ef: bool) -> StateBytes {
    let state_elems = VALUE_DIM * HEAD_DIM;
    let scale_elems = VALUE_DIM;
    StateBytes {
        conv: (0..layers)
            .map(|_| rng.f32_bytes(QKV_DIM * CONV_HISTORY, -0.5, 0.5))
            .collect(),
        s_q8: (0..layers)
            .map(|_| (0..state_elems).map(|_| rng.next() as u8).collect())
            .collect(),
        scales: (0..layers)
            .map(|_| rng.f32_bytes(scale_elems, 0.002, 0.02))
            .collect(),
        ef: if ef {
            (0..layers)
                .map(|_| {
                    (0..state_elems)
                        .flat_map(|_| {
                            let r = rng.next();
                            let bits =
                                ((r & 1) << 15) | (((r >> 1) % 8 + 8) << 10) | ((r >> 8) & 0x3ff);
                            (bits as u16).to_le_bytes()
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        },
    }
}

fn upload_state(gpu: &mut Gpu, seed: &StateBytes) -> GpuState {
    GpuState {
        conv: seed
            .conv
            .iter()
            .map(|b| upload(gpu, b, DType::F32))
            .collect(),
        s_q8: seed
            .s_q8
            .iter()
            .map(|b| upload(gpu, b, DType::Raw))
            .collect(),
        scales: seed
            .scales
            .iter()
            .map(|b| upload(gpu, b, DType::F32))
            .collect(),
        ef: seed.ef.iter().map(|b| upload(gpu, b, DType::F16)).collect(),
    }
}

fn state_view(state: &GpuState) -> GdnTapeRollbackState<'_> {
    GdnTapeRollbackState {
        conv_states: &state.conv,
        s_q8: &state.s_q8,
        s_scales: &state.scales,
        ef_residuals: &state.ef,
    }
}

fn reset_state(gpu: &Gpu, state: &GpuState, seed: &StateBytes) {
    for (dst, src) in state.conv.iter().zip(&seed.conv) {
        gpu.hip
            .memcpy_htod(&dst.buf, src)
            .expect("reset convolution ring");
    }
    for (dst, src) in state.s_q8.iter().zip(&seed.s_q8) {
        gpu.hip.memcpy_htod(&dst.buf, src).expect("reset Q8 state");
    }
    for (dst, src) in state.scales.iter().zip(&seed.scales) {
        gpu.hip
            .memcpy_htod(&dst.buf, src)
            .expect("reset state scales");
    }
    for (dst, src) in state.ef.iter().zip(&seed.ef) {
        gpu.hip.memcpy_htod(&dst.buf, src).expect("reset EF plane");
    }
}

fn copy_state(gpu: &Gpu, dst: &GpuState, src: &GpuState, seed: &StateBytes) {
    for (dst, src, bytes) in dst
        .conv
        .iter()
        .zip(&src.conv)
        .zip(&seed.conv)
        .map(|((d, s), b)| (d, s, b))
    {
        gpu.hip
            .memcpy_dtod_at(&dst.buf, 0, &src.buf, 0, bytes.len())
            .expect("restore convolution ring");
    }
    for (dst, src, bytes) in dst
        .s_q8
        .iter()
        .zip(&src.s_q8)
        .zip(&seed.s_q8)
        .map(|((d, s), b)| (d, s, b))
    {
        gpu.hip
            .memcpy_dtod_at(&dst.buf, 0, &src.buf, 0, bytes.len())
            .expect("restore Q8 state");
    }
    for (dst, src, bytes) in dst
        .scales
        .iter()
        .zip(&src.scales)
        .zip(&seed.scales)
        .map(|((d, s), b)| (d, s, b))
    {
        gpu.hip
            .memcpy_dtod_at(&dst.buf, 0, &src.buf, 0, bytes.len())
            .expect("restore state scales");
    }
    for (dst, src, bytes) in dst
        .ef
        .iter()
        .zip(&src.ef)
        .zip(&seed.ef)
        .map(|((d, s), b)| (d, s, b))
    {
        gpu.hip
            .memcpy_dtod_at(&dst.buf, 0, &src.buf, 0, bytes.len())
            .expect("restore EF plane");
    }
}

fn free_tensors(gpu: &mut Gpu, tensors: Vec<GpuTensor>) {
    for tensor in tensors {
        gpu.free_tensor(tensor).expect("free test tensor");
    }
}

fn free_state(gpu: &mut Gpu, state: GpuState) {
    free_tensors(gpu, state.conv);
    free_tensors(gpu, state.s_q8);
    free_tensors(gpu, state.scales);
    free_tensors(gpu, state.ef);
}

impl Fixture {
    fn new(
        gpu: &mut Gpu,
        rng: &mut Rng,
        layers: usize,
        rows: &[usize],
        ef: bool,
        with_b: bool,
    ) -> Self {
        let scratch_keep = *rows.iter().max().expect("at least one lane");
        assert!(!rows.is_empty() && scratch_keep > 0);
        let mut conv_weights = Vec::with_capacity(layers);
        for _ in 0..layers {
            conv_weights.push(upload(
                gpu,
                &rng.f32_bytes(QKV_DIM * 4, -0.1, 0.1),
                DType::F32,
            ));
        }
        let mut lanes = Vec::with_capacity(rows.len());
        for &n_rows in rows {
            let mut qkv = Vec::with_capacity(layers);
            let mut alpha = Vec::with_capacity(layers);
            let mut beta = Vec::with_capacity(layers);
            for _ in 0..layers {
                qkv.push(upload(
                    gpu,
                    &rng.f32_bytes(n_rows * QKV_DIM, -1.0, 1.0),
                    DType::F32,
                ));
                alpha.push(upload(
                    gpu,
                    &rng.f32_bytes(n_rows * VALUE_HEADS, -2.0, -0.01),
                    DType::F32,
                ));
                beta.push(upload(
                    gpu,
                    &rng.f32_bytes(n_rows * VALUE_HEADS, 0.02, 0.98),
                    DType::F32,
                ));
            }
            let snapshot_seed = make_state_bytes(rng, layers, ef);
            let initial_seed = make_state_bytes(rng, layers, ef);
            lanes.push(LaneFixture {
                rows: n_rows,
                qkv,
                alpha,
                beta,
                snapshot: upload_state(gpu, &snapshot_seed),
                live_a: upload_state(gpu, &initial_seed),
                live_b: with_b.then(|| upload_state(gpu, &initial_seed)),
                live_c: upload_state(gpu, &initial_seed),
                snapshot_seed,
                initial_seed,
            });
        }
        let rows_count = rows.len() * layers;
        let region_bytes = rows_count * scratch_keep * VALUE_DIM * size_of::<f32>();
        // Keep one extra word for full-size alignment probes.
        let scratch = alloc_bytes(gpu, region_bytes * 4 + size_of::<f32>());
        let pre_table = alloc_raw_bytes(
            gpu,
            rows_count * size_of::<DflashReplayPreTapeLaneFrom>() + size_of::<f32>(),
        );
        let gdn_table = alloc_raw_bytes(
            gpu,
            rows_count * size_of::<GdnLayerTapeLaneFrom>() + size_of::<f32>(),
        );
        let fallback = FallbackScratch {
            q_raw: alloc_bytes(gpu, scratch_keep * KEY_DIM * size_of::<f32>()),
            k_raw: alloc_bytes(gpu, scratch_keep * KEY_DIM * size_of::<f32>()),
            v: alloc_bytes(gpu, scratch_keep * VALUE_DIM * size_of::<f32>()),
            q: alloc_bytes(gpu, scratch_keep * VALUE_DIM * size_of::<f32>()),
            k: alloc_bytes(gpu, scratch_keep * VALUE_DIM * size_of::<f32>()),
            output: alloc_bytes(gpu, scratch_keep * VALUE_DIM * size_of::<f32>()),
        };
        Self {
            lanes,
            conv_weights,
            scratch,
            pre_table,
            gdn_table,
            fallback,
            reference_tables: Vec::new(),
            layers,
            scratch_keep,
        }
    }

    fn prepare_reference_tables(&mut self, gpu: &mut Gpu) {
        let scratch_base = self.scratch.buf.as_ptr() as usize;
        let region_bytes = self.layers * self.scratch_keep * VALUE_DIM * size_of::<f32>();
        for lane in &self.lanes {
            let mut pre = Vec::with_capacity(self.layers);
            let mut gdn = Vec::with_capacity(self.layers);
            for layer in 0..self.layers {
                let offset = layer * self.scratch_keep * VALUE_DIM * size_of::<f32>();
                let q = scratch_base + offset;
                let k = scratch_base + region_bytes + offset;
                let v = scratch_base + 2 * region_bytes + offset;
                let output = scratch_base + 3 * region_bytes + offset;
                pre.push(DflashReplayPreLayerFrom {
                    base: DflashReplayPreLayer {
                        qkv_tape: lane.qkv[layer].buf.as_ptr() as u64,
                        conv_w: self.conv_weights[layer].buf.as_ptr() as u64,
                        conv_state: lane.live_a.conv[layer].buf.as_ptr() as u64,
                        v_out: v as u64,
                        q_dst: q as u64,
                        k_dst: k as u64,
                    },
                    conv_state_src: lane.snapshot.conv[layer].buf.as_ptr() as u64,
                });
                gdn.push(GdnLayerTableFrom {
                    base: GdnLayerTable {
                        q: q as u64,
                        k: k as u64,
                        v: v as u64,
                        gate: lane.alpha[layer].buf.as_ptr() as u64,
                        beta: lane.beta[layer].buf.as_ptr() as u64,
                        s_q8: lane.live_a.s_q8[layer].buf.as_ptr() as u64,
                        s_scales: lane.live_a.scales[layer].buf.as_ptr() as u64,
                        output: output as u64,
                        ef: lane
                            .live_a
                            .ef
                            .get(layer)
                            .map_or(0, |t| t.buf.as_ptr() as u64),
                    },
                    s_q8_src: lane.snapshot.s_q8[layer].buf.as_ptr() as u64,
                    s_scales_src: lane.snapshot.scales[layer].buf.as_ptr() as u64,
                    ef_src: lane
                        .snapshot
                        .ef
                        .get(layer)
                        .map_or(0, |t| t.buf.as_ptr() as u64),
                });
            }
            let pre_table =
                alloc_raw_bytes(gpu, self.layers * size_of::<DflashReplayPreLayerFrom>());
            let gdn_table = alloc_raw_bytes(gpu, self.layers * size_of::<GdnLayerTableFrom>());
            gpu.hip
                .memcpy_htod(&pre_table.buf, table_bytes(&pre))
                .expect("upload singleton pre table");
            gpu.hip
                .memcpy_htod(&gdn_table.buf, table_bytes(&gdn))
                .expect("upload singleton GDN table");
            self.reference_tables.push((pre_table, gdn_table));
        }
    }

    fn lane_ops<'a>(&'a self, world: World, keeps: &[usize]) -> Vec<GdnTapeRollbackLane<'a>> {
        assert_eq!(keeps.len(), self.lanes.len());
        self.lanes
            .iter()
            .zip(keeps)
            .map(|(lane, &keep)| {
                let live = match world {
                    World::A => &lane.live_a,
                    World::B => lane.live_b.as_ref().expect("B world was allocated"),
                    World::C => &lane.live_c,
                };
                GdnTapeRollbackLane {
                    tape: GdnTapeView {
                        max_n: lane.rows,
                        qkv_dim: QKV_DIM,
                        qkv_bufs: &lane.qkv,
                        alpha_bufs: &lane.alpha,
                        beta_bufs: &lane.beta,
                    },
                    snapshot: state_view(&lane.snapshot),
                    live: state_view(live),
                    keep,
                }
            })
            .collect()
    }

    fn op<'a>(&'a self, lanes: &'a [GdnTapeRollbackLane<'a>]) -> GdnTapeRollbackOp<'a> {
        self.op_with_buffers(lanes, &self.scratch, &self.pre_table, &self.gdn_table)
    }

    fn op_with_buffers<'a>(
        &'a self,
        lanes: &'a [GdnTapeRollbackLane<'a>],
        scratch: &'a GpuTensor,
        pre_table: &'a GpuTensor,
        gdn_table: &'a GpuTensor,
    ) -> GdnTapeRollbackOp<'a> {
        GdnTapeRollbackOp {
            lanes,
            conv_weights: &self.conv_weights,
            scratch,
            pre_table,
            gdn_table,
            layers: self.layers,
            key_heads: KEY_HEADS,
            value_heads: VALUE_HEADS,
            key_head_dim: HEAD_DIM,
            value_head_dim: HEAD_DIM,
            norm_eps: EPS,
        }
    }

    fn reset_world(&self, gpu: &Gpu, world: World) {
        for lane in &self.lanes {
            let state = match world {
                World::A => &lane.live_a,
                World::B => lane.live_b.as_ref().expect("B world was allocated"),
                World::C => &lane.live_c,
            };
            reset_state(gpu, state, &lane.initial_seed);
        }
    }

    fn capture_world(&self, gpu: &Gpu, world: World, count: usize) -> Vec<StateBytes> {
        self.lanes[..count]
            .iter()
            .map(|lane| {
                let state = match world {
                    World::A => &lane.live_a,
                    World::B => lane.live_b.as_ref().expect("B world was allocated"),
                    World::C => &lane.live_c,
                };
                capture_state(gpu, state)
            })
            .collect()
    }

    fn free(mut self, gpu: &mut Gpu) {
        for lane in self.lanes.drain(..) {
            free_tensors(gpu, lane.qkv);
            free_tensors(gpu, lane.alpha);
            free_tensors(gpu, lane.beta);
            free_state(gpu, lane.snapshot);
            free_state(gpu, lane.live_a);
            if let Some(state) = lane.live_b {
                free_state(gpu, state);
            }
            free_state(gpu, lane.live_c);
        }
        free_tensors(gpu, self.conv_weights);
        free_tensor(gpu, self.scratch);
        free_tensor(gpu, self.pre_table);
        free_tensor(gpu, self.gdn_table);
        free_tensor(gpu, self.fallback.q_raw);
        free_tensor(gpu, self.fallback.k_raw);
        free_tensor(gpu, self.fallback.v);
        free_tensor(gpu, self.fallback.q);
        free_tensor(gpu, self.fallback.k);
        free_tensor(gpu, self.fallback.output);
        for (pre, gdn) in self.reference_tables.drain(..) {
            free_tensor(gpu, pre);
            free_tensor(gpu, gdn);
        }
    }
}

fn free_tensor(gpu: &mut Gpu, t: GpuTensor) {
    gpu.free_tensor(t).expect("free test tensor");
}

fn capture_state(gpu: &Gpu, state: &GpuState) -> StateBytes {
    StateBytes {
        conv: state
            .conv
            .iter()
            .map(|t| gpu.download_raw_bytes(t).expect("read conv ring"))
            .collect(),
        s_q8: state
            .s_q8
            .iter()
            .map(|t| gpu.download_raw_bytes(t).expect("read Q8 state"))
            .collect(),
        scales: state
            .scales
            .iter()
            .map(|t| gpu.download_raw_bytes(t).expect("read scales"))
            .collect(),
        ef: state
            .ef
            .iter()
            .map(|t| gpu.download_raw_bytes(t).expect("read EF plane"))
            .collect(),
    }
}

fn first_diff(a: &StateBytes, b: &StateBytes) -> Option<(&'static str, usize, usize)> {
    for (name, left, right) in [
        ("conv", &a.conv, &b.conv),
        ("s_q8", &a.s_q8, &b.s_q8),
        ("scales", &a.scales, &b.scales),
        ("ef", &a.ef, &b.ef),
    ] {
        if left.len() != right.len() {
            return Some((name, left.len().min(right.len()), 0));
        }
        for (layer, (x, y)) in left.iter().zip(right).enumerate() {
            if x.len() != y.len() {
                return Some((name, layer, x.len().min(y.len())));
            }
            if let Some(byte) = x.iter().zip(y).position(|(x, y)| x != y) {
                return Some((name, layer, byte));
            }
        }
    }
    None
}

fn diff_world(a: &[StateBytes], b: &[StateBytes]) -> Option<(usize, &'static str, usize, usize)> {
    for (lane, (x, y)) in a.iter().zip(b).enumerate() {
        if let Some((field, layer, byte)) = first_diff(x, y) {
            return Some((lane, field, layer, byte));
        }
    }
    (a.len() != b.len()).then_some((a.len().min(b.len()), "lane count", 0, 0))
}

fn compare_or_fail(report: &mut Report, label: &str, a: &[StateBytes], b: &[StateBytes]) {
    if let Some((lane, field, layer, byte)) = diff_world(a, b) {
        eprintln!("FAIL {label}: lane {lane} {field} layer {layer} byte {byte}");
        report.fails += 1;
    }
}

fn compare_info(report: &mut Report, label: &str, a: &[StateBytes], b: &[StateBytes]) {
    if let Some((lane, field, layer, byte)) = diff_world(a, b) {
        println!("info {label}: first difference lane {lane} {field} layer {layer} byte {byte}");
        report.info += 1;
    } else {
        println!("info {label}: byte-equal");
    }
}

fn snapshot_unchanged(gpu: &Gpu, fixture: &Fixture) -> bool {
    fixture
        .lanes
        .iter()
        .all(|lane| first_diff(&capture_state(gpu, &lane.snapshot), &lane.snapshot_seed).is_none())
}

fn reference_a(gpu: &mut Gpu, fixture: &Fixture, keeps: &[usize]) {
    for (lane_idx, &keep) in keeps.iter().enumerate() {
        let (pre, gdn) = &fixture.reference_tables[lane_idx];
        gpu.dflash_gdn_replay_pre_ml_from(
            pre.buf.as_ptr(),
            fixture.layers,
            VALUE_HEADS,
            KEY_HEADS,
            KEY_DIM,
            VALUE_DIM,
            QKV_DIM,
            keep,
            Q_SCALE,
            EPS,
        )
        .expect("singleton D8 preamble");
        gpu.gated_delta_net_q8_fast_ml_from(
            gdn.buf.as_ptr(),
            fixture.layers,
            keep,
            VALUE_HEADS,
            HEAD_DIM,
        )
        .expect("singleton D8 recurrence");
    }
}

fn restore_snapshot(gpu: &Gpu, lane: &LaneFixture) {
    let live = lane.live_b.as_ref().expect("B world was allocated");
    copy_state(gpu, live, &lane.snapshot, &lane.snapshot_seed);
}

fn reference_b(gpu: &mut Gpu, fixture: &Fixture, keeps: &[usize]) {
    for (lane_idx, &keep) in keeps.iter().enumerate() {
        let lane = &fixture.lanes[lane_idx];
        restore_snapshot(gpu, lane);
        let live = lane.live_b.as_ref().expect("B world was allocated");
        for layer in 0..fixture.layers {
            gpu.conv1d_silu_split_f32_n(
                &fixture.fallback.q_raw,
                &fixture.fallback.k_raw,
                &fixture.fallback.v,
                &lane.qkv[layer],
                &fixture.conv_weights[layer],
                &live.conv[layer],
                KEY_DIM,
                VALUE_DIM,
                keep,
            )
            .expect("gfx1151 fallback convolution");
            gpu.fused_qk_l2_norm_scale_f32_batched(
                &fixture.fallback.q_raw,
                &fixture.fallback.k_raw,
                KEY_HEADS,
                HEAD_DIM,
                Q_SCALE,
                EPS,
                keep,
            )
            .expect("gfx1151 fallback QK norm");
            gpu.repeat_interleave_qk_f32_batched(
                &fixture.fallback.q_raw,
                &fixture.fallback.k_raw,
                &fixture.fallback.q,
                &fixture.fallback.k,
                KEY_HEADS,
                VALUE_HEADS / KEY_HEADS,
                HEAD_DIM,
                keep,
            )
            .expect("gfx1151 fallback GQA repeat");
            gpu.gated_delta_net_q8_batch_seq(
                &fixture.fallback.q,
                &fixture.fallback.k,
                &fixture.fallback.v,
                &lane.alpha[layer],
                &lane.beta[layer],
                &live.s_q8[layer],
                &live.scales[layer],
                &fixture.fallback.output,
                keep,
                VALUE_HEADS,
                HEAD_DIM,
                live.ef.get(layer),
            )
            .expect("gfx1151 fallback recurrence");
        }
    }
}

fn frame_count(layers: usize, keeps: &[usize]) -> usize {
    layers * keeps.iter().sum::<usize>()
}

/// The process-global frame counter wraps at u32. Burn the complement after
/// one arm so the next arm starts with the same dither frame IDs.
fn wrap_to_same_frame_base(frames: usize) {
    assert!(frames > 0 && frames <= u32::MAX as usize);
    reserve_gdn_requant_frames(0u32.wrapping_sub(frames as u32));
}

fn run_round(gpu: &mut Gpu, fixture: &Fixture, keeps: &[usize], label: &str, report: &mut Report) {
    let lanes = fixture.lanes.len();
    let frames = frame_count(fixture.layers, keeps);
    fixture.reset_world(gpu, World::A);
    fixture.reset_world(gpu, World::C);
    reference_a(gpu, fixture, keeps);
    gpu.hip.device_synchronize().expect("sync singleton A");
    wrap_to_same_frame_base(frames);
    let lanes_c = fixture.lane_ops(World::C, keeps);
    execute_gdn_tape_rollback(gpu, &fixture.op(&lanes_c)).expect("two-launch tape rollback C");
    gpu.hip.device_synchronize().expect("sync lanes C");
    let state_a = fixture.capture_world(gpu, World::A, lanes);
    let state_c = fixture.capture_world(gpu, World::C, lanes);
    compare_or_fail(report, &format!("C == A {label}"), &state_c, &state_a);

    wrap_to_same_frame_base(frames);
    reference_b(gpu, fixture, keeps);
    gpu.hip.device_synchronize().expect("sync fallback B");
    let state_b = fixture.capture_world(gpu, World::B, lanes);
    compare_info(report, &format!("C == B {label}"), &state_c, &state_b);
}

fn run_case(
    gpu: &mut Gpu,
    rng: &mut Rng,
    lanes: usize,
    layers: usize,
    ef: bool,
    report: &mut Report,
) {
    let rows: Vec<usize> = (0..lanes).map(|i| 2 + (i * 3) % 7).collect();
    let rounds = *rows.iter().max().expect("rows") as u32;
    let mut fixture = Fixture::new(gpu, rng, layers, &rows, ef, true);
    fixture.prepare_reference_tables(gpu);
    println!("case lanes={lanes} layers={layers} EF={ef} rows={rows:?}");
    for round in 0..rounds {
        let keeps: Vec<usize> = rows
            .iter()
            .enumerate()
            .map(|(i, n)| 1 + (round as usize + i) % n)
            .collect();
        run_round(
            gpu,
            &fixture,
            &keeps,
            &format!("round={round} lanes={lanes} layers={layers} EF={ef}"),
            report,
        );
    }
    if !snapshot_unchanged(gpu, &fixture) {
        eprintln!("FAIL snapshot changed lanes={lanes} layers={layers} EF={ef}");
        report.fails += 1;
    }
    fixture.free(gpu);
}

fn run_mixed_keep_case(gpu: &mut Gpu, rng: &mut Rng, ef: bool, report: &mut Report) {
    let rows = [16, 16];
    let keeps = [9, 16];
    let mut fixture = Fixture::new(gpu, rng, 3, &rows, ef, true);
    fixture.prepare_reference_tables(gpu);
    println!("case mixed keeps={keeps:?} EF={ef}");
    run_round(
        gpu,
        &fixture,
        &keeps,
        &format!("mixed keeps={keeps:?} EF={ef}"),
        report,
    );
    if !snapshot_unchanged(gpu, &fixture) {
        eprintln!("FAIL mixed-keep case changed a snapshot (EF={ef})");
        report.fails += 1;
    }
    fixture.free(gpu);
}

fn run_negative_controls(gpu: &mut Gpu, rng: &mut Rng, ef: bool, report: &mut Report) {
    let rows = [6, 6, 6];
    let base_keeps = [3, 4, 5];
    let layers = 3;
    let frames = frame_count(layers, &base_keeps);
    let mut fixture = Fixture::new(gpu, rng, layers, &rows, ef, false);
    fixture.prepare_reference_tables(gpu);

    fixture.reset_world(gpu, World::C);
    let lanes = fixture.lane_ops(World::C, &base_keeps);
    let op = fixture.op(&lanes);
    execute_gdn_tape_rollback(gpu, &op).expect("negative control baseline");
    gpu.hip
        .device_synchronize()
        .expect("sync negative baseline");
    let expected = fixture.capture_world(gpu, World::C, rows.len());

    wrap_to_same_frame_base(frames);
    fixture.reset_world(gpu, World::C);
    let mut longer_keeps = base_keeps;
    longer_keeps[0] += 1;
    let longer = fixture.lane_ops(World::C, &longer_keeps);
    execute_gdn_tape_rollback(gpu, &fixture.op(&longer)).expect("longer-keep negative control");
    gpu.hip
        .device_synchronize()
        .expect("sync longer-keep control");
    let changed = fixture.capture_world(gpu, World::C, rows.len());
    if diff_world(&expected, &changed).is_none() {
        eprintln!("FAIL negative control: one lane kept one more row was not detected");
        report.fails += 1;
    } else {
        println!("PASS negative control: one lane kept one more row detected (EF={ef})");
    }

    wrap_to_same_frame_base(frame_count(layers, &longer_keeps));
    fixture.reset_world(gpu, World::C);
    let mut swapped = fixture.lane_ops(World::C, &base_keeps);
    for (lane_idx, lane) in swapped.iter_mut().enumerate() {
        lane.snapshot = state_view(&fixture.lanes[(lane_idx + 1) % rows.len()].snapshot);
    }
    execute_gdn_tape_rollback(gpu, &fixture.op(&swapped))
        .expect("swapped-snapshot negative control");
    gpu.hip
        .device_synchronize()
        .expect("sync swapped-snapshot control");
    let changed = fixture.capture_world(gpu, World::C, rows.len());
    if diff_world(&expected, &changed).is_none() {
        eprintln!("FAIL negative control: swapped snapshot pointers were not detected");
        report.fails += 1;
    } else {
        println!("PASS negative control: swapped snapshot pointers detected (EF={ef})");
    }
    if !snapshot_unchanged(gpu, &fixture) {
        eprintln!("FAIL negative controls changed the snapshot (EF={ef})");
        report.fails += 1;
    }
    fixture.free(gpu);
}

fn expect_rejected_without_mutation(
    gpu: &mut Gpu,
    fixture: &Fixture,
    op: &GdnTapeRollbackOp<'_>,
    label: &str,
    report: &mut Report,
) {
    let live_before = fixture.capture_world(gpu, World::C, fixture.lanes.len());
    let snapshots_before: Vec<_> = fixture
        .lanes
        .iter()
        .map(|lane| capture_state(gpu, &lane.snapshot))
        .collect();
    let scratch_before = gpu
        .download_raw_bytes(&fixture.scratch)
        .expect("read safety-probe scratch");
    let pre_before = gpu
        .download_raw_bytes(&fixture.pre_table)
        .expect("read safety-probe pre table");
    let gdn_before = gpu
        .download_raw_bytes(&fixture.gdn_table)
        .expect("read safety-probe GDN table");

    let rejected = execute_gdn_tape_rollback(gpu, op).is_err();
    gpu.hip.device_synchronize().expect("sync safety probe");

    let live_after = fixture.capture_world(gpu, World::C, fixture.lanes.len());
    let snapshots_after: Vec<_> = fixture
        .lanes
        .iter()
        .map(|lane| capture_state(gpu, &lane.snapshot))
        .collect();
    let unchanged = diff_world(&live_before, &live_after).is_none()
        && diff_world(&snapshots_before, &snapshots_after).is_none()
        && gpu
            .download_raw_bytes(&fixture.scratch)
            .expect("read safety-probe scratch")
            == scratch_before
        && gpu
            .download_raw_bytes(&fixture.pre_table)
            .expect("read safety-probe pre table")
            == pre_before
        && gpu
            .download_raw_bytes(&fixture.gdn_table)
            .expect("read safety-probe GDN table")
            == gdn_before;
    if rejected && unchanged {
        println!("PASS safety probe: {label} refused before mutation");
    } else {
        eprintln!("FAIL safety probe: {label} was accepted or mutated buffers");
        report.fails += 1;
    }
}

fn run_safety_probes(gpu: &mut Gpu, rng: &mut Rng, report: &mut Report) {
    let rows = [4, 4];
    let keeps = [3, 4];
    let fixture = Fixture::new(gpu, rng, 3, &rows, true, false);
    let scratch_marker = vec![0xC3; fixture.scratch.buf.size()];
    gpu.hip
        .memcpy_htod(&fixture.scratch.buf, &scratch_marker)
        .expect("seed safety-probe scratch");
    let pre_marker = vec![0xA5; fixture.pre_table.buf.size()];
    let gdn_marker = vec![0x5A; fixture.gdn_table.buf.size()];
    gpu.upload_gdn_tape_rollback_tables(
        &fixture.pre_table,
        &pre_marker,
        &fixture.gdn_table,
        &gdn_marker,
    )
    .expect("seed safety-probe tables");

    let lanes = fixture.lane_ops(World::C, &keeps);
    let pre_row_bytes = size_of::<DflashReplayPreTapeLaneFrom>();
    let gdn_row_bytes = size_of::<GdnLayerTapeLaneFrom>();
    let short_pre = fixture
        .pre_table
        .try_sub_offset(0, pre_row_bytes)
        .expect("one-row pre table view");
    let op = fixture.op_with_buffers(&lanes, &fixture.scratch, &short_pre, &fixture.gdn_table);
    expect_rejected_without_mutation(gpu, &fixture, &op, "short pre table", report);

    let short_gdn = fixture
        .gdn_table
        .try_sub_offset(0, gdn_row_bytes)
        .expect("one-row GDN table view");
    let op = fixture.op_with_buffers(&lanes, &fixture.scratch, &fixture.pre_table, &short_gdn);
    expect_rejected_without_mutation(gpu, &fixture, &op, "short GDN table", report);

    let misaligned_pre = fixture
        .pre_table
        .try_sub_offset(1, fixture.pre_table.numel() - 1)
        .expect("misaligned pre table view");
    assert_ne!(
        misaligned_pre.buf.as_ptr() as usize % align_of::<DflashReplayPreTapeLaneFrom>(),
        0,
        "pre table probe must be misaligned",
    );
    let op = fixture.op_with_buffers(
        &lanes,
        &fixture.scratch,
        &misaligned_pre,
        &fixture.gdn_table,
    );
    expect_rejected_without_mutation(gpu, &fixture, &op, "misaligned pre table", report);

    let misaligned_gdn = fixture
        .gdn_table
        .try_sub_offset(1, fixture.gdn_table.numel() - 1)
        .expect("misaligned GDN table view");
    assert_ne!(
        misaligned_gdn.buf.as_ptr() as usize % align_of::<GdnLayerTapeLaneFrom>(),
        0,
        "GDN table probe must be misaligned",
    );
    let op = fixture.op_with_buffers(
        &lanes,
        &fixture.scratch,
        &fixture.pre_table,
        &misaligned_gdn,
    );
    expect_rejected_without_mutation(gpu, &fixture, &op, "misaligned GDN table", report);

    let mut aliased_lanes = fixture.lane_ops(World::C, &keeps);
    aliased_lanes[0].snapshot = state_view(&fixture.lanes[0].live_c);
    let op = fixture.op(&aliased_lanes);
    expect_rejected_without_mutation(gpu, &fixture, &op, "snapshot aliases live state", report);

    let misaligned_scratch = fixture
        .scratch
        .try_sub_offset(1, fixture.scratch.numel() - 1)
        .expect("misaligned scratch view");
    assert_ne!(
        misaligned_scratch.buf.as_ptr() as usize % 16,
        0,
        "scratch probe must be misaligned",
    );
    let op = fixture.op_with_buffers(
        &lanes,
        &misaligned_scratch,
        &fixture.pre_table,
        &fixture.gdn_table,
    );
    expect_rejected_without_mutation(gpu, &fixture, &op, "misaligned scratch", report);

    let wrong_dtype = |tensors: &[GpuTensor]| {
        let mut views: Vec<_> = tensors.iter().map(GpuTensor::shallow_clone).collect();
        views[0] = borrowed_tensor_view(&tensors[0], 0, tensors[0].buf.size(), DType::F16);
        views
    };
    let lane = &fixture.lanes[0];
    let qkv = wrong_dtype(&lane.qkv);
    let scales = wrong_dtype(&lane.snapshot.scales);
    let state = wrong_dtype(&lane.live_c.s_q8);
    let mut bad = fixture.lane_ops(World::C, &keeps);
    bad[0].tape.qkv_bufs = &qkv;
    expect_rejected_without_mutation(gpu, &fixture, &fixture.op(&bad), "wrong QKV dtype", report);
    bad[0].tape.qkv_bufs = &lane.qkv;
    bad[0].snapshot.s_scales = &scales;
    expect_rejected_without_mutation(
        gpu,
        &fixture,
        &fixture.op(&bad),
        "wrong snapshot scale dtype",
        report,
    );
    bad[0].snapshot.s_scales = &lane.snapshot.scales;
    bad[0].live.s_q8 = &state;
    expect_rejected_without_mutation(
        gpu,
        &fixture,
        &fixture.op(&bad),
        "wrong live Q8 state dtype",
        report,
    );

    let qkv_bytes = fixture.lanes[0].rows * QKV_DIM * size_of::<f32>();
    let misaligned_qkv_owner = gpu
        .alloc_tensor(&[qkv_bytes / size_of::<f32>() + 1], DType::F32)
        .expect("allocate misaligned QKV probe owner");
    {
        let misaligned_qkv = borrowed_tensor_view(&misaligned_qkv_owner, 1, qkv_bytes, DType::F32);
        assert_ne!(
            misaligned_qkv.buf.as_ptr() as usize % align_of::<f32>(),
            0,
            "QKV probe must be misaligned to F32",
        );
        let mut misaligned_qkv_views: Vec<_> = fixture.lanes[0]
            .qkv
            .iter()
            .map(|tensor| tensor.shallow_clone())
            .collect();
        misaligned_qkv_views[0] = misaligned_qkv;
        let mut misaligned_qkv_lanes = fixture.lane_ops(World::C, &keeps);
        misaligned_qkv_lanes[0].tape.qkv_bufs = &misaligned_qkv_views;
        let op = fixture.op(&misaligned_qkv_lanes);
        expect_rejected_without_mutation(gpu, &fixture, &op, "misaligned QKV input", report);
    }
    free_tensor(gpu, misaligned_qkv_owner);

    let scale_bytes = VALUE_DIM * size_of::<f32>();
    let misaligned_scale_owner = gpu
        .alloc_tensor(&[VALUE_DIM + 1], DType::F32)
        .expect("allocate misaligned scale probe owner");
    {
        let misaligned_scale =
            borrowed_tensor_view(&misaligned_scale_owner, 1, scale_bytes, DType::F32);
        assert_ne!(
            misaligned_scale.buf.as_ptr() as usize % align_of::<f32>(),
            0,
            "scale probe must be misaligned to F32",
        );
        let mut misaligned_scales: Vec<_> = fixture.lanes[0]
            .snapshot
            .scales
            .iter()
            .map(|tensor| tensor.shallow_clone())
            .collect();
        misaligned_scales[0] = misaligned_scale;
        let mut misaligned_state_lanes = fixture.lane_ops(World::C, &keeps);
        misaligned_state_lanes[0].snapshot.s_scales = &misaligned_scales;
        let op = fixture.op(&misaligned_state_lanes);
        expect_rejected_without_mutation(gpu, &fixture, &op, "misaligned snapshot scales", report);
    }
    free_tensor(gpu, misaligned_scale_owner);
    fixture.free(gpu);

    let rows = [17];
    let keeps = [17];
    let fixture = Fixture::new(gpu, rng, 3, &rows, true, false);
    let pre_marker = vec![0xA5; fixture.pre_table.buf.size()];
    let gdn_marker = vec![0x5A; fixture.gdn_table.buf.size()];
    let scratch_marker = vec![0xC3; fixture.scratch.buf.size()];
    gpu.upload_gdn_tape_rollback_tables(
        &fixture.pre_table,
        &pre_marker,
        &fixture.gdn_table,
        &gdn_marker,
    )
    .expect("seed keep-17 tables");
    gpu.hip
        .memcpy_htod(&fixture.scratch.buf, &scratch_marker)
        .expect("seed keep-17 scratch");
    let lanes = fixture.lane_ops(World::C, &keeps);
    let op = fixture.op(&lanes);
    expect_rejected_without_mutation(gpu, &fixture, &op, "keep 17", report);
    fixture.free(gpu);
}

fn time_us(gpu: &mut Gpu, iterations: usize, mut run: impl FnMut(&mut Gpu)) -> f64 {
    run(gpu);
    gpu.hip.device_synchronize().expect("sync timing warmup");
    let start = Instant::now();
    for _ in 0..iterations {
        run(gpu);
        gpu.hip.device_synchronize().expect("sync timing iteration");
    }
    start.elapsed().as_secs_f64() * 1.0e6 / iterations as f64
}

fn timing(gpu: &mut Gpu, rng: &mut Rng) {
    const LAYERS: usize = 48;
    const ITERATIONS: usize = 5;
    let rows = [4; 16];
    let mut fixture = Fixture::new(gpu, rng, LAYERS, &rows, false, false);
    fixture.prepare_reference_tables(gpu);
    let lanes = fixture.lane_ops(World::C, &rows);
    println!("time | lanes | singleton A us | tape step C us");
    for n in [1, 2, 4, 8, 16] {
        let keeps = &rows[..n];
        let frames = frame_count(LAYERS, keeps);
        let a = time_us(gpu, ITERATIONS, |gpu| reference_a(gpu, &fixture, keeps));
        wrap_to_same_frame_base(frames);
        let op = fixture.op(&lanes[..n]);
        let c = time_us(gpu, ITERATIONS, |gpu| {
            execute_gdn_tape_rollback(gpu, &op).expect("timed lanes rollback");
        });
        println!("time | {n} | {a:.1} | {c:.1}");
    }
    fixture.free(gpu);
}

fn main() {
    let mut seed = 0x7167_646e_7461_7065u64;
    let mut time = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--time" => time = true,
            "--seed" => {
                seed = args
                    .next()
                    .expect("--seed value")
                    .parse()
                    .expect("seed is u64")
            }
            other => panic!("unknown argument {other}"),
        }
    }
    let mut gpu = Gpu::init().expect("Gpu::init");
    println!("gdn_tape_rollback_oracle on {} (seed {seed})", gpu.arch);
    let mut rng = Rng(seed);
    let mut report = Report::default();
    for ef in [false, true] {
        for lanes in 3..=17 {
            run_case(&mut gpu, &mut rng, lanes, 3, ef, &mut report);
        }
        run_case(&mut gpu, &mut rng, 3, 48, ef, &mut report);
        run_negative_controls(&mut gpu, &mut rng, ef, &mut report);
        run_mixed_keep_case(&mut gpu, &mut rng, ef, &mut report);
    }
    run_safety_probes(&mut gpu, &mut rng, &mut report);
    if time {
        timing(&mut gpu, &mut rng);
    }
    if report.fails == 0 {
        println!(
            "PASS gdn_tape_rollback_oracle (info differences: {})",
            report.info
        );
    } else {
        eprintln!(
            "FAIL gdn_tape_rollback_oracle ({} checks, {} info differences)",
            report.fails, report.info
        );
        std::process::exit(1);
    }
}
