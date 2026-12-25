// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Dispatch oracle of the packed MLA lane ops (HIPF-1819) against the separate
//! singleton calls they generalize, on synthetic Raon-geometry data
//! (H=40, nope=128, tail=64, v=128, latent=512, scale 192^-0.5).
//!
//! Every lane owns its latent cache, device position and expanded mirror. The
//! reference arm runs the singleton ops (`SplitKv`, `GatherLatent`,
//! `Decompress`, `Attention`) once per lane over that lane's own planes; the
//! candidate arm runs ONE packed op (`SplitKvLanes`, `GatherLatentLanes`,
//! `DecompressLanes`, `AttentionLanes`) over the rows of all lanes packed at
//! their `row_start`. The shared `kv_b` projection stays outside the ops (the
//! caller's ordinary projection over the packed gathered plane;
//! `program::mla_lane_steps` emits ONE `project_one` over the total rows), so
//! both arms receive the same projected bytes per row.
//!
//! Compared as bytes, per lane: the whole cache buffer, the whole mirror
//! planes, the gathered latent rows and the attention output. Cases:
//!
//! * `ar`: one row per lane, prefixes 7 / 40 / 123 (AR decode lanes).
//! * `verify`: unequal spans (counts 1 / 2 / 3 / 4, prefixes 5 / 17 / 64 /
//!   200), BF16 mirror (unequal DFlash2 verify blocks).
//! * `verify_q8`: the same spans on Q8 mirrors.
//! * `permutation`: the lanes vec ordered against the row_start order.
//! * `refusal`: a cache overflow and a mirror overflow must fail the op before
//!   any launch; no buffer byte may change.
//! * `overwrite`: four rows written, the position rolled back to a shorter
//!   committed prefix, two rows rewritten; the tail rows keep the first
//!   write's bytes in both arms.
//! * `isolation`: lane B's cache content changes between two packed attention
//!   runs; lane A's output must stay byte-identical (and B's must change).
//! * `control`: the packed query plane with two lanes' rows swapped must
//!   MISMATCH the singleton arm (the oracle can detect wrong addressing).
//!
//! Attention routes per case: the tiled route with the flash prefill
//! (`decode_exact_max` 0), the multi-row exact decode (`decode_exact_max` 16),
//! the serial reference (BF16 mirrors) and the absorbed route (flash and
//! exact). Each lane takes the route its own row count takes, so a lane is
//! byte-identical to its singleton call.
//!
//! `cargo run --release -p hipfire-arch-raon --features lab --example mla_lanes_oracle --
//!    [--seed U64]`
//!
//! Exit 0 = PASS, 1 = a mismatch or an undetected control.

use hipfire_arch_raon::mla::raon_mla_geometry;
use hipfire_dispatch::pipeline::latent_attention::{
    execute_latent_attention, AbsorbOperands, AttentionRoute, ExpandedMirror, KvExpansion,
    LatentAttentionOp, LatentCache, LatentGeometry, LatentLane, MlaRowsRoute, RowRange,
};
use rdna_compute::latent_attention_absorb::latent_attention_absorb_packed_elems;
use rdna_compute::latent_attention_decode::latent_attention_decode_workspace_elems;
use rdna_compute::latent_attention_tiled::q8_plane_row_bytes;
use rdna_compute::{DType, Gpu, GpuTensor};

const POISON_BF16: u16 = 0x7149;
const POISON_Q8: u8 = 0xA5;
const EPS: f32 = 1e-6;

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

fn he<T: std::fmt::Display>(e: T) -> String {
    e.to_string()
}

fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

fn up_f32(gpu: &mut Gpu, v: &[f32], shape: &[usize]) -> Result<GpuTensor, String> {
    gpu.upload_f32(v, shape).map_err(he)
}

fn alloc_f32(gpu: &mut Gpu, elems: usize) -> Result<GpuTensor, String> {
    gpu.zeros(&[elems], DType::F32).map_err(he)
}

fn poison_bf16(gpu: &mut Gpu, shape: &[usize]) -> Result<GpuTensor, String> {
    let t = gpu.alloc_tensor(shape, DType::BF16).map_err(he)?;
    let n: usize = shape.iter().product();
    let bytes: Vec<u8> = (0..n).flat_map(|_| POISON_BF16.to_le_bytes()).collect();
    gpu.memcpy_htod_auto(&t.buf, &bytes).map_err(he)?;
    Ok(t)
}

fn poison_raw(gpu: &mut Gpu, bytes: usize) -> Result<GpuTensor, String> {
    let t = gpu.alloc_tensor(&[bytes], DType::Raw).map_err(he)?;
    let buf = vec![POISON_Q8; bytes];
    gpu.memcpy_htod_auto(&t.buf, &buf).map_err(he)?;
    Ok(t)
}

fn set_pos(gpu: &mut Gpu, pos: &GpuTensor, p: usize) -> Result<(), String> {
    gpu.memcpy_htod_auto(&pos.buf, &(p as i32).to_le_bytes())
        .map_err(he)
}

fn download(gpu: &Gpu, t: &GpuTensor) -> Result<Vec<u8>, String> {
    gpu.hip.device_synchronize().map_err(he)?;
    gpu.download_raw_bytes(t).map_err(he)
}

/// Bytes that differ between two buffers.
fn diff_bytes(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// One lane of a case: its packed rows and its prefix.
#[derive(Clone, Copy)]
struct LaneSpec {
    row_start: usize,
    prefix: usize,
    count: usize,
}

/// The host data of one lane, shared by both arms so their inputs are
/// byte-identical.
struct LaneData {
    prefix_cache: Vec<u8>, // BF16 LE bytes [prefix, width]
    kv_a: Vec<f32>,        // [count, width]
    q: Vec<f32>,           // [count, H * qk]
    proj: Vec<f32>,        // [count, H * (nope + v)]
    proj_prefix: Vec<f32>, // [prefix, H * (nope + v)]
}

impl LaneData {
    fn new(g: &LatentGeometry, spec: &LaneSpec, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let width = g.row_width();
        let per = g.n_heads * (g.nope + g.v_dim);
        let prefix_cache: Vec<u8> = rng
            .bf16(spec.prefix * width, -1.0, 1.0)
            .iter()
            .flat_map(|f| f32_to_bf16(*f).to_le_bytes())
            .collect();
        Self {
            prefix_cache,
            kv_a: rng.bf16(spec.count * width, -1.0, 1.0),
            q: rng.bf16(spec.count * g.n_heads * g.qk_dim(), -1.0, 1.0),
            proj: rng.bf16(spec.count * per, -1.0, 1.0),
            proj_prefix: rng.bf16(spec.prefix * per, -1.0, 1.0),
        }
    }
}

/// One lane's device state in one arm.
struct LaneState {
    cache: GpuTensor,
    pos: GpuTensor,
    knope: GpuTensor,
    vmir: GpuTensor,
    cap: usize,
    mcap: usize,
    q8: bool,
}

impl LaneState {
    fn cache_view(&self, host_pos: usize) -> LatentCache<'_> {
        LatentCache {
            rows: &self.cache,
            capacity_rows: self.cap,
            pos: &self.pos,
            host_pos: Some(host_pos),
        }
    }
    fn mirror_view(&self) -> ExpandedMirror<'_> {
        ExpandedMirror {
            knope: &self.knope,
            vmir: &self.vmir,
            capacity_rows: self.mcap,
            q8: self.q8,
        }
    }
    fn dispatch_lane(&self, spec: &LaneSpec, host_pos: usize) -> LatentLane<'_> {
        LatentLane {
            row_start: spec.row_start,
            cache: self.cache_view(host_pos),
            mirror: Some(self.mirror_view()),
            range: RowRange::NewRows { count: spec.count },
        }
    }
    fn free(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.cache);
        let _ = gpu.free_tensor(self.pos);
        let _ = gpu.free_tensor(self.knope);
        let _ = gpu.free_tensor(self.vmir);
    }
}

fn free_lanes(gpu: &mut Gpu, lanes: Vec<LaneState>) {
    for l in lanes {
        l.free(gpu);
    }
}

/// Allocate one lane's state and load its prefix: cache rows, position and
/// the mirror's prefix rows (scattered from the lane's projected prefix plane,
/// the same bytes in both arms).
fn make_lane(
    gpu: &mut Gpu,
    g: &LatentGeometry,
    spec: &LaneSpec,
    data: &LaneData,
    q8: bool,
) -> Result<LaneState, String> {
    let width = g.row_width();
    let cap = spec.prefix + spec.count + 8;
    let mcap = cap;
    let cache = poison_bf16(gpu, &[cap, width])?;
    if spec.prefix > 0 {
        gpu.memcpy_htod_auto(&cache.buf, &data.prefix_cache)
            .map_err(he)?;
    }
    let pos = gpu.alloc_tensor(&[1], DType::F32).map_err(he)?;
    set_pos(gpu, &pos, spec.prefix)?;
    let (knope, vmir) = if q8 {
        (
            poison_raw(gpu, mcap * q8_plane_row_bytes(g.n_heads, g.nope))?,
            poison_raw(gpu, mcap * q8_plane_row_bytes(g.n_heads, g.v_dim))?,
        )
    } else {
        (
            poison_bf16(gpu, &[mcap, g.n_heads, g.nope])?,
            poison_bf16(gpu, &[mcap, g.n_heads, g.v_dim])?,
        )
    };
    let lane = LaneState {
        cache,
        pos,
        knope,
        vmir,
        cap,
        mcap,
        q8,
    };
    // Mirror prefix rows: the external scatter over an absolute range (the
    // mirror rebuild path), identical bytes in both arms.
    if spec.prefix > 0 {
        let proj = up_f32(
            gpu,
            &data.proj_prefix,
            &[spec.prefix, g.n_heads * (g.nope + g.v_dim)],
        )?;
        let op = LatentAttentionOp::Decompress {
            geometry: *g,
            cache: lane.cache_view(spec.prefix),
            mirror: lane.mirror_view(),
            expansion: KvExpansion::External { projected: &proj },
            range: RowRange::Absolute {
                start: 0,
                count: spec.prefix,
            },
        };
        execute_latent_attention(gpu, &op).map_err(he)?;
        let _ = gpu.free_tensor(proj);
    }
    Ok(lane)
}

/// The attention routes a case runs. Each maps to the singleton route and the
/// packed-op route plus `decode_exact_max`.
#[derive(Clone, Copy, PartialEq)]
enum RouteKind {
    TiledFlash,
    TiledExact,
    Reference,
    AbsorbedFlash,
    AbsorbedExact,
}

impl RouteKind {
    fn name(self) -> &'static str {
        match self {
            RouteKind::TiledFlash => "tiled-flash",
            RouteKind::TiledExact => "tiled-exact",
            RouteKind::Reference => "reference",
            RouteKind::AbsorbedFlash => "absorbed-flash",
            RouteKind::AbsorbedExact => "absorbed-exact",
        }
    }
    fn absorbed(self) -> bool {
        matches!(self, RouteKind::AbsorbedFlash | RouteKind::AbsorbedExact)
    }
    /// The singleton arm's route for a call of `count` rows.
    fn singleton_route<'a>(
        self,
        ws: &'a GpuTensor,
        absorb: Option<AbsorbOperands<'a>>,
        count: usize,
    ) -> AttentionRoute<'a> {
        match self {
            RouteKind::TiledFlash => AttentionRoute::Tiled {
                workspace: Some(ws),
            },
            RouteKind::TiledExact => {
                if count >= 2 {
                    AttentionRoute::TiledRows {
                        workspace: Some(ws),
                        rows_route: MlaRowsRoute::DecodeExact,
                    }
                } else {
                    AttentionRoute::Tiled {
                        workspace: Some(ws),
                    }
                }
            }
            RouteKind::Reference => AttentionRoute::Reference,
            RouteKind::AbsorbedFlash => AttentionRoute::Absorbed {
                ops: absorb.expect("absorbed operands"),
                workspace: Some(ws),
            },
            RouteKind::AbsorbedExact => {
                if count >= 2 {
                    AttentionRoute::AbsorbedRows {
                        ops: absorb.expect("absorbed operands"),
                        workspace: Some(ws),
                        rows_route: MlaRowsRoute::DecodeExact,
                    }
                } else {
                    AttentionRoute::Absorbed {
                        ops: absorb.expect("absorbed operands"),
                        workspace: Some(ws),
                    }
                }
            }
        }
    }
    /// The packed op's route and `decode_exact_max`.
    fn lanes_route<'a>(
        self,
        ws: &'a GpuTensor,
        absorb: Option<AbsorbOperands<'a>>,
    ) -> (AttentionRoute<'a>, usize) {
        match self {
            RouteKind::TiledFlash => (
                AttentionRoute::Tiled {
                    workspace: Some(ws),
                },
                0,
            ),
            RouteKind::TiledExact => (
                AttentionRoute::Tiled {
                    workspace: Some(ws),
                },
                16,
            ),
            RouteKind::Reference => (AttentionRoute::Reference, 0),
            RouteKind::AbsorbedFlash => (
                AttentionRoute::Absorbed {
                    ops: absorb.expect("absorbed operands"),
                    workspace: Some(ws),
                },
                0,
            ),
            RouteKind::AbsorbedExact => (
                AttentionRoute::Absorbed {
                    ops: absorb.expect("absorbed operands"),
                    workspace: Some(ws),
                },
                16,
            ),
        }
    }
}

/// The absorbed route's shared operands: the packed expansion weight and the
/// packed arm's scratch planes (sub-viewed per lane by the op).
struct AbsorbKit {
    packed: GpuTensor,
    big_q_abs: GpuTensor,
    big_z: GpuTensor,
}

impl AbsorbKit {
    fn new(gpu: &mut Gpu, g: &LatentGeometry, total: usize, seed: u64) -> Result<Self, String> {
        let mut rng = Rng(seed);
        let expanded = rng.bf16(g.latent * g.n_heads * (g.nope + g.v_dim), -0.5, 0.5);
        let expanded_t = up_f32(gpu, &expanded, &[g.latent, g.n_heads * (g.nope + g.v_dim)])?;
        let elems = latent_attention_absorb_packed_elems(g.n_heads, g.nope, g.v_dim, g.latent);
        let packed = gpu.zeros(&[elems], DType::BF16).map_err(he)?;
        execute_latent_attention(
            gpu,
            &LatentAttentionOp::PackAbsorbed {
                geometry: *g,
                expanded: &expanded_t,
                packed: &packed,
            },
        )
        .map_err(he)?;
        let _ = gpu.free_tensor(expanded_t);
        let big_q_abs = alloc_f32(gpu, total * g.n_heads * (g.latent + g.tail))?;
        let big_z = alloc_f32(gpu, total * g.n_heads * g.latent)?;
        Ok(Self {
            packed,
            big_q_abs,
            big_z,
        })
    }
    fn ops(&self) -> AbsorbOperands<'_> {
        AbsorbOperands {
            packed: &self.packed,
            q_abs: &self.big_q_abs,
            z: &self.big_z,
        }
    }
    fn free(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.packed);
        let _ = gpu.free_tensor(self.big_q_abs);
        let _ = gpu.free_tensor(self.big_z);
    }
}

struct Ctx {
    g: LatentGeometry,
    gamma: GpuTensor,
    ws: GpuTensor,
    scale: f32,
}

impl Ctx {
    fn new(gpu: &mut Gpu, g: LatentGeometry, seed: u64) -> Result<Self, String> {
        let mut rng = Rng(seed);
        let gamma = up_f32(gpu, &rng.bf16(g.latent, 0.5, 1.5), &[g.latent])?;
        // 16 workspace planes: enough for any lane count up to the multi-row cap.
        let ws = alloc_f32(
            gpu,
            latent_attention_decode_workspace_elems(g.n_heads, g.v_dim) * 16,
        )?;
        let scale = (g.qk_dim() as f32).powf(-0.5);
        Ok(Self {
            g,
            gamma,
            ws,
            scale,
        })
    }
}

/// Pack per-lane host planes into one plane at the lanes' row_start order.
fn pack_plane(
    lanes: &[(LaneSpec, &LaneData)],
    pick: for<'a> fn(&'a LaneData) -> &'a Vec<f32>,
    row_elems: usize,
    total: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; total * row_elems];
    for (spec, data) in lanes {
        let src = pick(data);
        out[spec.row_start * row_elems..(spec.row_start + spec.count) * row_elems]
            .copy_from_slice(&src[..spec.count * row_elems]);
    }
    out
}

/// Run one write+attention case: the packed arm against the singleton arm.
fn run_case(
    gpu: &mut Gpu,
    ctx: &Ctx,
    name: &str,
    specs: &[LaneSpec],
    q8: bool,
    routes: &[RouteKind],
    seed: u64,
) -> Result<bool, String> {
    let g = ctx.g;
    let width = g.row_width();
    let per = g.n_heads * (g.nope + g.v_dim);
    let dqk_row = g.n_heads * g.qk_dim();
    let dv_row = g.n_heads * g.v_dim;
    let total: usize = specs.iter().map(|s| s.count).sum();
    let data: Vec<LaneData> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| LaneData::new(&g, s, seed ^ ((i as u64) << 32)))
        .collect();
    let refs: Vec<(LaneSpec, &LaneData)> = specs.iter().copied().zip(data.iter()).collect();

    // Both arms: identical lane states.
    let mut arm_a = Vec::new();
    let mut arm_b = Vec::new();
    for (spec, d) in &refs {
        arm_a.push(make_lane(gpu, &g, spec, d, q8)?);
        arm_b.push(make_lane(gpu, &g, spec, d, q8)?);
    }

    // ── candidate arm: the packed ops ──
    let lanes_a: Vec<LatentLane> = refs
        .iter()
        .zip(&arm_a)
        .map(|((spec, _), st)| st.dispatch_lane(spec, spec.prefix))
        .collect();
    let kv_a_packed = up_f32(
        gpu,
        &pack_plane(&refs, |d| &d.kv_a, width, total),
        &[total, width],
    )?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::SplitKvLanes {
            geometry: g,
            lanes: lanes_a.clone(),
            kv_a: &kv_a_packed,
            gamma: &ctx.gamma,
            eps: EPS,
            rows: total,
        },
    )
    .map_err(he)?;
    let latent_packed = alloc_f32(gpu, total * g.latent)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::GatherLatentLanes {
            geometry: g,
            lanes: lanes_a.clone(),
            out: &latent_packed,
            rows: total,
        },
    )
    .map_err(he)?;
    let proj_packed = up_f32(
        gpu,
        &pack_plane(&refs, |d| &d.proj, per, total),
        &[total, per],
    )?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::DecompressLanes {
            geometry: g,
            lanes: lanes_a.clone(),
            projected: &proj_packed,
            rows: total,
        },
    )
    .map_err(he)?;
    let q_packed = up_f32(
        gpu,
        &pack_plane(&refs, |d| &d.q, dqk_row, total),
        &[total, dqk_row],
    )?;
    let y_packed = alloc_f32(gpu, total * dv_row)?;

    // ── reference arm: the singleton ops per lane ──
    // Per lane: the gathered plane, the query plane and the output plane stay
    // alive for the comparisons; the write inputs are freed after use.
    let mut lane_planes: Vec<(GpuTensor, GpuTensor, GpuTensor)> = Vec::new();
    for ((spec, d), st) in refs.iter().zip(&arm_b) {
        let kv_a = up_f32(gpu, &d.kv_a, &[spec.count, width])?;
        execute_latent_attention(
            gpu,
            &LatentAttentionOp::SplitKv {
                geometry: g,
                cache: st.cache_view(spec.prefix),
                kv_a: &kv_a,
                gamma: &ctx.gamma,
                rows: spec.count,
                eps: EPS,
            },
        )
        .map_err(he)?;
        let _ = gpu.free_tensor(kv_a);
        let latent = alloc_f32(gpu, spec.count * g.latent)?;
        execute_latent_attention(
            gpu,
            &LatentAttentionOp::GatherLatent {
                geometry: g,
                cache: st.cache_view(spec.prefix),
                range: RowRange::NewRows { count: spec.count },
                out: &latent,
            },
        )
        .map_err(he)?;
        let proj = up_f32(gpu, &d.proj, &[spec.count, per])?;
        execute_latent_attention(
            gpu,
            &LatentAttentionOp::Decompress {
                geometry: g,
                cache: st.cache_view(spec.prefix),
                mirror: st.mirror_view(),
                expansion: KvExpansion::External { projected: &proj },
                range: RowRange::NewRows { count: spec.count },
            },
        )
        .map_err(he)?;
        let _ = gpu.free_tensor(proj);
        let q = up_f32(gpu, &d.q, &[spec.count, dqk_row])?;
        let y = alloc_f32(gpu, spec.count * dv_row)?;
        lane_planes.push((latent, q, y));
    }

    // ── compare the write stages ──
    let mut pass = true;
    let mut notes = Vec::new();
    let gathered_a = download(gpu, &latent_packed)?;
    for (i, ((spec, _), st)) in refs.iter().zip(&arm_b).enumerate() {
        let cache_a = download(gpu, &arm_a[i].cache)?;
        let cache_b = download(gpu, &st.cache)?;
        let d = diff_bytes(&cache_a, &cache_b);
        if d > 0 {
            pass = false;
            notes.push(format!("lane {i} cache: {d} bytes differ"));
        }
        let (ka, kb) = (download(gpu, &arm_a[i].knope)?, download(gpu, &st.knope)?);
        let (va, vb) = (download(gpu, &arm_a[i].vmir)?, download(gpu, &st.vmir)?);
        let d = diff_bytes(&ka, &kb) + diff_bytes(&va, &vb);
        if d > 0 {
            pass = false;
            notes.push(format!("lane {i} mirror: {d} bytes differ"));
        }
        let g_b = download(gpu, &lane_planes[i].0)?;
        let row_bytes = spec.count * g.latent * 4;
        let start = spec.row_start * g.latent * 4;
        let d = diff_bytes(&gathered_a[start..start + row_bytes], &g_b);
        if d > 0 {
            pass = false;
            notes.push(format!("lane {i} gathered: {d} bytes differ"));
        }
    }

    // ── attention, per route ──
    let absorb = if routes.iter().any(|r| r.absorbed()) {
        Some(AbsorbKit::new(gpu, &g, total, seed ^ 0xAB5B)?)
    } else {
        None
    };
    // Singleton-arm absorbed scratch: one plane pair per lane.
    let mut absorb_lane = Vec::new();
    if absorb.is_some() {
        for spec in specs {
            absorb_lane.push((
                alloc_f32(gpu, spec.count * g.n_heads * (g.latent + g.tail))?,
                alloc_f32(gpu, spec.count * g.n_heads * g.latent)?,
            ));
        }
    }
    for &route in routes {
        if route == RouteKind::Reference && q8 {
            continue; // the reference route refuses a Q8 mirror
        }
        let (route_a, dex) = route.lanes_route(&ctx.ws, absorb.as_ref().map(|a| a.ops()));
        execute_latent_attention(
            gpu,
            &LatentAttentionOp::AttentionLanes {
                geometry: g,
                lanes: lanes_a.clone(),
                q: &q_packed,
                y: &y_packed,
                scale: ctx.scale,
                route: route_a,
                decode_exact_max: dex,
                rows: total,
            },
        )
        .map_err(he)?;
        for (i, ((spec, _), st)) in refs.iter().zip(&arm_b).enumerate() {
            let absorb_ops = absorb.as_ref().map(|a| AbsorbOperands {
                packed: &a.packed,
                q_abs: &absorb_lane[i].0,
                z: &absorb_lane[i].1,
            });
            let singleton = route.singleton_route(&ctx.ws, absorb_ops, spec.count);
            execute_latent_attention(
                gpu,
                &LatentAttentionOp::Attention {
                    geometry: g,
                    cache: st.cache_view(spec.prefix),
                    mirror: Some(st.mirror_view()),
                    q: &lane_planes[i].1,
                    y: &lane_planes[i].2,
                    rows: spec.count,
                    scale: ctx.scale,
                    route: singleton,
                },
            )
            .map_err(he)?;
        }
        let y_a = download(gpu, &y_packed)?;
        for (i, (spec, _)) in refs.iter().enumerate() {
            let y_b = download(gpu, &lane_planes[i].2)?;
            let row_bytes = spec.count * dv_row * 4;
            let start = spec.row_start * dv_row * 4;
            let d = diff_bytes(&y_a[start..start + row_bytes], &y_b);
            if d > 0 {
                pass = false;
                notes.push(format!("lane {i} y[{}]: {d} bytes differ", route.name()));
            }
        }
    }

    // ── free ──
    for t in [kv_a_packed, latent_packed, proj_packed, q_packed, y_packed] {
        let _ = gpu.free_tensor(t);
    }
    for (latent, q, y) in lane_planes {
        let _ = gpu.free_tensor(latent);
        let _ = gpu.free_tensor(q);
        let _ = gpu.free_tensor(y);
    }
    free_lanes(gpu, arm_a);
    free_lanes(gpu, arm_b);
    if let Some(a) = absorb {
        a.free(gpu);
    }
    for (q_abs, z) in absorb_lane {
        let _ = gpu.free_tensor(q_abs);
        let _ = gpu.free_tensor(z);
    }

    println!(
        "{name}: {} ({})",
        if pass { "PASS" } else { "FAIL" },
        if notes.is_empty() {
            "all bytes equal".to_string()
        } else {
            notes.join("; ")
        }
    );
    Ok(pass)
}

/// The refusal case: an overflowing lane must fail the op before any launch,
/// and no buffer byte may change.
fn run_refusal(gpu: &mut Gpu, ctx: &Ctx, seed: u64) -> Result<bool, String> {
    let g = ctx.g;
    let width = g.row_width();
    let per = g.n_heads * (g.nope + g.v_dim);
    // Lane 1 overflows its admitted capacity: prefix 6 + 4 rows > 8.
    let specs = [
        LaneSpec {
            row_start: 0,
            prefix: 3,
            count: 1,
        },
        LaneSpec {
            row_start: 1,
            prefix: 6,
            count: 4,
        },
    ];
    let data: Vec<LaneData> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| LaneData::new(&g, s, seed ^ ((i as u64) << 32)))
        .collect();
    let refs: Vec<(LaneSpec, &LaneData)> = specs.iter().copied().zip(data.iter()).collect();
    let mut states = Vec::new();
    for (spec, d) in &refs {
        states.push(make_lane(gpu, &g, spec, d, false)?);
    }
    let mut pass = true;

    // Cache overflow: lane 1's admitted capacity is 8 rows, its live need 10.
    let lanes: Vec<LatentLane> = refs
        .iter()
        .zip(&states)
        .map(|((spec, _), st)| {
            let mut l = st.dispatch_lane(spec, spec.prefix);
            if spec.row_start == 1 {
                l.cache = LatentCache {
                    rows: &st.cache,
                    capacity_rows: 8,
                    pos: &st.pos,
                    host_pos: Some(spec.prefix),
                };
            }
            l
        })
        .collect();
    let before: Vec<Vec<u8>> = states
        .iter()
        .map(|st| download(gpu, &st.cache))
        .collect::<Result<_, _>>()?;
    let kv_a = up_f32(gpu, &vec![0f32; 5 * width], &[5, width])?;
    let r = execute_latent_attention(
        gpu,
        &LatentAttentionOp::SplitKvLanes {
            geometry: g,
            lanes,
            kv_a: &kv_a,
            gamma: &ctx.gamma,
            eps: EPS,
            rows: 5,
        },
    );
    if r.is_ok() {
        pass = false;
        println!("refusal: FAIL (cache overflow accepted)");
    }
    for (i, st) in states.iter().enumerate() {
        let after = download(gpu, &st.cache)?;
        if diff_bytes(&before[i], &after) > 0 {
            pass = false;
            println!("refusal: FAIL (lane {i} cache mutated by the refused op)");
        }
    }

    // Mirror overflow: lane 1's mirror admits 8 rows, the live length needs 10.
    let mlanes: Vec<LatentLane> = refs
        .iter()
        .zip(&states)
        .map(|((spec, _), st)| {
            let mut l = st.dispatch_lane(spec, spec.prefix);
            if spec.row_start == 1 {
                l.mirror = Some(ExpandedMirror {
                    knope: &st.knope,
                    vmir: &st.vmir,
                    capacity_rows: 8,
                    q8: false,
                });
            }
            l
        })
        .collect();
    let mbefore: Vec<(Vec<u8>, Vec<u8>)> = states
        .iter()
        .map(|st| Ok((download(gpu, &st.knope)?, download(gpu, &st.vmir)?)))
        .collect::<Result<_, String>>()?;
    let proj = up_f32(gpu, &vec![0f32; 5 * per], &[5, per])?;
    let r = execute_latent_attention(
        gpu,
        &LatentAttentionOp::DecompressLanes {
            geometry: g,
            lanes: mlanes,
            projected: &proj,
            rows: 5,
        },
    );
    if r.is_ok() {
        pass = false;
        println!("refusal: FAIL (mirror overflow accepted)");
    }
    for (i, st) in states.iter().enumerate() {
        let (ka, va) = (download(gpu, &st.knope)?, download(gpu, &st.vmir)?);
        if diff_bytes(&mbefore[i].0, &ka) + diff_bytes(&mbefore[i].1, &va) > 0 {
            pass = false;
            println!("refusal: FAIL (lane {i} mirror mutated by the refused op)");
        }
    }
    let _ = gpu.free_tensor(kv_a);
    let _ = gpu.free_tensor(proj);
    free_lanes(gpu, states);
    println!("refusal: {}", if pass { "PASS" } else { "FAIL" });
    Ok(pass)
}

/// The overwrite case: four rows written, the position rolled back to a
/// shorter committed prefix (one row kept), two rows rewritten. The row beyond
/// the new live length keeps the first write's bytes in both arms, and both
/// arms end byte-identical.
fn run_overwrite(gpu: &mut Gpu, ctx: &Ctx, seed: u64) -> Result<bool, String> {
    let g = ctx.g;
    let width = g.row_width();
    let per = g.n_heads * (g.nope + g.v_dim);
    let prefix = 6usize;
    let spec1 = LaneSpec {
        row_start: 0,
        prefix,
        count: 4,
    };
    let data1 = LaneData::new(&g, &spec1, seed);
    // Call 2 commits at prefix+1 (one row of call 1 kept) and writes 2 rows;
    // call 1's row prefix+3 stays beyond the new live length.
    let spec2 = LaneSpec {
        row_start: 0,
        prefix: prefix + 1,
        count: 2,
    };
    let data2 = LaneData::new(&g, &spec2, seed ^ 0xBEEF);
    let mut arm = Vec::new();
    for _ in 0..2 {
        arm.push(make_lane(gpu, &g, &spec1, &data1, false)?);
    }

    // Call 1: four rows at the prefix; packed op on arm 0, singleton on arm 1.
    let kv_a1 = up_f32(gpu, &data1.kv_a, &[4, width])?;
    let proj1 = up_f32(gpu, &data1.proj, &[4, per])?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::SplitKvLanes {
            geometry: g,
            lanes: vec![arm[0].dispatch_lane(&spec1, prefix)],
            kv_a: &kv_a1,
            gamma: &ctx.gamma,
            eps: EPS,
            rows: 4,
        },
    )
    .map_err(he)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::DecompressLanes {
            geometry: g,
            lanes: vec![arm[0].dispatch_lane(&spec1, prefix)],
            projected: &proj1,
            rows: 4,
        },
    )
    .map_err(he)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::SplitKv {
            geometry: g,
            cache: arm[1].cache_view(prefix),
            kv_a: &kv_a1,
            gamma: &ctx.gamma,
            rows: 4,
            eps: EPS,
        },
    )
    .map_err(he)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::Decompress {
            geometry: g,
            cache: arm[1].cache_view(prefix),
            mirror: arm[1].mirror_view(),
            expansion: KvExpansion::External { projected: &proj1 },
            range: RowRange::NewRows { count: 4 },
        },
    )
    .map_err(he)?;
    let after1 = [download(gpu, &arm[0].cache)?, download(gpu, &arm[1].cache)?];

    // Roll both positions back to the shorter committed prefix (prefix + 1).
    for st in &arm {
        set_pos(gpu, &st.pos, prefix + 1)?;
    }
    // Call 2: two rows at the rolled-back position.
    let kv_a2 = up_f32(gpu, &data2.kv_a, &[2, width])?;
    let proj2 = up_f32(gpu, &data2.proj, &[2, per])?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::SplitKvLanes {
            geometry: g,
            lanes: vec![arm[0].dispatch_lane(&spec2, prefix + 1)],
            kv_a: &kv_a2,
            gamma: &ctx.gamma,
            eps: EPS,
            rows: 2,
        },
    )
    .map_err(he)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::DecompressLanes {
            geometry: g,
            lanes: vec![arm[0].dispatch_lane(&spec2, prefix + 1)],
            projected: &proj2,
            rows: 2,
        },
    )
    .map_err(he)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::SplitKv {
            geometry: g,
            cache: arm[1].cache_view(prefix + 1),
            kv_a: &kv_a2,
            gamma: &ctx.gamma,
            rows: 2,
            eps: EPS,
        },
    )
    .map_err(he)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::Decompress {
            geometry: g,
            cache: arm[1].cache_view(prefix + 1),
            mirror: arm[1].mirror_view(),
            expansion: KvExpansion::External { projected: &proj2 },
            range: RowRange::NewRows { count: 2 },
        },
    )
    .map_err(he)?;

    let mut pass = true;
    let row_bytes = width * 2;
    let (c0, c1) = (download(gpu, &arm[0].cache)?, download(gpu, &arm[1].cache)?);
    if diff_bytes(&c0, &c1) > 0 {
        pass = false;
        println!("overwrite: FAIL (cache bytes differ between arms)");
    }
    let (k0, k1) = (download(gpu, &arm[0].knope)?, download(gpu, &arm[1].knope)?);
    let (v0, v1) = (download(gpu, &arm[0].vmir)?, download(gpu, &arm[1].vmir)?);
    if diff_bytes(&k0, &k1) + diff_bytes(&v0, &v1) > 0 {
        pass = false;
        println!("overwrite: FAIL (mirror bytes differ between arms)");
    }
    // The rewritten rows changed; the tail row (prefix+3, beyond the new live
    // length) keeps the first write's bytes in both arms.
    let rewritten = (prefix + 1) * row_bytes..(prefix + 3) * row_bytes;
    let tail = (prefix + 3) * row_bytes..(prefix + 4) * row_bytes;
    if diff_bytes(&after1[0][rewritten.clone()], &c0[rewritten]) == 0 {
        pass = false;
        println!("overwrite: FAIL (the rewrite changed no cache byte)");
    }
    if diff_bytes(&after1[0][tail.clone()], &c0[tail.clone()]) > 0
        || diff_bytes(&after1[1][tail.clone()], &c1[tail]) > 0
    {
        pass = false;
        println!("overwrite: FAIL (the tail rows moved)");
    }
    for t in [kv_a1, proj1, kv_a2, proj2] {
        let _ = gpu.free_tensor(t);
    }
    free_lanes(gpu, arm);
    println!("overwrite: {}", if pass { "PASS" } else { "FAIL" });
    Ok(pass)
}

/// The isolation case: lane B's cache content changes between two packed
/// attention runs; lane A's output must stay byte-identical, B's must change.
fn run_isolation(gpu: &mut Gpu, ctx: &Ctx, seed: u64) -> Result<bool, String> {
    let g = ctx.g;
    let width = g.row_width();
    let per = g.n_heads * (g.nope + g.v_dim);
    let dqk_row = g.n_heads * g.qk_dim();
    let dv_row = g.n_heads * g.v_dim;
    let specs = [
        LaneSpec {
            row_start: 0,
            prefix: 30,
            count: 1,
        },
        LaneSpec {
            row_start: 1,
            prefix: 10,
            count: 1,
        },
    ];
    let data: Vec<LaneData> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| LaneData::new(&g, s, seed ^ ((i as u64) << 32)))
        .collect();
    let refs: Vec<(LaneSpec, &LaneData)> = specs.iter().copied().zip(data.iter()).collect();
    let mut states = Vec::new();
    for (spec, d) in &refs {
        states.push(make_lane(gpu, &g, spec, d, false)?);
    }
    let total = 2;
    let lanes: Vec<LatentLane> = refs
        .iter()
        .zip(&states)
        .map(|((spec, _), st)| st.dispatch_lane(spec, spec.prefix))
        .collect();
    // Write both lanes (packed), then attention run 1.
    let kv_a = up_f32(
        gpu,
        &pack_plane(&refs, |d| &d.kv_a, width, total),
        &[total, width],
    )?;
    let proj = up_f32(
        gpu,
        &pack_plane(&refs, |d| &d.proj, per, total),
        &[total, per],
    )?;
    let q = up_f32(
        gpu,
        &pack_plane(&refs, |d| &d.q, dqk_row, total),
        &[total, dqk_row],
    )?;
    let y = alloc_f32(gpu, total * dv_row)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::SplitKvLanes {
            geometry: g,
            lanes: lanes.clone(),
            kv_a: &kv_a,
            gamma: &ctx.gamma,
            eps: EPS,
            rows: total,
        },
    )
    .map_err(he)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::DecompressLanes {
            geometry: g,
            lanes: lanes.clone(),
            projected: &proj,
            rows: total,
        },
    )
    .map_err(he)?;
    let run_attn = |gpu: &mut Gpu, lanes: Vec<LatentLane>| -> Result<(), String> {
        execute_latent_attention(
            gpu,
            &LatentAttentionOp::AttentionLanes {
                geometry: g,
                lanes,
                q: &q,
                y: &y,
                scale: ctx.scale,
                route: AttentionRoute::Tiled {
                    workspace: Some(&ctx.ws),
                },
                decode_exact_max: 0,
                rows: total,
            },
        )
        .map_err(he)
    };
    run_attn(gpu, lanes.clone())?;
    let y1 = download(gpu, &y)?;

    // Change lane B's row: new kv_a/proj data for lane B only, rewritten at
    // the same position, then attention run 2. The rewrite call packs lane B
    // at row_start 0 of its own one-row planes.
    let mut rng = Rng(seed ^ 0x1501);
    let b_kv: Vec<f32> = rng.bf16(width, -1.0, 1.0);
    let b_proj: Vec<f32> = rng.bf16(per, -1.0, 1.0);
    let kv_b = up_f32(gpu, &b_kv, &[1, width])?;
    let proj_b = up_f32(gpu, &b_proj, &[1, per])?;
    let lane_b_rewrite = LatentLane {
        row_start: 0,
        cache: states[1].cache_view(specs[1].prefix),
        mirror: Some(states[1].mirror_view()),
        range: RowRange::NewRows { count: 1 },
    };
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::SplitKvLanes {
            geometry: g,
            lanes: vec![lane_b_rewrite],
            kv_a: &kv_b,
            gamma: &ctx.gamma,
            eps: EPS,
            rows: 1,
        },
    )
    .map_err(he)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::DecompressLanes {
            geometry: g,
            lanes: vec![lane_b_rewrite],
            projected: &proj_b,
            rows: 1,
        },
    )
    .map_err(he)?;
    run_attn(gpu, lanes)?;
    let y2 = download(gpu, &y)?;

    let row = dv_row * 4;
    let a_same = diff_bytes(&y1[..row], &y2[..row]) == 0;
    let b_changed = diff_bytes(&y1[row..2 * row], &y2[row..2 * row]) > 0;
    let pass = a_same && b_changed;
    if !a_same {
        println!("isolation: FAIL (lane A's output moved with lane B's cache)");
    }
    if !b_changed {
        println!("isolation: FAIL (lane B's output did not move: no control)");
    }
    for t in [kv_a, proj, q, y, kv_b, proj_b] {
        let _ = gpu.free_tensor(t);
    }
    free_lanes(gpu, states);
    println!("isolation: {}", if pass { "PASS" } else { "FAIL" });
    Ok(pass)
}

/// The negative control: the packed query plane with two lanes' rows swapped
/// must MISMATCH the singleton arm.
fn run_control(gpu: &mut Gpu, ctx: &Ctx, seed: u64) -> Result<bool, String> {
    let g = ctx.g;
    let width = g.row_width();
    let per = g.n_heads * (g.nope + g.v_dim);
    let dqk_row = g.n_heads * g.qk_dim();
    let dv_row = g.n_heads * g.v_dim;
    let specs = [
        LaneSpec {
            row_start: 0,
            prefix: 7,
            count: 1,
        },
        LaneSpec {
            row_start: 1,
            prefix: 40,
            count: 1,
        },
    ];
    let data: Vec<LaneData> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| LaneData::new(&g, s, seed ^ ((i as u64) << 32)))
        .collect();
    let refs: Vec<(LaneSpec, &LaneData)> = specs.iter().copied().zip(data.iter()).collect();
    let mut arm_a = Vec::new();
    let mut arm_b = Vec::new();
    for (spec, d) in &refs {
        arm_a.push(make_lane(gpu, &g, spec, d, false)?);
        arm_b.push(make_lane(gpu, &g, spec, d, false)?);
    }
    let total = 2;
    let lanes_a: Vec<LatentLane> = refs
        .iter()
        .zip(&arm_a)
        .map(|((spec, _), st)| st.dispatch_lane(spec, spec.prefix))
        .collect();
    // Identical writes in both arms.
    let kv_a = up_f32(
        gpu,
        &pack_plane(&refs, |d| &d.kv_a, width, total),
        &[total, width],
    )?;
    let proj = up_f32(
        gpu,
        &pack_plane(&refs, |d| &d.proj, per, total),
        &[total, per],
    )?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::SplitKvLanes {
            geometry: g,
            lanes: lanes_a.clone(),
            kv_a: &kv_a,
            gamma: &ctx.gamma,
            eps: EPS,
            rows: total,
        },
    )
    .map_err(he)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::DecompressLanes {
            geometry: g,
            lanes: lanes_a.clone(),
            projected: &proj,
            rows: total,
        },
    )
    .map_err(he)?;
    for (i, (spec, d)) in refs.iter().enumerate() {
        let kv1 = up_f32(gpu, &d.kv_a, &[spec.count, width])?;
        let pj1 = up_f32(gpu, &d.proj, &[spec.count, per])?;
        execute_latent_attention(
            gpu,
            &LatentAttentionOp::SplitKv {
                geometry: g,
                cache: arm_b[i].cache_view(spec.prefix),
                kv_a: &kv1,
                gamma: &ctx.gamma,
                rows: spec.count,
                eps: EPS,
            },
        )
        .map_err(he)?;
        execute_latent_attention(
            gpu,
            &LatentAttentionOp::Decompress {
                geometry: g,
                cache: arm_b[i].cache_view(spec.prefix),
                mirror: arm_b[i].mirror_view(),
                expansion: KvExpansion::External { projected: &pj1 },
                range: RowRange::NewRows { count: spec.count },
            },
        )
        .map_err(he)?;
        let _ = gpu.free_tensor(kv1);
        let _ = gpu.free_tensor(pj1);
    }
    // Swapped query rows in the packed arm.
    let mut q_swapped = pack_plane(&refs, |d| &d.q, dqk_row, total);
    {
        let (first, rest) = q_swapped.split_at_mut(dqk_row);
        first.swap_with_slice(&mut rest[..dqk_row]);
    }
    let q_packed = up_f32(gpu, &q_swapped, &[total, dqk_row])?;
    let y_packed = alloc_f32(gpu, total * dv_row)?;
    execute_latent_attention(
        gpu,
        &LatentAttentionOp::AttentionLanes {
            geometry: g,
            lanes: lanes_a,
            q: &q_packed,
            y: &y_packed,
            scale: ctx.scale,
            route: AttentionRoute::Tiled {
                workspace: Some(&ctx.ws),
            },
            decode_exact_max: 0,
            rows: total,
        },
    )
    .map_err(he)?;
    let y_a = download(gpu, &y_packed)?;
    let mut mismatch = 0usize;
    for (i, (spec, d)) in refs.iter().enumerate() {
        let q1 = up_f32(gpu, &d.q, &[spec.count, dqk_row])?;
        let y1 = alloc_f32(gpu, spec.count * dv_row)?;
        execute_latent_attention(
            gpu,
            &LatentAttentionOp::Attention {
                geometry: g,
                cache: arm_b[i].cache_view(spec.prefix),
                mirror: Some(arm_b[i].mirror_view()),
                q: &q1,
                y: &y1,
                rows: spec.count,
                scale: ctx.scale,
                route: AttentionRoute::Tiled {
                    workspace: Some(&ctx.ws),
                },
            },
        )
        .map_err(he)?;
        let y_b = download(gpu, &y1)?;
        let start = spec.row_start * dv_row * 4;
        mismatch += diff_bytes(&y_a[start..start + spec.count * dv_row * 4], &y_b);
        let _ = gpu.free_tensor(q1);
        let _ = gpu.free_tensor(y1);
    }
    let pass = mismatch > 0;
    println!(
        "control: {} (swapped rows gave {mismatch} differing bytes)",
        if pass { "PASS" } else { "FAIL" }
    );
    for t in [kv_a, proj, q_packed, y_packed] {
        let _ = gpu.free_tensor(t);
    }
    free_lanes(gpu, arm_a);
    free_lanes(gpu, arm_b);
    Ok(pass)
}

fn main() {
    let mut seed = 0x1819u64;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--seed" && i + 1 < args.len() {
            let raw = args[i + 1].as_str();
            seed = match raw.strip_prefix("0x") {
                Some(hex) => u64::from_str_radix(hex, 16).expect("seed"),
                None => raw.parse().expect("seed"),
            };
            i += 2;
        } else {
            eprintln!("usage: mla_lanes_oracle [--seed U64]");
            std::process::exit(2);
        }
    }
    let g = raon_mla_geometry();
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("mla_lanes_oracle: no GPU: {e}");
            std::process::exit(2);
        }
    };
    println!("mla_lanes_oracle: arch {} seed {seed:#x}", gpu.arch);
    let ctx = match Ctx::new(&mut gpu, g, seed) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("mla_lanes_oracle: setup: {e}");
            std::process::exit(2);
        }
    };
    let mut pass = true;
    let all_routes = [
        RouteKind::TiledFlash,
        RouteKind::TiledExact,
        RouteKind::Reference,
        RouteKind::AbsorbedFlash,
        RouteKind::AbsorbedExact,
    ];
    let mut run =
        |name: &str, specs: &[LaneSpec], q8: bool, routes: &[RouteKind], salt: u64| -> bool {
            match run_case(&mut gpu, &ctx, name, specs, q8, routes, seed ^ salt) {
                Ok(p) => p,
                Err(e) => {
                    println!("{name}: FAIL ({e})");
                    false
                }
            }
        };
    pass &= run(
        "ar",
        &[
            LaneSpec {
                row_start: 0,
                prefix: 7,
                count: 1,
            },
            LaneSpec {
                row_start: 1,
                prefix: 40,
                count: 1,
            },
            LaneSpec {
                row_start: 2,
                prefix: 123,
                count: 1,
            },
        ],
        false,
        &all_routes,
        0xA2,
    );
    let verify_specs = [
        LaneSpec {
            row_start: 0,
            prefix: 5,
            count: 1,
        },
        LaneSpec {
            row_start: 1,
            prefix: 17,
            count: 2,
        },
        LaneSpec {
            row_start: 3,
            prefix: 64,
            count: 3,
        },
        LaneSpec {
            row_start: 6,
            prefix: 200,
            count: 4,
        },
    ];
    pass &= run("verify", &verify_specs, false, &all_routes, 0xB1);
    pass &= run(
        "verify_q8",
        &verify_specs,
        true,
        &[
            RouteKind::TiledFlash,
            RouteKind::TiledExact,
            RouteKind::AbsorbedFlash,
        ],
        0xC3,
    );
    // Permutation: the lanes vec ordered against the row_start order.
    // Rows: lane 0 takes 1..3, lane 1 takes 0..1, lane 2 takes 3..6; the vec
    // order [1, 0, 3] is not the row_start order and no rows overlap.
    pass &= run(
        "permutation",
        &[
            LaneSpec {
                row_start: 1,
                prefix: 11,
                count: 2,
            },
            LaneSpec {
                row_start: 0,
                prefix: 22,
                count: 1,
            },
            LaneSpec {
                row_start: 3,
                prefix: 33,
                count: 3,
            },
        ],
        false,
        &all_routes,
        0xD4,
    );
    drop(run);
    for (name, f) in [
        (
            "refusal",
            run_refusal as fn(&mut Gpu, &Ctx, u64) -> Result<bool, String>,
        ),
        ("overwrite", run_overwrite),
        ("isolation", run_isolation),
        ("control", run_control),
    ] {
        match f(&mut gpu, &ctx, seed ^ 0xF00D) {
            Ok(p) => pass &= p,
            Err(e) => {
                println!("{name}: FAIL ({e})");
                pass = false;
            }
        }
    }
    println!("mla_lanes_oracle: {}", if pass { "PASS" } else { "FAIL" });
    std::process::exit(if pass { 0 } else { 1 });
}
