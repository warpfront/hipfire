// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The exact verify window's N-row forward (`DESIGN.md` §4, slice B3).
//!
//! [`forward_window_rows`] runs `N` consecutive rows through the 48 visits
//! visit by visit (the blocked prefill's structure: row-batched glue, which is
//! row-exact), but at every site that is not row-exact in the blocked
//! prefill the arithmetic is the shipped one-row C1 call's, per row:
//!
//! * **dense** (q/k/v/rel/gate/o projections): each row is the singleton MQ4
//!   GEMV (`weight_gemv_prerotated`; on gfx1201 the fused one-row launch), or,
//!   with [`WindowSites::dense`], the exact few-row tile that reads each
//!   weight once for all rows with the singleton's per-row arithmetic
//!   (`gemv_mq4g256v2_rows_x4` on gfx1151/gfx1201, the x-batched scalar GEMV
//!   on gfx1100);
//! * **attention**: the KV row is committed to its ring slot and the split-KV
//!   decode attention of row `i` runs over row `i`'s gather map, in position
//!   order, so a later row's ring write never reaches an earlier row's keys;
//! * **experts**: each row runs the one-row grouped route (the fused route-row
//!   producer on gfx1201), or, with [`WindowSites::experts`], one grouped
//!   producer + GEMM over every row's slots (one weight read per union
//!   expert);
//! * **head**: each row is the singleton LM-head GEMV, or, with
//!   [`WindowSites::head`], the few-row tile.
//!
//! Every other op (mix, norms, controllers, sinks, router, conv, clips,
//! SiTU, combine) is the batched row-exact kernel. The window's oracle is
//! `tests/verify_window_hw.rs`: every row's logits, taps and state against the
//! shipped C1 rows.

use super::*;
use hipfire_dispatch::ops::verify_rows;

/// Which sites run the exact N-row tile instead of the per-row C1 call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowSites {
    /// Dense q/k/v/rel/gate/o projections.
    pub dense: bool,
    /// Routed experts (grouped producer + GEMMs over all rows' slots).
    pub experts: bool,
    /// LM head.
    pub head: bool,
}

impl WindowSites {
    /// Every site per-row C1 (the interleaved N x C1 window).
    pub const ROWS: Self = Self {
        dense: false,
        experts: false,
        head: false,
    };

    /// Parse `rows` or a comma list of `dense`, `experts`, `head`.
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut r = Self::ROWS;
        for t in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            match t {
                "rows" => {}
                "dense" => r.dense = true,
                "experts" => r.experts = true,
                "head" => r.head = true,
                "all" => {
                    r = Self {
                        dense: true,
                        experts: true,
                        head: true,
                    }
                }
                other => return Err(format!("window sites: unknown site {other}")),
            }
        }
        Ok(r)
    }
}

/// What the window's head returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowHead {
    /// No head: state and taps only.
    None,
    /// The unpadded post-softcap logits of every row.
    Logits,
}

/// The conv-history snapshot bank of the open window (`[max_rows][n_visit]
/// [conv_bytes]`, slot 0 = the entry state): the window fills slots
/// `1..rows` visit by visit.
#[derive(Clone, Copy)]
pub struct WindowJournal<'a> {
    pub bank: &'a GpuTensor,
    pub n_visit: usize,
    pub conv_bytes: usize,
}

pub(super) struct WindowCtx<'a> {
    pub(super) sites: WindowSites,
    /// Decode gather maps of row `i` (position `p + i`).
    pub(super) maps: Vec<RowMaps>,
    pub(super) journal: Option<WindowJournal<'a>>,
}

const WIN_MODULE: &str = "inkling2_window";
const WIN_SYM: &str = "ink_win_kv_commit_row";
const WIN_SRC: &str = r#"
#include <hip/hip_runtime.h>
struct Planes8 { unsigned short* p[8]; };
// Commit row `row` of the F16 staged K/V `[nkv, rows, 128]` to its ring slot
// `(pos % ring_rows)` of every head plane.
extern "C" __global__ void ink_win_kv_commit_row(
    const unsigned short* __restrict__ ks, const unsigned short* __restrict__ vs,
    Planes8 kc, Planes8 vc, int rows, int row, int pos, int ring_rows)
{
    const int idx = (int)(blockIdx.x * 256 + threadIdx.x);
    if (idx >= 1024) return;
    const int h = idx >> 7;
    const int d = idx & 127;
    const size_t src = ((size_t)h * rows + row) * 128 + d;
    const size_t dst = (size_t)(pos % ring_rows) * 128 + d;
    kc.p[h][dst] = ks[src];
    vc.p[h][dst] = vs[src];
}
"#;

fn ensure_window_kernels(gpu: &mut Gpu) -> Result<(), String> {
    gpu.ensure_kernel_public(WIN_MODULE, WIN_SRC, WIN_SYM)
        .map_err(|e| format!("inkling2 window: kernel {WIN_SYM}: {e:?}"))
}

// ---------------------------------------------------------------------------
// Dense
// ---------------------------------------------------------------------------

/// The tile's weight contract: MQ4G256V2 at `k`. The dense sites also carry an
/// AWQ sidecar (their producers ran before the call); the LM head has none.
fn mq4_typed(w: &WeightTensor, k: usize) -> Result<(), String> {
    if w.gpu_dtype != DType::MQ4G256V2 || w.k != k {
        return Err(format!(
            "inkling2 window: tile needs MQ4G256V2 at k {k}, got {:?} k {}",
            w.gpu_dtype, w.k
        ));
    }
    Ok(())
}

/// The exact few-row tile over up to four matrices that read the same rotated
/// `[rows, k]` F32 `x`: every output element is bitwise the singleton GEMV of
/// that row on this card.
fn mq4_tile(
    gpu: &mut Gpu,
    parts: &[(&WeightTensor, &GpuTensor)],
    x: &GpuTensor,
    k: usize,
    rows: usize,
) -> Result<(), String> {
    for &(w, _) in parts {
        mq4_typed(w, k)?;
    }
    if gpu.arch_caps.is_gfx1100() {
        for &(w, y) in parts {
            hip(
                verify_rows::xbatch(gpu, &w.buf, x, y, w.m, k, rows),
                "window dense xbatch",
            )?;
        }
        return Ok(());
    }
    let first = parts.first().ok_or("inkling2 window: empty tile")?;
    let none = (&first.0.buf, first.1, 0usize);
    let mut p = [none; 4];
    for (slot, &(w, y)) in p.iter_mut().zip(parts) {
        *slot = (&w.buf, y, w.m);
    }
    hip(
        verify_rows::rows_x4(gpu, p, x, k, rows),
        "window dense rows tile",
    )
}

/// The singleton GEMV of one row of a pre-rotated projection.
fn dense_row(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    r: usize,
) -> Result<(), String> {
    let xr = view(x, r * w.k, &[w.k])?;
    let yr = view(y, r * w.m, &[w.m])?;
    hip(
        weight_gemv_prerotated(gpu, w, &xr, Some(&xr), &yr),
        "window dense gemv",
    )
}

/// `(w, x_rot [rows, k], y [rows, m])` projections of one visit's attention
/// inputs (q, k, v, rel, gate): the tile (grouped by shared `x`, four per
/// launch; more than one row, since at one row the per-row call is the
/// shipped C1 and the tile is slower) or, per row, what C1 runs at one row.
pub(super) fn dense_group(
    gpu: &mut Gpu,
    tile: bool,
    ps: &[(&WeightTensor, &GpuTensor, &GpuTensor)],
    rows: usize,
) -> Result<(), String> {
    if tile && rows > 1 {
        let mut done = vec![false; ps.len()];
        for i in 0..ps.len() {
            if done[i] {
                continue;
            }
            let x = ps[i].1;
            let mut parts: Vec<(&WeightTensor, &GpuTensor)> = Vec::new();
            for (j, p) in ps.iter().enumerate().skip(i) {
                if !done[j] && p.1.buf.as_ptr() == x.buf.as_ptr() && p.0.k == ps[i].0.k {
                    done[j] = true;
                    parts.push((p.0, p.2));
                    if parts.len() == 4 {
                        break;
                    }
                }
            }
            mq4_tile(gpu, &parts, x, ps[i].0.k, rows)?;
        }
        return Ok(());
    }
    for r in 0..rows {
        if gpu.arch_caps.is_gfx1201() {
            let k = ps[0].0.k;
            let views: Vec<(GpuTensor, GpuTensor)> = ps
                .iter()
                .map(|&(w, x, y)| Ok((view(x, r * k, &[k])?, view(y, r * w.m, &[w.m])?)))
                .collect::<Result<_, String>>()?;
            let row_ps: Vec<_> = ps
                .iter()
                .zip(&views)
                .map(|(&(w, _, _), (xr, yr))| (w, xr, yr))
                .collect();
            gemv_one_row(gpu, &row_ps)?;
        } else {
            for &(w, x, y) in ps {
                dense_row(gpu, w, x, y, r)?;
            }
        }
    }
    Ok(())
}

/// One pre-rotated projection (the attention output `wo`).
pub(super) fn dense_single(
    gpu: &mut Gpu,
    tile: bool,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    if tile && rows > 1 {
        return mq4_tile(gpu, &[(w, y)], x, w.k, rows);
    }
    for r in 0..rows {
        dense_row(gpu, w, x, y, r)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// Attention of the window's rows over their staged K/V (F16 `[nkv, rows, hd]`
/// or Q8 `[rows][row bytes]`): row `i` commits its key/value to the ring, then
/// the decode attention of row `i` runs over row `i`'s gather map.
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_rows(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    layer: &Inkling2GpuLayer,
    gs: &mut Inkling2GpuState,
    ar: &mut Arena,
    w: &WindowCtx<'_>,
    visit: usize,
    p: usize,
    n: usize,
    q: T,
    r: T,
    sinks: T,
    staged: (T, T),
    attn_heads: T,
) -> Result<(), String> {
    let nkv = cfg.n_head_kv;
    let ring = gs.visit_rows[visit];
    for i in 0..n {
        if gs.kv_codec.is_q8() {
            // Q8 rows are already in the shared plane layout: a byte copy.
            let row = INKLING2_Q8_ROW_BYTES;
            let slot = swa_slot(p + i, ring);
            for (stage, planes) in [
                (staged.0, &gs.k_cache[visit]),
                (staged.1, &gs.v_cache[visit]),
            ] {
                hip(
                    gpu.memcpy_dtod_at_auto(
                        &planes[0].buf,
                        slot * row,
                        &ar.get(stage).buf,
                        i * row,
                        row,
                    ),
                    "window kv q8 commit",
                )?;
            }
        } else {
            let mut b = KernargBlob::new();
            b.push_ptr(ptr(ar.get(staged.0)));
            b.push_ptr(ptr(ar.get(staged.1)));
            for h in 0..nkv {
                b.push_ptr(ptr(&gs.k_cache[visit][h]));
            }
            for h in 0..nkv {
                b.push_ptr(ptr(&gs.v_cache[visit][h]));
            }
            b.push_i32(n as i32);
            b.push_i32(i as i32);
            b.push_i32((p + i) as i32);
            b.push_i32(ring as i32);
            launch(gpu, WIN_SYM, [4, 1, 1], [256, 1, 1], 0, b)?;
        }
        kv_tags(gs, visit, p + i, 1);
        attn_one_row(
            gpu, cfg, layer, gs, ar, &w.maps[i], i, visit, q, r, sinks, attn_heads,
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Experts
// ---------------------------------------------------------------------------

/// Routed experts of the window: the grouped producer + GEMMs over every row's
/// slots ([`WindowSites::experts`]), or one one-row grouped route per row.
#[allow(clippy::too_many_arguments)]
pub(super) fn experts(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    w: &WindowCtx<'_>,
    layer: &Inkling2GpuLayer,
    ar: &mut Arena,
    ffn_normed: T,
    route: Route,
    moe_raw: T,
) -> Result<(), String> {
    if w.sites.experts {
        return experts_rows(gpu, c, layer, ar, ffn_normed, route, moe_raw);
    }
    let cfg = c.cfg;
    let (e, n_exp, k_top) = (cfg.n_embd, cfg.n_experts, cfg.n_expert_used);
    let one = BlockCtx {
        rows: 1,
        row_maps: None,
        win: None,
        ..*c
    };
    for i in 0..c.rows {
        let ffn = view(ar.get(ffn_normed), i * e, &[e])?;
        let logits = view(ar.get(route.logits), i * n_exp, &[n_exp])?;
        let idx = view(ar.get(route.idx), i * k_top, &[k_top])?;
        let wts = view(ar.get(route.w), i * k_top, &[k_top])?;
        let raw = view(ar.get(moe_raw), i * e, &[e])?;
        let (ffn, logits, idx, wts, raw) = (
            ar.push(ffn),
            ar.push(logits),
            ar.push(idx),
            ar.push(wts),
            ar.push(raw),
        );
        let ri = Route {
            logits,
            idx,
            w: wts,
        };
        experts_rows(gpu, &one, layer, ar, ffn, ri, raw)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Head
// ---------------------------------------------------------------------------

/// The LM head over the window's rows: the few-row tile or the singleton per
/// row, softcap, host download of each row's unpadded logits.
pub(super) fn head_rows(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    w: &WindowCtx<'_>,
    o: &Owned,
    head: HeadRows,
) -> Result<Vec<(usize, Vec<f32>)>, String> {
    let cfg = c.cfg;
    let gw = c.gw;
    let n = c.rows;
    let e = cfg.n_embd;
    let r0 = match head {
        HeadRows::None => return Ok(Vec::new()),
        HeadRows::Last => n - 1,
        HeadRows::From(f) => f.min(n),
    };
    let rows = n - r0;
    if rows == 0 {
        return Ok(Vec::new());
    }
    if gw.output_query.buf.size() / 4 != e {
        return Err(format!(
            "inkling2 window: output_query len {} != {e}",
            gw.output_query.buf.size() / 4
        ));
    }
    let x = o.x.as_ref().ok_or("inkling2 window: missing x")?;
    let mut ar = Arena::default();
    let r = (|| -> Result<Vec<(usize, Vec<f32>)>, String> {
        let mut states = Vec::with_capacity(o.blocks.len() + 1);
        for b in o.blocks.iter().chain(std::iter::once(x)) {
            states.push(view(b, r0 * e, &[rows, e])?);
        }
        let refs: Vec<&GpuTensor> = states.iter().collect();
        let hidden = ar.f32(gpu, rows * e, "hidden")?;
        head_hidden(gpu, cfg, gw, &refs, ar.get(hidden), rows)?;
        let vocab = cfg.vocab_size;
        let logits = ar.f32(gpu, rows * vocab, "logits")?;
        let wt = &gw.unembed;
        if w.sites.head && rows > 1 {
            hip(gpu.ensure_mq_signs(), "mq signs")?;
            let x_rot = ar.f32(gpu, rows * wt.k, "head_rot")?;
            hip(
                hipfire_runtime::llama::rotate_x_mq_batched_for(
                    gpu,
                    wt,
                    ar.get(hidden),
                    ar.get(x_rot),
                    wt.k,
                    rows,
                ),
                "window head rotate",
            )?;
            gpu.scratch
                .invalidate_x_caches_for(ar.get(x_rot).buf.as_ptr());
            mq4_tile(gpu, &[(wt, ar.get(logits))], ar.get(x_rot), wt.k, rows)?;
        } else {
            for i in 0..rows {
                let hv = view(ar.get(hidden), i * e, &[e])?;
                let lv = view(ar.get(logits), i * vocab, &[vocab])?;
                linear(gpu, wt, &hv, &lv, 1, true)?;
            }
        }
        hip(
            gpu.logit_softcap_f32(ar.get(logits), rows * vocab, cfg.softcap),
            "softcap",
        )?;
        let host = hip(
            gpu.download_f32(&view(ar.get(logits), 0, &[rows * vocab])?),
            "logits download",
        )?;
        Ok((0..rows)
            .map(|i| {
                (
                    c.p + r0 + i,
                    host[i * vocab..i * vocab + cfg.unpadded_vocab_size].to_vec(),
                )
            })
            .collect())
    })();
    ar.free(gpu);
    r
}

// ---------------------------------------------------------------------------
// Conv journal
// ---------------------------------------------------------------------------

/// Fill the window's conv snapshots of one visit: slot `j` (`1..rows`) = the
/// entry history (slot 0) advanced by the first `j` rows' raw inputs.
pub(super) fn journal_conv(
    gpu: &mut Gpu,
    j: &WindowJournal<'_>,
    visit: usize,
    streams: &[(&GpuTensor, usize, usize)],
    rows: usize,
) -> Result<(), String> {
    for jj in 1..rows {
        let dst = (jj * j.n_visit + visit) * j.conv_bytes;
        hip(
            gpu.memcpy_dtod_at_auto(
                &j.bank.buf,
                dst,
                &j.bank.buf,
                visit * j.conv_bytes,
                j.conv_bytes,
            ),
            "window conv snapshot copy",
        )?;
        let state = GpuTensor {
            buf: j.bank.buf.byte_view(dst, j.conv_bytes),
            shape: vec![j.conv_bytes / 4],
            dtype: DType::F32,
        };
        hip(
            gpu.inkling2_fz_conv_state(streams, &state, INKLING2_CONV_WIDTH, jj),
            "window conv snapshot",
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

/// Run `ids` at positions `start_pos..start_pos + ids.len()` (the session
/// cursor) as one exact window: state and cursor advance as `N` shipped
/// one-row calls would; `taps` (`[N, 4, n_embd]` F32) receives every row's
/// DSpark taps; the returned vector holds each row's unpadded logits when
/// `head` is [`WindowHead::Logits`]. With a `journal`, the conv-history
/// snapshots `1..N` of the open window are written along the way.
#[allow(clippy::too_many_arguments)]
pub fn forward_window_rows(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    ids: &[u32],
    start_pos: usize,
    sites: WindowSites,
    head: WindowHead,
    taps: Option<&GpuTensor>,
    journal: Option<WindowJournal<'_>>,
) -> Result<Vec<Vec<f32>>, String> {
    forward_window_rows_traced(
        bundle, gpu, ids, start_pos, sites, head, taps, journal, None,
    )
}

/// [`forward_window_rows`] that also fills `trace[visit]` with every visit's
/// output rows (`[rows * n_embd]` F32), as [`forward_prefill_gpu_with`] does
/// (evidence: localizes the first visit where a site departs from C1).
#[allow(clippy::too_many_arguments)]
pub fn forward_window_rows_traced(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    ids: &[u32],
    start_pos: usize,
    sites: WindowSites,
    head: WindowHead,
    taps: Option<&GpuTensor>,
    journal: Option<WindowJournal<'_>>,
    mut trace: Option<&mut Vec<Vec<f32>>>,
) -> Result<Vec<Vec<f32>>, String> {
    let n = ids.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if !prefill_supported(bundle, gpu) {
        return Err("inkling2 window: the blocked prefill is not available on this load".into());
    }
    if let Some(t) = taps {
        if t.dtype != DType::F32 || t.buf.size() < n * TAP_ROW * 4 {
            return Err(format!(
                "inkling2 window: taps must be F32 with {n} rows x {TAP_ROW}"
            ));
        }
    }
    let cfg = bundle.config.clone();
    let gw = bundle
        .gpu_weights
        .as_ref()
        .ok_or("inkling2 window: no gpu weights")?;
    let gs = bundle
        .gpu_state
        .as_mut()
        .ok_or("inkling2 window: no gpu state")?;
    if gs.verify_open {
        return Err("inkling2 window: a verify window is open on this state".into());
    }
    if start_pos != gs.seq_pos {
        return Err(format!(
            "inkling2 window: start_pos {start_pos} != seq_pos {} (out-of-order)",
            gs.seq_pos
        ));
    }
    let routes = gs.prefill_routes;
    let Some(scratch) = gs.prefill_scratch.take() else {
        return Err("inkling2 window: this load has no prefill scratch".into());
    };
    if n > scratch.rows {
        let rows = scratch.rows;
        gs.prefill_scratch = Some(scratch);
        return Err(format!(
            "inkling2 window: {n} rows exceed the load's prefill scratch ({rows} rows)"
        ));
    }
    if let Some(t) = trace.as_mut() {
        t.clear();
        t.resize(cfg.loop_cfg.n_slot(), Vec::new());
    }
    let r = (|| {
        ensure_kernels(gpu)?;
        ensure_pf_kernels(gpu)?;
        ensure_window_kernels(gpu)?;
        let saved = pin_dense_route(gpu, routes.dense);
        let ordinary = gpu.ordinary_prefill_enter();
        let r = run_window(
            gpu, &cfg, gw, gs, &scratch, ids, start_pos, sites, head, routes, taps, journal, trace,
        );
        gpu.ordinary_prefill_exit(ordinary);
        gpu.flags = saved;
        r
    })();
    gs.prefill_scratch = Some(scratch);
    r
}

#[allow(clippy::too_many_arguments)]
fn run_window(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &mut Inkling2GpuState,
    scratch: &PrefillScratch,
    ids: &[u32],
    p: usize,
    sites: WindowSites,
    head: WindowHead,
    routes: PrefillRoutes,
    taps: Option<&GpuTensor>,
    journal: Option<WindowJournal<'_>>,
    trace: Option<&mut Vec<Vec<f32>>>,
) -> Result<Vec<Vec<f32>>, String> {
    let n = ids.len();
    let mut maps = Vec::with_capacity(n);
    for i in 0..n {
        match RowMaps::upload(gpu, gs, p + i) {
            Ok(m) => maps.push(m),
            Err(e) => {
                for m in maps {
                    m.free(gpu);
                }
                return Err(e);
            }
        }
    }
    let wctx = WindowCtx {
        sites,
        maps,
        journal,
    };
    let blk_taps = match taps {
        Some(t) => Some(view(t, 0, &[n * TAP_ROW])?),
        None => None,
    };
    let want = match head {
        WindowHead::None => HeadRows::None,
        WindowHead::Logits => HeadRows::From(0),
    };
    let mut o = Owned::default();
    let r = {
        let ctx = BlockCtx {
            cfg,
            gw,
            scratch,
            mode: PrefillMode::BLOCKED,
            routes,
            rows: n,
            p,
            row_maps: None,
            frozen: None,
            taps: blk_taps.as_ref(),
            win: Some(&wctx),
        };
        drive_block(gpu, &ctx, gs, ids, &mut o, want, trace)
    };
    o.free(gpu);
    for m in wctx.maps {
        m.free(gpu);
    }
    Ok(r?.into_iter().map(|(_, l)| l).collect())
}
