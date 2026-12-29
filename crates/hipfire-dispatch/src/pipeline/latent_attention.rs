// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `LatentAttentionOp` / `execute_latent_attention`: the generic latent
//! attention pipeline (split latent/tail, latent row cache, bounded expanded
//! K/V mirrors, unequal QK/V attention with causal offsets, BF16 output gate).
//!
//! One call executes one stage; the caller sequences the stages around its own
//! projections (the query projection and any quantized expansion projector are
//! ordinary projections and stay outside this op):
//!
//! ```text
//! NormRows(q_a out) -> [caller: q = q_b * qlat]
//! SplitKv(kv_a out) -> latent cache row pos+i
//! Decompress(NewRows) | GatherLatent -> [caller projector] -> Decompress(External)
//! Attention(q, mirror) -> Gate(y, g)  -> [caller: o_proj]
//! ```
//!
//! The op borrows persistent buffers and owns nothing. Positions/lengths are a
//! device-resident i32 scalar (rows already cached) that no stage mutates, so
//! every stage is graph-capture safe and performs no host readback/allocation.
//! Decode is the `rows == 1` instance of the same route.

use rdna_compute::latent_attention_tiled::{q8_plane_row_bytes, LatentRows, TiledAttention};
use rdna_compute::{Gpu, GpuTensor};

use crate::types::DispatchError;

/// Independent attention geometry. Nothing here is checkpoint-specific.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentGeometry {
    pub n_heads: usize,
    /// Per-head key channels expanded from the latent.
    pub nope: usize,
    /// Cached channels shared by all heads (plain extra QK channels).
    pub tail: usize,
    /// Per-head value channels (independent of `nope + tail`).
    pub v_dim: usize,
    /// Normalized cached latent channels.
    pub latent: usize,
}

impl LatentGeometry {
    /// Query/key width per head.
    pub fn qk_dim(&self) -> usize {
        self.nope + self.tail
    }
    /// Cache row width (`latent + tail`).
    pub fn row_width(&self) -> usize {
        self.latent + self.tail
    }
    /// Expansion projection output width (`n_heads * (nope + v_dim)`).
    pub fn expanded_width(&self) -> usize {
        self.n_heads * (self.nope + self.v_dim)
    }
    /// Default score scale `(nope + tail)^-0.5`.
    pub fn default_scale(&self) -> f32 {
        (self.qk_dim() as f32).powf(-0.5)
    }
}

/// BF16 latent row cache for one layer/slot, row-major `[capacity_rows, latent+tail]`.
#[derive(Clone, Copy)]
pub struct LatentCache<'a> {
    pub rows: &'a GpuTensor,
    pub capacity_rows: usize,
    /// Device scalar: number of rows already cached before this call.
    pub pos: &'a GpuTensor,
    /// Optional host-known copy of `*pos` for eager callers; enables a
    /// capacity refusal before launch. Capture callers pass `None` and own the
    /// length accounting.
    pub host_pos: Option<usize>,
}

/// Bounded expanded mirrors, token-major, valid for `t < pos`.
/// `capacity_rows` is the number of rows the caller has physically backed
/// (independent of the latent cache's mapped capacity, and a bound rather than
/// a stride, so a mirror can grow by mapping more rows in place). Sized by the
/// caller; never an unconditional max-sequence allocation.
///
/// * `q8 == false`: BF16 planes `knope[t][h][nope]`, `vmir[t][h][v_dim]`.
/// * `q8 == true`: `Raw` byte planes of INT8 codes with one F16 scale per
///   (row, head); a plane row is `n_heads * (width + 2)` bytes, codes then
///   scales (see `rdna_compute::latent_attention_tiled::q8_plane_row_bytes`).
///   Served by the tiled routes only; written by the `External` expansion only.
#[derive(Clone, Copy)]
pub struct ExpandedMirror<'a> {
    pub knope: &'a GpuTensor,
    pub vmir: &'a GpuTensor,
    pub capacity_rows: usize,
    pub q8: bool,
}

/// Which cache rows a stage covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowRange {
    /// Rows `*pos + 0 .. *pos + count` (the rows written this call).
    NewRows { count: usize },
    /// Absolute rows `start .. start + count`.
    Absolute { start: usize, count: usize },
}

/// One lane of a packed latent-attention call (HIPF-1819): the lane's packed
/// rows start at `row_start` in the shared activation planes (`kv_a`, `q`,
/// `y`, the gathered latent plane, the projected expansion plane) and address
/// the lane's OWN cache, device position, capacity and expanded mirror.
///
/// Query row `i` of a lane sees only that lane's keys, through the lane's
/// local position: visible keys are `j <= *pos_lane + i` (the singleton
/// contract, per lane). Each lane is served by the same row-local launches
/// the singleton ops use, over sub-views of the shared planes, so a lane's
/// cache rows, mirror rows and attention output are byte-identical to the
/// separate singleton calls over that lane's rows.
///
/// The weight projections stay outside these ops (as in the singleton route):
/// the caller runs them ONCE over all packed rows, so one shared `kv_b`
/// projection serves every lane.
#[derive(Clone, Copy)]
pub struct LatentLane<'a> {
    /// First packed row of the lane in the shared activation planes.
    pub row_start: usize,
    /// The lane's own latent cache view (rows, device position, capacity).
    pub cache: LatentCache<'a>,
    /// The lane's own expanded mirror. Required by the decompressed routes;
    /// `None` for the absorbed route.
    pub mirror: Option<ExpandedMirror<'a>>,
    /// Which of the lane's cache rows the stage covers. `SplitKvLanes` and
    /// `AttentionLanes` take `NewRows` only (they are position-based, like
    /// their singleton twins); the gather and the mirror scatter also take
    /// `Absolute`.
    pub range: RowRange,
}

impl LatentLane<'_> {
    /// Packed rows of the lane.
    pub fn count(&self) -> usize {
        match self.range {
            RowRange::NewRows { count } | RowRange::Absolute { count, .. } => count,
        }
    }
}

/// How cached latent rows become expanded K_nope/V rows.
#[derive(Clone, Copy)]
pub enum KvExpansion<'a> {
    /// Built-in deterministic dense projector. `weight` is
    /// `[n_heads*(nope+v_dim), latent]` BF16 or F32 (row `h*(nope+v)+e`).
    Dense { weight: &'a GpuTensor },
    /// The caller already ran its own projector on a `GatherLatent` plane;
    /// `projected` is `[count, n_heads*(nope+v_dim)]` F32. This stage only
    /// rounds to BF16 and scatters into the mirrors.
    External { projected: &'a GpuTensor },
}

/// Operands of the absorbed-latent route (PLAN §1.6). The expansion weight is
/// absorbed into the query and the value instead of being applied to every
/// cached row, so attention reads only the latent cache (`latent + tail`
/// BF16 per token) and needs no expanded mirror. Not bit-exact to the
/// decompressed route (different reduction order, no intermediate BF16 K/V
/// rounding, BF16 query operand in the matrix-unit prefill kernel).
#[derive(Clone, Copy)]
pub struct AbsorbOperands<'a> {
    /// BF16 packed expansion weight from `Gpu::latent_attention_absorb_pack`.
    pub packed: &'a GpuTensor,
    /// F32 `[rows, n_heads, latent + tail]` scratch: `[q_nope^T Wk || q_tail]`.
    pub q_abs: &'a GpuTensor,
    /// F32 `[rows, n_heads, latent]` scratch: latent-space context `z`.
    pub z: &'a GpuTensor,
}

/// How a tiled attention stage with `rows > 1` query rows is served.
/// `rows == 1` is always the split-KV decode call, so the choice only matters
/// for multi-row stages (speculative-decode verify, prefill chunks).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MlaRowsRoute {
    /// The tiled causal flash prefill kernel (the default; reordered arithmetic,
    /// not bit-equal to the decode call of the same row).
    #[default]
    Flash,
    /// One multi-row split-KV decode launch (`rows <= LATENT_DECODE_ROWS_CAP`,
    /// needs the split-KV `workspace` sized for `rows`): row `r` is bit-identical
    /// to the rows == 1 decode call at length `*pos + r + 1`, so a verify row
    /// equals the autoregressive decode row bit for bit. The `rows` new cache
    /// rows (and mirror rows) must already be written.
    DecodeExact,
}

/// Which attention kernels serve an [`LatentAttentionOp::Attention`] stage.
#[derive(Clone, Copy)]
pub enum AttentionRoute<'a> {
    /// Deterministic per-head serial kernel over the expanded mirror: the
    /// oracle route.
    Reference,
    /// Tiled causal flash-style prefill (`rows > 1`) / split-KV decode
    /// (`rows == 1`, needs `workspace`) over the expanded mirror. Reordered
    /// arithmetic: inside the BF16 band, not bit-exact to `Reference`.
    Tiled { workspace: Option<&'a GpuTensor> },
    /// [`Self::Tiled`] with an explicit multi-row route; `rows_route: Flash` is
    /// exactly `Tiled`. Opt-in: nothing selects `DecodeExact` implicitly.
    TiledRows {
        workspace: Option<&'a GpuTensor>,
        rows_route: MlaRowsRoute,
    },
    /// Absorbed latent attention (no mirror needed); the tiled kernels run in
    /// latent space and the value expansion is applied to `z`.
    Absorbed {
        ops: AbsorbOperands<'a>,
        workspace: Option<&'a GpuTensor>,
    },
    /// [`Self::Absorbed`] with an explicit multi-row route for its latent-space
    /// attention (`rows_route: Flash` is exactly `Absorbed`).
    AbsorbedRows {
        ops: AbsorbOperands<'a>,
        workspace: Option<&'a GpuTensor>,
        rows_route: MlaRowsRoute,
    },
}

impl AttentionRoute<'_> {
    /// The multi-row route of this attention route (`Flash` unless a `*Rows`
    /// variant says otherwise).
    pub fn rows_route(&self) -> MlaRowsRoute {
        match self {
            AttentionRoute::TiledRows { rows_route, .. }
            | AttentionRoute::AbsorbedRows { rows_route, .. } => *rows_route,
            _ => MlaRowsRoute::Flash,
        }
    }
}

/// One stage of the latent attention pipeline.
pub enum LatentAttentionOp<'a> {
    /// RMS over the full row, BF16-rounded F32 result (`out` may alias `x`).
    NormRows {
        x: &'a GpuTensor,
        gamma: &'a GpuTensor,
        out: &'a GpuTensor,
        rows: usize,
        width: usize,
        eps: f32,
    },
    /// Normalize the latent channels only, append the raw tail, write BF16 row
    /// `*pos + i` of the cache.
    SplitKv {
        geometry: LatentGeometry,
        cache: LatentCache<'a>,
        kv_a: &'a GpuTensor,
        gamma: &'a GpuTensor,
        rows: usize,
        eps: f32,
    },
    /// Cache latent rows → F32 `[count, latent]` plane for an external projector.
    GatherLatent {
        geometry: LatentGeometry,
        cache: LatentCache<'a>,
        range: RowRange,
        out: &'a GpuTensor,
    },
    /// Cache latent rows → expanded BF16 K_nope/V mirror rows.
    Decompress {
        geometry: LatentGeometry,
        cache: LatentCache<'a>,
        mirror: ExpandedMirror<'a>,
        expansion: KvExpansion<'a>,
        range: RowRange,
    },
    /// Attention (query row `i` sees keys `j <= *pos + i`) on the selected
    /// [`AttentionRoute`]. `mirror` is required by `Reference` and `Tiled`.
    Attention {
        geometry: LatentGeometry,
        cache: LatentCache<'a>,
        mirror: Option<ExpandedMirror<'a>>,
        /// `[rows, n_heads, nope+tail]` F32 (BF16-valued).
        q: &'a GpuTensor,
        /// `[rows, n_heads, v_dim]` F32 (BF16-valued).
        y: &'a GpuTensor,
        rows: usize,
        scale: f32,
        route: AttentionRoute<'a>,
    },
    /// `out = bf16(y * bf16(sigmoid(g)))` (`out` may alias `y`).
    Gate {
        y: &'a GpuTensor,
        g: &'a GpuTensor,
        out: &'a GpuTensor,
        elements: usize,
    },
    /// `*pos += rows` on the device: the cache length advance after the last
    /// stage of a call that read it (graph-recordable, no host write).
    Advance { pos: &'a GpuTensor, rows: usize },
    /// Packed-lane cache write: every lane's rows normalize into the lane's
    /// own cache at the lane's own position. `kv_a` holds every lane's rows
    /// packed at its `row_start` (`[rows, latent + tail]` F32). Position-based
    /// (`NewRows` lanes only), like [`Self::SplitKv`].
    SplitKvLanes {
        geometry: LatentGeometry,
        lanes: Vec<LatentLane<'a>>,
        kv_a: &'a GpuTensor,
        gamma: &'a GpuTensor,
        eps: f32,
        /// Total packed rows over all lanes.
        rows: usize,
    },
    /// Packed-lane gather: every lane's `range` rows into one shared F32
    /// `[rows, latent]` plane at the lane's `row_start`, the operand of ONE
    /// shared external (e.g. `kv_b`) projection over all packed rows.
    GatherLatentLanes {
        geometry: LatentGeometry,
        lanes: Vec<LatentLane<'a>>,
        out: &'a GpuTensor,
        /// Total packed rows over all lanes.
        rows: usize,
    },
    /// Packed-lane mirror scatter from ONE shared projected plane: the
    /// external projector output `[rows, n_heads*(nope+v_dim)]` F32 (the shared
    /// `kv_b` projection over the gathered plane) scatters into each lane's own
    /// mirror at the lane's `range` rows. BF16 and Q8 mirrors per lane.
    DecompressLanes {
        geometry: LatentGeometry,
        lanes: Vec<LatentLane<'a>>,
        projected: &'a GpuTensor,
        /// Total packed rows over all lanes.
        rows: usize,
    },
    /// Packed-lane attention: query row `i` of a lane sees only that lane's
    /// keys through the lane's local position (`j <= *pos_lane + i`).
    /// Position-based (`NewRows` lanes only), like [`Self::Attention`]. Each
    /// lane launches the route its own row count takes, so unequal lane spans
    /// (AR rows, unequal DFlash2 verify blocks) are served in one op: a
    /// single-row lane takes the split-KV decode, a lane of
    /// `2..=decode_exact_max` rows the multi-row exact decode, a wider lane
    /// the flash prefill — the route each separate singleton call would take.
    /// The absorbed route reads each lane's own cache; its packed expansion
    /// weight is shared and its scratch planes are sub-viewed per lane.
    AttentionLanes {
        geometry: LatentGeometry,
        lanes: Vec<LatentLane<'a>>,
        /// `[rows, n_heads, nope+tail]` F32 (BF16-valued), packed at `row_start`.
        q: &'a GpuTensor,
        /// `[rows, n_heads, v_dim]` F32 (BF16-valued), packed at `row_start`.
        y: &'a GpuTensor,
        scale: f32,
        /// The attention route. The `*Rows` variants are refused here: the
        /// per-lane multi-row route comes from `decode_exact_max`.
        route: AttentionRoute<'a>,
        /// Widest lane row count that runs the multi-row exact decode (the
        /// device's row-exact verify width; below 2 disables it). At most
        /// `LATENT_DECODE_ROWS_CAP`.
        decode_exact_max: usize,
        /// Total packed rows over all lanes.
        rows: usize,
    },
    /// Pack a layer's expanded `kv_b` operator (`[latent, n_heads * (nope +
    /// v_dim)]` F32: the projector applied to the identity) into the absorbed
    /// route's BF16 weight. Load time.
    PackAbsorbed {
        geometry: LatentGeometry,
        expanded: &'a GpuTensor,
        packed: &'a GpuTensor,
    },
}

fn refuse(msg: String) -> DispatchError {
    DispatchError::Hip(format!("latent_attention: {msg}"))
}

fn hip(e: hip_bridge::HipError) -> DispatchError {
    DispatchError::Hip(e.to_string())
}

fn check_geometry(g: &LatentGeometry) -> Result<(), DispatchError> {
    if g.n_heads == 0 || g.latent == 0 || g.v_dim == 0 || g.nope + g.tail == 0 {
        return Err(refuse(format!("degenerate geometry {g:?}")));
    }
    Ok(())
}

/// Refuse when the host-known live length exceeds the mirror's admitted rows
/// (device-side kernels additionally clamp, never read/write past the stride).
fn check_mirror(m: &ExpandedMirror<'_>, end: Option<usize>) -> Result<(), DispatchError> {
    if m.capacity_rows == 0 {
        return Err(refuse("expanded mirror capacity is zero".into()));
    }
    if let Some(e) = end {
        if e > m.capacity_rows {
            return Err(refuse(format!(
                "expanded mirror holds {} rows, live length needs {e}",
                m.capacity_rows
            )));
        }
    }
    Ok(())
}

fn check_cache(c: &LatentCache<'_>, rows: usize) -> Result<(), DispatchError> {
    if c.capacity_rows == 0 {
        return Err(refuse("latent cache capacity is zero".into()));
    }
    if let Some(p) = c.host_pos {
        if p.checked_add(rows).map_or(true, |e| e > c.capacity_rows) {
            return Err(refuse(format!(
                "latent cache overflow: pos {p} + {rows} rows > capacity {}",
                c.capacity_rows
            )));
        }
    }
    Ok(())
}

/// Resolve a [`RowRange`] to `(use_device_base, row0, count)`.
fn resolve_range(
    c: &LatentCache<'_>,
    range: RowRange,
) -> Result<(bool, usize, usize), DispatchError> {
    match range {
        RowRange::NewRows { count } => {
            check_cache(c, count)?;
            Ok((true, 0, count))
        }
        RowRange::Absolute { start, count } => {
            if start
                .checked_add(count)
                .map_or(true, |e| e > c.capacity_rows)
            {
                return Err(refuse(format!(
                    "row range {start}+{count} exceeds cache capacity {}",
                    c.capacity_rows
                )));
            }
            Ok((false, start, count))
        }
    }
}

// ── packed lanes (HIPF-1819) ────────────────────────────────────────────────

/// Byte range of a tensor's buffer, for the lane aliasing checks.
fn tensor_bytes(t: &GpuTensor) -> (usize, usize) {
    let base = t.buf.as_ptr() as usize;
    (base, base.saturating_add(t.buf.size()))
}

fn overlaps(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// `rows * per_row` with an overflow refusal.
fn lane_elems(rows: usize, per_row: usize, what: &str) -> Result<usize, DispatchError> {
    rows.checked_mul(per_row).ok_or_else(|| {
        refuse(format!(
            "latent_attention lanes: {what} extent overflows usize"
        ))
    })
}

/// A shared plane holds at least `min_elems` elements of dtype `d`.
fn need_plane(
    t: &GpuTensor,
    d: rdna_compute::DType,
    min_elems: usize,
    what: &str,
) -> Result<(), DispatchError> {
    if t.dtype != d {
        return Err(refuse(format!(
            "latent_attention lanes: {what} must be {d:?}, got {:?}",
            t.dtype
        )));
    }
    if t.numel() < min_elems {
        return Err(refuse(format!(
            "latent_attention lanes: {what} holds {} elements, needs {min_elems}",
            t.numel()
        )));
    }
    Ok(())
}

/// The sub-view of a shared F32 plane at `row_start` keeps the 16-byte
/// alignment the launchers require of their base pointers (4 F32 elements).
fn check_lane_alignment(
    row_start: usize,
    row_elems: usize,
    what: &str,
) -> Result<(), DispatchError> {
    let off = row_start.checked_mul(row_elems).ok_or_else(|| {
        refuse(format!(
            "latent_attention lanes: {what} row offset overflows usize"
        ))
    })?;
    if row_elems != 0 && off % 4 != 0 {
        return Err(refuse(format!(
            "latent_attention lanes: {what} row {row_start} (row width {row_elems} elements) \
             breaks the 16-byte plane alignment"
        )));
    }
    Ok(())
}

/// The shared host checks of every packed-lane op: the lanes' packed rows are
/// disjoint and inside `rows`, each lane's cache range and mirror admission
/// hold, and no lane-state buffer (cache rows, position scalar, K_nope/V
/// mirror planes) aliases any other, across lanes and across roles within one
/// lane. Runs before any launch, so a refusal (capacity, aliasing, geometry)
/// mutates nothing. `need_mirror`: the op reads each lane's expanded mirror.
/// `pos_based`: the op is position-based and takes `NewRows` lanes only.
fn validate_lanes(
    lanes: &[LatentLane<'_>],
    rows: usize,
    need_mirror: bool,
    pos_based: bool,
) -> Result<(), DispatchError> {
    if lanes.is_empty() {
        return Err(refuse("latent_attention lanes: no lanes".into()));
    }
    for (i, lane) in lanes.iter().enumerate() {
        let count = lane.count();
        if count == 0 {
            return Err(refuse(format!(
                "latent_attention lanes: lane {i} has no rows"
            )));
        }
        if lane.row_start.checked_add(count).map_or(true, |e| e > rows) {
            return Err(refuse(format!(
                "latent_attention lanes: lane {i} rows {}..{} outside the {rows} packed rows",
                lane.row_start,
                lane.row_start.saturating_add(count)
            )));
        }
        if pos_based && !matches!(lane.range, RowRange::NewRows { .. }) {
            return Err(refuse(format!(
                "latent_attention lanes: lane {i} takes absolute rows; this op is position-based \
                 (NewRows lanes only)"
            )));
        }
        resolve_range(&lane.cache, lane.range)?;
        if need_mirror {
            let m = lane.mirror.ok_or_else(|| {
                refuse(format!(
                    "latent_attention lanes: lane {i} needs its expanded mirror"
                ))
            })?;
            let end = match lane.range {
                RowRange::Absolute { start, count } => start.checked_add(count),
                RowRange::NewRows { count } => lane.cache.host_pos.map(|p| p + count),
            };
            check_mirror(&m, end)?;
        }
    }
    for (i, lane) in lanes.iter().enumerate() {
        let end = lane.row_start.saturating_add(lane.count());
        for (j, other) in lanes.iter().enumerate().skip(i + 1) {
            let other_end = other.row_start.saturating_add(other.count());
            if lane.row_start < other_end && other.row_start < end {
                return Err(refuse(format!(
                    "latent_attention lanes: lanes {i} and {j} share packed rows"
                )));
            }
        }
    }
    // No two lane-state buffers may alias, across lanes and across roles
    // within one lane (HIPF-2000 S3): with `nope == v_dim` one lane's V
    // mirror can cover another lane's K_nope mirror, and the second scatter
    // would overwrite the first lane's keys.
    let mut state_bufs: Vec<((usize, usize), String)> = Vec::new();
    for (i, lane) in lanes.iter().enumerate() {
        state_bufs.push((tensor_bytes(lane.cache.rows), format!("lane {i} cache")));
        state_bufs.push((
            tensor_bytes(lane.cache.pos),
            format!("lane {i} position scalar"),
        ));
        if let Some(m) = lane.mirror {
            state_bufs.push((tensor_bytes(m.knope), format!("lane {i} K_nope mirror")));
            state_bufs.push((tensor_bytes(m.vmir), format!("lane {i} V mirror")));
        }
    }
    for a in 0..state_bufs.len() {
        let (range_a, what_a) = &state_bufs[a];
        // An empty buffer aliases nothing.
        if range_a.0 == range_a.1 {
            continue;
        }
        for (range_b, what_b) in &state_bufs[a + 1..] {
            if range_b.0 == range_b.1 {
                continue;
            }
            if overlaps(*range_a, *range_b) {
                return Err(refuse(format!(
                    "latent_attention lanes: {what_a} aliases {what_b}"
                )));
            }
        }
    }
    Ok(())
}

/// The multi-row route one lane takes under `decode_exact_max`: the multi-row
/// exact decode for `2..=decode_exact_max` rows, the flash prefill above it
/// (a single-row lane always takes the split-KV decode, whatever this says).
fn lane_rows_route(count: usize, decode_exact_max: usize) -> MlaRowsRoute {
    if count >= 2 && count <= decode_exact_max {
        MlaRowsRoute::DecodeExact
    } else {
        MlaRowsRoute::Flash
    }
}

/// The split-KV workspace a packed-lane attention op needs, refused before any
/// launch: one plane for any single-row lane (the split-KV decode), one plane
/// per row of a lane that takes the multi-row exact decode; the flash
/// prefill and the reference route need none.
fn validate_lane_workspace(
    g: &LatentGeometry,
    lanes: &[LatentLane<'_>],
    route: &AttentionRoute<'_>,
    decode_exact_max: usize,
) -> Result<(), DispatchError> {
    if decode_exact_max > rdna_compute::latent_attention_decode::LATENT_DECODE_ROWS_CAP {
        return Err(refuse(format!(
            "latent_attention lanes: decode_exact_max {decode_exact_max} exceeds the multi-row \
             decode cap {}",
            rdna_compute::latent_attention_decode::LATENT_DECODE_ROWS_CAP
        )));
    }
    let workspace = match route {
        AttentionRoute::Reference => return Ok(()),
        AttentionRoute::Tiled { workspace } | AttentionRoute::Absorbed { workspace, .. } => {
            *workspace
        }
        AttentionRoute::TiledRows { .. } | AttentionRoute::AbsorbedRows { .. } => {
            return Err(refuse(
                "latent_attention lanes: the *Rows routes are refused; the per-lane multi-row \
                 route comes from decode_exact_max"
                    .into(),
            ))
        }
    };
    let mut planes = 0usize;
    for lane in lanes {
        let c = lane.count();
        planes = planes.max(if c == 1 {
            1
        } else if lane_rows_route(c, decode_exact_max) == MlaRowsRoute::DecodeExact {
            c
        } else {
            0
        });
    }
    if planes == 0 {
        return Ok(());
    }
    let ws = workspace.ok_or_else(|| {
        refuse("latent_attention lanes: the decode route needs the split-KV workspace".into())
    })?;
    let need = lane_elems(
        rdna_compute::latent_attention_decode::latent_attention_decode_workspace_elems(
            g.n_heads,
            // The absorbed route attends in latent space: its value view is
            // the latent channels wide, not `v_dim`.
            match route {
                AttentionRoute::Absorbed { .. } | AttentionRoute::AbsorbedRows { .. } => g.latent,
                _ => g.v_dim,
            },
        ),
        planes,
        "split-KV workspace",
    )?;
    if ws.dtype != rdna_compute::DType::F32 || ws.numel() < need {
        return Err(refuse(format!(
            "latent_attention lanes: the split-KV workspace holds {} elements, needs {need} \
             ({planes} planes)",
            ws.numel()
        )));
    }
    Ok(())
}

impl LatentAttentionOp<'_> {
    /// The host checks [`execute_latent_attention`] runs before a stage
    /// launches (geometry, cache bounds, mirror admission, the attention
    /// route's operands); launch-free. `execute_latent_attention` runs it first.
    pub fn validate_for_gpu(&self, _gpu: &Gpu) -> Result<(), DispatchError> {
        self.validate()
    }

    /// [`Self::validate_for_gpu`] without a device (host tests).
    pub fn validate(&self) -> Result<(), DispatchError> {
        match self {
            LatentAttentionOp::NormRows { rows, width, .. } => {
                if *rows == 0 || *width == 0 {
                    return Err(refuse("norm rows with empty geometry".into()));
                }
            }
            LatentAttentionOp::SplitKv {
                geometry,
                cache,
                rows,
                ..
            } => {
                check_geometry(geometry)?;
                check_cache(cache, *rows)?;
            }
            LatentAttentionOp::Attention {
                geometry,
                cache,
                mirror,
                rows,
                route,
                ..
            } => {
                check_geometry(geometry)?;
                check_cache(cache, *rows)?;
                attention_preflight(geometry, cache, mirror.as_ref(), *rows, route)?;
            }
            LatentAttentionOp::GatherLatent {
                geometry,
                cache,
                range,
                ..
            } => {
                check_geometry(geometry)?;
                resolve_range(cache, *range)?;
            }
            LatentAttentionOp::Decompress {
                geometry,
                cache,
                mirror,
                expansion,
                range,
            } => {
                check_geometry(geometry)?;
                let mirror_end = match range {
                    RowRange::Absolute { start, count } => start.checked_add(*count),
                    RowRange::NewRows { count } => cache.host_pos.map(|p| p + *count),
                };
                check_mirror(mirror, mirror_end)?;
                resolve_range(cache, *range)?;
                if mirror.q8 && matches!(expansion, KvExpansion::Dense { .. }) {
                    return Err(refuse(
                        "the dense expansion writes BF16 mirrors only; a Q8 mirror takes the \
                         external expansion"
                            .into(),
                    ));
                }
            }
            LatentAttentionOp::Gate { elements, .. } => {
                if *elements == 0 {
                    return Err(refuse("gate with no elements".into()));
                }
            }
            LatentAttentionOp::Advance { pos, rows } => {
                if *rows == 0 || pos.buf.size() < 4 {
                    return Err(refuse(
                        "position advance needs rows and an i32 counter".into(),
                    ));
                }
            }
            LatentAttentionOp::SplitKvLanes {
                geometry,
                lanes,
                kv_a,
                gamma,
                rows,
                ..
            } => {
                check_geometry(geometry)?;
                validate_lanes(lanes, *rows, false, true)?;
                let width = geometry.row_width();
                need_plane(
                    kv_a,
                    rdna_compute::DType::F32,
                    lane_elems(*rows, width, "kv_a")?,
                    "kv_a plane",
                )?;
                if gamma.numel() < geometry.latent
                    || !matches!(
                        gamma.dtype,
                        rdna_compute::DType::F32 | rdna_compute::DType::BF16
                    )
                {
                    return Err(refuse(
                        "latent_attention lanes: the latent gamma must be F32 or BF16 and hold \
                         the latent channels"
                            .into(),
                    ));
                }
                for lane in lanes.iter() {
                    check_lane_alignment(lane.row_start, width, "kv_a")?;
                }
            }
            LatentAttentionOp::GatherLatentLanes {
                geometry,
                lanes,
                out,
                rows,
            } => {
                check_geometry(geometry)?;
                validate_lanes(lanes, *rows, false, false)?;
                need_plane(
                    out,
                    rdna_compute::DType::F32,
                    lane_elems(*rows, geometry.latent, "gather out")?,
                    "gathered latent plane",
                )?;
                for lane in lanes.iter() {
                    check_lane_alignment(lane.row_start, geometry.latent, "gather out")?;
                }
            }
            LatentAttentionOp::DecompressLanes {
                geometry,
                lanes,
                projected,
                rows,
            } => {
                check_geometry(geometry)?;
                validate_lanes(lanes, *rows, true, false)?;
                let per = geometry.n_heads * (geometry.nope + geometry.v_dim);
                need_plane(
                    projected,
                    rdna_compute::DType::F32,
                    lane_elems(*rows, per, "projected plane")?,
                    "projected expansion plane",
                )?;
                for lane in lanes.iter() {
                    check_lane_alignment(lane.row_start, per, "projected expansion plane")?;
                }
            }
            LatentAttentionOp::AttentionLanes {
                geometry,
                lanes,
                q,
                y,
                route,
                decode_exact_max,
                rows,
                ..
            } => {
                check_geometry(geometry)?;
                let absorbed = matches!(
                    route,
                    AttentionRoute::Absorbed { .. } | AttentionRoute::AbsorbedRows { .. }
                );
                validate_lanes(lanes, *rows, !absorbed, true)?;
                let dqk = geometry.n_heads * geometry.qk_dim();
                let dv = geometry.n_heads * geometry.v_dim;
                need_plane(
                    q,
                    rdna_compute::DType::F32,
                    lane_elems(*rows, dqk, "q")?,
                    "query plane",
                )?;
                need_plane(
                    y,
                    rdna_compute::DType::F32,
                    lane_elems(*rows, dv, "y")?,
                    "output plane",
                )?;
                for lane in lanes.iter() {
                    check_lane_alignment(lane.row_start, dqk, "query plane")?;
                    check_lane_alignment(lane.row_start, dv, "output plane")?;
                    attention_preflight(
                        geometry,
                        &lane.cache,
                        lane.mirror.as_ref(),
                        lane.count(),
                        route,
                    )?;
                }
                validate_lane_workspace(geometry, lanes, route, *decode_exact_max)?;
                if let AttentionRoute::Absorbed { ops, .. }
                | AttentionRoute::AbsorbedRows { ops, .. } = route
                {
                    let qa_row = geometry.n_heads * (geometry.latent + geometry.tail);
                    let z_row = geometry.n_heads * geometry.latent;
                    need_plane(
                        ops.q_abs,
                        rdna_compute::DType::F32,
                        lane_elems(*rows, qa_row, "q_abs")?,
                        "absorbed query scratch",
                    )?;
                    need_plane(
                        ops.z,
                        rdna_compute::DType::F32,
                        lane_elems(*rows, z_row, "z")?,
                        "absorbed context scratch",
                    )?;
                    for lane in lanes.iter() {
                        check_lane_alignment(lane.row_start, qa_row, "absorbed query scratch")?;
                        check_lane_alignment(lane.row_start, z_row, "absorbed context scratch")?;
                    }
                }
            }
            LatentAttentionOp::PackAbsorbed { geometry, .. } => check_geometry(geometry)?,
        }
        Ok(())
    }
}

/// Execute one latent-attention stage.
pub fn execute_latent_attention(
    gpu: &mut Gpu,
    op: &LatentAttentionOp<'_>,
) -> Result<(), DispatchError> {
    op.validate()?;
    match op {
        LatentAttentionOp::NormRows {
            x,
            gamma,
            out,
            rows,
            width,
            eps,
        } => gpu
            .latent_attention_rms_rows(x, gamma, out, *rows, *width, *eps)
            .map_err(hip),
        LatentAttentionOp::SplitKv {
            geometry,
            cache,
            kv_a,
            gamma,
            rows,
            eps,
        } => {
            check_geometry(geometry)?;
            check_cache(cache, *rows)?;
            gpu.latent_attention_split_kv(
                kv_a,
                gamma,
                cache.rows,
                cache.pos,
                *rows,
                geometry.latent,
                geometry.tail,
                *eps,
                cache.capacity_rows,
            )
            .map_err(hip)
        }
        LatentAttentionOp::GatherLatent {
            geometry,
            cache,
            range,
            out,
        } => {
            check_geometry(geometry)?;
            let (dev_base, row0, count) = resolve_range(cache, *range)?;
            gpu.latent_attention_gather_latent(
                cache.rows,
                dev_base.then_some(cache.pos),
                out,
                row0,
                count,
                geometry.latent,
                geometry.tail,
                cache.capacity_rows,
            )
            .map_err(hip)
        }
        LatentAttentionOp::Decompress {
            geometry,
            cache,
            mirror,
            expansion,
            range,
        } => {
            check_geometry(geometry)?;
            let mirror_end = match range {
                RowRange::Absolute { start, count } => start.checked_add(*count),
                RowRange::NewRows { count } => cache.host_pos.map(|p| p + *count),
            };
            check_mirror(mirror, mirror_end)?;
            let (dev_base, row0, count) = resolve_range(cache, *range)?;
            let base = dev_base.then_some(cache.pos);
            if mirror.q8 && matches!(expansion, KvExpansion::Dense { .. }) {
                return Err(refuse(
                    "the dense expansion writes BF16 mirrors only; a Q8 mirror takes the external \
                     expansion"
                        .into(),
                ));
            }
            match expansion {
                KvExpansion::Dense { weight } => gpu
                    .latent_attention_decompress_dense(
                        cache.rows,
                        base,
                        weight,
                        mirror.knope,
                        mirror.vmir,
                        row0,
                        count,
                        geometry.n_heads,
                        geometry.nope,
                        geometry.v_dim,
                        geometry.latent,
                        geometry.tail,
                        cache.capacity_rows,
                        mirror.capacity_rows,
                    )
                    .map_err(hip),
                KvExpansion::External { projected } if mirror.q8 => gpu
                    .latent_attention_scatter_expanded_q8(
                        projected,
                        mirror.knope,
                        mirror.vmir,
                        base,
                        row0,
                        count,
                        geometry.n_heads,
                        geometry.nope,
                        geometry.v_dim,
                        mirror.capacity_rows,
                    )
                    .map_err(hip),
                KvExpansion::External { projected } => gpu
                    .latent_attention_scatter_expanded(
                        projected,
                        mirror.knope,
                        mirror.vmir,
                        base,
                        row0,
                        count,
                        geometry.n_heads,
                        geometry.nope,
                        geometry.v_dim,
                        mirror.capacity_rows,
                    )
                    .map_err(hip),
            }
        }
        LatentAttentionOp::Attention {
            geometry,
            cache,
            mirror,
            q,
            y,
            rows,
            scale,
            route,
        } => {
            check_geometry(geometry)?;
            check_cache(cache, *rows)?;
            attention(
                gpu,
                geometry,
                cache,
                mirror.as_ref(),
                q,
                y,
                *rows,
                *scale,
                route,
            )
        }
        LatentAttentionOp::Gate {
            y,
            g,
            out,
            elements,
        } => gpu.latent_attention_gate(y, g, out, *elements).map_err(hip),
        LatentAttentionOp::Advance { pos, rows } => {
            gpu.device_counter_add_i32(pos, *rows as i32).map_err(hip)
        }
        LatentAttentionOp::SplitKvLanes {
            geometry,
            lanes,
            kv_a,
            gamma,
            eps,
            ..
        } => execute_split_kv_lanes(gpu, geometry, lanes, kv_a, gamma, *eps),
        LatentAttentionOp::GatherLatentLanes {
            geometry,
            lanes,
            out,
            ..
        } => execute_gather_lanes(gpu, geometry, lanes, out),
        LatentAttentionOp::DecompressLanes {
            geometry,
            lanes,
            projected,
            ..
        } => execute_decompress_lanes(gpu, geometry, lanes, projected),
        LatentAttentionOp::AttentionLanes {
            geometry,
            lanes,
            q,
            y,
            scale,
            route,
            decode_exact_max,
            ..
        } => execute_attention_lanes(gpu, geometry, lanes, q, y, *scale, route, *decode_exact_max),
        LatentAttentionOp::PackAbsorbed {
            geometry,
            expanded,
            packed,
        } => gpu
            .latent_attention_absorb_pack(
                expanded,
                packed,
                geometry.n_heads,
                geometry.nope,
                geometry.v_dim,
                geometry.latent,
            )
            .map_err(hip),
    }
}

fn need_mirror<'m, 'a>(
    mirror: Option<&'m ExpandedMirror<'a>>,
    cache: &LatentCache<'_>,
    rows: usize,
    route: &str,
) -> Result<&'m ExpandedMirror<'a>, DispatchError> {
    let m = mirror.ok_or_else(|| {
        refuse(format!(
            "the {route} attention route needs the expanded mirror"
        ))
    })?;
    check_mirror(m, cache.host_pos.map(|p| p + rows))?;
    Ok(m)
}

/// The refusals of [`attention`] that need no device: the mirror a route
/// reads (present, admitted for `host_pos + rows`, BF16 for the reference
/// kernel) and the absorbed route's packed weight. [`attention`] runs it
/// before its first launch and `validate_for_gpu` runs it as preflight.
fn attention_preflight(
    g: &LatentGeometry,
    cache: &LatentCache<'_>,
    mirror: Option<&ExpandedMirror<'_>>,
    rows: usize,
    route: &AttentionRoute<'_>,
) -> Result<(), DispatchError> {
    match route {
        AttentionRoute::Reference => {
            if need_mirror(mirror, cache, rows, "reference")?.q8 {
                return Err(refuse(
                    "the reference attention route does not read a Q8 expanded mirror".into(),
                ));
            }
        }
        AttentionRoute::Tiled { .. } | AttentionRoute::TiledRows { .. } => {
            need_mirror(mirror, cache, rows, "tiled")?;
        }
        AttentionRoute::Absorbed { ops, .. } | AttentionRoute::AbsorbedRows { ops, .. } => {
            let packed_ok = ops.packed.dtype == rdna_compute::DType::BF16
                && ops.packed.numel()
                    >= rdna_compute::latent_attention_absorb::latent_attention_absorb_packed_elems(
                        g.n_heads, g.nope, g.v_dim, g.latent,
                    );
            if !packed_ok {
                return Err(refuse(
                    "absorbed route: packed expansion weight is missing or undersized".into(),
                ));
            }
        }
    }
    Ok(())
}

/// The expanded-mirror K_nope/V views of a tiled call: BF16 element-unit views
/// for a BF16 mirror, byte-unit plane views for a Q8 mirror.
fn mirror_kv_views<'a>(
    g: &LatentGeometry,
    m: &ExpandedMirror<'a>,
) -> (LatentRows<'a>, LatentRows<'a>) {
    if m.q8 {
        (
            LatentRows {
                buf: m.knope,
                offset: 0,
                tok_stride: q8_plane_row_bytes(g.n_heads, g.nope),
                head_stride: g.nope,
                width: g.nope,
            },
            LatentRows {
                buf: m.vmir,
                offset: 0,
                tok_stride: q8_plane_row_bytes(g.n_heads, g.v_dim),
                head_stride: g.v_dim,
                width: g.v_dim,
            },
        )
    } else {
        (
            LatentRows {
                buf: m.knope,
                offset: 0,
                tok_stride: g.n_heads * g.nope,
                head_stride: g.nope,
                width: g.nope,
            },
            LatentRows {
                buf: m.vmir,
                offset: 0,
                tok_stride: g.n_heads * g.v_dim,
                head_stride: g.v_dim,
                width: g.v_dim,
            },
        )
    }
}

/// The absorbed route's latent-space views of one cache: K = the normalized
/// latent channels, the shared tail, V = the latent channels again.
fn absorbed_cache_views<'a>(
    g: &LatentGeometry,
    cache: &LatentCache<'a>,
) -> (LatentRows<'a>, LatentRows<'a>, LatentRows<'a>) {
    let width = g.row_width();
    (
        LatentRows {
            buf: cache.rows,
            offset: 0,
            tok_stride: width,
            head_stride: 0,
            width: g.latent,
        },
        LatentRows {
            buf: cache.rows,
            offset: g.latent,
            tok_stride: width,
            head_stride: 0,
            width: g.tail,
        },
        LatentRows {
            buf: cache.rows,
            offset: 0,
            tok_stride: width,
            head_stride: 0,
            width: g.latent,
        },
    )
}

/// Run the selected attention route for one stage.
#[allow(clippy::too_many_arguments)]
fn attention(
    gpu: &mut Gpu,
    g: &LatentGeometry,
    cache: &LatentCache<'_>,
    mirror: Option<&ExpandedMirror<'_>>,
    q: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
    scale: f32,
    route: &AttentionRoute<'_>,
) -> Result<(), DispatchError> {
    attention_preflight(g, cache, mirror, rows, route)?;
    let width = g.row_width();
    match route {
        AttentionRoute::Reference => {
            let m = need_mirror(mirror, cache, rows, "reference")?;
            gpu.latent_attention_serial(
                q,
                cache.rows,
                m.knope,
                m.vmir,
                y,
                cache.pos,
                rows,
                g.n_heads,
                g.nope,
                g.tail,
                g.v_dim,
                g.latent,
                cache.capacity_rows,
                m.capacity_rows,
                scale,
            )
            .map_err(hip)
        }
        AttentionRoute::Tiled { workspace } | AttentionRoute::TiledRows { workspace, .. } => {
            let rows_route = route.rows_route();
            let m = need_mirror(mirror, cache, rows, "tiled")?;
            let (k_a, v) = mirror_kv_views(g, m);
            let a = TiledAttention {
                q,
                y,
                k_a,
                k_b: LatentRows {
                    buf: cache.rows,
                    offset: g.latent,
                    tok_stride: width,
                    head_stride: 0,
                    width: g.tail,
                },
                v,
                pos: cache.pos,
                pos_offset: 0,
                n_rows: rows,
                n_heads: g.n_heads,
                scale,
                max_rows: cache.capacity_rows.min(m.capacity_rows),
                round_y_bf16: true,
            };
            run_tiled(gpu, &a, *workspace, m.q8, rows_route)
        }
        AttentionRoute::Absorbed { ops, workspace }
        | AttentionRoute::AbsorbedRows { ops, workspace, .. } => {
            let rows_route = route.rows_route();
            // The packed weight was admitted by `attention_preflight`.
            gpu.latent_attention_absorb_q(
                q, ops.packed, ops.q_abs, rows, g.n_heads, g.nope, g.tail, g.v_dim, g.latent,
            )
            .map_err(hip)?;
            let (k_a, k_b, v) = absorbed_cache_views(g, cache);
            let a = TiledAttention {
                q: ops.q_abs,
                y: ops.z,
                k_a,
                k_b,
                v,
                pos: cache.pos,
                pos_offset: 0,
                n_rows: rows,
                n_heads: g.n_heads,
                scale,
                max_rows: cache.capacity_rows,
                round_y_bf16: false,
            };
            run_tiled(gpu, &a, *workspace, false, rows_route)?;
            gpu.latent_attention_absorb_v(
                ops.z, ops.packed, y, rows, g.n_heads, g.nope, g.v_dim, g.latent, true,
            )
            .map_err(hip)
        }
    }
}

/// Prefill kernel for `rows > 1` (or the multi-row decode kernel under
/// [`MlaRowsRoute::DecodeExact`]), split-KV decode for `rows == 1`; `q8`: the
/// K_nope and V views are Q8 mirror planes.
fn run_tiled(
    gpu: &mut Gpu,
    a: &TiledAttention<'_>,
    workspace: Option<&GpuTensor>,
    q8: bool,
    rows_route: MlaRowsRoute,
) -> Result<(), DispatchError> {
    if a.n_rows == 1 {
        let ws =
            workspace.ok_or_else(|| refuse("tiled decode needs the split-KV workspace".into()))?;
        if q8 {
            gpu.latent_attention_decode_split_q8(a, ws).map_err(hip)
        } else {
            gpu.latent_attention_decode_split(a, ws).map_err(hip)
        }
    } else if rows_route == MlaRowsRoute::DecodeExact {
        let ws = workspace
            .ok_or_else(|| refuse("multi-row exact decode needs the split-KV workspace".into()))?;
        if q8 {
            gpu.latent_attention_decode_split_rows_q8(a, ws)
                .map_err(hip)
        } else {
            gpu.latent_attention_decode_split_rows(a, ws).map_err(hip)
        }
    } else if q8 {
        gpu.latent_attention_flash_prefill_q8(a).map_err(hip)
    } else {
        gpu.latent_attention_flash_prefill(a).map_err(hip)
    }
}

// ── packed-lane execution (HIPF-1819) ───────────────────────────────────────
//
// Every lane op validates all lanes before its first launch
// (`execute_latent_attention` runs `validate` first), then serves each lane
// with the same row-local launchers the singleton ops use, over non-owning
// sub-views of the shared planes. A lane's cache rows, mirror rows and
// attention output are therefore byte-identical to the separate singleton
// calls over that lane's rows; the weight projections stay outside these ops
// and run once over all packed rows.

/// Non-owning view of `count` rows of a shared plane at `row_start`.
fn lane_view(
    plane: &GpuTensor,
    row_start: usize,
    row_elems: usize,
    count: usize,
    what: &str,
) -> Result<GpuTensor, DispatchError> {
    let off = row_start.checked_mul(row_elems).ok_or_else(|| {
        refuse(format!(
            "latent_attention lanes: {what} row offset overflows usize"
        ))
    })?;
    let len = count.checked_mul(row_elems).ok_or_else(|| {
        refuse(format!(
            "latent_attention lanes: {what} view length overflows usize"
        ))
    })?;
    plane
        .try_sub_offset(off, len)
        .map_err(|e| refuse(format!("latent_attention lanes: {what}: {e}")))
}

fn execute_split_kv_lanes(
    gpu: &mut Gpu,
    g: &LatentGeometry,
    lanes: &[LatentLane<'_>],
    kv_a: &GpuTensor,
    gamma: &GpuTensor,
    eps: f32,
) -> Result<(), DispatchError> {
    let width = g.row_width();
    for lane in lanes {
        let count = lane.count();
        let view = lane_view(kv_a, lane.row_start, width, count, "kv_a plane")?;
        gpu.latent_attention_split_kv(
            &view,
            gamma,
            lane.cache.rows,
            lane.cache.pos,
            count,
            g.latent,
            g.tail,
            eps,
            lane.cache.capacity_rows,
        )
        .map_err(hip)?;
    }
    Ok(())
}

fn execute_gather_lanes(
    gpu: &mut Gpu,
    g: &LatentGeometry,
    lanes: &[LatentLane<'_>],
    out: &GpuTensor,
) -> Result<(), DispatchError> {
    for lane in lanes {
        let (dev_base, row0, count) = resolve_range(&lane.cache, lane.range)?;
        let view = lane_view(
            out,
            lane.row_start,
            g.latent,
            count,
            "gathered latent plane",
        )?;
        gpu.latent_attention_gather_latent(
            lane.cache.rows,
            dev_base.then_some(lane.cache.pos),
            &view,
            row0,
            count,
            g.latent,
            g.tail,
            lane.cache.capacity_rows,
        )
        .map_err(hip)?;
    }
    Ok(())
}

fn execute_decompress_lanes(
    gpu: &mut Gpu,
    g: &LatentGeometry,
    lanes: &[LatentLane<'_>],
    projected: &GpuTensor,
) -> Result<(), DispatchError> {
    let per = g.n_heads * (g.nope + g.v_dim);
    for lane in lanes {
        let m = lane.mirror.ok_or_else(|| {
            refuse(
                "latent_attention lanes: the mirror scatter needs the lane's expanded mirror"
                    .into(),
            )
        })?;
        let (dev_base, row0, count) = resolve_range(&lane.cache, lane.range)?;
        let base = dev_base.then_some(lane.cache.pos);
        let view = lane_view(
            projected,
            lane.row_start,
            per,
            count,
            "projected expansion plane",
        )?;
        if m.q8 {
            gpu.latent_attention_scatter_expanded_q8(
                &view,
                m.knope,
                m.vmir,
                base,
                row0,
                count,
                g.n_heads,
                g.nope,
                g.v_dim,
                m.capacity_rows,
            )
            .map_err(hip)?;
        } else {
            gpu.latent_attention_scatter_expanded(
                &view,
                m.knope,
                m.vmir,
                base,
                row0,
                count,
                g.n_heads,
                g.nope,
                g.v_dim,
                m.capacity_rows,
            )
            .map_err(hip)?;
        }
    }
    Ok(())
}

/// One lane's attention launch: the singleton route logic over the lane's own
/// cache, position, mirror and sub-viewed query/output planes. The multi-row
/// route follows the lane's own row count (`decode_exact_max`), so a lane is
/// byte-identical to the separate singleton call over its rows.
#[allow(clippy::too_many_arguments)]
fn attention_lane(
    gpu: &mut Gpu,
    g: &LatentGeometry,
    lane: &LatentLane<'_>,
    q: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
    scale: f32,
    route: &AttentionRoute<'_>,
    decode_exact_max: usize,
) -> Result<(), DispatchError> {
    let cache = &lane.cache;
    let mirror = lane.mirror.as_ref();
    let width = g.row_width();
    let rows_route = lane_rows_route(rows, decode_exact_max);
    match route {
        AttentionRoute::Reference => {
            let m = need_mirror(mirror, cache, rows, "reference")?;
            gpu.latent_attention_serial(
                q,
                cache.rows,
                m.knope,
                m.vmir,
                y,
                cache.pos,
                rows,
                g.n_heads,
                g.nope,
                g.tail,
                g.v_dim,
                g.latent,
                cache.capacity_rows,
                m.capacity_rows,
                scale,
            )
            .map_err(hip)
        }
        AttentionRoute::Tiled { workspace } | AttentionRoute::TiledRows { workspace, .. } => {
            let m = need_mirror(mirror, cache, rows, "tiled")?;
            let (k_a, v) = mirror_kv_views(g, m);
            let a = TiledAttention {
                q,
                y,
                k_a,
                k_b: LatentRows {
                    buf: cache.rows,
                    offset: g.latent,
                    tok_stride: width,
                    head_stride: 0,
                    width: g.tail,
                },
                v,
                pos: cache.pos,
                pos_offset: 0,
                n_rows: rows,
                n_heads: g.n_heads,
                scale,
                max_rows: cache.capacity_rows.min(m.capacity_rows),
                round_y_bf16: true,
            };
            run_tiled(gpu, &a, *workspace, m.q8, rows_route)
        }
        AttentionRoute::Absorbed { ops, workspace }
        | AttentionRoute::AbsorbedRows { ops, workspace, .. } => {
            let q_abs = lane_view(
                ops.q_abs,
                lane.row_start,
                g.n_heads * (g.latent + g.tail),
                rows,
                "absorbed query scratch",
            )?;
            let z = lane_view(
                ops.z,
                lane.row_start,
                g.n_heads * g.latent,
                rows,
                "absorbed context scratch",
            )?;
            gpu.latent_attention_absorb_q(
                q, ops.packed, &q_abs, rows, g.n_heads, g.nope, g.tail, g.v_dim, g.latent,
            )
            .map_err(hip)?;
            let (k_a, k_b, v) = absorbed_cache_views(g, cache);
            let a = TiledAttention {
                q: &q_abs,
                y: &z,
                k_a,
                k_b,
                v,
                pos: cache.pos,
                pos_offset: 0,
                n_rows: rows,
                n_heads: g.n_heads,
                scale,
                max_rows: cache.capacity_rows,
                round_y_bf16: false,
            };
            run_tiled(gpu, &a, *workspace, false, rows_route)?;
            gpu.latent_attention_absorb_v(
                &z, ops.packed, y, rows, g.n_heads, g.nope, g.v_dim, g.latent, true,
            )
            .map_err(hip)
        }
    }
}

fn execute_attention_lanes(
    gpu: &mut Gpu,
    g: &LatentGeometry,
    lanes: &[LatentLane<'_>],
    q: &GpuTensor,
    y: &GpuTensor,
    scale: f32,
    route: &AttentionRoute<'_>,
    decode_exact_max: usize,
) -> Result<(), DispatchError> {
    let dqk = g.n_heads * g.qk_dim();
    let dv = g.n_heads * g.v_dim;
    for lane in lanes {
        let count = lane.count();
        let q_view = lane_view(q, lane.row_start, dqk, count, "query plane")?;
        let y_view = lane_view(y, lane.row_start, dv, count, "output plane")?;
        attention_lane(
            gpu,
            g,
            lane,
            &q_view,
            &y_view,
            count,
            scale,
            route,
            decode_exact_max,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod rows_route_tests {
    use super::*;

    /// The multi-row exact decode is opt-in: the default route and the plain
    /// `Tiled` / `Absorbed` routes keep the flash prefill for `rows > 1`.
    #[test]
    fn decode_exact_is_opt_in() {
        assert_eq!(MlaRowsRoute::default(), MlaRowsRoute::Flash);
        assert_eq!(AttentionRoute::Reference.rows_route(), MlaRowsRoute::Flash);
        assert_eq!(
            AttentionRoute::Tiled { workspace: None }.rows_route(),
            MlaRowsRoute::Flash
        );
        assert_eq!(
            AttentionRoute::TiledRows {
                workspace: None,
                rows_route: MlaRowsRoute::DecodeExact
            }
            .rows_route(),
            MlaRowsRoute::DecodeExact
        );
        assert_eq!(
            AttentionRoute::TiledRows {
                workspace: None,
                rows_route: MlaRowsRoute::Flash
            }
            .rows_route(),
            MlaRowsRoute::Flash
        );
    }
}

#[cfg(test)]
mod validate_tests {
    use super::*;

    fn t(elements: usize, dtype: rdna_compute::DType) -> GpuTensor {
        let mut t = GpuTensor::null_for_test();
        t.shape = vec![elements];
        t.dtype = dtype;
        t
    }

    const G: LatentGeometry = LatentGeometry {
        n_heads: 2,
        nope: 8,
        tail: 4,
        v_dim: 8,
        latent: 16,
    };

    fn attention<'a>(
        cache: LatentCache<'a>,
        mirror: Option<ExpandedMirror<'a>>,
        x: &'a GpuTensor,
        rows: usize,
        route: AttentionRoute<'a>,
    ) -> LatentAttentionOp<'a> {
        LatentAttentionOp::Attention {
            geometry: G,
            cache,
            mirror,
            q: x,
            y: x,
            rows,
            scale: 1.0,
            route,
        }
    }

    /// Preflight refuses every attention operand the launch path would refuse,
    /// before the projections and the cache write of the layer ran.
    #[test]
    fn attention_preflight_matches_the_launch_refusals() {
        use rdna_compute::DType::{BF16, F32};
        let (x, pos) = (t(64, F32), t(1, F32));
        let cache = LatentCache {
            rows: &x,
            capacity_rows: 8,
            pos: &pos,
            host_pos: Some(4),
        };
        let mirror = |capacity_rows, q8| ExpandedMirror {
            knope: &x,
            vmir: &x,
            capacity_rows,
            q8,
        };
        let tiled = AttentionRoute::Tiled { workspace: None };
        assert!(attention(cache, Some(mirror(8, false)), &x, 4, tiled)
            .validate()
            .is_ok());
        // The cache, then the mirror, must hold host_pos + rows.
        assert!(attention(cache, Some(mirror(8, false)), &x, 5, tiled)
            .validate()
            .is_err());
        assert!(attention(cache, Some(mirror(7, false)), &x, 4, tiled)
            .validate()
            .is_err());
        assert!(attention(cache, None, &x, 1, tiled).validate().is_err());
        let reference = AttentionRoute::Reference;
        assert!(attention(cache, Some(mirror(8, true)), &x, 1, reference)
            .validate()
            .is_err());
        let elems = rdna_compute::latent_attention_absorb::latent_attention_absorb_packed_elems(
            2, 8, 8, 16,
        );
        let packed = t(elems, BF16);
        let short = t(16, BF16);
        let absorbed = |p| AttentionRoute::Absorbed {
            ops: AbsorbOperands {
                packed: p,
                q_abs: &x,
                z: &x,
            },
            workspace: None,
        };
        assert!(attention(cache, None, &x, 1, absorbed(&packed))
            .validate()
            .is_ok());
        assert!(attention(cache, None, &x, 1, absorbed(&short))
            .validate()
            .is_err());
    }

    #[test]
    fn advance_needs_rows_and_a_counter() {
        // A 4-byte counter (never dereferenced: validation is host-only).
        let mut pos = t(1, rdna_compute::DType::F32);
        pos.buf = unsafe { hip_bridge::DeviceBuffer::from_raw(std::ptr::dangling_mut(), 4) };
        let empty = t(0, rdna_compute::DType::F32);
        assert!(LatentAttentionOp::Advance { pos: &pos, rows: 1 }
            .validate()
            .is_ok());
        assert!(LatentAttentionOp::Advance { pos: &pos, rows: 0 }
            .validate()
            .is_err());
        assert!(LatentAttentionOp::Advance {
            pos: &empty,
            rows: 1
        }
        .validate()
        .is_err());
    }
}

#[cfg(test)]
mod lane_validate_tests {
    use super::*;
    use rdna_compute::DType;

    const G: LatentGeometry = LatentGeometry {
        n_heads: 2,
        nope: 8,
        tail: 4,
        v_dim: 8,
        latent: 16,
    };

    /// A host-only tensor with a distinct fake buffer (validation never
    /// dereferences it).
    fn fake(ptr: usize, bytes: usize, elements: usize, dtype: DType) -> GpuTensor {
        let mut t = GpuTensor::null_for_test();
        t.buf = unsafe { hip_bridge::DeviceBuffer::from_raw(ptr as *mut std::ffi::c_void, bytes) };
        t.shape = vec![elements];
        t.dtype = dtype;
        t
    }

    fn f32(ptr: usize, elements: usize) -> GpuTensor {
        fake(ptr, elements * 4, elements, DType::F32)
    }

    fn bf16(ptr: usize, elements: usize) -> GpuTensor {
        fake(ptr, elements * 2, elements, DType::BF16)
    }

    /// One lane with its own cache, position and mirror buffers.
    struct LaneBufs {
        cache: GpuTensor,
        pos: GpuTensor,
        knope: GpuTensor,
        vmir: GpuTensor,
    }

    fn lane_bufs(tag: usize, cap: usize) -> LaneBufs {
        let base = 0x1000_0000 + tag * 0x10_0000;
        LaneBufs {
            cache: bf16(base, cap * G.row_width()),
            pos: fake(base + 0x1000, 4, 1, DType::F32),
            knope: bf16(base + 0x2000, cap * G.n_heads * G.nope),
            vmir: bf16(base + 0x3000, cap * G.n_heads * G.v_dim),
        }
    }

    fn lane<'a>(
        row_start: usize,
        count: usize,
        b: &'a LaneBufs,
        cap: usize,
        host_pos: usize,
    ) -> LatentLane<'a> {
        LatentLane {
            row_start,
            cache: LatentCache {
                rows: &b.cache,
                capacity_rows: cap,
                pos: &b.pos,
                host_pos: Some(host_pos),
            },
            mirror: Some(ExpandedMirror {
                knope: &b.knope,
                vmir: &b.vmir,
                capacity_rows: cap,
                q8: false,
            }),
            range: RowRange::NewRows { count },
        }
    }

    fn split_kv_lanes<'a>(
        lanes: &[LatentLane<'a>],
        kv_a: &'a GpuTensor,
        gamma: &'a GpuTensor,
        rows: usize,
    ) -> LatentAttentionOp<'a> {
        LatentAttentionOp::SplitKvLanes {
            geometry: G,
            lanes: lanes.to_vec(),
            kv_a,
            gamma,
            eps: 1e-6,
            rows,
        }
    }

    #[test]
    fn disjoint_lanes_validate() {
        let (b0, b1) = (lane_bufs(0, 8), lane_bufs(1, 8));
        let lanes = [lane(0, 2, &b0, 8, 4), lane(2, 1, &b1, 8, 0)];
        let kv_a = f32(0x5000_0000, 3 * G.row_width());
        let gamma = f32(0x5000_1000, G.latent);
        assert!(split_kv_lanes(&lanes, &kv_a, &gamma, 3).validate().is_ok());
    }

    #[test]
    fn lanes_refuse_shared_and_outside_packed_rows() {
        let (b0, b1) = (lane_bufs(0, 8), lane_bufs(1, 8));
        let kv_a = f32(0x5000_0000, 3 * G.row_width());
        let gamma = f32(0x5000_1000, G.latent);
        // Overlapping packed rows.
        let lanes = [lane(0, 2, &b0, 8, 4), lane(1, 2, &b1, 8, 0)];
        assert!(split_kv_lanes(&lanes, &kv_a, &gamma, 3).validate().is_err());
        // Rows outside the packed plane.
        let lanes = [lane(0, 2, &b0, 8, 4), lane(2, 2, &b1, 8, 0)];
        assert!(split_kv_lanes(&lanes, &kv_a, &gamma, 3).validate().is_err());
        // No lanes, and a lane with no rows.
        assert!(split_kv_lanes(&[], &kv_a, &gamma, 3).validate().is_err());
        let lanes = [lane(0, 0, &b0, 8, 4)];
        assert!(split_kv_lanes(&lanes, &kv_a, &gamma, 3).validate().is_err());
    }

    #[test]
    fn lanes_refuse_cache_overflow_before_any_launch() {
        let (b0, b1) = (lane_bufs(0, 8), lane_bufs(1, 8));
        let kv_a = f32(0x5000_0000, 3 * G.row_width());
        let gamma = f32(0x5000_1000, G.latent);
        // Lane 1 overflows: host_pos 7 + 2 rows > capacity 8.
        let lanes = [lane(0, 1, &b0, 8, 4), lane(1, 2, &b1, 8, 7)];
        assert!(split_kv_lanes(&lanes, &kv_a, &gamma, 3).validate().is_err());
        // The mirror admission refuses the same overflow.
        let lanes = [lane(0, 1, &b0, 8, 4), lane(1, 2, &b1, 8, 7)];
        let projected = f32(0x5000_2000, 3 * G.n_heads * (G.nope + G.v_dim));
        assert!(LatentAttentionOp::DecompressLanes {
            geometry: G,
            lanes: lanes.to_vec(),
            projected: &projected,
            rows: 3,
        }
        .validate()
        .is_err());
    }

    #[test]
    fn lanes_refuse_aliased_buffers() {
        let b0 = lane_bufs(0, 8);
        let kv_a = f32(0x5000_0000, 2 * G.row_width());
        let gamma = f32(0x5000_1000, G.latent);
        // Two lanes over one cache buffer.
        let lanes = [lane(0, 1, &b0, 8, 4), lane(1, 1, &b0, 8, 4)];
        assert!(split_kv_lanes(&lanes, &kv_a, &gamma, 2).validate().is_err());
        // Two lanes over one position scalar.
        let b1 = lane_bufs(1, 8);
        let mut l1 = lane(1, 1, &b1, 8, 0);
        l1.cache.pos = &b0.pos;
        let lanes = [lane(0, 1, &b0, 8, 4), l1];
        assert!(split_kv_lanes(&lanes, &kv_a, &gamma, 2).validate().is_err());
        // Two lanes over one mirror buffer.
        let mut l1 = lane(1, 1, &b1, 8, 0);
        l1.mirror = Some(ExpandedMirror {
            knope: &b0.knope,
            vmir: &b1.vmir,
            capacity_rows: 8,
            q8: false,
        });
        let lanes = [lane(0, 1, &b0, 8, 4), l1];
        let projected = f32(0x5000_2000, 2 * G.n_heads * (G.nope + G.v_dim));
        assert!(LatentAttentionOp::DecompressLanes {
            geometry: G,
            lanes: lanes.to_vec(),
            projected: &projected,
            rows: 2,
        }
        .validate()
        .is_err());
        // Cross-role: lane B's V mirror IS lane A's K_nope mirror (Raon has
        // nope == v_dim, so both views fit); B's scatter would overwrite A's
        // keys. Same-role checks alone accept this.
        let mut l1 = lane(1, 1, &b1, 8, 0);
        l1.mirror = Some(ExpandedMirror {
            knope: &b1.knope,
            vmir: &b0.knope,
            capacity_rows: 8,
            q8: false,
        });
        let lanes = [lane(0, 1, &b0, 8, 4), l1];
        assert!(LatentAttentionOp::DecompressLanes {
            geometry: G,
            lanes: lanes.to_vec(),
            projected: &projected,
            rows: 2,
        }
        .validate()
        .is_err());
        // Within one lane: the K_nope and V mirrors alias each other.
        let mut l0 = lane(0, 1, &b0, 8, 4);
        l0.mirror = Some(ExpandedMirror {
            knope: &b0.knope,
            vmir: &b0.knope,
            capacity_rows: 8,
            q8: false,
        });
        let lanes = [l0];
        assert!(LatentAttentionOp::DecompressLanes {
            geometry: G,
            lanes: lanes.to_vec(),
            projected: &projected,
            rows: 1,
        }
        .validate()
        .is_err());
    }

    #[test]
    fn pos_based_lane_ops_refuse_absolute_rows() {
        let b0 = lane_bufs(0, 8);
        let kv_a = f32(0x5000_0000, G.row_width());
        let gamma = f32(0x5000_1000, G.latent);
        let mut l0 = lane(0, 1, &b0, 8, 4);
        l0.range = RowRange::Absolute { start: 4, count: 1 };
        let lanes = [l0];
        // SplitKvLanes is position-based: Absolute refuses.
        assert!(split_kv_lanes(&lanes, &kv_a, &gamma, 1).validate().is_err());
        // The gather takes Absolute rows.
        let out = f32(0x5000_3000, G.latent);
        assert!(LatentAttentionOp::GatherLatentLanes {
            geometry: G,
            lanes: lanes.to_vec(),
            out: &out,
            rows: 1,
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn lanes_refuse_misaligned_row_starts() {
        // A geometry whose plane row is not a multiple of 4 F32 elements.
        let g = LatentGeometry {
            n_heads: 1,
            nope: 4,
            tail: 2,
            v_dim: 4,
            latent: 6,
        };
        let b0 = lane_bufs(0, 8);
        let b1 = lane_bufs(1, 8);
        let mut l0 = lane(0, 1, &b0, 8, 0);
        let mut l1 = lane(1, 1, &b1, 8, 0);
        l0.cache = LatentCache {
            rows: &b0.cache,
            capacity_rows: 8,
            pos: &b0.pos,
            host_pos: Some(0),
        };
        l1.cache = LatentCache {
            rows: &b1.cache,
            capacity_rows: 8,
            pos: &b1.pos,
            host_pos: Some(0),
        };
        let lanes = [l0, l1];
        // Gather out row = latent = 6 elements: row_start 1 -> 6 % 4 != 0.
        let out = f32(0x5000_3000, 2 * g.latent);
        assert!(LatentAttentionOp::GatherLatentLanes {
            geometry: g,
            lanes: lanes.to_vec(),
            out: &out,
            rows: 2,
        }
        .validate()
        .is_err());
        // Row start 0 stays aligned.
        let lanes = [lane(0, 2, &b0, 8, 0)];
        let out = f32(0x5000_3000, 2 * g.latent);
        assert!(LatentAttentionOp::GatherLatentLanes {
            geometry: g,
            lanes: lanes.to_vec(),
            out: &out,
            rows: 2,
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn attention_lanes_need_the_workspace_and_the_row_cap() {
        let (b0, b1) = (lane_bufs(0, 8), lane_bufs(1, 8));
        let lanes = [lane(0, 1, &b0, 8, 4), lane(1, 1, &b1, 8, 0)];
        let q = f32(0x5000_0000, 2 * G.n_heads * G.qk_dim());
        let y = f32(0x5000_1000, 2 * G.n_heads * G.v_dim);
        let ws_elems =
            rdna_compute::latent_attention_decode::latent_attention_decode_workspace_elems(
                G.n_heads, G.v_dim,
            );
        let ws = f32(0x5000_2000, ws_elems);
        let attn = |route, decode_exact_max| LatentAttentionOp::AttentionLanes {
            geometry: G,
            lanes: lanes.to_vec(),
            q: &q,
            y: &y,
            scale: 1.0,
            route,
            decode_exact_max,
            rows: 2,
        };
        // Two single-row lanes under the tiled route need one workspace plane.
        assert!(attn(
            AttentionRoute::Tiled {
                workspace: Some(&ws)
            },
            0
        )
        .validate()
        .is_ok());
        assert!(attn(AttentionRoute::Tiled { workspace: None }, 0)
            .validate()
            .is_err());
        let small = f32(0x5000_3000, ws_elems - 1);
        assert!(attn(
            AttentionRoute::Tiled {
                workspace: Some(&small)
            },
            0
        )
        .validate()
        .is_err());
        // The *Rows routes are refused: decode_exact_max selects the per-lane route.
        assert!(attn(
            AttentionRoute::TiledRows {
                workspace: Some(&ws),
                rows_route: MlaRowsRoute::DecodeExact,
            },
            0,
        )
        .validate()
        .is_err());
        // decode_exact_max above the multi-row cap refuses.
        assert!(attn(
            AttentionRoute::Tiled {
                workspace: Some(&ws)
            },
            17
        )
        .validate()
        .is_err());
        // A 16-row lane under decode_exact_max 16 takes the multi-row exact
        // decode and needs 16 workspace planes.
        let wide = [lane(0, 16, &b0, 32, 4)];
        let q16 = f32(0x5000_0000, 16 * G.n_heads * G.qk_dim());
        let y16 = f32(0x5000_1000, 16 * G.n_heads * G.v_dim);
        let ws16 = f32(0x5000_2000, ws_elems * 16);
        let ws15 = f32(0x5000_3000, ws_elems * 15);
        assert!(LatentAttentionOp::AttentionLanes {
            geometry: G,
            lanes: wide.to_vec(),
            q: &q16,
            y: &y16,
            scale: 1.0,
            route: AttentionRoute::Tiled {
                workspace: Some(&ws16),
            },
            decode_exact_max: 16,
            rows: 16,
        }
        .validate()
        .is_ok());
        assert!(LatentAttentionOp::AttentionLanes {
            geometry: G,
            lanes: wide.to_vec(),
            q: &q16,
            y: &y16,
            scale: 1.0,
            route: AttentionRoute::Tiled {
                workspace: Some(&ws15),
            },
            decode_exact_max: 16,
            rows: 16,
        }
        .validate()
        .is_err());
        // The same lane above decode_exact_max takes the flash prefill: no
        // workspace needed.
        assert!(LatentAttentionOp::AttentionLanes {
            geometry: G,
            lanes: wide.to_vec(),
            q: &q16,
            y: &y16,
            scale: 1.0,
            route: AttentionRoute::Tiled { workspace: None },
            decode_exact_max: 4,
            rows: 16,
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn decompress_lanes_need_each_lanes_mirror() {
        let b0 = lane_bufs(0, 8);
        let mut l0 = lane(0, 1, &b0, 8, 4);
        l0.mirror = None;
        let lanes = [l0];
        let projected = f32(0x5000_2000, G.n_heads * (G.nope + G.v_dim));
        assert!(LatentAttentionOp::DecompressLanes {
            geometry: G,
            lanes: lanes.to_vec(),
            projected: &projected,
            rows: 1,
        }
        .validate()
        .is_err());
    }

    #[test]
    fn lanes_refuse_a_shared_cache_with_distinct_positions() {
        let (b0, b1) = (lane_bufs(0, 8), lane_bufs(1, 8));
        let kv_a = f32(0x5000_0000, 2 * G.row_width());
        let gamma = f32(0x5000_1000, G.latent);
        let mut l1 = lane(1, 1, &b1, 8, 0);
        l1.cache.rows = &b0.cache;
        let lanes = [lane(0, 1, &b0, 8, 4), l1];
        assert!(split_kv_lanes(&lanes, &kv_a, &gamma, 2).validate().is_err());
    }

    #[test]
    fn decompress_lanes_refuse_a_mirror_shorter_than_the_new_rows() {
        // The cache admits 16 rows, the mirror 8: host_pos 7 + 2 rows needs 9.
        let b0 = lane_bufs(0, 16);
        let mut l0 = lane(0, 2, &b0, 16, 7);
        l0.mirror = Some(ExpandedMirror {
            knope: &b0.knope,
            vmir: &b0.vmir,
            capacity_rows: 8,
            q8: false,
        });
        let projected = f32(0x5000_2000, 2 * G.n_heads * (G.nope + G.v_dim));
        let op = |l: LatentLane<'_>| {
            LatentAttentionOp::DecompressLanes {
                geometry: G,
                lanes: vec![l],
                projected: &projected,
                rows: 2,
            }
            .validate()
        };
        assert!(op(l0).is_err());
        l0.range = RowRange::NewRows { count: 1 };
        assert!(op(l0).is_ok());
    }

    #[test]
    fn lanes_refuse_a_partial_overlap_and_accept_adjacent_buffers() {
        // Lane 1's V mirror starts inside lane 0's K_nope mirror (not at its
        // start), then exactly at its end: a start-equality check accepts the
        // first, an inclusive range check refuses the second.
        let (b0, b1) = (lane_bufs(0, 8), lane_bufs(1, 8));
        let (k0, k0_end) = tensor_bytes(&b0.knope);
        let v_elems = 8 * G.n_heads * G.v_dim;
        let inside = bf16(k0 + 2, v_elems);
        let adjacent = bf16(k0_end, v_elems);
        let projected = f32(0x5000_2000, 2 * G.n_heads * (G.nope + G.v_dim));
        let op = |vmir: &GpuTensor| {
            let mut l1 = lane(1, 1, &b1, 8, 0);
            l1.mirror.as_mut().expect("lane mirror").vmir = vmir;
            LatentAttentionOp::DecompressLanes {
                geometry: G,
                lanes: vec![lane(0, 1, &b0, 8, 4), l1],
                projected: &projected,
                rows: 2,
            }
            .validate()
            .is_ok()
        };
        assert!(!op(&inside));
        assert!(op(&adjacent));
    }

    #[test]
    fn absorbed_lanes_workspace_uses_the_latent_width() {
        // The absorbed route attends in latent space: its value view is
        // `latent` wide, so the split-KV workspace planes are
        // ws_elems(n_heads, latent), not ws_elems(n_heads, v_dim).
        let b0 = lane_bufs(0, 8);
        let lanes = [lane(0, 1, &b0, 8, 4)];
        let q = f32(0x5000_0000, G.n_heads * G.qk_dim());
        let y = f32(0x5000_1000, G.n_heads * G.v_dim);
        let q_abs = f32(0x5000_2000, G.n_heads * (G.latent + G.tail));
        let z = f32(0x5000_3000, G.n_heads * G.latent);
        let packed = bf16(
            0x5000_4000,
            rdna_compute::latent_attention_absorb::latent_attention_absorb_packed_elems(
                G.n_heads, G.nope, G.v_dim, G.latent,
            ),
        );
        let ws_elems = |dv: usize| {
            rdna_compute::latent_attention_decode::latent_attention_decode_workspace_elems(
                G.n_heads, dv,
            )
        };
        let ws_vdim = f32(0x5000_5000, ws_elems(G.v_dim));
        let ws_latent = f32(0x5000_6000, ws_elems(G.latent));
        // A v_dim-sized workspace fits the decompressed route but not the
        // absorbed one (latent 16 > v_dim 8 in this geometry).
        assert!(ws_elems(G.latent) > ws_elems(G.v_dim));
        assert!(LatentAttentionOp::AttentionLanes {
            geometry: G,
            lanes: lanes.to_vec(),
            q: &q,
            y: &y,
            scale: 1.0,
            route: AttentionRoute::Absorbed {
                ops: AbsorbOperands {
                    packed: &packed,
                    q_abs: &q_abs,
                    z: &z,
                },
                workspace: Some(&ws_vdim),
            },
            decode_exact_max: 0,
            rows: 1,
        }
        .validate()
        .is_err());
        assert!(LatentAttentionOp::AttentionLanes {
            geometry: G,
            lanes: lanes.to_vec(),
            q: &q,
            y: &y,
            scale: 1.0,
            route: AttentionRoute::Absorbed {
                ops: AbsorbOperands {
                    packed: &packed,
                    q_abs: &q_abs,
                    z: &z,
                },
                workspace: Some(&ws_latent),
            },
            decode_exact_max: 0,
            rows: 1,
        }
        .validate()
        .is_ok());
    }
}
