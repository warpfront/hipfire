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
//!   (`gemv_mq4g256v2_rows_x4` on gfx1201, the x-batched scalar GEMV on
//!   gfx1100, the hipcc N-column twin `gemv_mq4g256v2_rows_x4_window_gfx1151_*`
//!   on gfx1151, HIPF-2273 — bitwise the C1 singleton there, where the
//!   PeaceMaker tile is not, HIPF-2014);
//! * **attention**: `window_attn8`, two ordered dispatches per visit: every
//!   row's split-KV decode partial reads keys before the window from the
//!   untouched live ring and the window's own keys from the stage (so a later
//!   row's ring write never reaches an earlier row's keys), then the merge
//!   commits every row's K/V to its ring slot;
//! * **experts**: each row runs the one-row grouped route (the fused route-row
//!   producer on gfx1201), or, with [`WindowSites::experts`], one grouped
//!   producer + GEMM over every row's slots (one weight read per union
//!   expert);
//! * **head**: each row is the singleton LM-head GEMV, or, with
//!   [`WindowSites::head`], the few-row tile — on gfx1151 the hipcc N-column
//!   twin, as the dense site is (HIPF-2273).
//!
//! Every other op (mix, norms, controllers, sinks, router, conv, clips,
//! SiTU, combine) is the batched row-exact kernel. The window's oracle is
//! `tests/verify_window_hw.rs`: every row's logits, taps and state against the
//! shipped C1 rows.

use super::*;
use hipfire_dispatch::ops::verify_rows;
use rdna_compute::inkling2_attention_window::{inkling2_window_split_cap, WindowAttnArgs};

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

/// Which exact few-row tile the window's dense and head sites run when
/// [`WindowSites::dense`] / [`WindowSites::head`] select a tile at all. Both are bitwise the
/// singleton GEMV of each row on the cards that run them; on gfx1151 the
/// window runs the hipcc N-column twin whatever this names (HIPF-2273: the
/// `rows_x4` PeaceMaker tile is not bitwise the singleton there, HIPF-2014,
/// and the twin is), so this field matters on gfx1201 and gfx1100 only. The
/// tiles differ in the code object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WindowDense {
    /// The eager window's tile: `gemv_mq4g256v2_rows_x4` (an embedded PeaceMaker image on
    /// gfx1201 and gfx1151; the hipcc x-batched GEMV on gfx1100).
    #[default]
    PmTile,
    /// The recorded recipe's tile: the hipcc `rows_x4_window_hip` (exact gfx1201 and
    /// gfx1151; no PeaceMaker object in a retained tape).
    Hipcc,
}

impl WindowDense {
    /// Stable code of the choice (key and recipe digests).
    pub const fn code(self) -> u8 {
        match self {
            Self::PmTile => 0,
            Self::Hipcc => 1,
        }
    }
}

/// What the window's head returns.
///
/// The padded-stride projection and the device softcap are the same on every
/// variant; the variants differ in what leaves the head buffer.
#[derive(Clone, Copy)]
pub enum WindowHead<'a> {
    /// No head: state and taps only.
    None,
    /// The unpadded post-softcap logits of every row, downloaded to the host
    /// and returned (diagnostic: the oracle's view of the head; allocates its
    /// logits per call).
    Logits,
    /// Greedy: the logits stay in `buf`'s resident `[rows, stride]` buffer and
    /// one strided argmax kernel over `[0, vreal)` of each row writes `buf`'s
    /// device picks. Nothing is downloaded here; the caller reads the
    /// `rows * 4` picks bytes ([`WindowHeadBuf::read_picks`]).
    Picks(&'a WindowHeadBuf),
    /// Sampled: the logits stay in `buf`'s resident buffer; no argmax, no
    /// download. Rows are read on demand ([`WindowHeadBuf::read_row`]).
    Resident(&'a WindowHeadBuf),
}

/// The resident head destination of a window: `[rows, stride]` F32 post-softcap
/// logits (`stride` = the padded vocabulary of the head projection) and the
/// device picks of the greedy argmax (`rows` u32). Allocated once by the
/// window's owner; the head writes into it instead of allocating per window.
pub struct WindowHeadBuf {
    logits: GpuTensor,
    picks: GpuTensor,
    rows: usize,
    stride: usize,
    vreal: usize,
}

impl WindowHeadBuf {
    /// A destination for windows of up to `rows` rows over a head of `stride`
    /// (padded) outputs of which the first `vreal` are real tokens.
    pub fn new(gpu: &mut Gpu, rows: usize, stride: usize, vreal: usize) -> Result<Self, String> {
        if rows == 0 || vreal == 0 || vreal > stride {
            return Err(format!(
                "inkling2 window head: {rows} rows, {vreal} real of {stride} outputs"
            ));
        }
        let logits = hip(
            gpu.alloc_tensor(&[rows * stride], DType::F32),
            "alloc head logits",
        )?;
        let picks = match gpu.alloc_tensor(&[rows * 4], DType::Raw) {
            Ok(t) => t,
            Err(e) => {
                let _ = gpu.free_tensor(logits);
                return Err(format!("inkling2 window head: alloc picks: {e:?}"));
            }
        };
        Ok(Self {
            logits,
            picks,
            rows,
            stride,
            vreal,
        })
    }

    /// A non-owning destination over caller-owned device views (the window arena's
    /// logits and picks regions): the same buffer the resident head writes, no allocation.
    pub(super) fn over_views(
        logits: GpuTensor,
        picks: GpuTensor,
        rows: usize,
        stride: usize,
        vreal: usize,
    ) -> Result<Self, String> {
        if rows == 0
            || vreal == 0
            || vreal > stride
            || logits.buf.size() < rows * stride * 4
            || picks.buf.size() < rows * 4
        {
            return Err(format!(
                "inkling2 window head: {rows} rows, {vreal} real of {stride} outputs over {} / {} B views",
                logits.buf.size(),
                picks.buf.size()
            ));
        }
        Ok(Self {
            logits,
            picks,
            rows,
            stride,
            vreal,
        })
    }

    /// The resident `[rows, stride]` logits (the head's projection target).
    pub(super) fn logits_tensor(&self) -> &GpuTensor {
        &self.logits
    }

    /// The device picks (`rows` u32).
    pub(super) fn picks_tensor(&self) -> &GpuTensor {
        &self.picks
    }

    /// Device bytes held.
    pub fn bytes(&self) -> u64 {
        (self.logits.buf.size() + self.picks.buf.size()) as u64
    }

    /// Rows the buffer serves.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Physical row stride (the head's padded output count).
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Real outputs per row (`[0, vreal)` is what argmax and row reads cover).
    pub fn vreal(&self) -> usize {
        self.vreal
    }

    /// Fill both device buffers with `byte` (verification: a stale or unwritten
    /// entry cannot be mistaken for a head result).
    pub fn poison(&self, gpu: &Gpu, byte: u8) -> Result<(), String> {
        for t in [&self.logits, &self.picks] {
            hip(
                gpu.memset_stream_ordered(&t.buf, i32::from(byte), t.buf.size()),
                "poison head buffer",
            )?;
        }
        Ok(())
    }

    /// The greedy picks of the first `rows` rows: one ordered `rows * 4` byte
    /// device-to-host copy.
    pub fn read_picks(&self, gpu: &Gpu, rows: usize) -> Result<Vec<u32>, String> {
        if rows == 0 || rows > self.rows {
            return Err(format!(
                "inkling2 window head: picks of {rows} rows from a {}-row buffer",
                self.rows
            ));
        }
        let view = GpuTensor {
            buf: self.picks.buf.byte_view(0, rows * 4),
            shape: vec![rows * 4],
            dtype: DType::Raw,
        };
        let bytes = hip(gpu.download_raw_bytes(&view), "picks download")?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Row `row`'s unpadded logits (`vreal` floats, replacing `host`): one
    /// device-to-host copy of exactly that row.
    pub fn read_row(&self, gpu: &Gpu, row: usize, host: &mut Vec<f32>) -> Result<(), String> {
        if row >= self.rows {
            return Err(format!(
                "inkling2 window head: row {row} of a {}-row buffer",
                self.rows
            ));
        }
        let off = if head_faults::is(head_faults::ROW_STRIDE) {
            row * self.vreal * 4
        } else {
            row * self.stride * 4
        };
        let view = GpuTensor {
            buf: self.logits.buf.byte_view(off, self.vreal * 4),
            shape: vec![self.vreal],
            dtype: DType::F32,
        };
        hip(gpu.download_f32_into(&view, host), "logits row download")
    }

    /// Release the device buffers (a view over a window arena releases nothing: the
    /// arena owns the allocation).
    pub fn free(self, gpu: &mut Gpu) {
        for t in [self.logits, self.picks] {
            if !t.buf.is_borrowed() {
                let _ = gpu.free_tensor(t);
            }
        }
    }
}

/// Test-only fault seam for the head's mechanisms (`tests/verify_window_hw.rs`,
/// `eager_argmax`): every default is off and nothing in the product sets it. A
/// planted fault must FAIL the oracle that guards that mechanism.
#[doc(hidden)]
pub mod head_faults {
    use std::sync::atomic::{AtomicU32, Ordering};

    /// The active fault (`NONE` by default).
    pub static ACTIVE: AtomicU32 = AtomicU32::new(0);
    pub const NONE: u32 = 0;
    /// Greedy picks rotated by one row (consumer indexing).
    pub const PICK_OFF_BY_ONE: u32 = 1;
    /// The argmax reads the padded tail (`vreal := stride`).
    pub const ARGMAX_READS_PAD: u32 = 2;
    /// The argmax launch is skipped (the picks buffer keeps stale bytes).
    pub const ARGMAX_SKIPPED: u32 = 3;
    /// The softcap is skipped on the resident logits.
    pub const NO_SOFTCAP: u32 = 4;
    /// The softcap runs twice on the resident logits.
    pub const DOUBLE_SOFTCAP: u32 = 5;
    /// A lazy row is read at stride `vreal` instead of the padded stride.
    pub const ROW_STRIDE: u32 = 6;
    /// A lazy row read returns the next row.
    pub const ROW_OFF_BY_ONE: u32 = 7;
    /// The lease is honoured after publish (no phase check).
    pub const LEASE_AFTER_PUBLISH: u32 = 8;
    /// A huge finite value is written into the first padded-tail entry of every
    /// resident row after the softcap (a correct argmax and row read never see
    /// it). `ARGMAX_READS_PAD` plants the same decoy.
    pub const TAIL_DECOY: u32 = 9;

    #[inline]
    pub fn is(f: u32) -> bool {
        ACTIVE.load(Ordering::Relaxed) == f
    }

    #[inline]
    pub fn set(f: u32) {
        ACTIVE.store(f, Ordering::Relaxed);
    }
}

/// The window kernels' hipcc source (the strided argmax among them), for the
/// oracle's mutated copies.
#[doc(hidden)]
pub const WINDOW_KERNELS_SRC: &str = WIN_SRC;

/// The conv-history journal bank of the open window (`[max_rows][n_visit]
/// [conv_bytes]`, slot 0 = the entry state).
///
/// With `raw8 == false` (the `Snapshots` encoding) the window fills slots
/// `1..rows` visit by visit ([`journal_conv`]). With `raw8 == true` it leaves
/// slots `1..` alone and the four raw conv producers of every multi-row visit
/// (`k_raw`, `v_raw`, `wo_out`, `moe_raw`) write into the bank past slot 0
/// instead of into arena temporaries (`[visit][stream][RAW8_ROWS][width]`, see
/// [`raw8_stream_offset_bytes`]); `restore_conv(k)` rebuilds history `k` from
/// the entry slot and those rows.
#[derive(Clone, Copy)]
pub struct WindowJournal<'a> {
    pub bank: &'a GpuTensor,
    pub n_visit: usize,
    pub conv_bytes: usize,
    pub raw8: bool,
}

/// Rows per stream of the `Raw8` payload (the layout stride; a window of
/// fewer rows fills the first rows of each stream).
pub const RAW8_ROWS: usize = 8;
/// Channels of the four raw conv streams (`k`, `v`, attention-out, MoE) and
/// their column offsets in a visit's `[3, 6656]` history.
pub const RAW8_WIDTH: [usize; 4] = [1024, 1024, 2304, 2304];
pub const RAW8_COL: [usize; 4] = [0, 1024, 2048, 4352];

/// Byte offset into the journal bank of stream `stream`'s `[RAW8_ROWS][width]`
/// rows of `visit`: the payload starts after slot 0 (`n_visit * conv_bytes`),
/// and holds `[visit][stream][row][channel]` as
/// `visit * 8 * 6656 + 8 * col[stream]` floats.
pub fn raw8_stream_offset_bytes(
    n_visit: usize,
    conv_bytes: usize,
    visit: usize,
    stream: usize,
) -> usize {
    n_visit * conv_bytes
        + 4 * (visit * RAW8_ROWS * INKLING2_CONV_WIDTH + RAW8_ROWS * RAW8_COL[stream])
}

/// Admission of the `Raw8` encoding for a journal arena (B4): the window must
/// have been built with `max_rows == RAW8_ROWS`, the conv history must be the
/// `[3, 6656]` layout the kernels index, the config's stream widths must be the
/// ones the layout bakes, and the payload (`n_visit * 8 * 6656 * 4` bytes) must
/// fit in the bank after slot 0 on a 256 B boundary. Returns the refusal
/// reason otherwise (the window then keeps the `Snapshots` encoding).
pub fn raw8_admission(
    max_rows: usize,
    n_visit: usize,
    conv_bytes: usize,
    bank_bytes: usize,
    ekv: usize,
    e: usize,
) -> Result<(), String> {
    if max_rows != RAW8_ROWS {
        return Err(format!(
            "arena built for {max_rows} rows, Raw8 needs exactly {RAW8_ROWS}"
        ));
    }
    if conv_bytes != 3 * INKLING2_CONV_WIDTH * 4 {
        return Err(format!(
            "conv history is {conv_bytes} B, Raw8 indexes [3, {INKLING2_CONV_WIDTH}] F32"
        ));
    }
    if [ekv, ekv, e, e] != RAW8_WIDTH || 2 * ekv + 2 * e != INKLING2_CONV_WIDTH {
        return Err(format!(
            "stream widths ({ekv}, {ekv}, {e}, {e}) differ from the Raw8 layout {RAW8_WIDTH:?}"
        ));
    }
    let start = n_visit * conv_bytes;
    let end = start + n_visit * RAW8_ROWS * INKLING2_CONV_WIDTH * 4;
    if start % 256 != 0 || end > bank_bytes {
        return Err(format!(
            "Raw8 payload [{start}, {end}) does not fit the {bank_bytes} B bank on a 256 B boundary"
        ));
    }
    Ok(())
}

/// Destination of one raw conv producer of `visit`: the `Raw8` bank rows when
/// the window journals raw rows and the visit is multi-row (a one-row visit
/// shifts its history in its conv launches and needs no journal), else an
/// arena temporary of `rows * width` floats.
pub(super) fn raw_stream(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    ar: &mut Arena,
    visit: usize,
    stream: usize,
    what: &str,
) -> Result<T, String> {
    let len = c.rows * RAW8_WIDTH[stream];
    if let Some(j) = c.win.and_then(|w| w.journal.as_ref()) {
        if j.raw8 && c.rows > 1 {
            if c.rows > RAW8_ROWS {
                return Err(format!(
                    "inkling2 window: {} rows exceed the Raw8 payload ({RAW8_ROWS})",
                    c.rows
                ));
            }
            let off = raw8_stream_offset_bytes(j.n_visit, j.conv_bytes, visit, stream);
            if off + len * 4 > j.bank.buf.size() {
                return Err(format!(
                    "inkling2 window: Raw8 stream view [{off}, {}) outside the {} B bank",
                    off + len * 4,
                    j.bank.buf.size()
                ));
            }
            return Ok(ar.push(GpuTensor {
                buf: j.bank.buf.byte_view(off, len * 4),
                shape: vec![len],
                dtype: DType::F32,
            }));
        }
    }
    ar.f32(gpu, len, what)
}

/// Frozen-window overlay of one visit (slice 1A, `window_frozen.rs`): the visit's fixed
/// destinations and grid capacity, so the visit body allocates nothing, reads no host
/// position and takes no per-window upload. Every address is a view of the load's window
/// arena, stable across windows.
pub(super) struct FrozenWin<'a> {
    /// The visit's FA2 partial grid width: the end bucket's cap (`WindowBucket::split_cap`).
    pub(super) split_cap: usize,
    /// `[N * n_embd]` F32 destination of the visit output.
    pub(super) visit_out: &'a GpuTensor,
    /// `[N * n_embd]` F32 destination of the block push (first visit of a block).
    pub(super) push_dst: Option<&'a GpuTensor>,
    /// Immutable `[0..N)` i32 stage-row indices of the Q8 stage writers.
    pub(super) q8_rows: &'a GpuTensor,
    /// FA2 partial records (`N * split_cap * 24` and `N * split_cap * 24 * 128` F32).
    pub(super) lse: &'a GpuTensor,
    pub(super) oacc: &'a GpuTensor,
}

pub(super) struct WindowCtx<'a> {
    pub(super) sites: WindowSites,
    /// The tile the dense and head sites run when [`WindowSites`] selects it.
    pub(super) dense: WindowDense,
    /// Device `pos[N]` (u32 `P + i`), staged once per window.
    pub(super) pos: GpuTensor,
    pub(super) journal: Option<WindowJournal<'a>>,
    /// What the head returns and where its logits live.
    pub(super) head: WindowHead<'a>,
    /// Frozen body overlay; `None` on the eager window.
    pub(super) frozen: Option<FrozenWin<'a>>,
}

/// The tile a window site (dense or head) runs on this card, and whether the
/// site takes a tile at all (`false` = the per-row C1 call). gfx1201 and
/// gfx1100 run the window's own `w.dense`; gfx1151 runs the hipcc N-column
/// twin (HIPF-2273: it is bitwise the C1 singleton there, while the
/// PeaceMaker `rows_x4` tile is not, HIPF-2014), whatever `w.dense` names;
/// every other card runs no tile (the window itself is admitted on the three
/// cards above only). The AR lane epoch does not come through here: it calls
/// the tiles directly with its own (accepted-drift) choice.
pub(super) fn site_tile(gpu: &Gpu, w: &WindowCtx<'_>) -> (WindowDense, bool) {
    if gpu.arch_caps.is_gfx1151() {
        (WindowDense::Hipcc, true)
    } else if gpu.arch_caps.is_gfx1201() || gpu.arch_caps.is_gfx1100() {
        (w.dense, true)
    } else {
        (w.dense, false)
    }
}

const WIN_MODULE: &str = "inkling2_window";
const WIN_SRC: &str = r#"
#include <hip/hip_runtime.h>

// Row argmax over the first `vreal` entries of each `stride`-strided row of
// `logits` (the head's padded tail `[vreal, stride)` is never read): the law of
// `llama::argmax` and of `argmax_f32` in tensor_ops.hip. The first index of the
// largest FINITE value; ties (+0 and -0 tie) resolve to the lowest index, so the
// reduction shape does not matter; NaN and +-inf never win; a row with no
// finite value yields 0. One block of exactly 1024 threads per row.
extern "C" __global__ void ink_win_argmax_strided(
    const float* __restrict__ logits, unsigned int* __restrict__ picks,
    int rows, int vreal, int stride)
{
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    __shared__ float values[1024];
    __shared__ int ids[1024];
    float best = -INFINITY;
    int best_id = 0;
    const float* base = logits + (size_t)row * (size_t)stride;
#pragma unroll 8
    for (int id = (int)threadIdx.x; id < vreal; id += (int)blockDim.x) {
        const float value = base[id];
        if (isfinite(value) && value > best) {
            best = value;
            best_id = id;
        }
    }
    values[threadIdx.x] = best;
    ids[threadIdx.x] = best_id;
    __syncthreads();
    for (int s = (int)blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            const float other = values[threadIdx.x + s];
            const int other_id = ids[threadIdx.x + s];
            if (other > values[threadIdx.x]
                || (other == values[threadIdx.x] && other_id < ids[threadIdx.x])) {
                values[threadIdx.x] = other;
                ids[threadIdx.x] = other_id;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) picks[row] = (unsigned int)ids[0];
}
"#;

const WIN_ARGMAX_SYM: &str = "ink_win_argmax_strided";

pub(super) fn ensure_window_kernels(gpu: &mut Gpu) -> Result<(), String> {
    gpu.ensure_kernel_public(WIN_MODULE, WIN_SRC, WIN_ARGMAX_SYM)
        .map_err(|e| format!("inkling2 window: kernel {WIN_ARGMAX_SYM}: {e:?}"))
}

/// Greedy pick of each of `rows` rows of `logits` (`[rows, stride]` F32, row `r`
/// at element `r * stride`): the law of `llama::argmax` over the first `vreal`
/// entries of the row, written to `picks[r]` (u32). The padded tail
/// `[vreal, stride)` is never read.
pub fn window_argmax_strided(
    gpu: &mut Gpu,
    logits: &GpuTensor,
    picks: &GpuTensor,
    rows: usize,
    vreal: usize,
    stride: usize,
) -> Result<(), String> {
    if logits.dtype != DType::F32 {
        return Err("inkling2 window argmax: logits must be F32".into());
    }
    if rows == 0 || vreal == 0 || vreal > stride {
        return Err(format!(
            "inkling2 window argmax: {rows} rows, {vreal} real of {stride} outputs"
        ));
    }
    let need = (rows - 1) * stride + vreal;
    if logits.buf.size() < need * 4 || picks.buf.size() < rows * 4 {
        return Err(format!(
            "inkling2 window argmax: {rows}x{stride} logits need {} bytes (have {}), picks {} (have {})",
            need * 4,
            logits.buf.size(),
            rows * 4,
            picks.buf.size()
        ));
    }
    let (ri, vi, si) = match (
        i32::try_from(rows),
        i32::try_from(vreal),
        i32::try_from(stride),
    ) {
        (Ok(r), Ok(v), Ok(s)) => (r, v, s),
        _ => return Err("inkling2 window argmax: extent exceeds i32".into()),
    };
    ensure_window_kernels(gpu)?;
    let mut b = KernargBlob::new();
    b.push_ptr(ptr(logits));
    b.push_ptr(ptr(picks));
    b.push_i32(ri);
    b.push_i32(vi);
    b.push_i32(si);
    launch(
        gpu,
        WIN_ARGMAX_SYM,
        [grid_u32(rows, "argmax rows")?, 1, 1],
        [1024, 1, 1],
        0,
        b,
    )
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

/// The few-row tile over up to four matrices that read the same rotated
/// `[rows, k]` F32 `x`: every output element is bitwise the singleton GEMV of
/// that row on gfx1201, gfx1100 and (with the hipcc twin, HIPF-2273) gfx1151.
/// On gfx1151 the embedded PeaceMaker `rows_x4` tile is not bitwise the
/// singleton (HIPF-2014 site probe: first departure at visit 0, every width
/// N >= 2), so the window selects no PeaceMaker tile there and runs the hipcc
/// N-column twin instead; the AR lane epoch still calls the PeaceMaker tile on
/// that card under `serve.batch_exact = off` (accepted drift). `dense` selects
/// the object: the embedded PeaceMaker tile (eager) or the hipcc twin (the
/// recorded recipe, exact gfx1201 and gfx1151).
pub(super) fn mq4_tile(
    gpu: &mut Gpu,
    dense: WindowDense,
    parts: &[(&WeightTensor, &GpuTensor)],
    x: &GpuTensor,
    k: usize,
    rows: usize,
) -> Result<(), String> {
    for &(w, _) in parts {
        mq4_typed(w, k)?;
    }
    if dense == WindowDense::Hipcc && !gpu.arch_caps.is_gfx1201() && !gpu.arch_caps.is_gfx1151() {
        return Err(format!(
            "inkling2 window: the hipcc window tile is exact gfx1201 and gfx1151 only, not {}",
            gpu.arch
        ));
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
    let tile = match dense {
        WindowDense::PmTile => verify_rows::rows_x4(gpu, p, x, k, rows),
        WindowDense::Hipcc => verify_rows::rows_x4_window_hip(gpu, p, x, k, rows),
    };
    hip(tile, "window dense rows tile")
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
    dense: WindowDense,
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
            mq4_tile(gpu, dense, &parts, x, ps[i].0.k, rows)?;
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
    dense: WindowDense,
    tile: bool,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    if tile && rows > 1 {
        return mq4_tile(gpu, dense, &[(w, y)], x, w.k, rows);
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
/// or Q8 `[rows][row bytes]`): `window_attn8` = Partial8 (key `t < P` from
/// the untouched live ring, `P <= t <= p_i` from the stage) then Merge_store8
/// (merge over `s_i` splits and the live store of every row's K/V), two
/// ordered dispatches whatever `n` is, positions from the staged `pos[N]`
/// (`P + i`; a window lane passes its rows' slice of the shared positions).
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_rows(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    layer: &Inkling2GpuLayer,
    gs: &Inkling2GpuState,
    ar: &mut Arena,
    w: &WindowCtx<'_>,
    pos: &GpuTensor,
    visit: usize,
    p: usize,
    n: usize,
    q: T,
    r: T,
    sinks: T,
    staged: (T, T),
    attn_heads: T,
) -> Result<(), String> {
    if !gs.attn_fa2 {
        return Err("inkling2 window: window_attn8 needs the FA2 attention route".into());
    }
    let (nh, hd) = (cfg.n_head, cfg.head_dim);
    let ring = gs.visit_rows[visit];
    // The frozen body takes its grid capacity and partial records from the arena (the
    // bucket's cap, validated by the planner outside the body); the eager window derives
    // them from the host position.
    let eager_scratch;
    let (cap, lse_t, oacc_t) = match &w.frozen {
        Some(f) => {
            if f.lse.buf.size() < n * f.split_cap * nh * 4
                || f.oacc.buf.size() < n * f.split_cap * nh * hd * 4
            {
                return Err(format!(
                    "inkling2 window: visit {visit} FA2 work area too small for {n} rows x {} splits",
                    f.split_cap
                ));
            }
            (f.split_cap, f.lse, f.oacc)
        }
        None => {
            let long = inkling2_attn_fa2_long_splits(&gpu.arch_caps);
            let cap = inkling2_window_split_cap(p, n, ring, long, gs.max_seq);
            for i in 0..n {
                let s = inkling2_attn_fa2_splits((p + i + 1).min(ring), long);
                if s > cap {
                    return Err(format!(
                        "inkling2 window: visit {visit} row {i} needs {s} splits, cap {cap}"
                    ));
                }
            }
            let lse = ar.f32(gpu, n * cap * nh, "window lse")?;
            let oacc = ar.f32(gpu, n * cap * nh * hd, "window oacc")?;
            eager_scratch = (lse, oacc);
            (cap, ar.get(eager_scratch.0), ar.get(eager_scratch.1))
        }
    };
    hip(
        gpu.inkling2_window_attn8(&WindowAttnArgs {
            q: ar.get(q),
            rel: ar.get(r),
            table: &layer.rel_table,
            sink: ar.get(sinks),
            pos,
            k_cache: &gs.k_cache[visit],
            v_cache: &gs.v_cache[visit],
            stage_k: ar.get(staged.0),
            stage_v: ar.get(staged.1),
            lse: lse_t,
            oacc: oacc_t,
            out: ar.get(attn_heads),
            ring,
            rows: n,
            split_cap: cap,
            n_rel: cfg.n_rel,
            n_extent: cfg.n_extent,
            q8: gs.kv_codec.is_q8(),
        }),
        "window attn8",
    )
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
            fused: false,
        };
        experts_rows(gpu, &one, layer, ar, ffn, ri, raw)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Head
// ---------------------------------------------------------------------------

/// The LM head over the window's rows: the few-row tile or the singleton per
/// row, softcap once on the device, then per [`WindowHead`]: the host download
/// of each row's unpadded logits (`Logits`), the strided device argmax into the
/// resident buffer (`Picks`), or nothing (`Resident`: the rows stay on the
/// device). `Picks` and `Resident` project straight into the resident buffer,
/// so the head allocates no logits.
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
    let vocab = cfg.vocab_size;
    let dest = match w.head {
        WindowHead::Picks(b) | WindowHead::Resident(b) => Some(b),
        WindowHead::None | WindowHead::Logits => None,
    };
    if let Some(b) = dest {
        if r0 != 0 || rows > b.rows || b.stride != vocab || b.vreal != cfg.unpadded_vocab_size {
            return Err(format!(
                "inkling2 window: head buffer {}x{} (real {}) cannot serve rows {r0}.. of {n} at stride {vocab} (real {})",
                b.rows, b.stride, b.vreal, cfg.unpadded_vocab_size
            ));
        }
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
        let lg = match dest {
            Some(b) => view(&b.logits, 0, &[rows * vocab])?,
            None => {
                let id = ar.f32(gpu, rows * vocab, "logits")?;
                view(ar.get(id), 0, &[rows * vocab])?
            }
        };
        let wt = &gw.unembed;
        // HIPF-2273: on gfx1151 the head site runs the hipcc N-column twin
        // (bitwise the C1 singleton there); the HIPF-2014 per-row fallback is
        // gone. Other cards keep their own tile choice.
        let (head_tile, head_tile_ok) = site_tile(gpu, w);
        if w.sites.head && rows > 1 && head_tile_ok {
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
            mq4_tile(gpu, head_tile, &[(wt, &lg)], ar.get(x_rot), wt.k, rows)?;
        } else {
            for i in 0..rows {
                let hv = view(ar.get(hidden), i * e, &[e])?;
                let lv = view(&lg, i * vocab, &[vocab])?;
                linear(gpu, wt, &hv, &lv, 1, true)?;
            }
        }
        if !head_faults::is(head_faults::NO_SOFTCAP) {
            hip(
                gpu.logit_softcap_f32(&lg, rows * vocab, cfg.softcap),
                "softcap",
            )?;
        }
        if head_faults::is(head_faults::DOUBLE_SOFTCAP) {
            hip(
                gpu.logit_softcap_f32(&lg, rows * vocab, cfg.softcap),
                "softcap",
            )?;
        }
        if head_faults::is(head_faults::TAIL_DECOY)
            || head_faults::is(head_faults::ARGMAX_READS_PAD)
        {
            let decoy = 1.0e30f32.to_ne_bytes();
            for i in 0..rows {
                if vocab <= cfg.unpadded_vocab_size {
                    break;
                }
                let at = GpuTensor {
                    buf: lg
                        .buf
                        .byte_view((i * vocab + cfg.unpadded_vocab_size) * 4, 4),
                    shape: vec![1],
                    dtype: DType::F32,
                };
                hip(gpu.memcpy_htod_auto(&at.buf, &decoy), "plant tail decoy")?;
            }
        }
        match w.head {
            WindowHead::Logits => {
                let host = hip(gpu.download_f32(&lg), "logits download")?;
                Ok((0..rows)
                    .map(|i| {
                        (
                            c.p + r0 + i,
                            host[i * vocab..i * vocab + cfg.unpadded_vocab_size].to_vec(),
                        )
                    })
                    .collect())
            }
            WindowHead::Picks(b) => {
                if !head_faults::is(head_faults::ARGMAX_SKIPPED) {
                    let vreal = if head_faults::is(head_faults::ARGMAX_READS_PAD) {
                        vocab
                    } else {
                        cfg.unpadded_vocab_size
                    };
                    window_argmax_strided(gpu, &lg, &b.picks, rows, vreal, vocab)?;
                }
                Ok(Vec::new())
            }
            WindowHead::Resident(_) | WindowHead::None => Ok(Vec::new()),
        }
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
/// `head` is [`WindowHead::Logits`] (and is empty for every other head: the
/// picks and the resident rows are in the head's [`WindowHeadBuf`]). With a
/// `journal`, the conv-history snapshots `1..N` of the open window are
/// written along the way.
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
    // The window's device positions `P + i`: one ordered H2D per window, read
    // by every visit's `window_attn8` (no per-row gather maps).
    let pos_bytes: Vec<u8> = (0..n)
        .flat_map(|i| u32::try_from(p + i).map(u32::to_le_bytes))
        .flatten()
        .collect();
    if pos_bytes.len() != n * 4 {
        return Err(format!("inkling2 window: position {} exceeds u32", p + n));
    }
    let pos = hip(
        gpu.alloc_tensor(&[pos_bytes.len()], DType::Raw),
        "window pos",
    )?;
    if let Err(e) = gpu.memcpy_htod_auto(&pos.buf, &pos_bytes) {
        let _ = gpu.free_tensor(pos);
        return Err(format!("inkling2 window: pos upload: {e:?}"));
    }
    let wctx = WindowCtx {
        sites,
        dense: WindowDense::PmTile,
        pos,
        journal,
        head,
        frozen: None,
    };
    let blk_taps = match taps {
        Some(t) => Some(view(t, 0, &[n * TAP_ROW])?),
        None => None,
    };
    let want = match head {
        WindowHead::None => HeadRows::None,
        WindowHead::Logits | WindowHead::Picks(_) | WindowHead::Resident(_) => HeadRows::From(0),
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
            lanes: None,
            lane_win: None,
            device_head: None,
        };
        drive_block(gpu, &ctx, gs, ids, &mut o, want, trace)
    };
    o.free(gpu);
    let _ = gpu.free_tensor(wctx.pos);
    Ok(r?.into_iter().map(|(_, l)| l).collect())
}

// ---------------------------------------------------------------------------
// Engine window lanes
// ---------------------------------------------------------------------------

/// The lanes of one shared window forward ([`forward_window_lanes`]): lane
/// `l` (state `l` of [`Gs::Lanes`]) holds block rows `segs[l].0..+segs[l].1`.
pub(crate) struct LaneWindowSet<'a> {
    segs: Vec<(usize, usize)>,
    journals: Vec<WindowJournal<'a>>,
    /// `[0..max rows)` i32 stage-row indices of the Q8 stage writers.
    q8_rows: Option<GpuTensor>,
}

/// One lane of a shared window: rows `ids` (`[seed, drafts..]`) at the
/// lane's committed position, its open journal, and the `[ids.len(),
/// TAP_ROW]` F32 destination of the rows' DSpark taps.
pub(crate) struct WindowLane<'a> {
    pub(crate) state: &'a mut Inkling2GpuState,
    pub(crate) ids: &'a [u32],
    pub(crate) journal: WindowJournal<'a>,
    pub(crate) taps: &'a GpuTensor,
}

/// Non-owning view of `rows` positions from `row0` of the window's `pos[N]`.
fn pos_rows(pos: &GpuTensor, row0: usize, rows: usize) -> GpuTensor {
    GpuTensor {
        buf: pos.buf.byte_view(row0 * 4, rows * 4),
        shape: vec![rows * 4],
        dtype: DType::Raw,
    }
}

/// Push a view of rows `row0..row0 + rows` of the `[N, width]` arena tensor `t`.
fn rows_of(ar: &mut Arena, t: T, row0: usize, rows: usize, width: usize) -> Result<T, String> {
    let v = view(ar.get(t), row0 * width, &[rows * width])?;
    Ok(ar.push(v))
}

/// The attention epilogue and `window_attn8` of every window lane on its own
/// state: the single window's sites over each lane's row segment, so each row
/// is bitwise the row of that lane's singleton window. `t` holds the visit's
/// `[q, rel, k_raw, v_raw, sinks, attn_heads]` rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_lanes(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    layer: &Inkling2GpuLayer,
    states: &[&mut Inkling2GpuState],
    lw: &LaneWindowSet<'_>,
    ar: &mut Arena,
    visit: usize,
    swa: bool,
    t: [T; 6],
    dyn_kv: Option<(T, T, usize)>,
) -> Result<(), String> {
    let cfg = c.cfg;
    let w = c.win.ok_or("inkling2 window lanes: no window context")?;
    let [q, r, k_raw, v_raw, sinks, attn_heads] = t;
    let (nh, nkv, hd) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
    let (ekv, eattn, erel) = (nkv * hd, nh * hd, nh * cfg.n_rel);
    for (l, lgs) in states.iter().enumerate() {
        let (row0, rows) = lw.segs[l];
        let p = lgs.seq_pos;
        let ring = lgs.visit_rows[visit];
        if !swa && p + rows > ring {
            return Err(format!(
                "inkling2 window lanes: visit {visit} KV overflow at pos {} (rows {ring})",
                p + rows - 1
            ));
        }
        check_pre_block_tags(lgs, visit, swa, p)?;
        let kv_q8 = lgs.kv_codec.is_q8();
        let (ks, vs) = if kv_q8 {
            (
                ar.alloc(gpu, &[rows * INKLING2_Q8_ROW_BYTES], DType::Raw, "k_stage")?,
                ar.alloc(gpu, &[rows * INKLING2_Q8_ROW_BYTES], DType::Raw, "v_stage")?,
            )
        } else {
            (
                ar.alloc(gpu, &[nkv * rows * hd], DType::F16, "k_stage")?,
                ar.alloc(gpu, &[nkv * rows * hd], DType::F16, "v_stage")?,
            )
        };
        let kv_f32 = if kv_q8 {
            Some((
                ar.f32(gpu, rows * ekv, "k_conv")?,
                ar.f32(gpu, rows * ekv, "vc")?,
            ))
        } else {
            None
        };
        let kv16 = (!kv_q8).then(|| {
            let at = |t: T, h: usize| {
                ar.get(t).buf.as_ptr().wrapping_byte_add(h * rows * hd * 2) as *const c_void
            };
            FzKv16 {
                k: std::array::from_fn(|h| if h < nkv { at(ks, h) } else { std::ptr::null() }),
                v: std::array::from_fn(|h| if h < nkv { at(vs, h) } else { std::ptr::null() }),
                row_ld: hd,
            }
        });
        let qs = rows_of(ar, q, row0, rows, eattn)?;
        let rs = rows_of(ar, r, row0, rows, erel)?;
        let ks_raw = rows_of(ar, k_raw, row0, rows, ekv)?;
        let vs_raw = rows_of(ar, v_raw, row0, rows, ekv)?;
        let sinks_s = rows_of(ar, sinks, row0, rows, nh)?;
        let heads_s = rows_of(ar, attn_heads, row0, rows, eattn)?;
        let dyn_s = match dyn_kv {
            Some((dk, dv, dw)) => Some((
                rows_of(ar, dk, row0, rows, dw)?,
                rows_of(ar, dv, row0, rows, dw)?,
                dw,
            )),
            None => None,
        };
        let post = Inkling2FzAttnPost {
            q: ar.get(qs),
            q_scale: &layer.q_clip,
            qk_clip: cfg.qk_clip,
            rel: ar.get(rs),
            rel_scale: &layer.rel_clip,
            rel_clip: cfg.rel_clip,
            k_raw: ar.get(ks_raw),
            v_raw: ar.get(vs_raw),
            k_sw: &layer.k_conv,
            v_sw: &layer.v_conv,
            dyn_kv: dyn_s.map(|(dk, dv, dw)| (ar.get(dk), ar.get(dv), dw)),
            conv_scale: if swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 },
            state: &lgs.conv[visit],
            state_stride: INKLING2_CONV_WIDTH,
            k_off: 0,
            v_off: ekv,
            state_update: rows == 1,
            v_eps: cfg.rms_norm_eps,
            k_f32: kv_f32.map(|(k, _)| ar.get(k)),
            v_f32: kv_f32.map(|(_, v)| ar.get(v)),
            kv16,
            rows,
            nh,
            nkv,
            tau: lgs.tau_operand(swa),
            pos0: p,
        };
        hip(
            gpu.inkling2_fz_attn_post(&post),
            "window lane attention epilogue",
        )?;
        if let Some((k32, v32)) = kv_f32 {
            let idx = lw
                .q8_rows
                .as_ref()
                .ok_or("inkling2 window lanes: Q8 KV without stage-row indices")?;
            for (src, dst) in [(k32, ks), (v32, vs)] {
                hip(
                    gpu.kv_cache_write_q8_0_batched(ar.get(dst), ar.get(src), idx, nkv, hd, rows),
                    "window lane kv q8 stage write",
                )?;
            }
        }
        let pos = pos_rows(&w.pos, row0, rows);
        attn_rows(
            gpu,
            cfg,
            layer,
            lgs,
            ar,
            w,
            &pos,
            visit,
            p,
            rows,
            qs,
            rs,
            sinks_s,
            (ks, vs),
            heads_s,
        )?;
    }
    Ok(())
}

/// One post conv + residual of every window lane over its row segment and its
/// conv history: `src = (rows, static taps, history column)`. A one-row lane
/// shifts its history in the launch, as a one-row window does.
#[allow(clippy::too_many_arguments)]
pub(super) fn conv_res_lanes(
    gpu: &mut Gpu,
    states: &[&mut Inkling2GpuState],
    lw: &LaneWindowSet<'_>,
    ar: &Arena,
    visit: usize,
    src: (T, &GpuTensor, usize),
    e: usize,
    res: Option<&GpuTensor>,
    out: T,
    what: &str,
) -> Result<(), String> {
    let (cur, static_w, col_off) = src;
    for (l, lgs) in states.iter().enumerate() {
        let (row0, rows) = lw.segs[l];
        let cur_s = view(ar.get(cur), row0 * e, &[rows * e])?;
        let res_s = res.map(|t| view(t, row0 * e, &[rows * e])).transpose()?;
        let out_s = view(ar.get(out), row0 * e, &[rows * e])?;
        hip(
            gpu.inkling2_fz_conv_res(
                &cur_s,
                static_w,
                &lgs.conv[visit],
                INKLING2_CONV_WIDTH,
                col_off,
                e,
                1.0 / 5.0f32.sqrt(),
                res_s.as_ref(),
                &out_s,
                rows,
                rows == 1,
            ),
            what,
        )?;
    }
    Ok(())
}

/// Advance the four conv histories of every multi-row window lane once every
/// conv has read the old ones, and journal the lane's intermediate histories
/// (the raw rows into its `Raw8` bank, or its `Snapshots`).
pub(super) fn conv_history_lanes(
    gpu: &mut Gpu,
    states: &[&mut Inkling2GpuState],
    lw: &LaneWindowSet<'_>,
    ar: &Arena,
    visit: usize,
    streams: [(T, usize, usize); 4],
) -> Result<(), String> {
    for (l, lgs) in states.iter().enumerate() {
        let (row0, rows) = lw.segs[l];
        if rows == 1 {
            continue;
        }
        let views = streams
            .iter()
            .map(|&(t, _, width)| view(ar.get(t), row0 * width, &[rows * width]))
            .collect::<Result<Vec<_>, _>>()?;
        let seg: Vec<(&GpuTensor, usize, usize)> = views
            .iter()
            .zip(&streams)
            .map(|(v, &(_, col, width))| (v, col, width))
            .collect();
        hip(
            gpu.inkling2_fz_conv_state(&seg, &lgs.conv[visit], INKLING2_CONV_WIDTH, rows),
            "window lane conv history",
        )?;
        let j = &lw.journals[l];
        if !j.raw8 {
            journal_conv(gpu, j, visit, &seg, rows)?;
            continue;
        }
        if rows > RAW8_ROWS {
            return Err(format!(
                "inkling2 window lanes: {rows} rows exceed the Raw8 payload ({RAW8_ROWS})"
            ));
        }
        for (stream, v) in views.iter().enumerate() {
            let off = raw8_stream_offset_bytes(j.n_visit, j.conv_bytes, visit, stream);
            hip(
                gpu.memcpy_dtod_at_auto(&j.bank.buf, off, &v.buf, 0, v.buf.size()),
                "window lane raw8 rows",
            )?;
        }
    }
    Ok(())
}

/// Run every lane's rows as one exact window: one forward over all rows (the
/// row-batched glue and the exact N-row tiles read each weight once), with
/// each lane's attention, conv and journal on its own state. Each row is
/// bitwise the row of that lane's singleton window, so each lane's state,
/// taps and greedy picks are those of its singleton window. `head` receives
/// every row's pick in lane order. Each lane's cursors advance by its rows;
/// the lane's journal ([`crate::spec_target::verify_window::VerifyWindow::lane_ran`])
/// takes them back to the entry prefix. On an error the rows may have run in
/// part: the caller undoes each lane from its journal.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_window_lanes(
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    scratch: &PrefillScratch,
    routes: PrefillRoutes,
    gpu: &mut Gpu,
    lanes: &mut [WindowLane<'_>],
    head: &WindowHeadBuf,
) -> Result<(), String> {
    let n: usize = lanes.iter().map(|l| l.ids.len()).sum();
    if lanes.is_empty() || lanes.iter().any(|l| l.ids.is_empty()) {
        return Err("inkling2 window lanes: an empty lane block".into());
    }
    if n > scratch.rows || n > head.rows() {
        return Err(format!(
            "inkling2 window lanes: {n} rows exceed the prefill scratch ({}) or the head ({})",
            scratch.rows,
            head.rows()
        ));
    }
    if !blocked_prefill_arch(&gpu.arch_caps) || gw.layers.iter().any(|l| l.xts.is_none()) {
        return Err(format!(
            "inkling2 window lanes: the exact window does not run on {} or this layout",
            gpu.arch
        ));
    }
    let codec = lanes[0].state.kv_codec;
    let mut segs = Vec::with_capacity(lanes.len());
    let mut ids = Vec::with_capacity(n);
    let mut pos_bytes = Vec::with_capacity(n * 4);
    for lane in lanes.iter() {
        let gs = &*lane.state;
        gs.check_decode_health()?;
        if gs.kv_codec != codec {
            return Err("inkling2 window lanes: mixed KV codecs in one window".into());
        }
        let p = gs.seq_pos;
        if p + lane.ids.len() > gs.max_seq {
            return Err(format!(
                "inkling2 window lanes: rows {p}..{} exceed the {}-row cache",
                p + lane.ids.len(),
                gs.max_seq
            ));
        }
        if lane
            .ids
            .iter()
            .any(|&t| t as usize >= cfg.unpadded_vocab_size)
        {
            return Err("inkling2 window lanes: token outside vocabulary".into());
        }
        if lane.taps.dtype != DType::F32 || lane.taps.buf.size() < lane.ids.len() * TAP_ROW * 4 {
            return Err("inkling2 window lanes: a lane's tap destination is short".into());
        }
        segs.push((ids.len(), lane.ids.len()));
        ids.extend_from_slice(lane.ids);
        for i in 0..lane.ids.len() {
            let at = u32::try_from(p + i)
                .map_err(|_| format!("inkling2 window lanes: position {} exceeds u32", p + i))?;
            pos_bytes.extend_from_slice(&at.to_le_bytes());
        }
    }
    ensure_kernels(gpu)?;
    ensure_pf_kernels(gpu)?;
    let pos = upload_pooled_raw(gpu, &pos_bytes, "window lanes pos")?;
    let q8_rows = if codec.is_q8() {
        let widest = segs.iter().map(|s| s.1).max().unwrap_or(0);
        let idx: Vec<u8> = (0..widest as i32).flat_map(i32::to_le_bytes).collect();
        match upload_pooled_raw(gpu, &idx, "window lanes q8 rows") {
            Ok(t) => Some(t),
            Err(e) => {
                let _ = gpu.free_tensor(pos);
                return Err(e);
            }
        }
    } else {
        None
    };
    let taps = match gpu.alloc_tensor(&[n * TAP_ROW], DType::F32) {
        Ok(t) => t,
        Err(e) => {
            let _ = gpu.free_tensor(pos);
            if let Some(t) = q8_rows {
                let _ = gpu.free_tensor(t);
            }
            return Err(format!("inkling2 window lanes: alloc taps: {e:?}"));
        }
    };
    let wctx = WindowCtx {
        sites: crate::spec_target::COPY_WINDOW_SITES,
        dense: WindowDense::PmTile,
        pos,
        journal: None,
        head: WindowHead::Picks(head),
        frozen: None,
    };
    let lws = LaneWindowSet {
        segs,
        journals: lanes.iter().map(|l| l.journal).collect(),
        q8_rows,
    };
    let saved = pin_dense_route(gpu, routes.dense);
    let ordinary = gpu.ordinary_prefill_enter();
    let mut o = Owned::default();
    let r = {
        let ctx = BlockCtx {
            cfg,
            gw,
            scratch,
            mode: PrefillMode::BLOCKED,
            routes,
            rows: n,
            p: 0,
            row_maps: None,
            frozen: None,
            taps: Some(&taps),
            win: Some(&wctx),
            lanes: None,
            lane_win: Some(&lws),
            device_head: None,
        };
        let mut states: Vec<&mut Inkling2GpuState> =
            lanes.iter_mut().map(|l| &mut *l.state).collect();
        let mut g = Gs::Lanes(&mut states);
        drive_trunk(gpu, &ctx, &mut g, &ids, &mut o, None)
            .and_then(|()| tap_final(gpu, &ctx, &o, HeadRows::From(0), &taps))
            .and_then(|()| super::head_rows(gpu, &ctx, &o, HeadRows::From(0)).map(drop))
    };
    gpu.ordinary_prefill_exit(ordinary);
    gpu.flags = saved;
    o.free(gpu);
    let copied = r.and_then(|()| {
        for (lane, &(row0, rows)) in lanes.iter().zip(&lws.segs) {
            hip(
                gpu.memcpy_dtod_at_auto(
                    &lane.taps.buf,
                    0,
                    &taps.buf,
                    row0 * TAP_ROW * 4,
                    rows * TAP_ROW * 4,
                ),
                "window lane taps",
            )?;
        }
        Ok(())
    });
    let _ = gpu.free_tensor(taps);
    let _ = gpu.free_tensor(wctx.pos);
    if let Some(t) = lws.q8_rows {
        let _ = gpu.free_tensor(t);
    }
    copied?;
    for lane in lanes.iter_mut() {
        let (p, rows) = (lane.state.seq_pos, lane.ids.len());
        lane.state.commit_step_rows(p, rows);
    }
    Ok(())
}
