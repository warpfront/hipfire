// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Slice 0 of the fixed-eight verify-window tape (`WINDOW-TAPE-DESIGN.md` §2 and §9): the
//! static contracts of the frozen window forward ([`super::window_frozen`]). Pure host
//! code: nothing here touches a device, so every rule below is checked by CPU tests.
//!
//! * **End buckets.** A window of `N` rows at committed row count `P` has last key count
//!   `e = P + N`. [`WindowBuckets`] cuts the legal range `e ∈ [N, max_seq]` at the decode
//!   tape's cuts (`128, 192, 2048, 4096, 8192`, clipped to `max_seq`) and gives every
//!   visit's FA2 partial grid the capacity `cap[v] = max { splits(min(c, R_v)) : max(1,
//!   lo - (N - 1)) <= c <= hi }` over the bucket `[lo, hi]` (saturated subtraction, ring
//!   `R_v`): the grid capacity only, since row `i` still partitions by its own
//!   `s_i = splits(min(P + i + 1, R_v))` and its excess workgroups exit before reading
//!   scratch. Full visits drop 16 -> 8 splits past 4096 keys, so `splits(hi)` is not a cap.
//! * **Input record.** [`WindowInput8`]: `pos[N]` u32 (`P + i`) at offset 0, then the `N`
//!   packed qt44 embedding rows at [`IO_ROWS_OFFSET`]: one reusable host record, one ordered
//!   upload to the arena's fixed `io` region.
//! * **Arena layout.** [`WindowLayout`]: the named, 256-byte aligned, pairwise disjoint byte
//!   regions of the load's window arena, and the bytes ledger.
//! * **Refusals.** [`WindowRefusal`]: every reason a window keeps the existing eager route,
//!   typed, so a caller never has to parse a message.
//! * **Key values.** [`WindowKeyParts`]: what the frozen body contributes to a retained
//!   tape's key (`n`, sites bits, bucket, capacity digest, recipe digest, schedule digest,
//!   taps); the load generation, layout epoch and owner belong to the executor.

use super::{PrefillScratch, WindowSites};
use crate::config::Inkling2Config;
use crate::decode_step::{ArenaRegion, MAX_VISITS};
use crate::dspark_body::TAP_ROW;
use crate::gpu::INKLING2_Q8_ROW_BYTES;
use hipfire_dispatch::families::moe::{grouped_moe_m_total_bound, MOE_GROUPED_BLOCK_M};
use hipfire_dispatch::pipeline::PrefillActTier;
use rdna_compute::inkling2_attention::{inkling2_attn_fa2_splits, INKLING2_ATTN_MAX_SPLITS};
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};

/// Rows of the frozen window body: the speculation window is exactly `[seed, d0..d6]`.
pub const WINDOW_ROWS: usize = 8;

/// Revision of the window ABI (region names and strides, position and stage rules, bucket
/// rule, body launch list); bump on any change a retained tape would not survive.
pub const WINDOW_ABI_REV: u32 = 1;

/// Key-count cuts of the end buckets (inclusive upper bounds), the decode tape's
/// (`decode_step.rs`): `max_seq` is appended as the final bound and every cut is clipped to it.
pub const WINDOW_BUCKET_CUTS: [usize; 5] = [128, 192, 2048, 4096, 8192];

/// Byte offset of the packed embedding rows in the input record (the `pos[N]` words sit at
/// offset 0; the gap is zero padding, never read).
pub const IO_ROWS_OFFSET: usize = 256;

/// Arena region alignment.
pub const WINDOW_ALIGN: usize = 256;

/// Starts of the pieces of `c -> splits(c)` (`inkling2_attn_fa2_splits`): the value changes
/// at 129, 193, 2049, 4097 and 8193. Both sides of each are listed so the evaluation stays
/// right if a break moves by one.
const SPLIT_BREAKS: [usize; 10] = [128, 129, 192, 193, 2048, 2049, 4096, 4097, 8192, 8193];

fn digest_of<T: Hash + ?Sized>(t: &T) -> u64 {
    let mut h = DefaultHasher::new();
    t.hash(&mut h);
    h.finish()
}

/// The three [`WindowSites`] choices as a key value (`dense | experts << 1 | head << 2`).
pub fn window_sites_bits(s: WindowSites) -> u8 {
    u8::from(s.dense) | (u8::from(s.experts) << 1) | (u8::from(s.head) << 2)
}

/// Why a window keeps the existing eager route (or why the frozen body cannot be armed).
/// A refusal is always a *clean pre-body decline*: nothing has run and the ticket is valid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowRefusal {
    /// The window is not the fixed width the body is frozen for.
    Rows { rows: usize },
    /// The sites are not the product's `all` (dense, experts and head on the exact tile).
    Sites { bits: u8 },
    /// No head was requested (`HeadOut::None`): the body always includes it.
    NoHead,
    /// Not the exact gfx1201 card the recorded recipe is built for.
    Arch(String),
    /// The load's attention is not the FA2 route `window_attn8` needs.
    NoFa2,
    /// The load runs no blocked body.
    Unsupported(String),
    /// The ticket's conv journal is not `Raw8` (the frozen body's producers write the raw
    /// bank; `Snapshots` copies per visit).
    NotRaw8,
    /// `Raw8` is refused by the journal arena (B4): the reason it gives.
    Raw8Refused(String),
    /// The arena was built for another load or geometry.
    Geometry(String),
    /// Fewer than two legal window starts, so no bucket can be calibrated at two positions.
    OneLegalStart { max_seq: usize },
    /// A visit's ring is shorter than the window.
    Ring {
        visit: usize,
        ring: usize,
        rows: usize,
    },
    /// `P + N` outside the cache, or a position past `u32`.
    Position {
        p: usize,
        rows: usize,
        max_seq: usize,
    },
    /// No bucket holds this last key count.
    NoBucket { end: usize },
    /// The last row's position is past the load's τ table.
    TauRange {
        last: usize,
        floor: usize,
        len: usize,
    },
    /// The frozen route is not enabled on this window.
    NotEnabled,
    /// The arena is lent out (a window is already running on it).
    ArenaBusy,
    /// The arena cannot hold the body's temporaries or the geometry overflowed.
    Capacity(String),
}

impl fmt::Display for WindowRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rows { rows } => write!(f, "{rows} rows, the frozen body is {WINDOW_ROWS}"),
            Self::Sites { bits } => write!(f, "window sites {bits:#05b} are not all"),
            Self::NoHead => write!(f, "no head requested"),
            Self::Arch(a) => write!(f, "arch {a} is not the exact gfx1201"),
            Self::NoFa2 => write!(f, "the load's attention is not the FA2 route"),
            Self::Unsupported(w) => write!(f, "no blocked body on this load: {w}"),
            Self::NotRaw8 => write!(f, "the ticket's conv journal is not Raw8"),
            Self::Raw8Refused(w) => write!(f, "Raw8 is not admitted: {w}"),
            Self::Geometry(w) => write!(f, "arena geometry: {w}"),
            Self::OneLegalStart { max_seq } => {
                write!(
                    f,
                    "max_seq {max_seq} leaves one legal window start (needs two to calibrate)"
                )
            }
            Self::Ring { visit, ring, rows } => {
                write!(
                    f,
                    "visit {visit} ring of {ring} rows is shorter than {rows}"
                )
            }
            Self::Position { p, rows, max_seq } => {
                write!(f, "rows {p}..{} outside a {max_seq}-row cache", p + rows)
            }
            Self::NoBucket { end } => write!(f, "no end bucket holds {end} keys"),
            Self::TauRange { last, floor, len } => {
                write!(
                    f,
                    "position {last} past the tau table ({len} entries from {floor})"
                )
            }
            Self::NotEnabled => write!(f, "the frozen window is not enabled"),
            Self::ArenaBusy => write!(f, "the window arena is lent out"),
            Self::Capacity(w) => write!(f, "capacity: {w}"),
        }
    }
}

impl std::error::Error for WindowRefusal {}

// ---------------------------------------------------------------------------
// End buckets
// ---------------------------------------------------------------------------

/// An end bucket: the inclusive interval `[lo, hi]` of the last key count `e = P + N`, and the
/// immutable FA2 partial grid width of every visit for windows ending inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowBucket {
    pub lo: u32,
    pub hi: u32,
    /// `cap[v]`; entries past the load's visit count are 0.
    pub split_cap: [u16; MAX_VISITS],
}

/// The inclusive spans of the end buckets of `rows`-row windows over a `max_seq`-row cache.
/// The legal last key counts are `[rows, max_seq]`; the cuts are clipped to `max_seq`; empty
/// buckets are discarded and a final bucket that holds one legal start is merged into its
/// predecessor (two positions are needed to calibrate a bucket). Fewer than two legal starts
/// in total is a refusal.
pub fn window_end_spans(rows: usize, max_seq: usize) -> Result<Vec<(usize, usize)>, WindowRefusal> {
    if rows == 0 || rows > WINDOW_ROWS {
        return Err(WindowRefusal::Rows { rows });
    }
    if max_seq < rows + 1 {
        return Err(WindowRefusal::OneLegalStart { max_seq });
    }
    let mut cuts: Vec<usize> = WINDOW_BUCKET_CUTS.iter().map(|&c| c.min(max_seq)).collect();
    cuts.push(max_seq);
    cuts.sort_unstable();
    cuts.dedup();
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(cuts.len());
    let mut lo = rows;
    for hi in cuts {
        if hi < lo {
            continue;
        }
        spans.push((lo, hi));
        lo = hi + 1;
    }
    if spans.len() > 1 {
        if let Some(&(l, h)) = spans.last() {
            if l == h {
                spans.pop();
                if let Some(prev) = spans.last_mut() {
                    prev.1 = h;
                }
            }
        }
    }
    Ok(spans)
}

/// `cap` of one visit ring over the end bucket `[lo, hi]`: the maximum of
/// `splits(min(c, ring))` over `c ∈ [max(1, lo - (rows - 1)), hi]`, evaluated at the interval
/// ends, the ring and every piece start of the split rule inside the interval (the function is
/// piecewise constant, so those points hold its maximum).
pub fn window_visit_split_cap(
    lo: usize,
    hi: usize,
    rows: usize,
    ring: usize,
    long: usize,
) -> usize {
    let a = lo.saturating_sub(rows.saturating_sub(1)).max(1);
    let f = |c: usize| inkling2_attn_fa2_splits(c.min(ring), long);
    let mut cap = f(a).max(f(hi));
    for x in SPLIT_BREAKS.iter().copied().chain([ring]) {
        if x >= a && x <= hi {
            cap = cap.max(f(x));
        }
    }
    cap
}

/// The end buckets of a load's window: spans of [`window_end_spans`] with every visit's cap.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WindowBuckets {
    rows: usize,
    list: Vec<WindowBucket>,
}

impl WindowBuckets {
    /// Plan the buckets of `rows`-row windows for visits with the given ring rows. `long` is
    /// the card's long-context split count.
    pub fn build(
        rows: usize,
        max_seq: usize,
        visit_rows: &[usize],
        long: usize,
    ) -> Result<Self, WindowRefusal> {
        if visit_rows.is_empty() || visit_rows.len() > MAX_VISITS {
            return Err(WindowRefusal::Geometry(format!(
                "{} visits (1..={MAX_VISITS})",
                visit_rows.len()
            )));
        }
        if let Some(v) = visit_rows.iter().position(|&r| r < rows || r == 0) {
            return Err(WindowRefusal::Ring {
                visit: v,
                ring: visit_rows[v],
                rows,
            });
        }
        // The device compares signed 32-bit key counts: the cache bound must fit `i32`.
        if i32::try_from(max_seq).is_err() {
            return Err(WindowRefusal::Position {
                p: 0,
                rows,
                max_seq,
            });
        }
        let mut list = Vec::new();
        for (lo, hi) in window_end_spans(rows, max_seq)? {
            let mut split_cap = [0u16; MAX_VISITS];
            let mut by_ring: Vec<(usize, u16)> = Vec::new();
            for (v, &ring) in visit_rows.iter().enumerate() {
                let cap = match by_ring.iter().find(|r| r.0 == ring) {
                    Some(r) => r.1,
                    None => {
                        let c = window_visit_split_cap(lo, hi, rows, ring, long);
                        if c == 0 || c > INKLING2_ATTN_MAX_SPLITS {
                            return Err(WindowRefusal::Capacity(format!(
                                "split cap {c} for ring {ring}"
                            )));
                        }
                        by_ring.push((ring, c as u16));
                        c as u16
                    }
                };
                split_cap[v] = cap;
            }
            list.push(WindowBucket {
                lo: lo as u32,
                hi: hi as u32,
                split_cap,
            });
        }
        Ok(Self { rows, list })
    }

    /// Rows per window the buckets were planned for.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The buckets in key-count order.
    pub fn list(&self) -> &[WindowBucket] {
        &self.list
    }

    /// Index of the bucket holding last key count `end`.
    pub fn select(&self, end: usize) -> Option<usize> {
        let end = u32::try_from(end).ok()?;
        let i = self.list.partition_point(|b| b.hi < end);
        self.list.get(i).filter(|b| b.lo <= end).map(|_| i)
    }

    /// The widest cap of any visit of any bucket (sizes the arena's FA2 work area).
    pub fn max_cap(&self) -> usize {
        self.list
            .iter()
            .flat_map(|b| b.split_cap.iter().copied())
            .max()
            .map_or(0, usize::from)
    }
}

// ---------------------------------------------------------------------------
// Input record
// ---------------------------------------------------------------------------

/// The window's staged input: `pos[N]` u32 (`P + i`) at offset 0 and the `N` packed qt44
/// embedding rows at [`IO_ROWS_OFFSET`], one record, written completely each window and
/// uploaded in one ordered copy to the arena's `io` region. The bytes between the two parts
/// are zero padding no kernel reads.
#[derive(Clone, Debug)]
pub struct WindowInput8 {
    rec: Vec<u8>,
    rows: usize,
    row_bytes: usize,
}

impl WindowInput8 {
    /// A record for `rows` rows of `row_bytes` packed bytes each (`n_embd / 256 * 136`).
    pub fn new(rows: usize, row_bytes: usize) -> Result<Self, WindowRefusal> {
        if rows == 0 || rows > WINDOW_ROWS || row_bytes == 0 || rows * 4 > IO_ROWS_OFFSET {
            return Err(WindowRefusal::Geometry(format!(
                "input record of {rows} rows x {row_bytes} B"
            )));
        }
        Ok(Self {
            rec: vec![0u8; IO_ROWS_OFFSET + rows * row_bytes],
            rows,
            row_bytes,
        })
    }

    /// Bytes of the whole record (the arena's `io` region holds exactly this).
    pub fn len(&self) -> usize {
        self.rec.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rec.is_empty()
    }

    /// Rows of the record.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Packed bytes per row.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Byte offset of row `i`'s packed embedding in the record.
    pub fn row_offset(&self, i: usize) -> usize {
        IO_ROWS_OFFSET + i * self.row_bytes
    }

    /// Write `pos[i] = p + i` (checked: every position must fit `u32`).
    pub fn set_positions(&mut self, p: usize) -> Result<(), WindowRefusal> {
        let last = p.checked_add(self.rows);
        if last.and_then(|l| u32::try_from(l).ok()).is_none() {
            return Err(WindowRefusal::Position {
                p,
                rows: self.rows,
                max_seq: u32::MAX as usize,
            });
        }
        for i in 0..self.rows {
            let at = i * 4;
            self.rec[at..at + 4].copy_from_slice(&((p + i) as u32).to_le_bytes());
        }
        Ok(())
    }

    /// Row `i`'s packed embedding bytes, for the host gather to fill.
    pub fn row_mut(&mut self, i: usize) -> &mut [u8] {
        let at = self.row_offset(i);
        &mut self.rec[at..at + self.row_bytes]
    }

    /// The position words as written.
    pub fn positions(&self) -> Vec<u32> {
        (0..self.rows)
            .map(|i| {
                let at = i * 4;
                u32::from_le_bytes([
                    self.rec[at],
                    self.rec[at + 1],
                    self.rec[at + 2],
                    self.rec[at + 3],
                ])
            })
            .collect()
    }

    /// The record to upload.
    pub fn bytes(&self) -> &[u8] {
        &self.rec
    }
}

// ---------------------------------------------------------------------------
// Arena layout
// ---------------------------------------------------------------------------

/// The named byte regions of the window arena slab, in layout order:
///
/// | region | bytes | role |
/// |---|---|---|
/// | `io` | `256 + N * row_bytes` | staged `pos[N]` + packed rows |
/// | `q8idx` | `N * 4` | immutable Q8 stage-row indices `[0, N)` |
/// | `emb` `x0` `x1` `prelude_x` `prev_out` `hidden` | `N * E * 4` each | embed output, ping-pong, banks' bases, head hidden |
/// | `pre` `prev` `cur` | `n * N * E * 4` | prelude / previous-pass / current block banks |
/// | `logits` | `N * Vpad * 4` | resident post-softcap logits |
/// | `picks` | `N * 4` | greedy picks |
/// | `taps` | `N * 4 * E * 4` | tapped rows `[N, 4, E]` |
/// | `head_rot` | `N * E * 4` | rotated rows of the head tile |
/// | `x_rot` `y_gu` `y_dn` `msg` | [`PrefillScratch::sizes`]`(cfg, N)` | N-row slices of the prefill scratch |
/// | `fa2_lse` `fa2_oacc` | `N * smax * 24 * (1, 128) * 4` | FA2 partial records |
/// | `vis` | bound of the visit temporaries | bump slab, rewound every visit |
#[derive(Clone, Debug)]
pub struct WindowLayout {
    pub regions: Vec<ArenaRegion>,
    /// Total slab bytes (256-aligned).
    pub total: usize,
    /// Bytes of the `vis` region.
    pub vis_capacity: usize,
}

/// Upper bound of one N-row visit's bump-carved temporaries. The bump arena reports its true
/// high-water mark and refuses (a range error at the first window, never an overrun) when the
/// bound is short; the oracle prints the margin.
fn vis_capacity(cfg: &Inkling2Config, rows: usize) -> usize {
    let e = cfg.n_embd;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let eattn = nh * hd;
    let erel = nh * cfg.n_rel;
    let ne = rows * e;
    let slots = rows * cfg.n_expert_used;
    let m_total = grouped_moe_m_total_bound(slots, cfg.n_experts);
    let rank = cfg.loop_cfg.gate_rank;
    // F32 words: the mix / norm / producer rows (rot_q, q_in, k_in, v_in, rot_r, rot_g,
    // rot_k, rot_v), the four controller gate inputs, the attention mix, cur, the FFN rows
    // and the controller outputs; the attention-width rows (q, gate, attn_heads, rot_o); rel;
    // sinks; the dynamic taps; the controller ranks; the router and top-k; the grouped
    // scatter maps.
    let floats = 32 * ne
        + 6 * rows * eattn
        + rows * erel
        + rows * nh
        + 2 * rows * nkv * 4
        + 8 * rows * rank
        + rows * cfg.n_experts
        + 2 * rows * cfg.n_expert_used
        + 2 * cfg.n_experts
        + 1
        + m_total
        + m_total / MOE_GROUPED_BLOCK_M
        + slots
        + 2 * rows * nkv * hd
        + 8192;
    let stage_f16 = 2 * nkv * rows * hd * 2;
    let stage_q8 = 2 * rows * INKLING2_Q8_ROW_BYTES;
    floats * 4 + stage_f16.max(stage_q8) + 192 * WINDOW_ALIGN
}

impl WindowLayout {
    /// The layout for `rows`-row windows over `cfg`, with the block banks' entry counts
    /// (`DecodeSchedule::{n_pre, n_prev, n_cur}`), the widest FA2 grid `smax` and the packed
    /// embedding row size.
    pub fn for_config(
        cfg: &Inkling2Config,
        rows: usize,
        banks: (usize, usize, usize),
        smax: usize,
        embed_row_bytes: usize,
    ) -> Result<Self, String> {
        let e = cfg.n_embd;
        if rows == 0 || rows > WINDOW_ROWS || smax == 0 || smax > INKLING2_ATTN_MAX_SPLITS {
            return Err(format!(
                "inkling2 window arena: {rows} rows, FA2 grid {smax} out of range"
            ));
        }
        if embed_row_bytes != e / 256 * 136 || !(rows * e * 4).is_multiple_of(WINDOW_ALIGN) {
            return Err(format!(
                "inkling2 window arena: embed row {embed_row_bytes} B / {rows} rows x {e} words not aligned"
            ));
        }
        if TAP_ROW != 4 * e {
            return Err(format!("inkling2 window arena: n_embd {e} != tap width"));
        }
        let (n_pre, n_prev, n_cur) = banks;
        let (f, _) = PrefillScratch::sizes(cfg, rows);
        let nh = cfg.n_head;
        let hd = cfg.head_dim;
        let vis = vis_capacity(cfg, rows);
        let re = rows * e * 4;
        let mut lb = Builder::default();
        lb.add("io", IO_ROWS_OFFSET + rows * embed_row_bytes);
        lb.add("q8idx", rows * 4);
        for name in ["emb", "x0", "x1", "prelude_x", "prev_out", "hidden"] {
            lb.add(name, re);
        }
        lb.add("pre", n_pre * re);
        lb.add("prev", n_prev * re);
        lb.add("cur", n_cur * re);
        lb.add("logits", rows * cfg.vocab_size * 4);
        lb.add("picks", rows * 4);
        lb.add("taps", rows * TAP_ROW * 4);
        lb.add("head_rot", re);
        lb.add("x_rot", f[0] * 4);
        lb.add("y_gu", f[1] * 4);
        lb.add("y_dn", f[2] * 4);
        lb.add("msg", f[3] * 4);
        lb.add("fa2_lse", rows * smax * nh * 4);
        lb.add("fa2_oacc", rows * smax * nh * hd * 4);
        lb.add("vis", vis);
        let (regions, total) = lb.finish()?;
        Ok(Self {
            regions,
            total,
            vis_capacity: vis,
        })
    }

    /// The region named `name`.
    pub fn region(&self, name: &str) -> Result<&ArenaRegion, String> {
        self.regions
            .iter()
            .find(|r| r.name == name)
            .ok_or_else(|| format!("inkling2 window arena: no region {name}"))
    }

    /// `(name, bytes)` of every region, the slab total last: the bytes ledger.
    pub fn ledger(&self) -> Vec<(&'static str, usize)> {
        let mut v: Vec<_> = self.regions.iter().map(|r| (r.name, r.bytes)).collect();
        v.push(("total", self.total));
        v
    }

    /// Digest of every region (name, offset, bytes): the capacity half of a tape key.
    pub fn digest(&self) -> u64 {
        let mut h = DefaultHasher::new();
        for r in &self.regions {
            (r.name, r.offset, r.bytes).hash(&mut h);
        }
        self.total.hash(&mut h);
        h.finish()
    }
}

#[derive(Default)]
struct Builder {
    end: usize,
    regions: Vec<ArenaRegion>,
}

impl Builder {
    fn add(&mut self, name: &'static str, bytes: usize) {
        let offset = self.end;
        self.regions.push(ArenaRegion {
            name,
            offset,
            bytes,
        });
        self.end = (offset + bytes).next_multiple_of(WINDOW_ALIGN);
    }

    /// Boundary and pairwise-liveness audit: aligned, in range, disjoint.
    fn finish(self) -> Result<(Vec<ArenaRegion>, usize), String> {
        for r in &self.regions {
            if r.offset % WINDOW_ALIGN != 0 || r.offset + r.bytes > self.end {
                return Err(format!(
                    "inkling2 window arena: region {} misplaced",
                    r.name
                ));
            }
        }
        for (i, a) in self.regions.iter().enumerate() {
            for b in &self.regions[i + 1..] {
                if a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes {
                    return Err(format!(
                        "inkling2 window arena: regions {} and {} overlap",
                        a.name, b.name
                    ));
                }
            }
        }
        Ok((self.regions, self.end))
    }
}

// ---------------------------------------------------------------------------
// Admission, recipe and key values
// ---------------------------------------------------------------------------

/// What admission needs to know about one window, all host facts.
#[derive(Clone, Copy, Debug)]
pub struct WindowAdmission {
    pub rows: usize,
    pub sites: WindowSites,
    /// A head is requested (everything but `HeadOut::None`).
    pub head: bool,
    /// The device is the exact gfx1201.
    pub gfx1201: bool,
    /// The load's attention is the FA2 route.
    pub fa2: bool,
    /// The ticket's conv journal is the `Raw8` encoding.
    pub raw8: bool,
}

/// The typed admission of a window to the frozen body: `N = 8`, sites `all`, a head, the exact
/// gfx1201, the FA2 attention and the `Raw8` journal. Anything else keeps the eager route.
pub fn admit_window8(a: &WindowAdmission) -> Result<(), WindowRefusal> {
    if a.rows != WINDOW_ROWS {
        return Err(WindowRefusal::Rows { rows: a.rows });
    }
    let all = WindowSites {
        dense: true,
        experts: true,
        head: true,
    };
    if a.sites != all {
        return Err(WindowRefusal::Sites {
            bits: window_sites_bits(a.sites),
        });
    }
    if !a.head {
        return Err(WindowRefusal::NoHead);
    }
    if !a.gfx1201 {
        return Err(WindowRefusal::Arch("not gfx1201".into()));
    }
    if !a.fa2 {
        return Err(WindowRefusal::NoFa2);
    }
    if !a.raw8 {
        return Err(WindowRefusal::NotRaw8);
    }
    Ok(())
}

/// The route-affecting recipe of the frozen body on this device: what a tape recorded for one
/// recipe must never replay under another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowRecipe {
    pub arch_id: u32,
    pub abi_rev: u32,
    /// The load's KV codec is F16 (`false`: the shared Q8_0 plane).
    pub kv_f16: bool,
    pub dense_tier: u8,
    pub expert_tier: u8,
    pub attn_fa2: bool,
    pub fused_producer: bool,
    /// [`super::WindowDense::code`]: the tile object of the dense and head sites.
    pub dense: u8,
    /// The attention variant (`window_attn8`: eight rows per dispatch, device positions).
    pub attn_rows_pos: bool,
    /// The conv journal encoding (`Raw8`: the producers write the journal bank).
    pub raw8: bool,
}

impl WindowRecipe {
    pub fn digest(&self) -> u64 {
        digest_of(self)
    }
}

/// Code of a prefill activation tier (key value).
pub fn tier_code(t: PrefillActTier) -> u8 {
    match t {
        PrefillActTier::F16 => 0,
        PrefillActTier::Fp8 => 1,
        PrefillActTier::A8 => 2,
        PrefillActTier::A4 => 3,
    }
}

/// What the frozen body contributes to a retained tape's key. The executor adds the load
/// generation, layout epoch and device/queue owner and compares the whole key for equality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowKeyParts {
    pub n: u8,
    pub sites_bits: u8,
    pub bucket_lo: u32,
    pub bucket_hi: u32,
    /// Digest of the arena regions, the bucket table and the load's capacity facts.
    pub capacity: u64,
    /// [`WindowRecipe::digest`].
    pub recipe: u64,
    /// Digest of the static visit schedule.
    pub schedule: u64,
    /// The body writes the tap bank (`[5, 23, 41]` entering streams and the final hidden).
    pub taps: bool,
}

// ---------------------------------------------------------------------------
// CPU tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode_step::DecodeSchedule;

    fn cfg() -> Inkling2Config {
        Inkling2Config::from_metadata_json(crate::TEST_METADATA).expect("config")
    }

    fn rings(cfg: &Inkling2Config, max_seq: usize) -> Vec<usize> {
        (0..cfg.loop_cfg.n_slot())
            .map(|v| {
                if cfg.swa_layers[cfg.loop_cfg.layer_phys(v)] {
                    max_seq.min(crate::gpu::SWA_WINDOW_ROWS)
                } else {
                    max_seq
                }
            })
            .collect()
    }

    /// The brute-force definition of `cap[v]`: the maximum over every key count in the
    /// bucket's range, one by one.
    fn brute_cap(lo: usize, hi: usize, rows: usize, ring: usize, long: usize) -> usize {
        let a = lo.saturating_sub(rows - 1).max(1);
        (a..=hi)
            .map(|c| inkling2_attn_fa2_splits(c.min(ring), long))
            .max()
            .unwrap()
    }

    #[test]
    fn spans_partition_the_legal_range_and_merge_a_one_start_tail() {
        for rows in 1..=WINDOW_ROWS {
            for max_seq in [
                rows + 1,
                100,
                128,
                129,
                130,
                192,
                193,
                2048,
                2053,
                4096,
                4097,
            ]
            .into_iter()
            .chain([8192, 8193, 8200, 32768])
            {
                if max_seq < rows + 1 {
                    continue;
                }
                let spans = window_end_spans(rows, max_seq).unwrap();
                assert_eq!(
                    spans.first().unwrap().0,
                    rows,
                    "starts at the first legal end"
                );
                assert_eq!(spans.last().unwrap().1, max_seq, "ends at max_seq");
                for w in spans.windows(2) {
                    assert_eq!(w[1].0, w[0].1 + 1, "adjacent, no gap or overlap");
                }
                for &(lo, hi) in &spans {
                    assert!(lo <= hi);
                }
                if spans.len() > 1 {
                    let (l, h) = *spans.last().unwrap();
                    assert!(h > l, "a one-start tail is merged ({rows}, {max_seq})");
                }
                // Every legal end is in exactly one span.
                for e in rows..=max_seq.min(300) {
                    assert_eq!(spans.iter().filter(|s| s.0 <= e && e <= s.1).count(), 1);
                }
            }
        }
        // 129 keys: [8, 128] + a one-start tail [129, 129] -> one bucket [8, 129].
        assert_eq!(window_end_spans(8, 129).unwrap(), vec![(8, 129)]);
        assert_eq!(
            window_end_spans(8, 130).unwrap(),
            vec![(8, 128), (129, 130)]
        );
        // The standard cuts at a long cache.
        assert_eq!(
            window_end_spans(8, 32768).unwrap(),
            vec![
                (8, 128),
                (129, 192),
                (193, 2048),
                (2049, 4096),
                (4097, 8192),
                (8193, 32768)
            ]
        );
        // One legal start: max_seq == rows.
        assert_eq!(
            window_end_spans(8, 8),
            Err(WindowRefusal::OneLegalStart { max_seq: 8 })
        );
        assert!(matches!(
            window_end_spans(9, 100),
            Err(WindowRefusal::Rows { rows: 9 })
        ));
        assert!(matches!(
            window_end_spans(0, 100),
            Err(WindowRefusal::Rows { rows: 0 })
        ));
    }

    /// Every legal `(P, row, visit)`: the row's C1 split count fits the bucket cap of the
    /// window's end, and the cap is exactly the brute-force maximum (tight, never short).
    #[test]
    fn caps_cover_every_row_of_every_window_and_match_the_brute_force_definition() {
        let c = cfg();
        for &(long, max_seq) in &[
            (8usize, 2112usize),
            (8, 8200),
            (32, 8200),
            (8, 9100),
            (32, 9100),
        ] {
            let r = rings(&c, max_seq);
            let buckets = WindowBuckets::build(WINDOW_ROWS, max_seq, &r, long).unwrap();
            let full = (0..48)
                .find(|&v| !c.swa_layers[c.loop_cfg.layer_phys(v)])
                .unwrap();
            let swa = (0..48)
                .find(|&v| c.swa_layers[c.loop_cfg.layer_phys(v)])
                .unwrap();
            for b in buckets.list() {
                for v in 0..48 {
                    assert_eq!(
                        usize::from(b.split_cap[v]),
                        brute_cap(b.lo as usize, b.hi as usize, WINDOW_ROWS, r[v], long),
                        "bucket [{}, {}] visit {v} ring {} long {long}",
                        b.lo,
                        b.hi,
                        r[v]
                    );
                }
            }
            for p in 0..=(max_seq - WINDOW_ROWS) {
                let end = p + WINDOW_ROWS;
                let bi = buckets.select(end).expect("every legal end has a bucket");
                let b = buckets.list()[bi];
                assert!(b.lo as usize <= end && end <= b.hi as usize);
                for v in 0..48 {
                    for i in 0..WINDOW_ROWS {
                        let s = inkling2_attn_fa2_splits((p + i + 1).min(r[v]), long);
                        assert!(
                            s <= usize::from(b.split_cap[v]),
                            "P {p} row {i} visit {v}: {s} splits > cap {}",
                            b.split_cap[v]
                        );
                    }
                }
            }
            // The 16 -> 8 drop: a window straddling 4096 keys needs room for 16 even
            // though its last row needs 8. The saturated `lo - (N - 1)` of the bucket that
            // starts at 4097 reaches back to 4090 keys, so that bucket's cap is 16 too
            // (conservative by design: the cap is grid capacity, `s_i` bounds the work);
            // SWA visits stay at their ring's 8.
            if max_seq >= 4200 {
                let straddle = buckets.select(4094 + WINDOW_ROWS).unwrap();
                assert_eq!(buckets.list()[straddle].split_cap[full], 16, "P=4094 N=8");
                let above = buckets.select(4097 + WINDOW_ROWS).unwrap();
                assert_eq!(buckets.list()[above].lo, 4097);
                assert_eq!(buckets.list()[above].split_cap[full], 16);
                assert_eq!(buckets.list()[above].split_cap[swa], 8);
            }
            // Past 8192 keys the card's long count (32 on gfx1100/gfx1151, 8 on gfx1201).
            if max_seq > 8200 {
                let last = buckets.list().last().unwrap();
                assert_eq!(usize::from(last.split_cap[full]), long.max(8));
                assert_eq!(
                    usize::from(last.split_cap[swa]),
                    8,
                    "SWA stays at its ring cap"
                );
            }
        }
    }

    /// The planner and the incumbent's per-window cap agree wherever the window starts.
    #[test]
    fn caps_equal_the_eager_windows_own_cap() {
        let c = cfg();
        let max_seq = 9100;
        for &long in &[8usize, 32] {
            let r = rings(&c, max_seq);
            let buckets = WindowBuckets::build(WINDOW_ROWS, max_seq, &r, long).unwrap();
            for p in (0..=(max_seq - WINDOW_ROWS)).step_by(7).chain(4085..4110) {
                if p + WINDOW_ROWS > max_seq {
                    continue;
                }
                let b = buckets.list()[buckets.select(p + WINDOW_ROWS).unwrap()];
                for v in [0usize, 1, 2, 5, 9, 20, 47] {
                    let want = rdna_compute::inkling2_attention_window::inkling2_window_split_cap(
                        p,
                        WINDOW_ROWS,
                        r[v],
                        long,
                        max_seq,
                    );
                    assert_eq!(usize::from(b.split_cap[v]), want, "P {p} visit {v}");
                }
            }
        }
    }

    #[test]
    fn bucket_selection_and_refusals() {
        let c = cfg();
        let r = rings(&c, 2053);
        let b = WindowBuckets::build(WINDOW_ROWS, 2053, &r, 8).unwrap();
        assert_eq!(
            b.max_cap(),
            16,
            "the 2049..2053 bucket holds 16-split visits"
        );
        assert_eq!(b.select(7), None, "below the first legal end");
        assert_eq!(b.select(8), Some(0));
        assert_eq!(b.select(128), Some(0));
        assert_eq!(b.select(129), Some(1));
        assert_eq!(b.select(2053), Some(3));
        assert_eq!(b.select(2054), None, "past the cache");
        // A ring shorter than the window is refused with its visit.
        let mut short = r.clone();
        short[3] = 4;
        assert!(matches!(
            WindowBuckets::build(WINDOW_ROWS, 2053, &short, 8),
            Err(WindowRefusal::Ring {
                visit: 3,
                ring: 4,
                rows: 8
            })
        ));
        // One legal start.
        assert!(matches!(
            WindowBuckets::build(WINDOW_ROWS, 8, &rings(&c, 8), 8),
            Err(WindowRefusal::OneLegalStart { max_seq: 8 })
        ));
    }

    #[test]
    fn admission_names_every_refusal() {
        let all = WindowSites::parse("all").unwrap();
        let ok = WindowAdmission {
            rows: 8,
            sites: all,
            head: true,
            gfx1201: true,
            fa2: true,
            raw8: true,
        };
        assert_eq!(admit_window8(&ok), Ok(()));
        for rows in [1usize, 2, 7] {
            assert_eq!(
                admit_window8(&WindowAdmission { rows, ..ok }),
                Err(WindowRefusal::Rows { rows })
            );
        }
        assert_eq!(
            admit_window8(&WindowAdmission {
                sites: WindowSites::parse("dense,experts").unwrap(),
                ..ok
            }),
            Err(WindowRefusal::Sites { bits: 0b011 })
        );
        assert_eq!(
            admit_window8(&WindowAdmission {
                sites: WindowSites::ROWS,
                ..ok
            }),
            Err(WindowRefusal::Sites { bits: 0 })
        );
        assert_eq!(
            admit_window8(&WindowAdmission { head: false, ..ok }),
            Err(WindowRefusal::NoHead)
        );
        assert!(matches!(
            admit_window8(&WindowAdmission {
                gfx1201: false,
                ..ok
            }),
            Err(WindowRefusal::Arch(_))
        ));
        assert_eq!(
            admit_window8(&WindowAdmission { fa2: false, ..ok }),
            Err(WindowRefusal::NoFa2)
        );
        assert_eq!(
            admit_window8(&WindowAdmission { raw8: false, ..ok }),
            Err(WindowRefusal::NotRaw8)
        );
        assert_eq!(window_sites_bits(all), 0b111);
        assert_eq!(window_sites_bits(WindowSites::ROWS), 0);
        assert_eq!(
            window_sites_bits(WindowSites::parse("head").unwrap()),
            0b100
        );
    }

    #[test]
    fn input_record_layout_is_aligned_and_checked() {
        let c = cfg();
        let row_bytes = c.n_embd / 256 * 136;
        let mut rec = WindowInput8::new(WINDOW_ROWS, row_bytes).unwrap();
        assert_eq!(rec.len(), IO_ROWS_OFFSET + WINDOW_ROWS * row_bytes);
        assert_eq!(rec.row_offset(0) % 16, 0);
        assert_eq!(rec.row_offset(0), IO_ROWS_OFFSET);
        assert_eq!(rec.row_offset(7), IO_ROWS_OFFSET + 7 * row_bytes);
        rec.set_positions(121).unwrap();
        assert_eq!(rec.positions(), (121..129).collect::<Vec<u32>>());
        for i in 0..WINDOW_ROWS {
            rec.row_mut(i).fill(i as u8 + 1);
        }
        assert!(
            rec.bytes()[32..IO_ROWS_OFFSET].iter().all(|&b| b == 0),
            "padding"
        );
        assert_eq!(rec.bytes()[IO_ROWS_OFFSET], 1);
        assert_eq!(*rec.bytes().last().unwrap(), 8);
        // Positions are rewritten completely each window; the rows are not touched.
        rec.set_positions(4090).unwrap();
        assert_eq!(rec.positions(), (4090..4098).collect::<Vec<u32>>());
        assert_eq!(rec.bytes()[IO_ROWS_OFFSET], 1);
        // A position past u32 is refused, not wrapped.
        assert!(matches!(
            rec.set_positions(u32::MAX as usize - 3),
            Err(WindowRefusal::Position { .. })
        ));
        assert!(WindowInput8::new(0, row_bytes).is_err());
        assert!(WindowInput8::new(9, row_bytes).is_err());
    }

    #[test]
    fn arena_layout_is_aligned_disjoint_and_the_ledger_adds_up() {
        let c = cfg();
        let max_seq = 2053;
        let sched = DecodeSchedule::build(&c, &rings(&c, max_seq)).unwrap();
        let banks = (
            sched.n_pre as usize,
            sched.n_prev as usize,
            sched.n_cur as usize,
        );
        assert_eq!(banks, (1, 3, 4));
        let row_bytes = c.n_embd / 256 * 136;
        let l = WindowLayout::for_config(&c, WINDOW_ROWS, banks, 16, row_bytes).unwrap();
        assert!(l.regions.iter().all(|r| r.offset % WINDOW_ALIGN == 0));
        assert_eq!(l.total % WINDOW_ALIGN, 0);
        let end: usize = l.regions.iter().map(|r| r.offset + r.bytes).max().unwrap();
        assert!(
            end <= l.total && l.total - end < WINDOW_ALIGN,
            "no slack past the last region"
        );
        // Pairwise disjoint (also audited by the builder).
        for (i, a) in l.regions.iter().enumerate() {
            for b in &l.regions[i + 1..] {
                assert!(a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset);
            }
        }
        let names: Vec<&str> = l.regions.iter().map(|r| r.name).collect();
        for want in [
            "io",
            "q8idx",
            "emb",
            "x0",
            "x1",
            "prelude_x",
            "prev_out",
            "hidden",
            "pre",
            "prev",
            "cur",
            "logits",
            "picks",
            "taps",
            "head_rot",
            "x_rot",
            "y_gu",
            "y_dn",
            "msg",
            "fa2_lse",
            "fa2_oacc",
            "vis",
        ] {
            assert!(names.contains(&want), "region {want}");
        }
        let re = WINDOW_ROWS * c.n_embd * 4;
        assert_eq!(
            l.region("logits").unwrap().bytes,
            WINDOW_ROWS * c.vocab_size * 4
        );
        assert_eq!(
            l.region("taps").unwrap().bytes,
            WINDOW_ROWS * 4 * c.n_embd * 4
        );
        assert_eq!(l.region("cur").unwrap().bytes, 4 * re);
        assert_eq!(
            l.region("io").unwrap().bytes,
            IO_ROWS_OFFSET + 8 * row_bytes
        );
        let (f, _) = PrefillScratch::sizes(&c, WINDOW_ROWS);
        assert_eq!(l.region("y_gu").unwrap().bytes, f[1] * 4);
        assert_eq!(
            l.region("fa2_oacc").unwrap().bytes,
            WINDOW_ROWS * 16 * c.n_head * c.head_dim * 4
        );
        let ledger = l.ledger();
        assert_eq!(ledger.last().unwrap().0, "total");
        // Distinct arenas have distinct digests; the same layout the same one.
        let l2 = WindowLayout::for_config(&c, WINDOW_ROWS, banks, 16, row_bytes).unwrap();
        assert_eq!(l.digest(), l2.digest());
        let l3 = WindowLayout::for_config(&c, WINDOW_ROWS, banks, 8, row_bytes).unwrap();
        assert_ne!(
            l.digest(),
            l3.digest(),
            "the FA2 grid is part of the capacity"
        );
        // Refusals.
        assert!(WindowLayout::for_config(&c, 9, banks, 16, row_bytes).is_err());
        assert!(WindowLayout::for_config(&c, 8, banks, 0, row_bytes).is_err());
        assert!(WindowLayout::for_config(&c, 8, banks, 33, row_bytes).is_err());
        assert!(WindowLayout::for_config(&c, 8, banks, 16, row_bytes + 1).is_err());
        // The visit slab bound is a bound: positive, aligned, far above one row's.
        assert!(l.vis_capacity > 1 << 20 && l.region("vis").unwrap().bytes == l.vis_capacity);
    }

    #[test]
    fn recipe_and_key_values_discriminate() {
        let base = WindowRecipe {
            arch_id: 24,
            abi_rev: WINDOW_ABI_REV,
            kv_f16: true,
            dense_tier: tier_code(PrefillActTier::A8),
            expert_tier: tier_code(PrefillActTier::A8),
            attn_fa2: true,
            fused_producer: true,
            dense: 0,
            attn_rows_pos: true,
            raw8: true,
        };
        let d = base.digest();
        assert_eq!(d, base.digest());
        for other in [
            WindowRecipe {
                kv_f16: false,
                ..base
            },
            WindowRecipe { dense: 1, ..base },
            WindowRecipe {
                dense_tier: 0,
                ..base
            },
            WindowRecipe {
                abi_rev: WINDOW_ABI_REV + 1,
                ..base
            },
            WindowRecipe {
                fused_producer: false,
                ..base
            },
        ] {
            assert_ne!(other.digest(), d);
        }
        let k = WindowKeyParts {
            n: 8,
            sites_bits: 0b111,
            bucket_lo: 129,
            bucket_hi: 192,
            capacity: 1,
            recipe: d,
            schedule: 2,
            taps: false,
        };
        assert_eq!(k, k);
        assert_ne!(k, WindowKeyParts { taps: true, ..k });
        assert_ne!(
            k,
            WindowKeyParts {
                sites_bits: 0b011,
                ..k
            }
        );
        assert_ne!(
            k,
            WindowKeyParts {
                bucket_lo: 130,
                ..k
            }
        );
        assert_ne!(k, WindowKeyParts { n: 7, ..k });
    }
}
