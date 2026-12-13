// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Batched verify transaction ([`VerifyWindow`]: ticket, per-row C1 window,
//! `publish_prefix`, `abort`, `shrink_last`) against fresh C1 on the typed-XTS
//! artifact, on gfx1201, gfx1100 or gfx1151 (each card against itself).
//! Design veto rules 1 and 2 for N = 1..=8.
//!
//! One prefill of `P` rows is snapshotted (all 48 visits' K/V planes, conv
//! histories, tags, caps, cursor). A reference ("fresh C1") is built from it
//! for a window's ids: for every `keep = 0..=8`, restore the snapshot, run
//! `keep` shipped one-row tapped decode steps, record the reachable-state
//! digest, then run 8 continuation rows and record their logits. Every
//! scenario restores the snapshot, runs the window, resolves it, and compares:
//!
//! * every row's unpadded logits (`to_bits`) and all four F32 taps against the
//!   C1 rows of the same ids;
//! * the reachable state after resolution against the reference at the kept
//!   prefix: every visit's live K/V rows (hash of the live ring rows in
//!   position order, all 16 planes), the conv histories, every tag, every
//!   cap, `seq_pos`;
//! * the next 8 C1 rows (so the next 1, 2 and 8 tokens) bit for bit.
//!
//! Scenarios: every `(N, keep)` with `keep <= N` over N = 1..=8, a second
//! rejected tail for the same keep, abandon, double shrink (`shrink_last`
//! twice, each step checked), and latent scratch poisoned before every
//! window and between the rows' enqueue and its resolution (FA2 partials,
//! decode arena slab, prefill scratch, journal arena, buffer pool). Entry
//! positions cover conv 0..3, the SWA ring edge (1021, 1023, 1024, 1025) and
//! a second wrap inside a window (2046). Planted faults must fail the digest.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 \
//!   cargo test --release -p hipfire-arch-inkling2 --test verify_window_hw -- \
//!   --ignored --nocapture --test-threads=1 <name>
//! ```
//!
//! `INKLING2_KV=q8` runs every scenario on a Q8_0 KV load (the window against
//! the Q8 one-row C1 rows; planes hashed as opaque 1088 B ring rows).

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
pub(crate) mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::dspark_body::TAP_ROW;
use hipfire_arch_inkling2::gpu_prefill::WindowSites;
use hipfire_arch_inkling2::spec_target::verify_window::{HeadOut, Ticket, VerifyWindow};
use hipfire_arch_inkling2::{
    forward_decode_gpu, forward_decode_gpu_taps, forward_plain_ar_gpu, Inkling2KvCodec,
    INKLING2_Q8_ROW_BYTES,
};
use oracle::{load_kv, prefill, reset, tokens};
use rdna_compute::{DType, Gpu, GpuTensor};
use sha2::{Digest as _, Sha256};
use std::time::Instant;

pub(crate) const MAX_SEQ: usize = 2112;
pub(crate) const ROWS: usize = 8;

/// The oracle load with the KV codec named by `INKLING2_KV` (default F16).
pub(crate) fn load(gpu: &mut Gpu, max_seq: usize) -> Inkling2Bundle {
    let kv = Inkling2KvCodec::from_kv_mode(std::env::var("INKLING2_KV").ok().as_deref())
        .expect("INKLING2_KV");
    println!("kv codec: {kv:?}");
    load_kv(gpu, max_seq, kv)
}

/// The window under test. `INKLING2_WINDOW_SITES` selects the row engine:
/// unset or `legacy` = the A5 window (N shipped one-row C1 calls); otherwise
/// the interleaved window with `rows` (every site per-row C1), `all`, or a
/// comma list of `dense`, `experts`, `head` on the exact N-row tile.
pub(crate) fn new_win(b: &Inkling2Bundle, gpu: &mut Gpu) -> VerifyWindow {
    let mut w = VerifyWindow::new(b, gpu, ROWS).expect("window");
    match std::env::var("INKLING2_WINDOW_SITES") {
        Ok(s) if s != "legacy" && !s.is_empty() => {
            let sites = WindowSites::parse(&s).expect("INKLING2_WINDOW_SITES");
            println!("window engine: interleaved, sites {sites:?}");
            w.set_sites(Some(sites));
        }
        _ => println!("window engine: legacy N x C1"),
    }
    // raw8 slice: `INKLING2_WINDOW_JOURNAL=snapshots` forces the Snapshots
    // conv journal (default: Raw8 whenever admitted).
    if std::env::var("INKLING2_WINDOW_JOURNAL").as_deref() == Ok("snapshots") {
        println!("window conv journal: Snapshots forced");
        w.set_prefix_policy(
            hipfire_arch_inkling2::spec_target::verify_window::PrefixPolicy::Snapshots,
        );
    }
    arm_frozen(b, gpu, &mut w);
    w
}

/// `INKLING2_WINDOW_FROZEN=pm|hipcc` runs every 8-row sites-`all` window of this oracle on the
/// frozen window body (slice 1A) with that dense tile; unset (the default) runs the eager
/// window. Every other window (fewer rows, other sites, the `Snapshots` journal, no head)
/// keeps the eager route, and [`frozen_expect_route`] asserts which route each window took, so
/// the oracle can never pass vacuously on the wrong engine.
pub(crate) fn frozen_mode() -> Option<hipfire_arch_inkling2::gpu_prefill::WindowDense> {
    use hipfire_arch_inkling2::gpu_prefill::WindowDense;
    match std::env::var("INKLING2_WINDOW_FROZEN").as_deref() {
        Ok("pm") => Some(WindowDense::PmTile),
        Ok("hipcc") => Some(WindowDense::Hipcc),
        Ok("") | Err(_) => None,
        Ok(other) => panic!("INKLING2_WINDOW_FROZEN={other}: want pm or hipcc"),
    }
}

/// Opt `w` in to the frozen window body when `INKLING2_WINDOW_FROZEN` asks for it and the
/// window runs the interleaved engine with sites `all`. An arena the frozen body refuses
/// (B4: not built with 8 rows, `Raw8` not admitted) stays on the eager route, printed.
pub(crate) fn arm_frozen(b: &Inkling2Bundle, gpu: &mut Gpu, w: &mut VerifyWindow) {
    let Some(dense) = frozen_mode() else { return };
    if w.sites() != Some(WindowSites::parse("all").unwrap()) {
        return;
    }
    match w.enable_frozen(b, gpu, dense) {
        Ok(()) => {}
        Err(why) => println!("frozen window refused ({why}): eager route"),
    }
}

/// With the frozen route armed on `win`: after an `n`-row `enqueue`, the window must have
/// taken the frozen body exactly when it is an 8-row, sites-`all`, `Raw8` window, and the
/// eager route (with a typed decline) otherwise. A no-op without an armed route.
pub(crate) fn frozen_expect_route(win: &VerifyWindow, n: usize) -> Result<(), String> {
    use hipfire_arch_inkling2::spec_target::verify_window::{PrefixEncoding, WindowRoute};
    if !win.frozen_route() {
        return Ok(());
    }
    let r = win
        .last_route()
        .ok_or("frozen route armed but no route recorded")?;
    let want_frozen = n == ROWS
        && win.sites() == Some(WindowSites::parse("all").unwrap())
        && win.prefix_encoding() == Some(PrefixEncoding::Raw8);
    match (want_frozen, r.route, &r.declined) {
        (true, WindowRoute::Frozen, None) => Ok(()),
        (false, WindowRoute::Eager, Some(_)) => Ok(()),
        _ => Err(format!(
            "frozen route: n {n}, want frozen {want_frozen}, took {:?} (declined {:?})",
            r.route, r.declined
        )),
    }
}

// ---------------------------------------------------------------------------
// State: snapshot, restore, digest
// ---------------------------------------------------------------------------

pub(crate) fn planes(b: &Inkling2Bundle, v: usize) -> Vec<&GpuTensor> {
    let gs = b.gpu_state.as_ref().unwrap();
    gs.k_cache[v].iter().chain(gs.v_cache[v].iter()).collect()
}

/// Full copy of everything a window can touch: the entry state of one prefill.
pub(crate) struct Snap {
    conv: Vec<Vec<u8>>,
    planes: Vec<Vec<Vec<u8>>>,
    tags: Vec<Vec<u32>>,
    caps: Vec<usize>,
    seq_pos: usize,
}

pub(crate) fn snap(b: &Inkling2Bundle, gpu: &Gpu) -> Snap {
    let gs = b.gpu_state.as_ref().unwrap();
    Snap {
        conv: gs
            .conv
            .iter()
            .map(|c| gpu.download_raw_bytes(c).expect("conv"))
            .collect(),
        planes: (0..gs.conv.len())
            .map(|v| {
                planes(b, v)
                    .into_iter()
                    .map(|p| gpu.download_raw_bytes(p).expect("plane"))
                    .collect()
            })
            .collect(),
        tags: gs.visit_pos_tags.clone(),
        caps: gs.visit_cap.clone(),
        seq_pos: gs.seq_pos,
    }
}

pub(crate) fn restore(b: &mut Inkling2Bundle, gpu: &Gpu, s: &Snap) {
    {
        let gs = b.gpu_state.as_ref().unwrap();
        for (c, bytes) in gs.conv.iter().zip(&s.conv) {
            gpu.memcpy_htod_auto(&c.buf, bytes).expect("conv restore");
        }
    }
    for v in 0..s.conv.len() {
        for (p, bytes) in planes(b, v).into_iter().zip(&s.planes[v]) {
            gpu.memcpy_htod_auto(&p.buf, bytes).expect("plane restore");
        }
    }
    let gs = b.gpu_state.as_mut().unwrap();
    gs.visit_pos_tags = s.tags.clone();
    gs.visit_cap = s.caps.clone();
    gs.seq_pos = s.seq_pos;
    gs.verify_open = false;
}

/// The reachable state: cursor, caps, every tag, the conv histories and a hash
/// of each plane's live rows in position order.
#[derive(Clone)]
pub(crate) struct Digest {
    seq_pos: usize,
    caps: Vec<usize>,
    tags: Vec<Vec<u32>>,
    conv: Vec<Vec<u8>>,
    /// `[visit][plane]`.
    kv: Vec<Vec<[u8; 32]>>,
}

pub(crate) fn digest(b: &Inkling2Bundle, gpu: &Gpu) -> Digest {
    let gs = b.gpu_state.as_ref().unwrap();
    let rb = row_bytes(b);
    let mut kv = Vec::new();
    for v in 0..gs.conv.len() {
        let ring = gs.visit_rows[v];
        let cap = gs.visit_cap[v];
        let lo = cap.saturating_sub(ring);
        let mut per = Vec::new();
        for p in planes(b, v) {
            let all = gpu.download_raw_bytes(p).expect("plane");
            let mut h = Sha256::new();
            for pos in lo..cap {
                let slot = pos % ring;
                h.update(&all[slot * rb..(slot + 1) * rb]);
            }
            per.push(<[u8; 32]>::from(h.finalize()));
        }
        kv.push(per);
    }
    Digest {
        seq_pos: gs.seq_pos,
        caps: gs.visit_cap.clone(),
        tags: gs.visit_pos_tags.clone(),
        conv: gs
            .conv
            .iter()
            .map(|c| gpu.download_raw_bytes(c).expect("conv"))
            .collect(),
        kv,
    }
}

/// Bytes of one ring row of one K/V plane.
fn row_bytes(b: &Inkling2Bundle) -> usize {
    if b.gpu_state.as_ref().unwrap().kv_codec.is_q8() {
        INKLING2_Q8_ROW_BYTES
    } else {
        b.config.head_dim * 2
    }
}

pub(crate) fn diff(want: &Digest, got: &Digest) -> Option<String> {
    if want.seq_pos != got.seq_pos {
        return Some(format!("seq_pos {} vs {}", want.seq_pos, got.seq_pos));
    }
    if want.caps != got.caps {
        return Some(format!("caps {:?} vs {:?}", want.caps, got.caps));
    }
    for v in 0..want.tags.len() {
        if want.tags[v] != got.tags[v] {
            let i = want.tags[v]
                .iter()
                .zip(&got.tags[v])
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Some(format!(
                "visit {v} tag[{i}]: {} vs {}",
                want.tags[v][i], got.tags[v][i]
            ));
        }
        if let Some(o) = want.conv[v]
            .iter()
            .zip(&got.conv[v])
            .position(|(a, b)| a != b)
        {
            return Some(format!("visit {v} conv byte {o}"));
        }
        for (pl, (a, b)) in want.kv[v].iter().zip(&got.kv[v]).enumerate() {
            if a != b {
                return Some(format!(
                    "visit {v} {} plane {} live K/V rows differ",
                    if pl < 8 { "K" } else { "V" },
                    pl % 8
                ));
            }
        }
    }
    None
}

pub(crate) fn bits_diff(want: &[f32], got: &[f32]) -> Option<String> {
    if want.len() != got.len() {
        return Some(format!("len {} vs {}", want.len(), got.len()));
    }
    want.iter()
        .zip(got)
        .position(|(a, b)| a.to_bits() != b.to_bits())
        .map(|i| {
            format!(
                "[{i}] {:#010x} ({}) vs {:#010x} ({})",
                want[i].to_bits(),
                want[i],
                got[i].to_bits(),
                got[i]
            )
        })
}

// ---------------------------------------------------------------------------
// Scratch poison
// ---------------------------------------------------------------------------

/// Every latent buffer a row could read before writing: FA2 partials, the
/// decode arena slab, the prefill scratch, and the pool's parked buffers.
pub(crate) fn poison_scratch(b: &mut Inkling2Bundle, gpu: &mut Gpu, salt: u32) {
    oracle::poison(b, gpu, salt);
    let byte = (salt * 53 + 17) as u8;
    let gs = b.gpu_state.as_ref().unwrap();
    gs.prefill_scratch
        .as_ref()
        .expect("prefill scratch")
        .poison(gpu, byte)
        .expect("poison prefill scratch");
    // Pool: park poisoned buffers of the sizes the call allocates; its next
    // allocations reuse them uninitialised.
    let mut held = Vec::new();
    let mut sz = 1usize << 12;
    while sz <= 1 << 26 {
        if let Ok(t) = gpu.alloc_tensor(&[sz], DType::Raw) {
            gpu.memset_stream_ordered(&t.buf, i32::from(byte), t.buf.size())
                .expect("pool poison");
            held.push(t);
        }
        sz <<= 1;
    }
    for t in held {
        gpu.free_tensor(t).ok();
    }
}

// ---------------------------------------------------------------------------
// C1 references
// ---------------------------------------------------------------------------

/// Poison the frozen window arena's latent scratch (no-op without one) with the byte
/// [`poison_scratch`] uses for `salt`.
pub(crate) fn poison_window_latent(win: &VerifyWindow, gpu: &Gpu, salt: u32) {
    win.poison_latent(gpu, (salt * 53 + 17) as u8)
        .expect("poison the frozen window arena");
}

pub(crate) fn taps_buf(gpu: &mut Gpu, rows: usize) -> GpuTensor {
    gpu.alloc_tensor(&[rows * TAP_ROW], DType::F32)
        .expect("taps alloc")
}

pub(crate) fn tap_row(t: &GpuTensor, row: usize) -> GpuTensor {
    GpuTensor {
        buf: t.buf.byte_view(row * TAP_ROW * 4, TAP_ROW * 4),
        shape: vec![TAP_ROW],
        dtype: DType::F32,
    }
}

/// `ids` as C1 rows at `p..`; per-row logits, taps into `taps`.
fn c1_run(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    ids: &[u32],
    p: usize,
    taps: &GpuTensor,
) -> Vec<Vec<f32>> {
    ids.iter()
        .enumerate()
        .map(|(i, &t)| {
            forward_decode_gpu_taps(b, gpu, t, p + i, &tap_row(taps, i)).expect("c1 row")
        })
        .collect()
}

struct Refs {
    row_logits: Vec<Vec<f32>>,
    row_taps: Vec<f32>,
    /// `[keep 0..=ROWS]`.
    digest: Vec<Digest>,
    /// `[keep][continuation row]` logits.
    cont: Vec<Vec<Vec<f32>>>,
}

/// Fresh C1 for `ids` (ROWS ids) at `p` and every keep, from the entry snapshot.
fn build_refs(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    s: &Snap,
    p: usize,
    ids: &[u32],
    cont: &[u32],
) -> Refs {
    let mut refs = Refs {
        row_logits: Vec::new(),
        row_taps: Vec::new(),
        digest: Vec::new(),
        cont: Vec::new(),
    };
    let taps = taps_buf(gpu, ROWS);
    for k in 0..=ROWS {
        restore(b, gpu, s);
        let rows = c1_run(b, gpu, &ids[..k], p, &taps);
        if k == ROWS {
            refs.row_logits = rows;
            refs.row_taps = gpu.download_f32(&taps).expect("taps");
        }
        refs.digest.push(digest(b, gpu));
        refs.cont.push(c1_run(b, gpu, cont, p + k, &taps));
    }
    gpu.free_tensor(taps).ok();
    refs
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

/// How a window ends.
#[derive(Clone, Debug)]
enum End {
    /// `publish_prefix(keep)` then each `shrink_last` length in order.
    Publish {
        keep: usize,
        shrinks: Vec<usize>,
    },
    Abort,
}

impl End {
    fn final_keep(&self) -> usize {
        match self {
            End::Publish { keep, shrinks } => shrinks.last().copied().unwrap_or(*keep),
            End::Abort => 0,
        }
    }
}

struct Ctx<'a> {
    p: usize,
    s: &'a Snap,
    refs: &'a Refs,
    cont: &'a [u32],
}

#[allow(clippy::too_many_arguments)]
/// Run one window over `ids` (any width, any tail) and check it end to end.
fn scenario(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    win: &mut VerifyWindow,
    c: &Ctx<'_>,
    ids: &[u32],
    end: &End,
    poison: bool,
    salt: u32,
) -> Result<(), String> {
    let n = ids.len();
    restore(b, gpu, c.s);
    if poison {
        win.poison(gpu, 0xA5 ^ salt as u8).expect("poison arena");
        poison_scratch(b, gpu, salt);
        poison_window_latent(win, gpu, salt);
    }
    let t: Ticket = win.prepare(b, gpu, c.p, ids)?;
    let taps = taps_buf(gpu, n);
    let rows = win.enqueue(b, gpu, &t, HeadOut::AllLogits, Some(&taps))?;
    raw8_expect_encoding(win, n)?;
    if poison {
        // Latent scratch between the rows and the verdict; the journal stays.
        poison_scratch(b, gpu, salt + 1);
        poison_window_latent(win, gpu, salt + 1);
    }
    // Rows: logits and taps bit equal to the C1 rows of the same ids.
    for i in 0..n {
        if let Some(d) = bits_diff(&c.refs.row_logits[i], &rows.logits[i]) {
            return Err(format!("row {i} logits vs C1: {d}"));
        }
    }
    let got_taps = gpu.download_f32(&taps).expect("taps");
    gpu.free_tensor(taps).ok();
    if let Some(d) = bits_diff(&c.refs.row_taps[..n * TAP_ROW], &got_taps[..n * TAP_ROW]) {
        return Err(format!("taps vs C1: {d}"));
    }
    // Committed prefix is still [0, P) while the ticket is open.
    {
        let gs = b.gpu_state.as_ref().unwrap();
        if gs.seq_pos != c.p || gs.visit_cap.iter().any(|&x| x != c.p) || !gs.verify_open {
            return Err(format!(
                "open ticket: seq_pos {} caps {:?} verify_open {}",
                gs.seq_pos, gs.visit_cap, gs.verify_open
            ));
        }
    }
    match end {
        End::Abort => win.abort(b, gpu, &t)?,
        End::Publish { keep, shrinks } => {
            win.publish_prefix(b, gpu, &t, *keep)?;
            if !shrinks.is_empty() {
                let d = digest(b, gpu);
                if let Some(x) = diff(&c.refs.digest[*keep], &d) {
                    return Err(format!("after publish({keep}): {x}"));
                }
            }
            for &k2 in shrinks {
                win.shrink_last(b, gpu, &t, &ids[..k2])?;
                let d = digest(b, gpu);
                if let Some(x) = diff(&c.refs.digest[k2], &d) {
                    return Err(format!("after shrink_last({k2}): {x}"));
                }
            }
            win.finalize(b)?;
        }
    }
    if b.gpu_state.as_ref().unwrap().verify_open {
        return Err("verify_open still set after resolution".into());
    }
    let k = end.final_keep();
    if let Some(x) = diff(&c.refs.digest[k], &digest(b, gpu)) {
        return Err(format!("state after keep {k}: {x}"));
    }
    if poison {
        poison_scratch(b, gpu, salt + 2);
        poison_window_latent(win, gpu, salt + 2);
    }
    // The next 8 tokens (so the next 1 and 2) are fresh C1's, bit for bit.
    let taps1 = taps_buf(gpu, 1);
    for (j, &tok) in c.cont.iter().enumerate() {
        let l = forward_decode_gpu_taps(b, gpu, tok, c.p + k + j, &tap_row(&taps1, 0))
            .map_err(|e| format!("continuation row {j}: {e}"))?;
        if let Some(d) = bits_diff(&c.refs.cont[k][j], &l) {
            gpu.free_tensor(taps1).ok();
            return Err(format!("continuation row {j} after keep {k}: {d}"));
        }
    }
    gpu.free_tensor(taps1).ok();
    Ok(())
}

/// A different tail: rows `from..` replaced by other ids, so the rejected
/// rows differ while the kept prefix is the same.
fn alt_tail(ids: &[u32], from: usize, other: &[u32]) -> Vec<u32> {
    let mut v = ids.to_vec();
    v[from..].copy_from_slice(&other[from..ids.len()]);
    v
}

fn run_positions(positions: &[usize], tail_variants_at: &[usize], cont_len: usize) {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    run_positions_on(&mut gpu, &mut b, positions, tail_variants_at, cont_len);
}

fn run_positions_on(
    gpu_in: &mut Gpu,
    b_in: &mut Inkling2Bundle,
    positions: &[usize],
    tail_variants_at: &[usize],
    cont_len: usize,
) {
    let (mut gpu, mut b) = (gpu_in, b_in);
    let toks = tokens((positions.iter().max().copied().unwrap_or(0) + ROWS + 64).max(MAX_SEQ + 64));
    let mut win = new_win(&b, &mut gpu);
    println!("arch {} journal arena {} KiB", gpu.arch, win.bytes() / 1024);
    let mut fails: Vec<String> = Vec::new();
    for &p in positions {
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..p]);
        let s = snap(&b, &gpu);
        let ids_a: Vec<u32> = toks[p..p + ROWS].to_vec();
        let ids_b: Vec<u32> = toks[p + 40..p + 40 + ROWS].to_vec();
        let cont: Vec<u32> = toks[p + 8..p + 8 + cont_len].to_vec();
        let t0 = Instant::now();
        let refs_a = build_refs(&mut b, &mut gpu, &s, p, &ids_a, &cont);
        let ca = Ctx {
            p,
            s: &s,
            refs: &refs_a,
            cont: &cont,
        };
        println!("P={p}: refs built in {:.1}s", t0.elapsed().as_secs_f64());
        let mut count = 0;
        // Every (N, keep), tail A. Scratch poisoned throughout.
        for n in 1..=ROWS {
            for keep in 0..=n {
                let end = End::Publish {
                    keep,
                    shrinks: vec![],
                };
                let r = scenario(
                    &mut b,
                    &mut gpu,
                    &mut win,
                    &ca,
                    &ids_a[..n],
                    &end,
                    true,
                    (n * 16 + keep) as u32,
                );
                count += 1;
                if let Err(e) = r {
                    fails.push(format!("P={p} N={n} keep={keep}: {e}"));
                    println!("P={p} N={n} keep={keep}: FAIL {e}");
                    // A failed window may leave the state open; reset the
                    // arena's view of it for the next scenario.
                    win = new_win(&b, &mut gpu);
                }
            }
        }
        println!("P={p}: {count} (N,keep) windows done");
        // Abandon at every width.
        for n in 1..=ROWS {
            let r = scenario(
                &mut b,
                &mut gpu,
                &mut win,
                &ca,
                &ids_a[..n],
                &End::Abort,
                true,
                100 + n as u32,
            );
            if let Err(e) = r {
                fails.push(format!("P={p} N={n} abort: {e}"));
                println!("P={p} N={n} abort: FAIL {e}");
                win = new_win(&b, &mut gpu);
            }
        }
        // Double shrink: each publish length, then two shrinks.
        for (n, keep, shrinks) in [
            (8usize, 8usize, vec![6usize, 1]),
            (8, 8, vec![7, 7, 3, 0]),
            (5, 3, vec![2, 0]),
            (4, 4, vec![1]),
            (1, 1, vec![0]),
        ] {
            let end = End::Publish { keep, shrinks };
            let r = scenario(
                &mut b,
                &mut gpu,
                &mut win,
                &ca,
                &ids_a[..n],
                &end,
                true,
                200 + (n * 8 + keep) as u32,
            );
            if let Err(e) = r {
                fails.push(format!("P={p} N={n} {end:?}: {e}"));
                println!("P={p} N={n} {end:?}: FAIL {e}");
                win = new_win(&b, &mut gpu);
            }
        }
        // A second rejected tail for the same kept prefix: the window's first
        // `keep` ids are tail A's, the rejected rows are tail B's. Its end
        // state is compared to the fresh C1 of those ids, so two different
        // tails with the same keep both equal the same fresh C1 prefix.
        if tail_variants_at.contains(&p) {
            for keep in [0usize, 2, 4, 6] {
                let mixed = alt_tail(&ids_a, keep, &ids_b);
                let refs_m = build_refs(&mut b, &mut gpu, &s, p, &mixed, &cont);
                let cm = Ctx {
                    p,
                    s: &s,
                    refs: &refs_m,
                    cont: &cont,
                };
                let end = End::Publish {
                    keep,
                    shrinks: vec![],
                };
                let r = scenario(
                    &mut b,
                    &mut gpu,
                    &mut win,
                    &cm,
                    &mixed,
                    &end,
                    true,
                    300 + keep as u32,
                );
                if let Err(e) = r {
                    fails.push(format!("P={p} other tail keep={keep}: {e}"));
                    println!("P={p} other tail keep={keep}: FAIL {e}");
                    win = new_win(&b, &mut gpu);
                }
            }
        }
        println!("P={p}: done");
    }
    win.free(&mut gpu);
    assert!(
        fails.is_empty(),
        "{} failing windows (first 12): {:#?}",
        fails.len(),
        &fails[..fails.len().min(12)]
    );
}

// ---------------------------------------------------------------------------
// Site probe: one site configuration, every N, no early stop
// ---------------------------------------------------------------------------

/// First visit/row where the window's visit outputs depart from the C1 rows'
/// (and the logits), for `ids` at `p` under `sites`. Evidence for localizing a
/// failing site; the state is restored afterwards.
fn trace_diag(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    s: &Snap,
    p: usize,
    ids: &[u32],
    sites: WindowSites,
) -> String {
    use hipfire_arch_inkling2::gpu_prefill::{forward_window_rows_traced, WindowHead};
    use hipfire_arch_inkling2::{forward_prefill_gpu_with, prefill_chunk_rows};
    use hipfire_arch_inkling2::{PrefillLogits, PrefillMode};
    let routes = b.gpu_state.as_ref().unwrap().prefill_routes;
    let block = prefill_chunk_rows(b, gpu);
    restore(b, gpu, s);
    let mut c1_tr: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut c1_lg: Vec<Vec<f32>> = Vec::new();
    for (i, &t) in ids.iter().enumerate() {
        let mut tr = Vec::new();
        let mut lg = Vec::new();
        forward_prefill_gpu_with(
            b,
            gpu,
            &[t],
            p + i,
            PrefillLogits::Last(&mut lg),
            PrefillMode::BLOCKED,
            routes,
            block,
            Some(&mut tr),
        )
        .expect("c1 traced row");
        c1_tr.push(tr);
        c1_lg.push(lg);
    }
    restore(b, gpu, s);
    let mut tr = Vec::new();
    let lg = match forward_window_rows_traced(
        b,
        gpu,
        ids,
        p,
        sites,
        WindowHead::Logits,
        None,
        None,
        Some(&mut tr),
    ) {
        Ok(l) => l,
        Err(e) => {
            restore(b, gpu, s);
            return format!("window traced run failed: {e}");
        }
    };
    restore(b, gpu, s);
    let e = b.config.n_embd;
    for v in 0..tr.len() {
        for r in 0..ids.len() {
            let want = &c1_tr[r][v];
            let got = &tr[v][r * e..(r + 1) * e];
            let bad = want
                .iter()
                .zip(got)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            if bad > 0 {
                return format!("first departure at visit {v} row {r}: {bad}/{e} words differ");
            }
        }
    }
    for r in 0..ids.len() {
        if let Some(d) = bits_diff(&c1_lg[r], &lg[r]) {
            return format!("visits equal; logits row {r}: {d}");
        }
    }
    "all visits and logits equal".to_string()
}

/// Every width N = 1..=8 under every site configuration of
/// `INKLING2_WINDOW_SITES` (`;`-separated: `legacy`, `rows`, `all`, comma lists)
/// at every position of `INKLING2_PROBE_P` (comma list, default 128): the full
/// scenario (logits, taps, state after publish(N), the next 8 C1 rows), then
/// the visit-level diagnostic of any failing width. One model load; prints one
/// `SITE_PROBE` line per (config, P, N); fails at the end.
#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_site_probe() {
    let ps: Vec<usize> = std::env::var("INKLING2_PROBE_P")
        .unwrap_or_else(|_| "128".into())
        .split(',')
        .map(|s| s.trim().parse().expect("INKLING2_PROBE_P"))
        .collect();
    let specs: Vec<String> = std::env::var("INKLING2_WINDOW_SITES")
        .unwrap_or_else(|_| "rows".into())
        .split(';')
        .map(|s| s.trim().to_string())
        .collect();
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ + 64);
    let mut fails = Vec::new();
    for &p in &ps {
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..p]);
        let s = snap(&b, &gpu);
        let cont: Vec<u32> = toks[p + 8..p + 16].to_vec();
        // Three id sets: random ids (wide expert unions), one repeated id (every
        // row routes alike: the most rows per expert), and the 8 ids before P
        // (a copied span: routes the prefix already used).
        let variants: Vec<(&str, Vec<u32>)> = vec![
            ("rand", toks[p..p + ROWS].to_vec()),
            ("same", vec![toks[p]; ROWS]),
            ("copy", toks[p - ROWS..p].to_vec()),
        ];
        for (vname, ids) in &variants {
            let refs = build_refs(&mut b, &mut gpu, &s, p, ids, &cont);
            let c = Ctx {
                p,
                s: &s,
                refs: &refs,
                cont: &cont,
            };
            for spec in &specs {
                let mk = |b: &Inkling2Bundle, gpu: &mut Gpu| {
                    let mut w = VerifyWindow::new(b, gpu, ROWS).expect("window");
                    if spec != "legacy" {
                        w.set_sites(Some(WindowSites::parse(spec).expect("sites")));
                    }
                    w
                };
                let mut win = mk(&b, &mut gpu);
                let sites = win.sites();
                for n in 1..=ROWS {
                    let end = End::Publish {
                        keep: n,
                        shrinks: vec![],
                    };
                    let r = scenario(
                        &mut b,
                        &mut gpu,
                        &mut win,
                        &c,
                        &ids[..n],
                        &end,
                        true,
                        n as u32,
                    );
                    let card = gpu.arch.clone();
                    match r {
                        Ok(()) => println!(
                            "SITE_PROBE card={card} sites={spec} ids={vname} P={p} N={n} PASS"
                        ),
                        Err(e) => {
                            println!(
                                "SITE_PROBE card={card} sites={spec} ids={vname} P={p} N={n} FAIL {e}"
                            );
                            fails.push(format!("{spec} {vname} P={p} N={n}"));
                            win = mk(&b, &mut gpu);
                            if let Some(sites) = sites {
                                let d = trace_diag(&mut b, &mut gpu, &s, p, &ids[..n], sites);
                                println!(
                                    "SITE_PROBE_DIAG card={card} sites={spec} ids={vname} P={p} N={n} {d}"
                                );
                            }
                        }
                    }
                }
                win.free(&mut gpu);
            }
        }
    }
    assert!(fails.is_empty(), "failing: {fails:?}");
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_early_conv_0_to_3() {
    run_positions(&[0, 1, 2, 3], &[0, 2], 8);
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_mid_300() {
    run_positions(&[300], &[300], 8);
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_swa_ring_edge() {
    // Wrap inside the window (1021), at its first row (1023), exactly at and
    // after it (1024, 1025).
    run_positions(&[1021, 1023, 1024, 1025], &[1021], 8);
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_second_wrap_2046() {
    // Rows 2046..2053 cross the second ring wrap at 2048.
    run_positions(&[2046], &[2046], 8);
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_cross_8192() {
    // The tau guard at position 8192 is gone: every window start 8188..=8199
    // (rows 8188..8206 straddle 8192), all (N, keep), abort, double shrink,
    // two rejected tails at 8188, rows/taps/state bitwise vs fresh one-row C1.
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, 8192 + 128);
    let ps: Vec<usize> = (8188..=8199).collect();
    run_positions_on(&mut gpu, &mut b, &ps, &[8188], 8);
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_cache_cap_edge() {
    // The last row of every window lands exactly on the last cache row
    // (`P + 8 == MAX_SEQ`): all (N, keep) at the cap, no continuation past it.
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    run_positions_on(&mut gpu, &mut b, &[MAX_SEQ - 8], &[], 0);
    // One row more is refused before anything is touched.
    let toks = tokens(MAX_SEQ + 8);
    let p = MAX_SEQ - 7;
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..p]);
    let mut win = new_win(&b, &mut gpu);
    let err = win
        .prepare(&mut b, &mut gpu, p, &toks[p..p + 8])
        .expect_err("a window past the cache must be refused");
    println!("refused past the cap: {err}");
    assert!(!win.is_open() && !b.gpu_state.as_ref().unwrap().verify_open);
    // The last 7 rows still fit and the state is untouched.
    let t = win
        .prepare(&mut b, &mut gpu, p, &toks[p..p + 7])
        .expect("a window ending at the cap");
    win.abort(&mut b, &mut gpu, &t).expect("abort");
    win.free(&mut gpu);
}

// ---------------------------------------------------------------------------
// Guards and refusals
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_guards_and_refusals() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(256);
    let p = 40;
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..p]);
    let mut win = new_win(&b, &mut gpu);
    let s = snap(&b, &gpu);
    let ids = &toks[p..p + 4];
    let mut checks = 0usize;
    macro_rules! refused {
        ($what:expr, $e:expr) => {{
            let r = $e;
            assert!(r.is_err(), "{} was accepted", $what);
            println!("refused: {} ({})", $what, r.err().unwrap());
            checks += 1;
        }};
    }
    // Entry refusals leave nothing open and the state usable.
    refused!("0 rows", win.prepare(&mut b, &mut gpu, p, &[]));
    refused!("9 rows", win.prepare(&mut b, &mut gpu, p, &toks[p..p + 9]));
    refused!("wrong position", win.prepare(&mut b, &mut gpu, p + 1, ids));
    refused!(
        "entry beyond the cursor (position mismatch)",
        win.prepare(&mut b, &mut gpu, MAX_SEQ - 1, ids)
    );
    assert!(!win.is_open() && !b.gpu_state.as_ref().unwrap().verify_open);
    forward_decode_gpu(&mut b, &mut gpu, toks[p], p).expect("forward after refused entry");
    restore(&mut b, &gpu, &s);

    // An open ticket refuses every ordinary route to the state.
    let t = win.prepare(&mut b, &mut gpu, p, ids).expect("prepare");
    assert!(win.is_open());
    refused!(
        "forward while open",
        forward_decode_gpu(&mut b, &mut gpu, toks[p], p)
    );
    let mut l = Vec::new();
    refused!(
        "plain AR while open",
        forward_plain_ar_gpu(&mut b, &mut gpu, toks[p], p, &mut l)
    );
    refused!("reset while open", {
        let gs = b.gpu_state.as_mut().unwrap();
        gs.reset_session_state(&mut gpu)
    });
    refused!("second prepare", win.prepare(&mut b, &mut gpu, p, ids));
    refused!(
        "publish before enqueue",
        win.publish_prefix(&mut b, &mut gpu, &t, 1)
    );
    refused!(
        "shrink unpublished",
        win.shrink_last(&mut b, &mut gpu, &t, &[])
    );
    refused!("finalize unpublished", win.finalize(&mut b));
    let taps_small = taps_buf(&mut gpu, 1);
    refused!(
        "taps too small",
        win.enqueue(&mut b, &mut gpu, &t, HeadOut::Picks, Some(&taps_small))
    );
    gpu.free_tensor(taps_small).ok();
    let rows = win
        .enqueue(&mut b, &mut gpu, &t, HeadOut::Picks, None)
        .expect("enqueue untapped");
    assert_eq!(rows.picks.len(), 4);
    refused!(
        "enqueue twice",
        win.enqueue(&mut b, &mut gpu, &t, HeadOut::Picks, None)
    );
    refused!("keep > N", win.publish_prefix(&mut b, &mut gpu, &t, 5));
    win.publish_prefix(&mut b, &mut gpu, &t, 3)
        .expect("publish");
    refused!("abort after publish", win.abort(&mut b, &mut gpu, &t));
    refused!("publish twice", win.publish_prefix(&mut b, &mut gpu, &t, 2));
    refused!(
        "shrink longer than published",
        win.shrink_last(&mut b, &mut gpu, &t, &ids[..4])
    );
    refused!(
        "shrink to other ids",
        win.shrink_last(&mut b, &mut gpu, &t, &[ids[0] ^ 1, ids[1]])
    );
    // Still open after publication: forwards stay refused until finalize.
    refused!(
        "forward after publish, before finalize",
        forward_decode_gpu(&mut b, &mut gpu, toks[p + 3], p + 3)
    );
    win.shrink_last(&mut b, &mut gpu, &t, &ids[..2])
        .expect("shrink");
    win.shrink_last(&mut b, &mut gpu, &t, &ids[..2])
        .expect("shrink to the same length is a no-op");
    win.finalize(&mut b).expect("finalize");
    refused!("stale ticket", win.publish_prefix(&mut b, &mut gpu, &t, 1));
    forward_decode_gpu(&mut b, &mut gpu, toks[p + 2], p + 2).expect("forward after finalize");

    // Abort of a prepared-only ticket restores nothing and reopens the state.
    restore(&mut b, &gpu, &s);
    let t = win.prepare(&mut b, &mut gpu, p, ids).expect("prepare");
    win.abort(&mut b, &mut gpu, &t).expect("abort prepared");
    forward_decode_gpu(&mut b, &mut gpu, toks[p], p).expect("forward after abort");
    // The next prepare finalizes a published ticket.
    restore(&mut b, &gpu, &s);
    let t = win.prepare(&mut b, &mut gpu, p, ids).expect("prepare");
    win.enqueue(&mut b, &mut gpu, &t, HeadOut::None, None)
        .expect("enqueue no head");
    win.publish_prefix(&mut b, &mut gpu, &t, 2)
        .expect("publish");
    let t2 = win
        .prepare(&mut b, &mut gpu, p + 2, &toks[p + 2..p + 4])
        .expect("prepare finalizes the published ticket");
    win.abort(&mut b, &mut gpu, &t2).expect("abort");
    refused!("stale after next prepare", win.abort(&mut b, &mut gpu, &t));
    println!("{checks} refusals checked");
    win.free(&mut gpu);
}

// ---------------------------------------------------------------------------
// Planted faults: the digest must fail
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_planted_faults_are_caught() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ);
    // Wrap inside the window: rows >= 3 overwrite live ring slots 0..4.
    let p = 1021;
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..p]);
    let s = snap(&b, &gpu);
    let ids: Vec<u32> = toks[p..p + ROWS].to_vec();
    let cont: Vec<u32> = toks[p + 8..p + 16].to_vec();
    let refs = build_refs(&mut b, &mut gpu, &s, p, &ids, &cont);
    let mut win = new_win(&b, &mut gpu);
    let keep = 5;
    let resolve = |b: &mut Inkling2Bundle, gpu: &mut Gpu, win: &mut VerifyWindow| {
        restore(b, gpu, &s);
        let t = win.prepare(b, gpu, p, &ids).expect("prepare");
        win.enqueue(b, gpu, &t, HeadOut::Picks, None)
            .expect("enqueue");
        win.publish_prefix(b, gpu, &t, keep).expect("publish");
        win.finalize(b).expect("finalize");
    };
    // Control: the untouched resolution matches.
    resolve(&mut b, &mut gpu, &mut win);
    assert!(
        diff(&refs.digest[keep], &digest(&b, &gpu)).is_none(),
        "control resolution must match fresh C1"
    );
    // The reference of another keep must NOT match (swapped verdict).
    assert!(
        diff(&refs.digest[keep + 1], &digest(&b, &gpu)).is_some(),
        "keep+1 reference matched a keep window"
    );
    assert!(
        diff(&refs.digest[keep - 1], &digest(&b, &gpu)).is_some(),
        "keep-1 reference matched a keep window"
    );
    type Plant = Box<dyn Fn(&mut Inkling2Bundle, &mut Gpu)>;
    let plants: Vec<(&str, Plant)> = vec![
        (
            "leaked conv tail (one conv word)",
            Box::new(|b, gpu| {
                let gs = b.gpu_state.as_ref().unwrap();
                let mut bytes = gpu.download_raw_bytes(&gs.conv[10]).unwrap();
                bytes[4096] ^= 0x40;
                gpu.memcpy_htod_auto(&gs.conv[10].buf, &bytes).unwrap();
            }),
        ),
        (
            "rejected row left in a live ring slot (visit 0 K, slot 0)",
            Box::new(|b, gpu| {
                let gs = b.gpu_state.as_ref().unwrap();
                let hd = b.config.head_dim;
                let junk = vec![0x5au8; hd * 2];
                gpu.memcpy_htod_auto(&gs.k_cache[0][0].buf.byte_view(0, hd * 2), &junk)
                    .unwrap();
            }),
        ),
        (
            "stale tag of a rejected row",
            Box::new(|b, _| {
                let gs = b.gpu_state.as_mut().unwrap();
                let ring = gs.visit_rows[0];
                gs.visit_pos_tags[0][(1021 + 7) % ring] = (1021 + 7) as u32;
            }),
        ),
        (
            "cap one past the kept prefix",
            Box::new(|b, _| {
                b.gpu_state.as_mut().unwrap().visit_cap[3] += 1;
            }),
        ),
        (
            "cursor one past the kept prefix",
            Box::new(|b, _| {
                b.gpu_state.as_mut().unwrap().seq_pos += 1;
            }),
        ),
    ];
    for (name, plant) in &plants {
        resolve(&mut b, &mut gpu, &mut win);
        plant(&mut b, &mut gpu);
        let d = diff(&refs.digest[keep], &digest(&b, &gpu));
        println!("planted '{name}': {}", d.as_deref().unwrap_or("NOT CAUGHT"));
        assert!(d.is_some(), "planted fault '{name}' was not caught");
    }
    win.free(&mut gpu);
}

// ---------------------------------------------------------------------------
// Window wall time
// ---------------------------------------------------------------------------

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Whole-window wall ms per N: prepare + enqueue (picks, taps) + publish all
/// rows, and prepare + enqueue + abort, against N plain C1 rows (tapped, host
/// argmax). Device-synchronised at each phase edge. Run alone (timing class).
#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151; timing class"]
fn window_wall_ms() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ + 64);
    let mut win = new_win(&b, &mut gpu);
    let reps: usize = std::env::var("INKLING2_VW_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    for p in [128usize, 2048] {
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..p]);
        let s = snap(&b, &gpu);
        let taps = taps_buf(&mut gpu, ROWS);
        // C1 baseline: per-row wall ms.
        let mut c1 = Vec::new();
        for _ in 0..reps + 1 {
            restore(&mut b, &gpu, &s);
            for i in 0..ROWS {
                let t0 = Instant::now();
                let l = forward_decode_gpu_taps(
                    &mut b,
                    &mut gpu,
                    toks[p + i],
                    p + i,
                    &tap_row(&taps, i),
                )
                .expect("c1");
                let _ = hipfire_runtime::llama::argmax(&l);
                c1.push(ms(t0));
            }
        }
        // Drop the first repetition's rows (warm-up).
        let mut c1_rows = c1[ROWS..].to_vec();
        let t_c1 = median(&mut c1_rows);
        restore(&mut b, &gpu, &s);
        println!(
            "WINDOW_MS card={} P={p} C1 row median {t_c1:.3} ms ({} samples)",
            gpu.arch,
            c1_rows.len()
        );
        for n in 1..=ROWS {
            let ids = &toks[p..p + n];
            let mut prep = Vec::new();
            let mut enq = Vec::new();
            let mut publ = Vec::new();
            let mut tot = Vec::new();
            let mut abort_tot = Vec::new();
            for r in 0..reps + 1 {
                // Publish all N rows.
                let t0 = Instant::now();
                let t = win.prepare(&mut b, &mut gpu, p, ids).expect("prepare");
                gpu.hip.device_synchronize().unwrap();
                let t1 = Instant::now();
                win.enqueue(&mut b, &mut gpu, &t, HeadOut::Picks, Some(&taps))
                    .expect("enqueue");
                gpu.hip.device_synchronize().unwrap();
                let t2 = Instant::now();
                win.publish_prefix(&mut b, &mut gpu, &t, n)
                    .expect("publish");
                gpu.hip.device_synchronize().unwrap();
                let t3 = Instant::now();
                // Back to entry (untimed), then the abort path.
                win.shrink_last(&mut b, &mut gpu, &t, &[]).expect("shrink");
                win.finalize(&mut b).expect("finalize");
                let u0 = Instant::now();
                let t = win.prepare(&mut b, &mut gpu, p, ids).expect("prepare");
                win.enqueue(&mut b, &mut gpu, &t, HeadOut::Picks, Some(&taps))
                    .expect("enqueue");
                win.abort(&mut b, &mut gpu, &t).expect("abort");
                gpu.hip.device_synchronize().unwrap();
                let u1 = Instant::now();
                if r > 0 {
                    prep.push((t1 - t0).as_secs_f64() * 1e3);
                    enq.push((t2 - t1).as_secs_f64() * 1e3);
                    publ.push((t3 - t2).as_secs_f64() * 1e3);
                    tot.push((t3 - t0).as_secs_f64() * 1e3);
                    abort_tot.push((u1 - u0).as_secs_f64() * 1e3);
                }
            }
            println!(
                "WINDOW_MS card={} P={p} N={n} total {:.3} (prepare {:.3} enqueue {:.3} publish {:.3}) abort_total {:.3} | N x C1 {:.3} | overhead {:.3}",
                gpu.arch,
                median(&mut tot.clone()),
                median(&mut prep),
                median(&mut enq),
                median(&mut publ),
                median(&mut abort_tot),
                t_c1 * n as f64,
                median(&mut tot.clone()) - t_c1 * n as f64
            );
        }
        gpu.free_tensor(taps).ok();
    }
    win.free(&mut gpu);
}

/// Window wall ms per (P, N, site configuration), ABBA across configurations in
/// one process. Configurations come from `INKLING2_WALL_SITES` (`;`-separated:
/// `legacy`, `rows`, comma lists, `all`); the first is repeated at the end as the
/// A/A pair. Round `r` runs the configurations in order (odd rounds reversed),
/// `INKLING2_VW_REPS` (default 5) windows each, after one warm-up; a cell's
/// value is the median of the per-round medians, its A/A noise the spread of
/// the first configuration's per-round medians and its distance to its repeat.
/// No taps (the copy lane needs none), host argmax of every row, whole
/// transaction: prepare + enqueue + publish(N), device-synchronised at each
/// edge. Also times the shipped one-row C1 (eager, untapped) per P. Timing class.
#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151; timing class"]
fn window_wall_matrix() {
    let specs: Vec<String> = std::env::var("INKLING2_WALL_SITES")
        .unwrap_or_else(|_| "legacy;rows;all".into())
        .split(';')
        .map(|s| s.trim().to_string())
        .collect();
    let ps: Vec<usize> = std::env::var("INKLING2_WALL_P")
        .unwrap_or_else(|_| "128,2048".into())
        .split(',')
        .map(|s| s.trim().parse().expect("INKLING2_WALL_P"))
        .collect();
    let ns: Vec<usize> = std::env::var("INKLING2_WALL_N")
        .unwrap_or_else(|_| "1,2,3,4,5,6,7,8".into())
        .split(',')
        .map(|s| s.trim().parse().expect("INKLING2_WALL_N"))
        .collect();
    let reps: usize = std::env::var("INKLING2_VW_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    // B8: rows kept at publish (`INKLING2_WALL_KEEP`, clamped to N; default N =
    // full accept). Served windows nearly always reject rows, so keep < N
    // prices the conv/KV restore that a full accept never runs.
    let keep_env: Option<usize> = std::env::var("INKLING2_WALL_KEEP")
        .ok()
        .map(|s| s.trim().parse().expect("INKLING2_WALL_KEEP"));
    let rounds = 4usize;
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ + 64);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    // Slots: the configurations then the first again (A/A).
    let mut slots: Vec<String> = specs.clone();
    slots.push(specs[0].clone());
    let mut wins: Vec<VerifyWindow> = slots
        .iter()
        .map(|spec| {
            let mut w = VerifyWindow::new(&b, &mut gpu, ROWS).expect("window");
            if spec != "legacy" {
                w.set_sites(Some(WindowSites::parse(spec).expect("sites")));
            }
            w
        })
        .collect();
    for &p in &ps {
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..p]);
        let s = snap(&b, &gpu);
        // The shipped one-row C1 (eager, untapped, host argmax).
        let mut c1 = Vec::new();
        for rep in 0..reps * 2 + 1 {
            restore(&mut b, &gpu, &s);
            for i in 0..ROWS {
                let t0 = Instant::now();
                let l = forward_decode_gpu(&mut b, &mut gpu, toks[p + i], p + i).expect("c1");
                let _ = hipfire_runtime::llama::argmax(&l);
                if rep > 0 {
                    c1.push(ms(t0));
                }
            }
        }
        restore(&mut b, &gpu, &s);
        let t_c1 = median(&mut c1);
        println!(
            "WALL_C1 card={} P={p} one-row C1 eager median {t_c1:.3} ms ({} samples)",
            gpu.arch,
            c1.len()
        );
        for &n in &ns {
            let ids = &toks[p..p + n];
            let keep = keep_env.map_or(n, |k| k.min(n));
            // [slot][round] -> (total, prepare, enqueue, publish) medians.
            let mut cell: Vec<Vec<[f64; 4]>> = vec![Vec::new(); slots.len()];
            for round in 0..rounds {
                let order: Vec<usize> = if round % 2 == 0 {
                    (0..slots.len()).collect()
                } else {
                    (0..slots.len()).rev().collect()
                };
                for si in order {
                    let win = &mut wins[si];
                    let mut v: Vec<[f64; 4]> = Vec::new();
                    for r in 0..reps + 1 {
                        let t0 = Instant::now();
                        let t = win.prepare(&mut b, &mut gpu, p, ids).expect("prepare");
                        gpu.hip.device_synchronize().unwrap();
                        let t1 = Instant::now();
                        win.enqueue(&mut b, &mut gpu, &t, HeadOut::Picks, None)
                            .expect("enqueue");
                        gpu.hip.device_synchronize().unwrap();
                        let t2 = Instant::now();
                        win.publish_prefix(&mut b, &mut gpu, &t, keep)
                            .expect("publish");
                        gpu.hip.device_synchronize().unwrap();
                        let t3 = Instant::now();
                        win.shrink_last(&mut b, &mut gpu, &t, &[]).expect("shrink");
                        win.finalize(&mut b).expect("finalize");
                        if r > 0 {
                            v.push([
                                (t3 - t0).as_secs_f64() * 1e3,
                                (t1 - t0).as_secs_f64() * 1e3,
                                (t2 - t1).as_secs_f64() * 1e3,
                                (t3 - t2).as_secs_f64() * 1e3,
                            ]);
                        }
                    }
                    let med = |k: usize| median(&mut v.iter().map(|x| x[k]).collect::<Vec<_>>());
                    cell[si].push([med(0), med(1), med(2), med(3)]);
                }
            }
            let agg = |si: usize, k: usize| {
                median(&mut cell[si].iter().map(|x| x[k]).collect::<Vec<_>>())
            };
            for (si, spec) in slots.iter().enumerate() {
                let rm: Vec<String> = cell[si].iter().map(|x| format!("{:.3}", x[0])).collect();
                println!(
                    "WALL card={} P={p} N={n} keep={keep} sites={spec}{} total={:.3} prepare={:.3} enqueue={:.3} publish={:.3} rounds=[{}] c1={t_c1:.3} nxc1={:.3}",
                    gpu.arch,
                    if si == slots.len() - 1 { " (A/A repeat)" } else { "" },
                    agg(si, 0),
                    agg(si, 1),
                    agg(si, 2),
                    agg(si, 3),
                    rm.join(","),
                    t_c1 * n as f64
                );
            }
            let a0 = &cell[0];
            let spread = a0.iter().map(|x| x[0]).fold(f64::MIN, f64::max)
                - a0.iter().map(|x| x[0]).fold(f64::MAX, f64::min);
            let aa = (agg(0, 0) - agg(slots.len() - 1, 0)).abs();
            println!(
                "WALL_AA card={} P={p} N={n} round_spread={spread:.3} aa_distance={aa:.3}",
                gpu.arch
            );
        }
    }
    for w in wins {
        w.free(&mut gpu);
    }
}

// ===========================================================================
// raw8 slice (spec2/eager-raw8): Raw8 conv journal, one-kernel restore gather,
// one-kernel KV undo (WINDOW-TAPE-VERDICT B1.1, B1.4, B4, B5)
// ===========================================================================

use hipfire_arch_inkling2::spec_target::verify_window::{
    PrefixEncoding, PrefixPolicy, WindowFault,
};

/// The conv journal encoding the open ticket must carry after `enqueue` of an
/// `n`-row window: `Raw8` exactly when the interleaved engine runs a multi-row
/// window on an arena that admitted it and whose policy is `Auto`.
fn raw8_expect_encoding(win: &VerifyWindow, n: usize) -> Result<(), String> {
    let want = if n > 1
        && win.sites().is_some()
        && win.raw8_refusal().is_none()
        && win.prefix_policy() == PrefixPolicy::Auto
    {
        PrefixEncoding::Raw8
    } else {
        PrefixEncoding::Snapshots
    };
    match win.prefix_encoding() {
        Some(got) if got == want => frozen_expect_route(win, n),
        got => Err(format!(
            "conv journal encoding {got:?}, want {want:?} (n {n}, sites {:?}, policy {:?}, refusal {:?})",
            win.sites(),
            win.prefix_policy(),
            win.raw8_refusal()
        )),
    }
}

/// An arena of `rows` rows on the interleaved engine (`all` sites unless
/// `sites` is given; `None` sites = the legacy N x C1 window).
fn raw8_win(
    b: &Inkling2Bundle,
    gpu: &mut Gpu,
    rows: usize,
    policy: PrefixPolicy,
    sites: Option<&str>,
) -> VerifyWindow {
    let mut w = VerifyWindow::new(b, gpu, rows).expect("window");
    w.set_sites(sites.map(|s| WindowSites::parse(s).expect("sites")));
    w.set_prefix_policy(policy);
    arm_frozen(b, gpu, &mut w);
    w
}

/// One entry state: the prefill of `p` rows, its snapshot, the ids of tail A,
/// the fresh-C1 references of every keep.
struct Raw8Entry {
    p: usize,
    s: Snap,
    refs: Refs,
    ids: Vec<u32>,
    cont: Vec<u32>,
}

fn raw8_entry(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32], p: usize) -> Raw8Entry {
    reset(b, gpu);
    prefill(b, gpu, &toks[..p]);
    let s = snap(b, gpu);
    let ids: Vec<u32> = toks[p..p + ROWS].to_vec();
    let cont: Vec<u32> = toks[p + 8..p + 16].to_vec();
    let refs = build_refs(b, gpu, &s, p, &ids, &cont);
    Raw8Entry {
        p,
        s,
        refs,
        ids,
        cont,
    }
}

impl Raw8Entry {
    fn ctx(&self) -> Ctx<'_> {
        Ctx {
            p: self.p,
            s: &self.s,
            refs: &self.refs,
            cont: &self.cont,
        }
    }
}

/// Every `(keep, keep')` double-shrink pair with `keep' in {0, 1, 2}` (and
/// `keep' <= keep`) of an `n`-row window, at several entry positions (early
/// conv, mid, SWA wrap inside the window), on the Raw8 encoding: publish
/// `keep`, `shrink_last(keep')`, the state compared after each step.
#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_raw8_double_shrink_pairs() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ + 64);
    let mut win = raw8_win(&b, &mut gpu, ROWS, PrefixPolicy::Auto, Some("all"));
    assert!(win.raw8_refusal().is_none(), "{:?}", win.raw8_refusal());
    let mut fails: Vec<String> = Vec::new();
    let mut count = 0;
    for p in [1usize, 300, 1021] {
        let e = raw8_entry(&mut b, &mut gpu, &toks, p);
        let c = e.ctx();
        for n in [ROWS, 4] {
            for keep in 0..=n {
                for k2 in 0..=keep.min(2) {
                    let end = End::Publish {
                        keep,
                        shrinks: vec![k2],
                    };
                    let r = scenario(
                        &mut b,
                        &mut gpu,
                        &mut win,
                        &c,
                        &e.ids[..n],
                        &end,
                        true,
                        (400 + n * 16 + keep * 3 + k2) as u32,
                    );
                    count += 1;
                    if let Err(x) = r {
                        fails.push(format!("P={p} N={n} keep={keep} keep'={k2}: {x}"));
                        println!("P={p} N={n} keep={keep} keep'={k2}: FAIL {x}");
                        win.force_close(&mut b);
                        win.free(&mut gpu);
                        win = raw8_win(&b, &mut gpu, ROWS, PrefixPolicy::Auto, Some("all"));
                    }
                }
            }
        }
        println!("P={p}: raw8 double-shrink pairs done");
    }
    win.free(&mut gpu);
    println!("RAW8_PAIRS windows={count} fails={}", fails.len());
    assert!(
        fails.is_empty(),
        "{} failing windows (first 12): {:#?}",
        fails.len(),
        &fails[..fails.len().min(12)]
    );
}

/// B4: the Raw8 admission and the fallback. An 8-row arena takes Raw8 (every
/// multi-row window of it is checked to carry the Raw8 encoding), the same
/// arena with the policy forced to Snapshots, a 7-row arena (refused: built
/// with `max_rows != 8`) and the legacy engine take Snapshots; all four pass
/// the full (N, keep) oracle.
#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_raw8_admission_and_snapshots_fallback() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ + 64);
    let mut fails: Vec<String> = Vec::new();
    for p in [2usize, 1021] {
        let e = raw8_entry(&mut b, &mut gpu, &toks, p);
        let c = e.ctx();
        let configs: Vec<(&str, VerifyWindow, usize)> = vec![
            (
                "8 rows, Auto (Raw8)",
                raw8_win(&b, &mut gpu, ROWS, PrefixPolicy::Auto, Some("all")),
                ROWS,
            ),
            (
                "8 rows, Snapshots forced",
                raw8_win(&b, &mut gpu, ROWS, PrefixPolicy::Snapshots, Some("all")),
                ROWS,
            ),
            (
                "7 rows (Raw8 refused)",
                raw8_win(&b, &mut gpu, 7, PrefixPolicy::Auto, Some("all")),
                7,
            ),
            (
                "8 rows, legacy engine",
                raw8_win(&b, &mut gpu, ROWS, PrefixPolicy::Auto, None),
                ROWS,
            ),
        ];
        for (name, mut win, max_n) in configs {
            match name {
                "8 rows, Auto (Raw8)" => assert!(win.raw8_refusal().is_none()),
                "7 rows (Raw8 refused)" => {
                    let why = win.raw8_refusal().expect("7-row arena must refuse Raw8");
                    assert!(why.contains("exactly 8"), "{why}");
                    println!("refused: {why}");
                }
                _ => {}
            }
            let mut cnt = 0;
            for n in 1..=max_n {
                for keep in 0..=n {
                    let end = End::Publish {
                        keep,
                        shrinks: vec![],
                    };
                    let r = scenario(
                        &mut b,
                        &mut gpu,
                        &mut win,
                        &c,
                        &e.ids[..n],
                        &end,
                        true,
                        (500 + n * 16 + keep) as u32,
                    );
                    cnt += 1;
                    if let Err(x) = r {
                        fails.push(format!("P={p} [{name}] N={n} keep={keep}: {x}"));
                        println!("P={p} [{name}] N={n} keep={keep}: FAIL {x}");
                        win.force_close(&mut b);
                        win.free(&mut gpu);
                        win = raw8_win(
                            &b,
                            &mut gpu,
                            max_n,
                            win_policy(name),
                            if name.contains("legacy") {
                                None
                            } else {
                                Some("all")
                            },
                        );
                    }
                }
            }
            println!("RAW8_ADMISSION P={p} [{name}]: {cnt} windows");
            win.free(&mut gpu);
        }
    }
    assert!(
        fails.is_empty(),
        "failing: {:#?}",
        &fails[..fails.len().min(12)]
    );
}

fn win_policy(name: &str) -> PrefixPolicy {
    if name.contains("Snapshots forced") {
        PrefixPolicy::Snapshots
    } else {
        PrefixPolicy::Auto
    }
}

/// B5 mechanism faults of the journal restore, through the `#[doc(hidden)]`
/// fault seam of the window: each is planted into the real restore (kernel
/// word or raw bank), and the oracle (reachable-state digest after resolution,
/// compared with fresh C1) must FAIL. The unfaulted control passes first.
#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_raw8_planted_mechanism_faults_are_caught() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ + 64);
    // Wrap inside the window: rows >= 3 overwrite live SWA ring slots 0..5.
    let e = raw8_entry(&mut b, &mut gpu, &toks, 1021);
    let c = e.ctx();
    let swa_visit = {
        let gs = b.gpu_state.as_ref().unwrap();
        (0..gs.visit_rows.len())
            .find(|&v| gs.visit_rows[v] < MAX_SEQ)
            .expect("an SWA visit")
    };
    let publish = |keep: usize, shrinks: &[usize]| End::Publish {
        keep,
        shrinks: shrinks.to_vec(),
    };
    let cases: Vec<(&str, WindowFault, End)> = vec![
        (
            "Raw8 restore k+1",
            WindowFault::RawRestoreKPlus1,
            publish(5, &[]),
        ),
        (
            "Raw8 restore k-1",
            WindowFault::RawRestoreKMinus1,
            publish(5, &[]),
        ),
        (
            "Raw8 restore k+1 on a shrink",
            WindowFault::RawRestoreKPlus1,
            publish(8, &[3]),
        ),
        // The base only matters for history lanes `j = k + a < 3`, i.e. k < 3:
        // a second restore to k >= 3 reads raw rows alone.
        (
            "Raw8 base = latest live history on a second shrink (6 -> 2)",
            WindowFault::RawBaseLive,
            publish(6, &[2]),
        ),
        (
            "Raw8 base = latest live history on a second shrink (7 -> 1)",
            WindowFault::RawBaseLive,
            publish(7, &[1]),
        ),
        (
            "K and V raw streams swapped",
            WindowFault::RawSwapKV,
            publish(5, &[]),
        ),
        (
            "attention-out and MoE raw streams swapped",
            WindowFault::RawSwapAttnMoe,
            publish(5, &[]),
        ),
        (
            "raw rows of visit v+1",
            WindowFault::RawNextVisit,
            publish(5, &[]),
        ),
        (
            "raw bank overwritten between publish and shrink",
            WindowFault::RawBankOverwrittenAfterPublish,
            publish(6, &[3]),
        ),
        (
            "KV undo skipped on one SWA visit",
            WindowFault::KvUndoSkipVisit(swa_visit),
            publish(5, &[]),
        ),
        (
            "KV undo restored for a kept row",
            WindowFault::KvUndoRestoresKeptRow,
            publish(5, &[]),
        ),
    ];
    let mut uncaught: Vec<&str> = Vec::new();
    for (i, (name, fault, end)) in cases.iter().enumerate() {
        // Control: the same resolution unfaulted passes.
        let mut win = raw8_win(&b, &mut gpu, ROWS, PrefixPolicy::Auto, Some("all"));
        assert!(win.raw8_refusal().is_none());
        let ids = &e.ids[..];
        scenario(
            &mut b,
            &mut gpu,
            &mut win,
            &c,
            ids,
            end,
            true,
            600 + i as u32,
        )
        .unwrap_or_else(|x| panic!("control of '{name}' failed: {x}"));
        win.set_fault(Some(*fault));
        let r = scenario(
            &mut b,
            &mut gpu,
            &mut win,
            &c,
            ids,
            end,
            true,
            650 + i as u32,
        );
        match &r {
            Err(x) => println!("PLANTED '{name}': FAIL as required ({x})"),
            Ok(()) => {
                println!("PLANTED '{name}': NOT CAUGHT");
                uncaught.push(name);
            }
        }
        win.force_close(&mut b);
        win.free(&mut gpu);
    }
    assert!(
        uncaught.is_empty(),
        "planted faults not caught: {uncaught:?}"
    );
}

/// The restore gather's index law against the shipped kernel it mirrors, over
/// every k = 0..=8, from the entry history and raw rows the window itself
/// produced: for every kept row count the Raw8 restore (reached through
/// `publish_prefix`, then the digest) and the Snapshots restore of the same
/// window must leave byte-identical conv histories. Both are also compared with
/// fresh C1 by the oracle; this test pins Raw8 to Snapshots directly.
#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn window_raw8_equals_snapshots_for_every_k() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ + 64);
    let mut fails: Vec<String> = Vec::new();
    for p in [0usize, 1, 2, 3, 700, 1020, 1021] {
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..p]);
        let s = snap(&b, &gpu);
        let ids: Vec<u32> = toks[p..p + ROWS].to_vec();
        for k in 0..=ROWS {
            let mut digests: Vec<Digest> = Vec::new();
            for policy in [PrefixPolicy::Auto, PrefixPolicy::Snapshots] {
                let mut win = raw8_win(&b, &mut gpu, ROWS, policy, Some("all"));
                restore(&mut b, &gpu, &s);
                poison_scratch(&mut b, &mut gpu, k as u32);
                let t = win.prepare(&mut b, &mut gpu, p, &ids).expect("prepare");
                win.enqueue(&mut b, &mut gpu, &t, HeadOut::None, None)
                    .expect("enqueue");
                let want = if policy == PrefixPolicy::Auto {
                    PrefixEncoding::Raw8
                } else {
                    PrefixEncoding::Snapshots
                };
                assert_eq!(win.prefix_encoding(), Some(want));
                win.publish_prefix(&mut b, &mut gpu, &t, k)
                    .expect("publish");
                digests.push(digest(&b, &gpu));
                win.finalize(&mut b).expect("finalize");
                win.free(&mut gpu);
            }
            if let Some(x) = diff(&digests[1], &digests[0]) {
                fails.push(format!("P={p} k={k}: Raw8 vs Snapshots: {x}"));
            }
        }
        println!("P={p}: raw8 vs snapshots, k = 0..=8 done");
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Windows for a launch census under `rocprofv3 --kernel-trace
/// --memory-copy-trace` (correct class; the trace difference between
/// `INKLING2_CENSUS_WINDOWS=W` and `2W` is exactly `W` windows): at
/// `INKLING2_CENSUS_P` (default 2048) each window is prepare, enqueue (8 rows,
/// picks), `publish_prefix(5)` (a `0 < k < N` conv restore + the rejected rows'
/// undo), `shrink_last(&[])` (the entry restore + undo of every row), finalize.
/// `INKLING2_WINDOW_JOURNAL=snapshots` selects the Snapshots encoding.
#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact; correct class census"]
fn window_raw8_census_windows() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ + 64);
    let env_n = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let (p, windows) = (
        env_n("INKLING2_CENSUS_P", 2048),
        env_n("INKLING2_CENSUS_WINDOWS", 4),
    );
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..p]);
    let mut win = raw8_win(&b, &mut gpu, ROWS, PrefixPolicy::Auto, Some("all"));
    if std::env::var("INKLING2_WINDOW_JOURNAL").as_deref() == Ok("snapshots") {
        win.set_prefix_policy(PrefixPolicy::Snapshots);
    }
    let ids = &toks[p..p + ROWS];
    println!(
        "CENSUS_BEGIN P={p} windows={windows} policy={:?}",
        win.prefix_policy()
    );
    for _ in 0..windows {
        let t = win.prepare(&mut b, &mut gpu, p, ids).expect("prepare");
        win.enqueue(&mut b, &mut gpu, &t, HeadOut::Picks, None)
            .expect("enqueue");
        win.publish_prefix(&mut b, &mut gpu, &t, 5)
            .expect("publish");
        win.shrink_last(&mut b, &mut gpu, &t, &[]).expect("shrink");
        win.finalize(&mut b).expect("finalize");
    }
    gpu.hip.device_synchronize().unwrap();
    println!("CENSUS_END P={p}");
    win.free(&mut gpu);
}

// ===========================================================================
// SLICE attn8 (InkSpec5.EagerAttn8): `window_attn8` positions, mechanism-level
// planted faults (VERDICT B5) and the launch census. These run the interleaved
// window, so they need `INKLING2_WINDOW_SITES` set (`all` or `rows`).
// ===========================================================================

use rdna_compute::inkling2_attention_window::{
    WINDOW_ATTN8_FAULT, WINDOW_FAULT_LIVE_READ_FROM_P, WINDOW_FAULT_MERGE_PADDED,
    WINDOW_FAULT_STAGE_READ_BELOW_P, WINDOW_FAULT_STORE_BEFORE_PARTIAL,
};
use std::sync::atomic::Ordering;

/// Plants fault bits in the next `window_attn8` launches; cleared on drop.
struct Attn8Fault;

impl Attn8Fault {
    fn plant(bits: u32) -> Self {
        WINDOW_ATTN8_FAULT.store(bits, Ordering::SeqCst);
        Attn8Fault
    }
}

impl Drop for Attn8Fault {
    fn drop(&mut self) {
        WINDOW_ATTN8_FAULT.store(0, Ordering::SeqCst);
    }
}

fn attn8_need_interleaved() {
    match std::env::var("INKLING2_WINDOW_SITES") {
        Ok(s) if s != "legacy" && !s.is_empty() => {}
        _ => panic!("attn8 tests need INKLING2_WINDOW_SITES=all (or rows): the legacy window never runs window_attn8"),
    }
    assert_eq!(WINDOW_ATTN8_FAULT.load(Ordering::SeqCst), 0);
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn attn8_source_boundary_57_63() {
    // The live/stage boundary `t = P` falls inside the first 64-key tile.
    attn8_need_interleaved();
    let ps: Vec<usize> = (57..=63).collect();
    run_positions(&ps, &[], 8);
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn attn8_staged_keys_in_other_split_121_128() {
    // Rows cross 128 keys (2 -> 4 splits) and the staged keys start in a
    // different split than the live ones.
    attn8_need_interleaved();
    let ps: Vec<usize> = (121..=128).collect();
    run_positions(&ps, &[], 8);
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn attn8_straddle_4096_split_drop() {
    // Rows 4090..4103 cross 4096 keys: full visits drop 16 -> 8 splits inside
    // one window, so the grid cap (16) exceeds the later rows' split count.
    attn8_need_interleaved();
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, 4096 + 128);
    let ps: Vec<usize> = (4090..=4095).collect();
    run_positions_on(&mut gpu, &mut b, &ps, &[], 8);
}

/// Plant `bits` at entry position `p` (window of 8 rows, keep 8): the oracle
/// must reject the window, and the untouched control before and after must
/// pass.
fn attn8_fault_case(gpu: &mut Gpu, b: &mut Inkling2Bundle, p: usize, bits: u32, name: &str) {
    let toks = tokens(p + ROWS + 64);
    reset(b, gpu);
    prefill(b, gpu, &toks[..p]);
    let s = snap(b, gpu);
    let ids: Vec<u32> = toks[p..p + ROWS].to_vec();
    let cont: Vec<u32> = toks[p + 8..p + 16].to_vec();
    let refs = build_refs(b, gpu, &s, p, &ids, &cont);
    let c = Ctx {
        p,
        s: &s,
        refs: &refs,
        cont: &cont,
    };
    let end = End::Publish {
        keep: ROWS,
        shrinks: vec![],
    };
    let mut win = new_win(b, gpu);
    scenario(b, gpu, &mut win, &c, &ids, &end, false, 7)
        .unwrap_or_else(|e| panic!("control before '{name}' at P={p}: {e}"));
    let r = {
        let _fault = Attn8Fault::plant(bits);
        scenario(b, gpu, &mut win, &c, &ids, &end, false, 8)
    };
    match &r {
        Ok(()) => panic!("planted attn8 fault '{name}' (bits {bits:#x}) at P={p} was NOT caught"),
        Err(e) => println!("planted attn8 '{name}' at P={p}: CAUGHT: {e}"),
    }
    // A failed window leaves its ticket open; the next scenario restores the
    // snapshot into a fresh arena view.
    let mut win = new_win(b, gpu);
    scenario(b, gpu, &mut win, &c, &ids, &end, false, 9)
        .unwrap_or_else(|e| panic!("control after '{name}' at P={p}: {e}"));
    win.free(gpu);
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn attn8_planted_faults_are_caught() {
    attn8_need_interleaved();
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    // Live read for t >= P: the unwritten ring slots stand in for the stage.
    attn8_fault_case(
        &mut gpu,
        &mut b,
        57,
        WINDOW_FAULT_LIVE_READ_FROM_P,
        "live read for t>=P",
    );
    // Stage read for t < P.
    attn8_fault_case(
        &mut gpu,
        &mut b,
        57,
        WINDOW_FAULT_STAGE_READ_BELOW_P,
        "stage read for t<P",
    );
    // Merge to the padded cap: rows 0..2 have 2 splits, the cap is 4.
    attn8_fault_case(
        &mut gpu,
        &mut b,
        126,
        WINDOW_FAULT_MERGE_PADDED,
        "merge to padded cap",
    );
    // Store before partial: wrapped rows destroy the old keys earlier rows read.
    attn8_fault_case(
        &mut gpu,
        &mut b,
        1021,
        WINDOW_FAULT_STORE_BEFORE_PARTIAL,
        "store before partial",
    );
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn attn8_planted_merge_padded_straddle_4096() {
    // Cap 16, rows past 4096 keys use 8.
    attn8_need_interleaved();
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, 4096 + 128);
    attn8_fault_case(
        &mut gpu,
        &mut b,
        4090,
        WINDOW_FAULT_MERGE_PADDED,
        "merge to padded cap (4096 drop)",
    );
}

/// One N=8 window at P=128 and nothing else, for the launch census under
/// `rocprofv3 --kernel-trace` (count `inkling2_win_attn8_*` symbols: 48
/// partial + 48 merge_store per window).
#[test]
#[ignore = "launch census: run under rocprofv3 --kernel-trace"]
fn attn8_launch_census() {
    attn8_need_interleaved();
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let p = 128;
    let toks = tokens(p + ROWS);
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..p]);
    let mut win = new_win(&b, &mut gpu);
    let t = win
        .prepare(&mut b, &mut gpu, p, &toks[p..p + ROWS])
        .expect("prepare");
    win.enqueue(&mut b, &mut gpu, &t, HeadOut::Picks, None)
        .expect("enqueue");
    win.abort(&mut b, &mut gpu, &t).expect("abort");
    win.free(&mut gpu);
    println!(
        "CENSUS one N={ROWS} window at P={p} done (arch {})",
        gpu.arch
    );
}

// ===========================================================================
// EAGER-ARGMAX slice (spec2/eager-argmax): the resident head (`[N, Vpad]`
// post-softcap logits kept on the device), the one strided device argmax and
// the 32-byte greedy readback, and `RowsOnDemand` with ticket-scoped leases.
//
// Oracle: every row's logits bits come from fresh C1 (`build_refs`), so a
// resident row or a device pick that differs from C1's row is a failure; the
// whole existing suite above also runs its `HeadOut::AllLogits` view through
// the resident buffer (that variant now reads each row back out of it).
// Planted faults (B5) are mechanism-level: a mutated argmax kernel, and the
// `head_faults` seam in the head / the pick consumer / the lease check.
//
// ```sh
// INKLING2_MQ4=... INKLING2_KV=f16|q8 HIPFIRE_GRAPH=0 <test-binary> --ignored \
//   --nocapture --test-threads=1 --exact eager_argmax::<name>
// ```
// `INKLING2_ARGMAX_P` (default `130,1023`) names the entry positions; every
// scenario runs under the head tile (`all`) and the per-row head
// (`dense,experts`).
// ===========================================================================
mod eager_argmax {
    use super::*;
    use hip_bridge::launch_counters as lc;
    use hip_bridge::KernargBlob;
    use hipfire_arch_inkling2::gpu_prefill::{
        head_faults, window_argmax_strided, WINDOW_KERNELS_SRC,
    };
    use hipfire_arch_inkling2::spec_target::verify_window::WindowLease;
    use hipfire_arch_inkling2::spec_target::{
        attach_copy_window, BundleTapForward, InklingSpecTarget,
    };
    use hipfire_runtime::llama::argmax as host_argmax;
    use hipfire_runtime::spec::SpecTarget;
    use std::ffi::c_void;

    // -----------------------------------------------------------------------
    // The argmax kernel against `llama::argmax` on planted rows
    // -----------------------------------------------------------------------

    /// A value larger than any head output: the padded tail's decoy.
    const TAIL_BIG: f32 = 3.0e38;

    fn xs(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// `vreal` distinct-ish values in `[-1, 1)`.
    fn rnd_row(state: &mut u64, vreal: usize) -> Vec<f32> {
        (0..vreal)
            .map(|_| ((xs(state) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
            .collect()
    }

    struct Case {
        name: String,
        /// `stride` floats: the real head then the padded tail.
        row: Vec<f32>,
        /// The id the law demands, where the planted row fixes it.
        want: Option<u32>,
    }

    fn planted_cases(vreal: usize, stride: usize) -> Vec<Case> {
        let mut st = 0x9E37_79B9_7F4A_7C15u64 ^ vreal as u64;
        let mut cases: Vec<Case> = Vec::new();
        let mut add = |name: &str, mut head: Vec<f32>, tail: f32, want: Option<u32>| {
            head.truncate(vreal);
            head.resize(stride, tail);
            cases.push(Case {
                name: name.to_string(),
                row: head,
                want,
            });
        };
        let set = |v: &mut Vec<f32>, id: usize, x: f32| {
            if id < vreal {
                v[id] = x;
            }
        };
        let r = rnd_row(&mut st, vreal);
        add("random/tail big", r.clone(), TAIL_BIG, None);
        add("random/tail +inf", r.clone(), f32::INFINITY, None);
        add("random/tail nan", r.clone(), f32::NAN, None);
        // Ties: the lowest id wins wherever the equal maxima sit.
        let mut v = r.clone();
        for id in [vreal / 3, vreal / 2, vreal - 1] {
            set(&mut v, id, 7.0);
        }
        add("ties spread", v, TAIL_BIG, Some((vreal / 3) as u32));
        // The same thread (ids 1024 apart) and the thread boundary.
        let mut v = r.clone();
        for id in [5, 5 + 1024, 5 + 2048] {
            set(&mut v, id, 7.0);
        }
        add("ties same thread", v, TAIL_BIG, (vreal > 5).then_some(5));
        let mut v = r.clone();
        for id in [1023, 1024, 2047, 2048] {
            set(&mut v, id, 7.0);
        }
        add(
            "ties at the 1024 boundary",
            v,
            TAIL_BIG,
            (vreal > 1023).then_some(1023),
        );
        // Signed zeros tie (-0 and +0 are equal): the first of them wins.
        let mut v = vec![-1.0f32; vreal];
        for (id, x) in [(5, -0.0f32), (7, 0.0), (9, 0.0)] {
            set(&mut v, id, x);
        }
        add("zeros -0 first", v, TAIL_BIG, (vreal > 9).then_some(5));
        let mut v = vec![-1.0f32; vreal];
        for (id, x) in [(5, 0.0f32), (9, -0.0)] {
            set(&mut v, id, x);
        }
        add("zeros +0 first", v, TAIL_BIG, (vreal > 9).then_some(5));
        let v: Vec<f32> = (0..vreal)
            .map(|i| if i % 2 == 0 { -0.0 } else { 0.0 })
            .collect();
        add("zeros alternating", v, TAIL_BIG, Some(0));
        // NaN and infinities never win and never hide a finite maximum.
        let mut v = r.clone();
        set(&mut v, 0, f32::NAN);
        set(&mut v, vreal / 2, 2.0);
        add(
            "nan first",
            v,
            TAIL_BIG,
            (vreal > 1).then_some((vreal / 2) as u32),
        );
        let mut v = r.clone();
        set(&mut v, vreal / 2, f32::NAN);
        set(&mut v, vreal / 2 + 1, 1.5);
        add(
            "nan where the max would be",
            v,
            TAIL_BIG,
            (vreal > 12).then_some((vreal / 2 + 1) as u32),
        );
        let mut v = r.clone();
        set(&mut v, 3, f32::INFINITY);
        set(&mut v, 4, f32::NEG_INFINITY);
        set(&mut v, 10, 2.0);
        add("inf mix", v, TAIL_BIG, (vreal > 10).then_some(10));
        add("all nan", vec![f32::NAN; vreal], TAIL_BIG, Some(0));
        add("all +inf", vec![f32::INFINITY; vreal], TAIL_BIG, Some(0));
        add(
            "all -inf",
            vec![f32::NEG_INFINITY; vreal],
            TAIL_BIG,
            Some(0),
        );
        let v: Vec<f32> = (0..vreal)
            .map(|i| [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][i % 3])
            .collect();
        add("non-finite mix", v, TAIL_BIG, Some(0));
        add("all nan, finite tail", vec![f32::NAN; vreal], 5.0, Some(0));
        // Magnitudes: all very negative, subnormal maximum.
        let mut v = vec![-1.0e30f32; vreal];
        set(&mut v, vreal - 1, -1.0e29);
        add("all very negative", v, TAIL_BIG, Some((vreal - 1) as u32));
        let mut v = vec![0.0f32; vreal];
        set(&mut v, 11, 1.0e-40);
        add("subnormal max", v, TAIL_BIG, (vreal > 11).then_some(11));
        let mut v = r.clone();
        set(&mut v, 0, 9.0);
        add("max first", v, TAIL_BIG, Some(0));
        let mut v = r.clone();
        set(&mut v, vreal - 1, 9.0);
        add("max last", v, TAIL_BIG, Some((vreal - 1) as u32));
        // The padded tail holds a larger value and must never be read.
        let mut v = vec![-5.0f32; vreal];
        set(&mut v, 4, -4.0);
        add("tail holds the max", v, 100.0, (vreal > 4).then_some(4));
        // Random rows with the maximum planted at three ids.
        for k in 0..8 {
            let mut v = rnd_row(&mut st, vreal);
            let ids: Vec<usize> = (0..3)
                .map(|_| (xs(&mut st) % vreal as u64) as usize)
                .collect();
            for &id in &ids {
                set(&mut v, id, 5.0);
            }
            let first = *ids.iter().min().unwrap() as u32;
            add(&format!("random dup max {k}"), v, TAIL_BIG, Some(first));
        }
        cases
    }

    fn upload_rows(gpu: &mut Gpu, rows: &[&[f32]]) -> GpuTensor {
        let flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        gpu.upload_f32(&flat, &[flat.len()]).expect("upload rows")
    }

    fn picks_alloc(gpu: &mut Gpu, rows: usize) -> GpuTensor {
        gpu.alloc_tensor(&[rows * 4], DType::Raw).expect("picks")
    }

    fn picks_read(gpu: &Gpu, t: &GpuTensor, rows: usize) -> Vec<u32> {
        let view = GpuTensor {
            buf: t.buf.byte_view(0, rows * 4),
            shape: vec![rows * 4],
            dtype: DType::Raw,
        };
        gpu.download_raw_bytes(&view)
            .expect("picks d2h")
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Launch a MUTATED copy of the window argmax (own module and symbol: the
    /// function cache is keyed by symbol name, so the product kernel is never
    /// shadowed).
    #[allow(clippy::too_many_arguments)]
    fn launch_mutant(
        gpu: &mut Gpu,
        tag: &str,
        from: &str,
        to: &str,
        logits: &GpuTensor,
        picks: &GpuTensor,
        rows: usize,
        vreal: usize,
        stride: usize,
    ) {
        assert!(
            WINDOW_KERNELS_SRC.contains(from),
            "mutation anchor `{from}` is not in the kernel source"
        );
        let sym = format!("ink_win_argmax_strided_{tag}");
        let src = WINDOW_KERNELS_SRC
            .replace("ink_win_argmax_strided", &sym)
            .replace(from, to);
        gpu.ensure_kernel_public(&format!("inkling2_window_fault_{tag}"), &src, &sym)
            .expect("mutant compile");
        let mut b = KernargBlob::new();
        b.push_ptr(logits.buf.as_ptr() as *const c_void);
        b.push_ptr(picks.buf.as_ptr() as *const c_void);
        b.push_i32(rows as i32);
        b.push_i32(vreal as i32);
        b.push_i32(stride as i32);
        b.pad_to(16);
        gpu.launch_blob_recorded(
            &sym,
            [rows as u32, 1, 1],
            [1024, 1, 1],
            0,
            b.as_mut_slice(),
            rdna_compute::ReplayLaunchBindings::NONE,
        )
        .expect("mutant launch");
    }

    /// `(vreal, stride)` of the shapes the argmax is checked at: tiny rows, the
    /// 1024-thread boundaries, and the real head (200058 of 201024).
    const SHAPES: [(usize, usize); 9] = [
        (1, 8),
        (2, 9),
        (13, 20),
        (63, 64),
        (1024, 1031),
        (1025, 1032),
        (2047, 2054),
        (4099, 4106),
        (200_058, 201_024),
    ];

    /// Mismatches of the product kernel against `llama::argmax` (and against
    /// the law's stated id where the planted row fixes it) at one shape.
    fn argmax_failures(gpu: &mut Gpu, vreal: usize, stride: usize) -> Vec<String> {
        let cases = planted_cases(vreal, stride);
        let rows: Vec<&[f32]> = cases.iter().map(|c| c.row.as_slice()).collect();
        let logits = upload_rows(gpu, &rows);
        let picks = picks_alloc(gpu, cases.len());
        window_argmax_strided(gpu, &logits, &picks, cases.len(), vreal, stride)
            .expect("argmax launch");
        let got = picks_read(gpu, &picks, cases.len());
        gpu.free_tensor(logits).ok();
        gpu.free_tensor(picks).ok();
        let mut bad = Vec::new();
        for (c, &g) in cases.iter().zip(&got) {
            let want = host_argmax(&c.row[..vreal]);
            if let Some(w) = c.want {
                assert_eq!(
                    want, w,
                    "{}: the reference law itself disagrees with the planted answer (V={vreal})",
                    c.name
                );
            }
            if g != want {
                bad.push(format!(
                    "V={vreal}/{stride} '{}': device {g} vs llama::argmax {want}",
                    c.name
                ));
            }
        }
        bad
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn argmax_kernel_planted_rows() {
        let mut gpu = Gpu::init().expect("gpu");
        let mut all = Vec::new();
        let mut n_cases = 0;
        for (v, s) in SHAPES {
            n_cases += planted_cases(v, s).len();
            all.extend(argmax_failures(&mut gpu, v, s));
        }
        println!(
            "argmax: {n_cases} planted rows over {} shapes, {} mismatches",
            SHAPES.len(),
            all.len()
        );
        assert!(all.is_empty(), "argmax mismatches: {all:#?}");
    }

    /// B5, kernel level: each mutated kernel must FAIL the same oracle the
    /// product kernel passes.
    #[test]
    #[ignore = "needs a GPU"]
    fn planted_argmax_kernel_faults_fail_the_oracle() {
        let mut gpu = Gpu::init().expect("gpu");
        // (tag, anchor, mutation)
        let mutants: [(&str, &str, &str); 6] = [
            (
                "tiehigh",
                "other_id < ids[threadIdx.x]",
                "other_id > ids[threadIdx.x]",
            ),
            ("infwins", "isfinite(value) && value > best", "value > best"),
            ("readpad", "id < vreal; id +=", "id < stride; id +="),
            (
                "rowbase",
                "(size_t)row * (size_t)stride",
                "(size_t)row * (size_t)vreal",
            ),
            ("nomerge", "int s = (int)blockDim.x / 2", "int s = 0"),
            (
                "laterinthread",
                "isfinite(value) && value > best",
                "isfinite(value) && value >= best",
            ),
        ];
        // The unmutated kernel passes at these shapes (control).
        for (v, s) in [(4099usize, 4106usize), (200_058, 201_024)] {
            let bad = argmax_failures(&mut gpu, v, s);
            assert!(bad.is_empty(), "control failed: {bad:#?}");
        }
        for (tag, from, to) in mutants {
            let mut caught = 0usize;
            for (vreal, stride) in [(4099usize, 4106usize), (200_058, 201_024)] {
                let cases = planted_cases(vreal, stride);
                let rows: Vec<&[f32]> = cases.iter().map(|c| c.row.as_slice()).collect();
                let logits = upload_rows(&mut gpu, &rows);
                let picks = picks_alloc(&mut gpu, cases.len());
                launch_mutant(
                    &mut gpu,
                    tag,
                    from,
                    to,
                    &logits,
                    &picks,
                    cases.len(),
                    vreal,
                    stride,
                );
                let got = picks_read(&gpu, &picks, cases.len());
                gpu.free_tensor(logits).ok();
                gpu.free_tensor(picks).ok();
                caught += cases
                    .iter()
                    .zip(&got)
                    .filter(|(c, &g)| g != host_argmax(&c.row[..vreal]))
                    .count();
            }
            println!("planted argmax fault '{tag}': {caught} rows FAIL the oracle");
            assert!(caught > 0, "planted argmax fault '{tag}' was not caught");
        }
    }

    // -----------------------------------------------------------------------
    // Real windows
    // -----------------------------------------------------------------------

    fn positions() -> Vec<usize> {
        std::env::var("INKLING2_ARGMAX_P")
            .unwrap_or_else(|_| "130,1023".into())
            .split(',')
            .map(|s| s.trim().parse().expect("INKLING2_ARGMAX_P"))
            .collect()
    }

    /// The two head routes: the few-row tile (`all`) and the per-row singleton.
    fn variants() -> Vec<(&'static str, WindowSites)> {
        vec![
            ("all", WindowSites::parse("all").unwrap()),
            (
                "dense,experts",
                WindowSites::parse("dense,experts").unwrap(),
            ),
        ]
    }

    fn win_sites(b: &Inkling2Bundle, gpu: &mut Gpu, sites: WindowSites) -> VerifyWindow {
        let mut w = VerifyWindow::new(b, gpu, ROWS).expect("window");
        w.set_sites(Some(sites));
        arm_frozen(b, gpu, &mut w);
        w
    }

    /// Replace `win` by a fresh window (freeing the old one: after a failed
    /// scenario its ticket may be open).
    fn renew(b: &Inkling2Bundle, gpu: &mut Gpu, win: &mut VerifyWindow, sites: WindowSites) {
        let fresh = win_sites(b, gpu, sites);
        std::mem::replace(win, fresh).free(gpu);
    }

    fn dtoh() -> (u64, u64) {
        (lc::memcpy_dtoh::count(), lc::memcpy_dtoh::bytes())
    }

    fn fx() -> hip_bridge::memory_effects::MemoryEffects {
        hip_bridge::memory_effects::snapshot()
    }

    fn sub(a: (u64, u64), b: (u64, u64)) -> (u64, u64) {
        (a.0 - b.0, a.1 - b.1)
    }

    /// One entry position: prefill, snapshot, fresh C1 for 8 ids.
    struct Entry {
        s: Snap,
        refs: Refs,
        ids: Vec<u32>,
        cont: Vec<u32>,
    }

    fn entry(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32], p: usize) -> Entry {
        reset(b, gpu);
        prefill(b, gpu, &toks[..p]);
        let s = snap(b, gpu);
        let ids: Vec<u32> = toks[p..p + ROWS].to_vec();
        let cont: Vec<u32> = toks[p + 8..p + 10].to_vec();
        let refs = build_refs(b, gpu, &s, p, &ids, &cont);
        Entry { s, refs, ids, cont }
    }

    fn entry_ctx(e: &Entry, p: usize) -> Ctx<'_> {
        Ctx {
            p,
            s: &e.s,
            refs: &e.refs,
            cont: &e.cont,
        }
    }

    /// The window's state after `keep` kept rows equals fresh C1's, and the
    /// next two C1 rows are bit equal.
    fn check_state(
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        c: &Ctx<'_>,
        keep: usize,
    ) -> Result<(), String> {
        if b.gpu_state.as_ref().unwrap().verify_open {
            return Err("verify_open still set after resolution".into());
        }
        if let Some(x) = diff(&c.refs.digest[keep], &digest(b, gpu)) {
            return Err(format!("state after keep {keep}: {x}"));
        }
        let taps1 = taps_buf(gpu, 1);
        for (j, &tok) in c.cont.iter().enumerate() {
            let l = forward_decode_gpu_taps(b, gpu, tok, c.p + keep + j, &tap_row(&taps1, 0))
                .map_err(|e| format!("continuation row {j}: {e}"))?;
            if let Some(d) = bits_diff(&c.refs.cont[keep][j], &l) {
                gpu.free_tensor(taps1).ok();
                return Err(format!("continuation row {j} after keep {keep}: {d}"));
            }
        }
        gpu.free_tensor(taps1).ok();
        Ok(())
    }

    /// What the diagnostic and the no-head windows cost in device-to-host
    /// copies, for ids `ids` from the entry state (each window aborted).
    struct Base {
        /// `(count, bytes)` of `enqueue` with no head.
        none: (u64, u64),
        all: hipfire_arch_inkling2::spec_target::verify_window::WindowRows,
    }

    fn baseline(
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        win: &mut VerifyWindow,
        c: &Ctx<'_>,
        ids: &[u32],
        salt: u32,
    ) -> Result<Base, String> {
        restore(b, gpu, c.s);
        win.poison(gpu, 0xA5 ^ salt as u8)?;
        poison_scratch(b, gpu, salt);
        poison_window_latent(win, gpu, salt);
        let t = win.prepare(b, gpu, c.p, ids)?;
        let d0 = dtoh();
        let all = win.enqueue(b, gpu, &t, HeadOut::AllLogits, None)?;
        let all_d2h = sub(dtoh(), d0);
        win.abort(b, gpu, &t)?;
        let t = win.prepare(b, gpu, c.p, ids)?;
        let d0 = dtoh();
        win.enqueue(b, gpu, &t, HeadOut::None, None)?;
        let none = sub(dtoh(), d0);
        win.abort(b, gpu, &t)?;
        let n = ids.len() as u64;
        let row = 4 * b.config.unpadded_vocab_size as u64;
        if all_d2h != (none.0 + n, none.1 + n * row) {
            return Err(format!(
                "AllLogits enqueue D2H {all_d2h:?}, want the no-head window's {none:?} + {n} row copies of {row} bytes"
            ));
        }
        Ok(Base { none, all })
    }

    /// Greedy window: the device argmax + one `N * 4` byte readback, every
    /// pick equal to the host argmax of the diagnostic window's row and of
    /// fresh C1's row, taps and the resolved state equal to C1's.
    #[allow(clippy::too_many_arguments)]
    fn picks_scenario(
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        win: &mut VerifyWindow,
        c: &Ctx<'_>,
        ids: &[u32],
        keep: usize,
        base: &Base,
        salt: u32,
    ) -> Result<(), String> {
        let n = ids.len();
        restore(b, gpu, c.s);
        win.poison(gpu, 0xA5 ^ salt as u8)?;
        poison_scratch(b, gpu, salt);
        poison_window_latent(win, gpu, salt);
        let t = win.prepare(b, gpu, c.p, ids)?;
        let taps = taps_buf(gpu, n);
        let d0 = dtoh();
        let rows = win.enqueue(b, gpu, &t, HeadOut::Picks, Some(&taps))?;
        let d = sub(dtoh(), d0);
        poison_scratch(b, gpu, salt + 1);
        poison_window_latent(win, gpu, salt + 1);
        if rows.picks.len() != n || !rows.logits.is_empty() || rows.lease.is_some() {
            return Err(format!(
                "picks window returned {} picks, {} host rows, lease {:?}",
                rows.picks.len(),
                rows.logits.len(),
                rows.lease
            ));
        }
        // The readback is the picks and nothing else: no vocabulary row left
        // the device.
        let want_d2h = (base.none.0 + 1, base.none.1 + 4 * n as u64);
        if d != want_d2h {
            return Err(format!(
                "picks enqueue D2H (count, bytes) {d:?}, want the no-head window's {:?} + one {} byte copy = {want_d2h:?}",
                base.none,
                4 * n
            ));
        }
        for i in 0..n {
            let c1 = host_argmax(&c.refs.row_logits[i]);
            if rows.picks[i] != base.all.picks[i] || rows.picks[i] != c1 {
                return Err(format!(
                    "row {i}: device pick {} vs AllLogits host argmax {} vs C1 argmax {c1}",
                    rows.picks[i], base.all.picks[i]
                ));
            }
        }
        let got_taps = gpu.download_f32(&taps).expect("taps");
        gpu.free_tensor(taps).ok();
        if let Some(x) = bits_diff(&c.refs.row_taps[..n * TAP_ROW], &got_taps[..n * TAP_ROW]) {
            return Err(format!("taps vs C1: {x}"));
        }
        win.publish_prefix(b, gpu, &t, keep)?;
        win.finalize(b)?;
        check_state(b, gpu, c, keep)
    }

    /// Sampled window: no argmax and no download at enqueue, a lease and
    /// nothing else; rows read on demand are bit equal to the C1 rows and to
    /// the diagnostic window's rows, each read is one row's bytes; the lease is
    /// scoped to its ticket and its Enqueued phase.
    #[allow(clippy::too_many_arguments)]
    fn lazy_scenario(
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        win: &mut VerifyWindow,
        c: &Ctx<'_>,
        ids: &[u32],
        keep: usize,
        base: &Base,
        salt: u32,
    ) -> Result<(), String> {
        let n = ids.len();
        let vreal = b.config.unpadded_vocab_size;
        restore(b, gpu, c.s);
        win.poison(gpu, 0xA5 ^ salt as u8)?;
        poison_scratch(b, gpu, salt);
        poison_window_latent(win, gpu, salt);
        // [C] first ticket: read, forge, abort.
        let t1 = win.prepare(b, gpu, c.p, ids)?;
        let taps = taps_buf(gpu, n);
        let d0 = dtoh();
        let rows = win.enqueue(b, gpu, &t1, HeadOut::RowsOnDemand, Some(&taps))?;
        let d = sub(dtoh(), d0);
        gpu.free_tensor(taps).ok();
        if d != base.none {
            return Err(format!(
                "RowsOnDemand enqueue D2H {d:?} != the no-head window's {:?}",
                base.none
            ));
        }
        let Some(lease1) = rows.lease else {
            return Err("RowsOnDemand returned no lease".into());
        };
        if !rows.picks.is_empty() || !rows.logits.is_empty() {
            return Err("RowsOnDemand pulled picks or host rows at enqueue".into());
        }
        if lease1.rows() != n || lease1.start() != c.p || lease1.window() != win.uid() {
            return Err(format!("lease names {lease1:?}, want {n} rows at {}", c.p));
        }
        poison_scratch(b, gpu, salt + 1);
        poison_window_latent(win, gpu, salt + 1);
        let mut host = Vec::new();
        let order: Vec<usize> = (0..n).rev().chain(0..n).collect();
        for &i in &order {
            let d0 = dtoh();
            win.read_logit_row(gpu, &lease1, i, &mut host)?;
            let d = sub(dtoh(), d0);
            if d != (1, 4 * vreal as u64) {
                return Err(format!(
                    "row {i} read D2H {d:?}, want one {} byte copy",
                    4 * vreal
                ));
            }
            if let Some(x) = bits_diff(&c.refs.row_logits[i], &host) {
                return Err(format!("lazy row {i} vs C1: {x}"));
            }
            if let Some(x) = bits_diff(&base.all.logits[i], &host) {
                return Err(format!("lazy row {i} vs AllLogits row: {x}"));
            }
        }
        // Out of range and forged leases are refused and leave `host` alone.
        let sentinel = vec![1.25f32, -2.5];
        let forged = [
            ("row past the window", None, n),
            (
                "other window",
                Some(WindowLease::new(
                    lease1.window() + 1,
                    lease1.ticket(),
                    c.p,
                    n,
                )),
                0,
            ),
            (
                "other ticket",
                Some(WindowLease::new(
                    lease1.window(),
                    lease1.ticket() + 1,
                    c.p,
                    n,
                )),
                0,
            ),
            (
                "other start",
                Some(WindowLease::new(
                    lease1.window(),
                    lease1.ticket(),
                    c.p + 1,
                    n,
                )),
                0,
            ),
            (
                "other width",
                Some(WindowLease::new(
                    lease1.window(),
                    lease1.ticket(),
                    c.p,
                    n + 1,
                )),
                0,
            ),
        ];
        for (what, lease, row) in forged {
            let mut h = sentinel.clone();
            if win
                .read_logit_row(gpu, &lease.unwrap_or(lease1), row, &mut h)
                .is_ok()
                || h != sentinel
            {
                return Err(format!("a lease for '{what}' was honoured"));
            }
        }
        win.abort(b, gpu, &t1)?;
        let mut h = sentinel.clone();
        if win.read_logit_row(gpu, &lease1, 0, &mut h).is_ok() || h != sentinel {
            return Err("a lease was honoured after abort".into());
        }
        // [D] a greedy window keeps no resident rows: even a lease that names
        // it exactly is refused.
        let t2 = win.prepare(b, gpu, c.p, ids)?;
        win.enqueue(b, gpu, &t2, HeadOut::Picks, None)?;
        let forged = WindowLease::new(win.uid(), lease1.ticket() + 1, c.p, n);
        match win.read_logit_row(gpu, &forged, 0, &mut h) {
            Err(e) if e.contains("no resident logits") => {}
            other => return Err(format!("a Picks window served a resident row: {other:?}")),
        }
        win.abort(b, gpu, &t2)?;
        // [E] a new ticket: the first lease stays dead; publish, trim and
        // finalize each kill the new one.
        let t3 = win.prepare(b, gpu, c.p, ids)?;
        let rows = win.enqueue(b, gpu, &t3, HeadOut::RowsOnDemand, None)?;
        let lease3 = rows.lease.ok_or("no lease on the new ticket")?;
        if lease3 == lease1 {
            return Err("the new ticket reused the old lease".into());
        }
        if win.read_logit_row(gpu, &lease1, 0, &mut h).is_ok() || h != sentinel {
            return Err("the old ticket's lease was honoured on the new ticket".into());
        }
        for i in [n - 1, 0] {
            win.read_logit_row(gpu, &lease3, i, &mut host)?;
            if let Some(x) = bits_diff(&c.refs.row_logits[i], &host) {
                return Err(format!("new ticket: lazy row {i} vs C1: {x}"));
            }
        }
        win.publish_prefix(b, gpu, &t3, keep)?;
        match win.read_logit_row(gpu, &lease3, 0, &mut h) {
            Err(e) if e.contains("enqueued") && h == sentinel => {}
            other => return Err(format!("a lease was honoured after publish: {other:?}")),
        }
        if keep > 0 {
            win.shrink_last(b, gpu, &t3, &ids[..keep - 1])?;
            if win.read_logit_row(gpu, &lease3, 0, &mut h).is_ok() || h != sentinel {
                return Err("a lease was honoured after trim".into());
            }
        }
        win.finalize(b)?;
        if win.read_logit_row(gpu, &lease3, 0, &mut h).is_ok() || h != sentinel {
            return Err("a lease was honoured after finalize".into());
        }
        check_state(b, gpu, c, keep.saturating_sub(usize::from(keep > 0)))
    }

    #[test]
    #[ignore = "needs a GPU and the oracle artifact"]
    fn picks_equal_allogits_argmax_every_n_and_keep() {
        run_scenarios(false);
    }

    #[test]
    #[ignore = "needs a GPU and the oracle artifact"]
    fn lazy_rows_are_bit_equal_and_lease_scoped() {
        run_scenarios(true);
    }

    fn run_scenarios(lazy: bool) {
        let mut gpu = Gpu::init().expect("gpu");
        let mut b = load(&mut gpu, MAX_SEQ);
        let ps = positions();
        let toks = tokens((ps.iter().max().copied().unwrap_or(0) + ROWS + 64).max(MAX_SEQ + 64));
        let mut fails: Vec<String> = Vec::new();
        let mut count = 0usize;
        for &p in &ps {
            let e = entry(&mut b, &mut gpu, &toks, p);
            let c = entry_ctx(&e, p);
            for (vname, sites) in variants() {
                let mut win = win_sites(&b, &mut gpu, sites);
                for n in 1..=ROWS {
                    let ids = &e.ids[..n];
                    let base = match baseline(&mut b, &mut gpu, &mut win, &c, ids, n as u32) {
                        Ok(x) => x,
                        Err(err) => {
                            fails.push(format!("P={p} {vname} N={n} baseline: {err}"));
                            renew(&b, &mut gpu, &mut win, sites);
                            continue;
                        }
                    };
                    for keep in 0..=n {
                        let salt = (n * 16 + keep) as u32;
                        let r = if lazy {
                            lazy_scenario(&mut b, &mut gpu, &mut win, &c, ids, keep, &base, salt)
                        } else {
                            picks_scenario(&mut b, &mut gpu, &mut win, &c, ids, keep, &base, salt)
                        };
                        count += 1;
                        if let Err(err) = r {
                            fails.push(format!("P={p} {vname} N={n} keep={keep}: {err}"));
                            println!("P={p} {vname} N={n} keep={keep}: FAIL {err}");
                            renew(&b, &mut gpu, &mut win, sites);
                        }
                    }
                }
                println!(
                    "P={p} sites={vname}: head arena {} KiB, {count} scenarios so far",
                    win.bytes() / 1024
                );
                win.free(&mut gpu);
            }
        }
        assert!(
            fails.is_empty(),
            "{} of {count} scenarios failed (first 12): {:#?}",
            fails.len(),
            &fails[..fails.len().min(12)]
        );
        println!(
            "{} {count} scenarios PASS on {}",
            if lazy { "lazy rows" } else { "device picks" },
            gpu.arch
        );
    }

    // -----------------------------------------------------------------------
    // B6: every device-to-host copy of the window body, by phase
    // -----------------------------------------------------------------------

    /// Counts and bytes of every D2H in `prepare`, `enqueue` (per head) and
    /// resolution, with markers on stderr. Run it with `HIPFIRE_DTOH_DUMP=1`
    /// to get each copy's `file:line`.
    #[test]
    #[ignore = "needs a GPU and the oracle artifact"]
    fn d2h_inventory_of_the_window_body() {
        let mut gpu = Gpu::init().expect("gpu");
        let mut b = load(&mut gpu, MAX_SEQ);
        let p = 130;
        let toks = tokens(MAX_SEQ + 64);
        let e = entry(&mut b, &mut gpu, &toks, p);
        let mut win = win_sites(&b, &mut gpu, WindowSites::parse("all").unwrap());
        let vreal = b.config.unpadded_vocab_size as u64;
        let mut report = Vec::new();
        for (name, head) in [
            ("None", HeadOut::None),
            ("Picks", HeadOut::Picks),
            ("RowsOnDemand", HeadOut::RowsOnDemand),
            ("AllLogits", HeadOut::AllLogits),
        ] {
            // Warm: the first window of a kind loads modules.
            for round in 0..2 {
                restore(&mut b, &gpu, &e.s);
                eprintln!("D2H-MARK head={name} round={round} prepare");
                let (d0, f0) = (dtoh(), fx());
                let t = win.prepare(&mut b, &mut gpu, p, &e.ids).expect("prepare");
                let (dp, fp) = (sub(dtoh(), d0), fx().since(f0));
                let taps = taps_buf(&mut gpu, ROWS);
                eprintln!("D2H-MARK head={name} round={round} enqueue");
                let (d0, f0) = (dtoh(), fx());
                win.enqueue(&mut b, &mut gpu, &t, head, Some(&taps))
                    .expect("enqueue");
                let (de, fe) = (sub(dtoh(), d0), fx().since(f0));
                eprintln!("D2H-MARK head={name} round={round} publish");
                let (d0, f0) = (dtoh(), fx());
                win.publish_prefix(&mut b, &mut gpu, &t, 3)
                    .expect("publish");
                let (dr, fr) = (sub(dtoh(), d0), fx().since(f0));
                win.finalize(&mut b).expect("finalize");
                gpu.free_tensor(taps).ok();
                eprintln!("D2H-MARK head={name} round={round} end");
                // Both counters see every device-to-host copy (blocking,
                // ranged and stream-ordered): they must agree.
                assert_eq!(fp.dtoh, dp.0, "{name} prepare: memory_effects vs counters");
                assert_eq!(fe.dtoh, de.0, "{name} enqueue: memory_effects vs counters");
                assert_eq!(fr.dtoh, dr.0, "{name} publish: memory_effects vs counters");
                if round == 1 {
                    report.push((name, dp, de, dr, fp, fe, fr));
                }
            }
        }
        println!(
            "D2H inventory per 8-row window (count, bytes), vocabulary row = {} bytes:",
            4 * vreal
        );
        for (name, dp, de, dr, fp, fe, fr) in &report {
            println!("D2H head={name:<13} prepare={dp:?} enqueue={de:?} publish(keep 3)={dr:?}");
            println!("EFFECTS head={name:<13} prepare={fp:?}");
            println!("EFFECTS head={name:<13} enqueue={fe:?}");
            println!("EFFECTS head={name:<13} publish(keep 3)={fr:?}");
        }
        let none = report[0].2;
        assert_eq!(none, (0, 0), "the window body copies nothing to the host");
        assert_eq!(
            report[1].2,
            (none.0 + 1, none.1 + 32),
            "Picks: +1 copy of 32 B"
        );
        assert_eq!(report[2].2, none, "RowsOnDemand: no copy at enqueue");
        assert_eq!(
            report[3].2,
            (none.0 + 8, none.1 + 8 * 4 * vreal),
            "AllLogits: +8 row copies"
        );
        win.free(&mut gpu);
    }

    // -----------------------------------------------------------------------
    // B5: planted mechanism faults in the head
    // -----------------------------------------------------------------------

    /// A fault, the oracle(s) that must see it.
    #[test]
    #[ignore = "needs a GPU and the oracle artifact"]
    fn planted_head_mechanism_faults_fail_the_oracle() {
        let mut gpu = Gpu::init().expect("gpu");
        let mut b = load(&mut gpu, MAX_SEQ);
        let toks = tokens(MAX_SEQ + 64);
        // A row-permutation fault is invisible when every row picks the same
        // token, so move the entry until the C1 picks are not invariant under
        // the rotation the plant applies (the picks depend on the arch and
        // codec, so a fixed entry is not enough).
        let (p, e) = (130..130 + 64)
            .step_by(7)
            .map(|p| (p, entry(&mut b, &mut gpu, &toks, p)))
            .find(|(_, e)| {
                let picks: Vec<u32> = e.refs.row_logits[..ROWS]
                    .iter()
                    .map(|r| host_argmax(r))
                    .collect();
                (0..ROWS).any(|i| picks[i] != picks[(i + 1) % ROWS])
            })
            .expect("an entry whose C1 picks a row rotation changes");
        println!("entry p={p}");
        let c = entry_ctx(&e, p);
        let sites = WindowSites::parse("all").unwrap();
        let mut win = win_sites(&b, &mut gpu, sites);
        let ids = &e.ids[..ROWS];
        let base = baseline(&mut b, &mut gpu, &mut win, &c, ids, 1).expect("baseline");
        // Control: no fault, both oracles pass.
        head_faults::set(head_faults::NONE);
        picks_scenario(&mut b, &mut gpu, &mut win, &c, ids, 5, &base, 2).expect("picks control");
        lazy_scenario(&mut b, &mut gpu, &mut win, &c, ids, 5, &base, 3).expect("lazy control");
        // Control 2: a huge finite decoy in every row's padded tail is never
        // seen by a correct argmax or a correct row read.
        head_faults::set(head_faults::TAIL_DECOY);
        let rp = picks_scenario(&mut b, &mut gpu, &mut win, &c, ids, 5, &base, 6);
        let rl = lazy_scenario(&mut b, &mut gpu, &mut win, &c, ids, 5, &base, 7);
        head_faults::set(head_faults::NONE);
        rp.expect("picks control with a padded-tail decoy");
        rl.expect("lazy control with a padded-tail decoy");
        let faults: [(&str, u32); 8] = [
            ("picks rotated by one row", head_faults::PICK_OFF_BY_ONE),
            (
                "argmax reads the padded tail",
                head_faults::ARGMAX_READS_PAD,
            ),
            ("argmax skipped (stale picks)", head_faults::ARGMAX_SKIPPED),
            ("softcap skipped", head_faults::NO_SOFTCAP),
            ("softcap applied twice", head_faults::DOUBLE_SOFTCAP),
            ("lazy row at stride vreal", head_faults::ROW_STRIDE),
            ("lazy row off by one", head_faults::ROW_OFF_BY_ONE),
            (
                "lease honoured after publish",
                head_faults::LEASE_AFTER_PUBLISH,
            ),
        ];
        let mut missed = Vec::new();
        for (name, f) in faults {
            head_faults::set(f);
            renew(&b, &mut gpu, &mut win, sites);
            let rp = picks_scenario(&mut b, &mut gpu, &mut win, &c, ids, 5, &base, 4);
            renew(&b, &mut gpu, &mut win, sites);
            let rl = lazy_scenario(&mut b, &mut gpu, &mut win, &c, ids, 5, &base, 5);
            head_faults::set(head_faults::NONE);
            println!(
                "planted '{name}': picks oracle {}, lazy oracle {}",
                rp.as_ref().err().map_or("PASSED", |_| "FAILED (caught)"),
                rl.as_ref().err().map_or("PASSED", |_| "FAILED (caught)")
            );
            if let Err(x) = &rp {
                println!("    picks: {x}");
            }
            if let Err(x) = &rl {
                println!("    lazy:  {x}");
            }
            if rp.is_ok() && rl.is_ok() {
                missed.push(name);
            }
            // The fault must leave no hang-over: the state resolves again.
            renew(&b, &mut gpu, &mut win, sites);
        }
        head_faults::set(head_faults::NONE);
        win.free(&mut gpu);
        assert!(missed.is_empty(), "planted faults not caught: {missed:?}");
    }

    // -----------------------------------------------------------------------
    // Through the speculation target (`BundleTapForward` / `InklingSpecTarget`)
    // -----------------------------------------------------------------------

    /// The product seam on a real window at P=0 (the target's own cursor):
    /// greedy `verify_block_capture_gpu` returns the C1 argmax of every row and
    /// moves less than one vocabulary row to the host; sampled
    /// `verify_row_logits` serves bit-exact C1 rows lazily, moving only the
    /// rows the verdict read; `commit_prefix` / `abandon_verify` leave fresh
    /// C1's state.
    #[test]
    #[ignore = "needs a GPU and the oracle artifact"]
    fn target_seam_serves_picks_and_lazy_rows_exactly() {
        let mut gpu = Gpu::init().expect("gpu");
        let mut b = load(&mut gpu, MAX_SEQ);
        let toks = tokens(MAX_SEQ + 64);
        let e = entry(&mut b, &mut gpu, &toks, 0);
        let c = entry_ctx(&e, 0);
        attach_copy_window(&mut b, &mut gpu, false).expect("attach window");
        let vreal = b.config.unpadded_vocab_size;
        let row_bytes = 4 * vreal as u64;
        let capture = taps_buf(&mut gpu, ROWS);
        let mut fails = Vec::new();
        let mut count = 0;
        for n in 2..=ROWS {
            let block = &e.ids[..n];
            // Greedy: every keep 1..=n, and abandon.
            for keep in 0..=n {
                restore(&mut b, &gpu, &e.s);
                let mut target = InklingSpecTarget::new(BundleTapForward::new(Box::new(b)));
                target.set_batched_verify(true);
                let mut sc = target.new_spec_scratch(&mut gpu, ROWS).expect("scratch");
                let d0 = dtoh();
                let r = target.verify_block_capture_gpu(&mut gpu, block, 0, sc.as_mut(), &capture);
                let d = sub(dtoh(), d0);
                let mut err: Option<String> = None;
                match r {
                    Ok((picks, true)) if picks.len() == n => {
                        for i in 0..n {
                            if picks[i] != host_argmax(&e.refs.row_logits[i]) {
                                err = Some(format!("pick {i} {} vs C1 argmax", picks[i]));
                            }
                        }
                        if d.1 >= row_bytes {
                            err = Some(format!(
                                "greedy window moved {} bytes to the host (a row is {row_bytes})",
                                d.1
                            ));
                        }
                    }
                    other => err = Some(format!("verify_block_capture_gpu: {other:?}")),
                }
                let res = if keep == 0 {
                    target.abandon_verify(&mut gpu, sc.as_mut())
                } else {
                    target.commit_prefix(&mut gpu, block, keep - 1, 0, sc.as_mut())
                };
                b = *target.into_inner().into_bundle();
                if let Err(x) = res {
                    err.get_or_insert(format!("resolve: {x}"));
                }
                if err.is_none() {
                    if let Err(x) = check_state(&mut b, &mut gpu, &c, keep) {
                        err = Some(x);
                    }
                }
                count += 1;
                if let Some(x) = err {
                    fails.push(format!("greedy N={n} keep={keep}: {x}"));
                }
            }
            // Sampled: the walk reads rows 0..=j, then commits j+1 rows.
            for j in 0..n {
                restore(&mut b, &gpu, &e.s);
                let mut target = InklingSpecTarget::new(BundleTapForward::new(Box::new(b)));
                target.set_batched_verify(true);
                let mut sc = target.new_spec_scratch(&mut gpu, ROWS).expect("scratch");
                let mut host = Vec::new();
                let mut err: Option<String> = None;
                let d0 = dtoh();
                for row in 0..=j {
                    if let Err(x) = target.verify_row_logits(
                        &mut gpu,
                        block,
                        0,
                        row,
                        sc.as_mut(),
                        &capture,
                        &mut host,
                    ) {
                        err = Some(format!("row {row}: {x}"));
                        break;
                    }
                    if let Some(x) = bits_diff(&e.refs.row_logits[row], &host) {
                        err = Some(format!("lazy row {row} vs C1: {x}"));
                        break;
                    }
                }
                let d = sub(dtoh(), d0);
                if err.is_none() && j + 1 < n && d.1 >= n as u64 * row_bytes {
                    err = Some(format!(
                        "reading {} of {n} rows moved {} bytes (all {n} rows are {})",
                        j + 1,
                        d.1,
                        n as u64 * row_bytes
                    ));
                }
                if err.is_none() && d.1 < (j as u64 + 1) * row_bytes {
                    err = Some(format!("reading {} rows moved only {} bytes", j + 1, d.1));
                }
                let res = target.commit_prefix(&mut gpu, block, j, 0, sc.as_mut());
                b = *target.into_inner().into_bundle();
                if let Err(x) = res {
                    err.get_or_insert(format!("commit: {x}"));
                }
                if err.is_none() {
                    if let Err(x) = check_state(&mut b, &mut gpu, &c, j + 1) {
                        err = Some(x);
                    }
                }
                count += 1;
                if let Some(x) = err {
                    fails.push(format!("sampled N={n} rows 0..={j}: {x}"));
                }
            }
        }
        gpu.free_tensor(capture).ok();
        assert!(
            fails.is_empty(),
            "{} of {count} target-seam scenarios failed (first 12): {:#?}",
            fails.len(),
            &fails[..fails.len().min(12)]
        );
        println!("{count} target-seam scenarios PASS on {}", gpu.arch);
    }
}
