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
mod oracle;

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

const MAX_SEQ: usize = 2112;
const ROWS: usize = 8;

/// The oracle load with the KV codec named by `INKLING2_KV` (default F16).
fn load(gpu: &mut Gpu, max_seq: usize) -> Inkling2Bundle {
    let kv = Inkling2KvCodec::from_kv_mode(std::env::var("INKLING2_KV").ok().as_deref())
        .expect("INKLING2_KV");
    println!("kv codec: {kv:?}");
    load_kv(gpu, max_seq, kv)
}

/// The window under test. `INKLING2_WINDOW_SITES` selects the row engine:
/// unset or `legacy` = the A5 window (N shipped one-row C1 calls); otherwise
/// the interleaved window with `rows` (every site per-row C1), `all`, or a
/// comma list of `dense`, `experts`, `head` on the exact N-row tile.
fn new_win(b: &Inkling2Bundle, gpu: &mut Gpu) -> VerifyWindow {
    let mut w = VerifyWindow::new(b, gpu, ROWS).expect("window");
    match std::env::var("INKLING2_WINDOW_SITES") {
        Ok(s) if s != "legacy" && !s.is_empty() => {
            let sites = WindowSites::parse(&s).expect("INKLING2_WINDOW_SITES");
            println!("window engine: interleaved, sites {sites:?}");
            w.set_sites(Some(sites));
        }
        _ => println!("window engine: legacy N x C1"),
    }
    w
}

// ---------------------------------------------------------------------------
// State: snapshot, restore, digest
// ---------------------------------------------------------------------------

fn planes(b: &Inkling2Bundle, v: usize) -> Vec<&GpuTensor> {
    let gs = b.gpu_state.as_ref().unwrap();
    gs.k_cache[v].iter().chain(gs.v_cache[v].iter()).collect()
}

/// Full copy of everything a window can touch: the entry state of one prefill.
struct Snap {
    conv: Vec<Vec<u8>>,
    planes: Vec<Vec<Vec<u8>>>,
    tags: Vec<Vec<u32>>,
    caps: Vec<usize>,
    seq_pos: usize,
}

fn snap(b: &Inkling2Bundle, gpu: &Gpu) -> Snap {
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

fn restore(b: &mut Inkling2Bundle, gpu: &Gpu, s: &Snap) {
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
struct Digest {
    seq_pos: usize,
    caps: Vec<usize>,
    tags: Vec<Vec<u32>>,
    conv: Vec<Vec<u8>>,
    /// `[visit][plane]`.
    kv: Vec<Vec<[u8; 32]>>,
}

fn digest(b: &Inkling2Bundle, gpu: &Gpu) -> Digest {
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

fn diff(want: &Digest, got: &Digest) -> Option<String> {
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

fn bits_diff(want: &[f32], got: &[f32]) -> Option<String> {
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
fn poison_scratch(b: &mut Inkling2Bundle, gpu: &mut Gpu, salt: u32) {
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

fn taps_buf(gpu: &mut Gpu, rows: usize) -> GpuTensor {
    gpu.alloc_tensor(&[rows * TAP_ROW], DType::F32)
        .expect("taps alloc")
}

fn tap_row(t: &GpuTensor, row: usize) -> GpuTensor {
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
    }
    let t: Ticket = win.prepare(b, gpu, c.p, ids)?;
    let taps = taps_buf(gpu, n);
    let rows = win.enqueue(b, gpu, &t, HeadOut::AllLogits, Some(&taps))?;
    if poison {
        // Latent scratch between the rows and the verdict; the journal stays.
        poison_scratch(b, gpu, salt + 1);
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
                        win.publish_prefix(&mut b, &mut gpu, &t, n)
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
                    "WALL card={} P={p} N={n} sites={spec}{} total={:.3} prepare={:.3} enqueue={:.3} publish={:.3} rounds=[{}] c1={t_c1:.3} nxc1={:.3}",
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
