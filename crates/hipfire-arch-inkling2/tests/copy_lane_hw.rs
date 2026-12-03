// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The n-gram copy lane of the explicit Inkling route (slice B4) on the real
//! trunk, on gfx1201, gfx1100 or gfx1151 (each card against itself).
//!
//! Two layers, both against the shipped one-row decode (`forward_plain_ar_gpu_taps`,
//! the route's own one-row step) as the reference:
//!
//! 1. **The target seam** (`copy_window_seam_*`): the real [`InklingSpecTarget`]
//!    over the real bundle with the exact batched window attached
//!    ([`attach_copy_window`]). A copy window `[seed, t1..td, wrong, ..]`
//!    (candidates accepted up to depth `d`, then one wrong candidate) is
//!    verified with `set_batched_verify(true)`, the accepted prefix is
//!    committed, and the rest must be as if it had never run:
//!    every accepted row's logits (the sampled path) and taps are bit-equal to
//!    the one-row reference, the greedy picks accept exactly `d`, and the next
//!    9 one-row rows after the commit are bit-equal to the reference chain
//!    (state, KV, conv, tags and caps are all read by them). Also: an abandoned
//!    window, a terminal trim ([`SpecTarget::repair_committed_prefix`], the
//!    window's `shrink_last`), and a PLANTED FAULT (a commit that keeps one
//!    row too many, so a rejected candidate's row stays in the state) that the
//!    same comparison must catch.
//! 2. **The route** (`copy_only_route_*`): the real `DsparkDrafter` with the
//!    copy-only body and the copy lane drives a greedy request on a prompt that
//!    repeats itself; its emitted ids must be the one-row chain's, byte for
//!    byte, with copy windows taken, some candidates accepted and some
//!    rejected.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 \
//!   cargo test --release -p hipfire-arch-inkling2 --test copy_lane_hw -- \
//!   --ignored --nocapture --test-threads=1 <name>
//! ```

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::copy_body::CopyOnlyBody;
use hipfire_arch_inkling2::dspark_body::TAP_ROW;
use hipfire_arch_inkling2::forward_plain_ar_gpu_taps;
use hipfire_arch_inkling2::spec_target::{attach_copy_window, BundleTapForward, InklingSpecTarget};
use hipfire_runtime::copy_lane::{CopyLane, COPY_LANE_WINDOW_ROWS};
use hipfire_runtime::dspark_core::new_dspark_committed_drafter;
use hipfire_runtime::spec::{
    accept_greedy_prefix, MtpDrafter, PrefillOutcome, SpecRequestConfig, SpecTapSink, SpecTarget,
};
use oracle::{load, reset, tokens};
use rdna_compute::{DType, Gpu, GpuTensor};

const MAX_SEQ: usize = 2112;
const EOS: u32 = 200006;
/// One-row continuation rows compared after a window resolves.
const CONT: usize = 9;
/// Reference chain length past the entry (window rows + continuation).
const CHAIN: usize = COPY_LANE_WINDOW_ROWS + CONT + 2;

type Target = InklingSpecTarget<BundleTapForward>;

fn argmax(v: &[f32]) -> u32 {
    hipfire_runtime::llama::argmax(v)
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

/// A `SpecTapSink` that drops the taps (the seam test needs the prefill's
/// state, not its taps).
struct NullSink {
    chunk: GpuTensor,
    rows: usize,
}

impl SpecTapSink for NullSink {
    fn chunk(&self) -> &GpuTensor {
        &self.chunk
    }
    fn rows_capacity(&self) -> usize {
        self.rows
    }
    fn on_rows(&mut self, _gpu: &mut Gpu, _start: usize, _rows: usize) -> Result<(), String> {
        Ok(())
    }
}

/// The one-row reference chain from a `p`-row prefill: the seed's row, then each
/// pick forwarded in turn. `ids[j]` is the input of row `j` (`ids[0]` the seed),
/// `logits[j]` its logits, `taps[j]` its four tap streams.
struct Chain {
    ids: Vec<u32>,
    logits: Vec<Vec<f32>>,
    taps: Vec<Vec<f32>>,
}

fn prefill_ids(p: usize) -> Vec<u32> {
    tokens(p + 1)[..p].to_vec()
}

fn seed_id(p: usize) -> u32 {
    tokens(p + 1)[p]
}

fn chain(b: &mut Inkling2Bundle, gpu: &mut Gpu, p: usize) -> Chain {
    reset(b, gpu);
    oracle::prefill(b, gpu, &prefill_ids(p));
    let taps = gpu
        .alloc_tensor(&[TAP_ROW], DType::F32)
        .expect("taps alloc");
    let mut c = Chain {
        ids: vec![seed_id(p)],
        logits: Vec::new(),
        taps: Vec::new(),
    };
    for j in 0..CHAIN {
        let mut logits = Vec::new();
        forward_plain_ar_gpu_taps(b, gpu, c.ids[j], p + j, &mut logits, &taps).expect("chain row");
        c.taps.push(gpu.download_f32(&taps).expect("taps"));
        c.ids.push(argmax(&logits));
        c.logits.push(logits);
    }
    let _ = gpu.free_tensor(taps);
    c
}

/// The bundle at entry (`p`-row prefill) inside a spec target at position `p`,
/// with the exact window attached.
fn enter(b: Inkling2Bundle, gpu: &mut Gpu, p: usize) -> Target {
    let mut b = b;
    reset(&mut b, gpu);
    attach_copy_window(&mut b, gpu, false).expect("attach window");
    let mut target = InklingSpecTarget::new(BundleTapForward::new(Box::new(b)));
    let rows = target.spec_tap_chunk_rows(gpu).max(256);
    let chunk = gpu
        .alloc_tensor(&[rows * TAP_ROW], DType::F32)
        .expect("chunk");
    let mut sink = NullSink { chunk, rows };
    let never = || false;
    target
        .spec_advance_taps_gpu(gpu, &prefill_ids(p), 0, &never, &mut sink)
        .expect("prefill through the target");
    let _ = gpu.free_tensor(sink.chunk);
    target
}

fn leave(t: Target) -> Inkling2Bundle {
    *t.into_inner().into_bundle()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// The commit keeps one row too many: a rejected candidate's row stays in
    /// the target state.
    KeepOneTooMany,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Verdict {
    /// Greedy picks (`verify_block_capture_gpu`).
    Greedy,
    /// The sampled seam (`verify_row_logits`, every row's logits).
    Sampled,
    /// An abandoned window: nothing committed.
    Abandon,
    /// Commit `d + 1` rows, then trim the published window to `trim` rows.
    Trim(usize),
}

/// One copy window of `n` rows whose candidates are right up to depth `d`
/// (`d == n - 1`: all right) and then wrong. Returns the first difference from
/// the one-row reference, or `None`.
#[allow(clippy::too_many_arguments)]
fn window_case(
    gpu: &mut Gpu,
    b: Inkling2Bundle,
    c: &Chain,
    p: usize,
    n: usize,
    d: usize,
    verdict: Verdict,
    fault: Fault,
) -> (Inkling2Bundle, Option<String>) {
    let mut block: Vec<u32> = c.ids[..n].to_vec();
    if d + 1 < n {
        // A wrong candidate at row d + 1, filler after it.
        block[d + 1] = c.ids[d + 1] ^ 1;
        for (i, t) in block.iter_mut().enumerate().skip(d + 2) {
            *t = 100 + 7 * i as u32;
        }
    }
    let mut target = enter(b, gpu, p);
    let mut scratch = target
        .new_spec_scratch(gpu, COPY_LANE_WINDOW_ROWS)
        .expect("scratch");
    let capture = gpu
        .alloc_tensor(&[COPY_LANE_WINDOW_ROWS * TAP_ROW], DType::F32)
        .expect("capture");
    let mut diff: Option<String> = None;
    let mut note = |d: String| {
        diff.get_or_insert(d);
    };
    let mut kept = 0usize; // rows the target state holds past `p`
    target.set_batched_verify(true);
    match verdict {
        Verdict::Greedy | Verdict::Trim(_) => {
            let (picks, captured) = target
                .verify_block_capture_gpu(gpu, &block, p, scratch.as_mut(), &capture)
                .expect("window verify");
            target.set_batched_verify(false);
            assert!(captured && picks.len() == n);
            let acc = accept_greedy_prefix(&block[1..], &picks, Some(EOS));
            if acc.accepted != d {
                note(format!(
                    "accepted {} candidates, expected {d}",
                    acc.accepted
                ));
            }
            // Every row's taps up to the verdict equal the one-row reference's.
            let all = gpu.download_f32(&capture).expect("capture");
            for j in 0..=d.min(n - 1) {
                if let Some(m) = bits_diff(&c.taps[j], &all[j * TAP_ROW..(j + 1) * TAP_ROW]) {
                    note(format!("taps of row {j}: {m}"));
                }
            }
            let keep = match fault {
                Fault::None => acc.accepted,
                Fault::KeepOneTooMany => (acc.accepted + 1).min(n - 1),
            };
            target
                .commit_prefix(gpu, &block, keep, p, scratch.as_mut())
                .expect("commit");
            kept = keep + 1;
            if let Verdict::Trim(m) = verdict {
                assert!(m <= kept);
                let replay: Vec<u32> = block[..m].to_vec();
                let done = target
                    .repair_committed_prefix(gpu, scratch.as_mut(), p, &replay)
                    .expect("trim");
                if !done {
                    note("the published window could not be trimmed".into());
                }
                kept = m;
            }
        }
        Verdict::Sampled => {
            let mut logits = Vec::new();
            for row in 0..n {
                target
                    .verify_row_logits(gpu, &block, p, row, scratch.as_mut(), &capture, &mut logits)
                    .expect("window row");
                if row <= d {
                    if let Some(m) = bits_diff(&c.logits[row], &logits) {
                        note(format!("logits of row {row}: {m}"));
                    }
                }
            }
            target.set_batched_verify(false);
            let keep = match fault {
                Fault::None => d,
                Fault::KeepOneTooMany => (d + 1).min(n - 1),
            };
            target
                .commit_prefix(gpu, &block, keep, p, scratch.as_mut())
                .expect("commit");
            kept = keep + 1;
        }
        Verdict::Abandon => {
            let _ = target
                .verify_block_capture_gpu(gpu, &block, p, scratch.as_mut(), &capture)
                .expect("window verify");
            target.set_batched_verify(false);
            target
                .abandon_verify(gpu, scratch.as_mut())
                .expect("abandon");
        }
    }
    target.set_batched_verify(false);
    // The continuation: the true one-row chain from the committed prefix. Rows
    // forwarded one at a time through the target's own seam.
    let mut logits = Vec::new();
    for j in kept..kept + CONT {
        target
            .verify_row_logits(
                gpu,
                &[c.ids[j]],
                p + j,
                0,
                scratch.as_mut(),
                &capture,
                &mut logits,
            )
            .expect("continuation row");
        target
            .commit_prefix(gpu, &[c.ids[j]], 0, p + j, scratch.as_mut())
            .expect("continuation commit");
        if let Some(m) = bits_diff(&c.logits[j], &logits) {
            note(format!("continuation row {j} (kept {kept}): {m}"));
            break;
        }
    }
    let _ = gpu.free_tensor(capture);
    scratch.free(gpu);
    (leave(target), diff)
}

fn seam(verdict: Verdict) {
    let mut gpu = Gpu::init().expect("gpu init");
    println!("[copy-seam] arch={} verdict={verdict:?}", gpu.arch);
    let mut b = load(&mut gpu, MAX_SEQ);
    let mut checked = 0;
    // Entry positions: early conv, the SWA ring edge and a second wrap.
    for &p in &[128usize, 1021, 2040] {
        let c = chain(&mut b, &mut gpu, p);
        for &n in &[2usize, 5, 8] {
            let depths: Vec<usize> = match verdict {
                Verdict::Trim(_) | Verdict::Abandon => vec![n - 1],
                _ => {
                    let mut v = vec![0, n / 2, n - 1];
                    v.dedup();
                    v
                }
            };
            for d in depths {
                let verdict = match verdict {
                    // A trim to the window's first `d.min(2) + 1` rows.
                    Verdict::Trim(_) => Verdict::Trim(1 + d.min(2)),
                    v => v,
                };
                let (nb, diff) = window_case(&mut gpu, b, &c, p, n, d, verdict, Fault::None);
                b = nb;
                println!(
                    "[copy-seam] p={p} n={n} d={d} {verdict:?}: {}",
                    diff.as_deref().unwrap_or("bit-equal")
                );
                assert!(diff.is_none(), "p={p} n={n} d={d} {verdict:?}: {diff:?}");
                checked += 1;
            }
        }
    }
    println!("[copy-seam] {checked} windows PASS");
}

#[test]
#[ignore = "needs a GPU and INKLING2_MQ4"]
fn copy_window_seam_greedy_is_the_one_row_chain() {
    seam(Verdict::Greedy);
}

#[test]
#[ignore = "needs a GPU and INKLING2_MQ4"]
fn copy_window_seam_sampled_rows_are_the_one_row_logits() {
    seam(Verdict::Sampled);
}

#[test]
#[ignore = "needs a GPU and INKLING2_MQ4"]
fn copy_window_seam_abandon_leaves_the_entry_state() {
    seam(Verdict::Abandon);
}

#[test]
#[ignore = "needs a GPU and INKLING2_MQ4"]
fn copy_window_seam_terminal_trim_is_the_shorter_prefix() {
    seam(Verdict::Trim(0));
}

/// The planted fault: a commit that keeps one row too many leaves a rejected
/// candidate's row in the state, which the continuation comparison must catch
/// for every window that has a rejected tail.
#[test]
#[ignore = "needs a GPU and INKLING2_MQ4"]
fn planted_kept_rejected_row_fails_the_comparison() {
    let mut gpu = Gpu::init().expect("gpu init");
    let mut b = load(&mut gpu, MAX_SEQ);
    let p = 1021usize;
    let c = chain(&mut b, &mut gpu, p);
    for verdict in [Verdict::Greedy, Verdict::Sampled] {
        for (n, d) in [(5usize, 1usize), (8, 3), (8, 0)] {
            let (nb, diff) = window_case(&mut gpu, b, &c, p, n, d, verdict, Fault::KeepOneTooMany);
            b = nb;
            println!(
                "[copy-seam] planted fault n={n} d={d} {verdict:?}: {}",
                diff.as_deref().unwrap_or("NOT DETECTED")
            );
            assert!(
                diff.is_some(),
                "n={n} d={d} {verdict:?}: the planted kept rejected row went undetected"
            );
        }
    }
}

/// One greedy request on the real committed driver with the copy-only body,
/// the copy lane on or off. Returns the emitted ids, the lane's counters and
/// the bundle back.
fn route_run(
    gpu: &mut Gpu,
    mut b: Inkling2Bundle,
    prompt: &[u32],
    gen: usize,
    lane_on: bool,
) -> (
    Vec<u32>,
    hipfire_runtime::spec::MtpRequestStats,
    Inkling2Bundle,
) {
    reset(&mut b, gpu);
    let max_seq = b.gpu_state.as_ref().unwrap().max_seq;
    let mut drafter = new_dspark_committed_drafter(Box::new(CopyOnlyBody::new(max_seq)), max_seq);
    if lane_on {
        let lane = CopyLane::new((5, 1, 63), COPY_LANE_WINDOW_ROWS).expect("lane");
        drafter = drafter.with_copy_lane(lane).expect("lane on the body");
    }
    let mut target = InklingSpecTarget::new(BundleTapForward::new(Box::new(b)));
    drafter.configure_request(SpecRequestConfig::default());
    let never = || false;
    let first = match drafter
        .mtp_prefill(gpu, &mut target, prompt, prompt, 0, false, &never)
        .expect("prefill")
    {
        PrefillOutcome::Ready { first_token } => first_token,
        PrefillOutcome::Aborted => unreachable!(),
    };
    let mut emitted = vec![first];
    let mut position = prompt.len();
    while emitted.len() < gen {
        let seed = *emitted.last().unwrap();
        let w = drafter
            .mtp_step(
                gpu,
                &mut target,
                position,
                seed,
                &emitted,
                COPY_LANE_WINDOW_ROWS - 1,
                EOS,
                None,
            )
            .expect("window");
        position += w.committed.len();
        emitted.extend_from_slice(&w.committed);
    }
    emitted.truncate(gen);
    let stats = drafter.request_stats();
    (emitted, stats, leave(target))
}

/// The route: the same greedy request with the copy lane off (every window one
/// target row: the shipped route) and on (copy windows through the exact
/// batched window) must emit the same ids. The prompt is the model's own
/// continuation fed back after the passage, so it tends to repeat it: copy
/// candidates are often right and sometimes wrong.
#[test]
#[ignore = "needs a GPU and INKLING2_MQ4"]
fn copy_only_route_greedy_stream_is_the_lane_off_stream() {
    let mut gpu = Gpu::init().expect("gpu init");
    println!("[copy-route] arch={}", gpu.arch);
    let mut b = load(&mut gpu, MAX_SEQ);
    attach_copy_window(&mut b, &mut gpu, false).expect("attach window");
    let passage = tokens(48);
    let mut seed_prompt: Vec<u32> = Vec::new();
    for _ in 0..3 {
        seed_prompt.extend_from_slice(&passage);
    }
    let gen = 120usize;
    let (g, _, nb) = route_run(&mut gpu, b, &seed_prompt, gen, false);
    b = nb;
    // Feed the model's own text back so it is inclined to repeat it.
    let mut prompt = seed_prompt.clone();
    prompt.extend_from_slice(&g);
    prompt.extend_from_slice(&g[..12]);

    let (want, off_stats, nb) = route_run(&mut gpu, b, &prompt, gen, false);
    b = nb;
    let (got, stats, nb) = route_run(&mut gpu, b, &prompt, gen, true);
    drop(nb);
    println!(
        "[copy-route] {} tokens: lane off: copy windows {} ar windows {}; lane on: copy windows {} proposed {} accepted {} ar windows {}",
        got.len(),
        off_stats.ngram_mod_windows,
        off_stats.ar_windows,
        stats.ngram_mod_windows,
        stats.ngram_mod_drafts,
        stats.ngram_mod_accepted,
        stats.ar_windows
    );
    assert_eq!(
        got, want,
        "the copy-armed stream must be the lane-off stream"
    );
    assert!(stats.ngram_mod_windows > 0, "no copy window ran");
    assert!(stats.ngram_mod_accepted > 0, "no candidate was accepted");
    assert!(
        stats.ngram_mod_drafts > stats.ngram_mod_accepted,
        "no candidate was rejected: the rewind is unexercised"
    );
    assert_eq!(stats.mtp_windows, 0, "a copy-only route never drafts");
}
