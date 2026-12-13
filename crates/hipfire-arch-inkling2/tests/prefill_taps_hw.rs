// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! DSpark tap capture on the shipped prefill and eager one-row decode
//! (`forward_prefill_gpu_taps`, `forward_decode_gpu_taps`) on the typed-XTS
//! artifact, on gfx1201, gfx1100 or gfx1151 (each card against itself).
//!
//! * `taps_leave_logits_and_state_bit_equal`: the same prompt prefilled
//!   untapped and tapped (same chunk partition, `[0, P)` then a second call
//!   with no logits), then three eager decode steps untapped and tapped. After
//!   every call the logits (`to_bits`), every visit's write-slot K/V rows,
//!   conv history, position tags, caps, `seq_pos` and a hash of every other
//!   live K/V row are compared byte for byte.
//! * `taps_match_the_harness_definition`: the captured rows against the
//!   `mtp` harness definition (`inkling_mtp::gpu_worker`): slots 0..3 are the
//!   stream entering visits 5, 23, 41 (`visit_out[visit - 1]` of the same
//!   blocked call's trace, bit equal), slot 3 is the output-query mix of the
//!   AttnRes blocks and the final RMSNorm, recomputed on the CPU from the
//!   trace (tolerance: CPU against device arithmetic). Also the decode rows.
//! * `untapped_calls_take_no_tap_work`: memory-effect counters of the untapped
//!   prefill and decode calls against the tapped ones (printed; the tapped
//!   call adds copies and launches, the untapped call is the identical code
//!   path with `taps = None`).
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 \
//!   cargo test --release -p hipfire-arch-inkling2 --test prefill_taps_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact <name>
//! ```

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hip_bridge::memory_effects;
use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::dspark_body::{TAP_ROW, TAP_VISITS};
use hipfire_arch_inkling2::{
    forward_decode_gpu, forward_decode_gpu_taps, forward_prefill_gpu, forward_prefill_gpu_taps,
    forward_prefill_gpu_with, prefill_chunk_rows, PrefillLogits, PrefillMode, PrefillRoutes,
};
use oracle::{compare_post, load, post_state, reset, tokens, witness};
use rdna_compute::{DType, Gpu, GpuTensor};

const PROMPT: usize = 1100;
const DECODE: usize = 3;
/// First prefill call's rows (the second call starts mid-sequence).
const SPLIT: usize = 700;

fn env_n(k: &str, d: usize) -> usize {
    std::env::var(k).ok().map_or(d, |v| v.parse().expect(k))
}

/// Prompt rows (`INKLING2_TAPS_PROMPT`; exceed the block rows to cross a chunk boundary).
fn prompt() -> usize {
    env_n("INKLING2_TAPS_PROMPT", PROMPT)
}

/// First prefill call's rows (`INKLING2_TAPS_SPLIT`).
fn split() -> usize {
    env_n("INKLING2_TAPS_SPLIT", SPLIT)
}

fn max_seq() -> usize {
    prompt() + 64
}

fn taps_buf(gpu: &mut Gpu, rows: usize) -> GpuTensor {
    gpu.alloc_tensor(&[rows * TAP_ROW], DType::F32)
        .expect("taps alloc")
}

fn routes(b: &Inkling2Bundle) -> PrefillRoutes {
    b.gpu_state.as_ref().unwrap().prefill_routes
}

/// Labelled post-states, the prefill taps and the per-step decode taps of one arm.
type ArmOut = (Vec<(String, oracle::Post, String)>, Vec<f32>, Vec<Vec<f32>>);

/// One arm: prefill in two calls, then `DECODE` eager steps; a labelled
/// post-state after every call. `tapped` captures the taps and returns them.
fn run_arm(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32], tapped: bool) -> ArmOut {
    reset(b, gpu);
    let mut out = Vec::new();
    let mut pre_taps = Vec::new();
    let mut dec_taps = Vec::new();
    let t = tapped.then(|| taps_buf(gpu, prompt()));
    // Call 1: no logits, rows [0, SPLIT).
    {
        let ids = &toks[..split()];
        match &t {
            Some(t) => forward_prefill_gpu_taps(b, gpu, ids, 0, PrefillLogits::None, t),
            None => forward_prefill_gpu(b, gpu, ids, 0, PrefillLogits::None),
        }
        .expect("prefill 1");
        out.push((
            "prefill[0,SPLIT)".to_string(),
            post_state(b, gpu, split() - 1, Vec::new()),
            witness(b, gpu, split() - 1),
        ));
    }
    // Call 2: last-row logits, rows [SPLIT, prompt()). The taps buffer view is the
    // call's own rows.
    {
        let ids = &toks[split()..prompt()];
        let mut logits = Vec::new();
        match &t {
            Some(t) => {
                let t2 = GpuTensor {
                    buf: t
                        .buf
                        .byte_view(split() * TAP_ROW * 4, ids.len() * TAP_ROW * 4),
                    shape: vec![ids.len() * TAP_ROW],
                    dtype: DType::F32,
                };
                forward_prefill_gpu_taps(
                    b,
                    gpu,
                    ids,
                    split(),
                    PrefillLogits::Last(&mut logits),
                    &t2,
                )
            }
            None => forward_prefill_gpu(b, gpu, ids, split(), PrefillLogits::Last(&mut logits)),
        }
        .expect("prefill 2");
        out.push((
            "prefill[SPLIT,P)".to_string(),
            post_state(b, gpu, prompt() - 1, logits),
            witness(b, gpu, prompt() - 1),
        ));
    }
    if let Some(t) = t {
        pre_taps = gpu.download_f32(&t).expect("taps download");
        gpu.free_tensor(t).ok();
    }
    for i in 0..DECODE {
        let pos = prompt() + i;
        let tok = toks[pos];
        let logits = if tapped {
            let t1 = taps_buf(gpu, 1);
            let l = forward_decode_gpu_taps(b, gpu, tok, pos, &t1).expect("decode taps");
            dec_taps.push(gpu.download_f32(&t1).expect("decode taps download"));
            gpu.free_tensor(t1).ok();
            l
        } else {
            forward_decode_gpu(b, gpu, tok, pos).expect("decode")
        };
        out.push((
            format!("decode@{pos}"),
            post_state(b, gpu, pos, logits),
            witness(b, gpu, pos),
        ));
    }
    (out, pre_taps, dec_taps)
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn taps_leave_logits_and_state_bit_equal() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, max_seq());
    let toks = tokens(prompt() + DECODE);
    println!(
        "arch {} block rows {} routes {:?}",
        gpu.arch,
        prefill_chunk_rows(&b, &gpu),
        routes(&b)
    );
    let (plain, _, _) = run_arm(&mut b, &mut gpu, &toks, false);
    let (tapped, taps, dec) = run_arm(&mut b, &mut gpu, &toks, true);
    assert_eq!(plain.len(), tapped.len());
    let mut fails = Vec::new();
    for ((la, pa, wa), (_, pb, wb)) in plain.iter().zip(&tapped) {
        let d = compare_post(pa, pb);
        let w = (wa != wb).then(|| "live K/V witness differs".to_string());
        println!("{la}: state {}", d.as_deref().unwrap_or("bit equal"));
        if let Some(d) = d.or(w) {
            fails.push(format!("{la}: {d}"));
        }
    }
    assert!(taps.iter().all(|v| v.is_finite()), "prefill taps finite");
    assert!(
        dec.iter().flatten().all(|v| v.is_finite()),
        "decode taps finite"
    );
    assert!(
        taps.iter().any(|&v| v != 0.0),
        "prefill taps were never written"
    );
    assert!(fails.is_empty(), "taps changed the call: {fails:?}");
}

fn rmsnorm(x: &[f32]) -> Vec<f32> {
    let m = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (m + 1e-6).sqrt();
    x.iter().map(|v| v * s).collect()
}

fn cos_rel(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut d, mut na, mut nb, mut e) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        d += x * y;
        na += x * x;
        nb += y * y;
        e += (x - y) * (x - y);
    }
    (d / (na.sqrt() * nb.sqrt()), (e / nb).sqrt())
}

/// The harness's final tap over a trace: AttnRes blocks, output-query mix,
/// final RMSNorm with the norm gain (`inkling_mtp::gpu_worker`).
fn harness_final(
    b: &Inkling2Bundle,
    gpu: &Gpu,
    trace: &[Vec<f32>],
    row: usize,
    tok_x: &[f32],
) -> Vec<f32> {
    let cfg = &b.config;
    let lc = &cfg.loop_cfg;
    let e = cfg.n_embd;
    let gw = b.gpu_weights.as_ref().unwrap();
    let out_q = gpu.download_f32(&gw.output_query).unwrap();
    let norm = gpu.download_f32(&gw.norm).unwrap();
    let row_of = |v: usize| trace[v][row * e..(row + 1) * e].to_vec();
    let input = |v: usize| -> Vec<f32> {
        let core = lc.core_end - lc.core_start;
        let pass_start = v >= lc.core_start
            && v < lc.core_start + lc.num_passes * core
            && (v - lc.core_start).is_multiple_of(core);
        if v == 0 {
            tok_x.to_vec()
        } else if pass_start {
            row_of(lc.core_start - 1)
        } else {
            row_of(v - 1)
        }
    };
    let mut blocks: Vec<Vec<f32>> = Vec::new();
    let mut prelude_blocks = Vec::new();
    for v in 0..lc.n_slot() {
        let phys = lc.layer_phys(v);
        if v == lc.core_start {
            prelude_blocks = blocks.clone();
        }
        if v >= lc.core_start
            && v < lc.core_start + lc.num_passes * (lc.core_end - lc.core_start)
            && (v - lc.core_start).is_multiple_of(lc.core_end - lc.core_start)
        {
            blocks = prelude_blocks.clone();
        }
        if phys.is_multiple_of(cfg.attn_res_block) {
            blocks.push(input(v));
        }
    }
    let x = hipfire_arch_inkling2::oracle::mix(&blocks, &row_of(lc.n_slot() - 1), &out_q, e, 1);
    rmsnorm(&x).iter().zip(&norm).map(|(v, g)| v * g).collect()
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn taps_match_the_harness_definition() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, max_seq());
    let toks = tokens(prompt() + DECODE);
    let e = b.config.n_embd;
    assert_eq!(TAP_VISITS, [5, 23, 41, 48]);
    assert_eq!(TAP_ROW, 4 * e);
    let block_rows = prefill_chunk_rows(&b, &gpu);
    let r = routes(&b);

    // The call under test.
    reset(&mut b, &mut gpu);
    let t = taps_buf(&mut gpu, prompt());
    forward_prefill_gpu_taps(
        &mut b,
        &mut gpu,
        &toks[..prompt()],
        0,
        PrefillLogits::None,
        &t,
    )
    .expect("tapped prefill");
    let taps = gpu.download_f32(&t).expect("taps");

    // The same blocked call with the per-visit trace (rows in call order).
    reset(&mut b, &mut gpu);
    let mut trace = Vec::new();
    forward_prefill_gpu_with(
        &mut b,
        &mut gpu,
        &toks[..prompt()],
        0,
        PrefillLogits::None,
        PrefillMode::BLOCKED,
        r,
        block_rows,
        Some(&mut trace),
    )
    .expect("traced prefill");
    for (s, &v) in TAP_VISITS[..3].iter().enumerate() {
        let input = &trace[v - 1];
        for row in 0..prompt() {
            let got = &taps[row * TAP_ROW + s * e..row * TAP_ROW + (s + 1) * e];
            let want = &input[row * e..(row + 1) * e];
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "slot {s} (visit {v}) row {row} differs from the trace"
            );
        }
    }
    println!(
        "slots 0..3: {} rows bit equal to the trace's streams entering visits 5/23/41",
        prompt()
    );
    // Final tap: the harness formula, rows across block boundaries and the tail.
    let gw = b.gpu_weights.as_ref().unwrap();
    let mut worst = (1f64, 0f64);
    for row in [
        0,
        1,
        block_rows - 1,
        block_rows,
        699,
        700,
        1023,
        prompt() - 1,
    ]
    .into_iter()
    .filter(|&r| r < prompt())
    {
        let tok_row = gw.embed_packed.row_f32(toks[row]).expect("embed row");
        let embed_norm = gpu.download_f32(&gw.embed_norm).unwrap();
        let tok_x: Vec<f32> = rmsnorm(&tok_row)
            .iter()
            .zip(&embed_norm)
            .map(|(v, g)| v * g)
            .collect();
        let want = harness_final(&b, &gpu, &trace, row, &tok_x);
        let got = &taps[row * TAP_ROW + 3 * e..(row + 1) * TAP_ROW];
        let (c, rel) = cos_rel(got, &want);
        println!("final tap row {row}: cos {c:.7} rel_l2 {rel:.2e}");
        worst = (worst.0.min(c), worst.1.max(rel));
    }
    assert!(
        worst.0 > 0.9999 && worst.1 < 5e-3,
        "final tap off the harness formula: cos {} rel {}",
        worst.0,
        worst.1
    );

    // Decode rows: the eager one-row steps' taps. Two identical sequences over
    // one prefill: the tapped steps, then the same steps traced (one-row
    // blocked call), so both see the same history.
    let history = |b: &mut Inkling2Bundle, gpu: &mut Gpu| {
        reset(b, gpu);
        forward_prefill_gpu(b, gpu, &toks[..prompt()], 0, PrefillLogits::None).expect("history");
    };
    history(&mut b, &mut gpu);
    let mut got = Vec::new();
    for i in 0..DECODE {
        let t1 = taps_buf(&mut gpu, 1);
        forward_decode_gpu_taps(&mut b, &mut gpu, toks[prompt() + i], prompt() + i, &t1)
            .expect("decode taps");
        got.push(gpu.download_f32(&t1).unwrap());
        gpu.free_tensor(t1).ok();
    }
    history(&mut b, &mut gpu);
    for (i, got) in got.iter().enumerate() {
        let pos = prompt() + i;
        let mut tr1 = Vec::new();
        forward_prefill_gpu_with(
            &mut b,
            &mut gpu,
            &toks[pos..pos + 1],
            pos,
            PrefillLogits::None,
            PrefillMode::BLOCKED,
            r,
            block_rows,
            Some(&mut tr1),
        )
        .expect("traced step");
        for (s, &v) in TAP_VISITS[..3].iter().enumerate() {
            assert!(
                got[s * e..(s + 1) * e]
                    .iter()
                    .zip(&tr1[v - 1])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "decode@{pos} slot {s} differs from the traced step"
            );
        }
        let gw = b.gpu_weights.as_ref().unwrap();
        let tok_row = gw.embed_packed.row_f32(toks[pos]).unwrap();
        let en = gpu.download_f32(&gw.embed_norm).unwrap();
        let tok_x: Vec<f32> = rmsnorm(&tok_row)
            .iter()
            .zip(&en)
            .map(|(v, g)| v * g)
            .collect();
        let want = harness_final(&b, &gpu, &tr1, 0, &tok_x);
        let (c, rel) = cos_rel(&got[3 * e..], &want);
        println!("decode@{pos}: slots 0..3 bit equal; final tap cos {c:.7} rel_l2 {rel:.2e}");
        assert!(c > 0.9999 && rel < 5e-3, "decode@{pos} final tap off");
    }
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + gfx1201/gfx1100/gfx1151"]
fn untapped_calls_take_no_tap_work() {
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, max_seq());
    let toks = tokens(prompt() + 2);
    let eff = |gpu: &mut Gpu, b: &mut Inkling2Bundle, tapped: bool, ids: &[u32], pos: usize| {
        let t = tapped.then(|| taps_buf(gpu, ids.len()));
        let before = memory_effects::snapshot();
        match &t {
            Some(t) => forward_prefill_gpu_taps(b, gpu, ids, pos, PrefillLogits::None, t),
            None => forward_prefill_gpu(b, gpu, ids, pos, PrefillLogits::None),
        }
        .expect("call");
        let fx = memory_effects::snapshot().since(before);
        if let Some(t) = t {
            gpu.free_tensor(t).ok();
        }
        fx
    };
    for (name, ids_n) in [("prefill", prompt()), ("decode", 1)] {
        let base = if name == "decode" { prompt() } else { 0 };
        reset(&mut b, &mut gpu);
        if base > 0 {
            forward_prefill_gpu(&mut b, &mut gpu, &toks[..base], 0, PrefillLogits::None).unwrap();
        }
        let u1 = eff(&mut gpu, &mut b, false, &toks[base..base + ids_n], base);
        reset(&mut b, &mut gpu);
        if base > 0 {
            forward_prefill_gpu(&mut b, &mut gpu, &toks[..base], 0, PrefillLogits::None).unwrap();
        }
        let u2 = eff(&mut gpu, &mut b, false, &toks[base..base + ids_n], base);
        reset(&mut b, &mut gpu);
        if base > 0 {
            forward_prefill_gpu(&mut b, &mut gpu, &toks[..base], 0, PrefillLogits::None).unwrap();
        }
        let tp = eff(&mut gpu, &mut b, true, &toks[base..base + ids_n], base);
        println!("{name}: untapped {u1:?} / {u2:?}; tapped {tp:?}");
        assert_eq!(u1.launches, u2.launches, "{name}: untapped launches stable");
        assert_eq!(u1.dtod, u2.dtod, "{name}: untapped dtod stable");
        assert!(
            tp.launches > u1.launches || tp.dtod > u1.dtod,
            "{name}: the tapped call must add the tap work"
        );
    }
}
