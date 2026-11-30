// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4a: full-state oracle of the gfx1151 mix/norm/rotate PM family bound into the eager decode body
//! (`HIPFIRE_INKLING2_MIX_PM=1`, `--features lab`), against the same body with the binding suspended (hipcc).
//!
//! F16 KV, paired restore: every compared step starts the four arms from the **same** pre-step state
//! (`decode_step_hw`'s save/restore of conv histories, write-slot K/V rows, tags, caps and cursor):
//! stock body hipcc, restore, frozen body hipcc, restore, stock body PM, restore, frozen body PM. Scratch is
//! poisoned with the same pattern before the two arms of a body. Compared bit for bit between hipcc and PM of a
//! body: full logits, the write slot of every visit's 16 K/V planes, every conv history, ring tags, caps and
//! cursor, a SHA-256 of every WHOLE K/V plane (rows past the live window, i.e. the untouched guards, included),
//! the whole decode arena slab (every raw/normed/rotated intermediate and every bank), the FA2 partial scratch,
//! and the per-occurrence LEDGER: one row per mix seam call (shape, row count, width, disposition) with a
//! digest of every output buffer of that call. The PM arms must show every occurrence bound to PM (the census
//! printed per step), the hipcc arms every occurrence suspended; counts must agree between arms.
//!
//! Q8 KV: planes are packed rows, so the arms run as two sequences over one reset+prefill (hipcc pass, then PM
//! pass) with per-step full-state digests.
//!
//! Positions 1023/1024/1025 (cap 2053), 8191/8192/8193 (cap 8200), caps 2053 and 4100, the over-cap refusal.
//! Planted controls: one corrupted output word of the k-th PM occurrence must be reported.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini.mq4-xts HIPFIRE_GRAPH=0 HIPFIRE_INKLING2_MIX_PM=1 \
//!   cargo test --release --features lab -p hipfire-arch-inkling2 --test mix_pm_state_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact <name>
//! ```
#![cfg(feature = "lab")]

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_frozen, forward_decode_gpu, plan_decode_step,
    Inkling2KvCodec,
};
use oracle::{
    compare_post, load, load_kv, poison, post_state, prefill, reset, restore, save_pre, sha,
    tokens, witness,
};
use rdna_compute::inkling2_mix_pm::MixPmLedgerRow;
use rdna_compute::Gpu;

/// Mix seam occurrences of one decode step (I0 fixtures: 169 launches per token, 23 cells).
const OCCURRENCES_PER_STEP: usize = 169;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Body {
    Stock,
    Frozen,
}

/// Everything compared between two arms (hashes for the large parts).
struct Full {
    logits: Vec<f32>,
    conv: Vec<String>,
    tags: Vec<Vec<u32>>,
    caps: Vec<usize>,
    seq_pos: usize,
    planes: Vec<String>,
    arena: String,
    fa2: (String, String),
    ledger: Vec<MixPmLedgerRow>,
}

fn full_state(
    b: &Inkling2Bundle,
    gpu: &Gpu,
    logits: Vec<f32>,
    ledger: Vec<MixPmLedgerRow>,
) -> Full {
    let gs = b.gpu_state.as_ref().unwrap();
    let h = |t: &rdna_compute::GpuTensor| sha(&gpu.download_raw_bytes(t).expect("download"));
    let mut planes = Vec::new();
    for v in 0..gs.k_cache.len() {
        for t in gs.k_cache[v].iter().chain(gs.v_cache[v].iter()) {
            planes.push(h(t));
        }
    }
    Full {
        logits,
        conv: gs.conv.iter().map(h).collect(),
        tags: gs.visit_pos_tags.clone(),
        caps: gs.visit_cap.clone(),
        seq_pos: gs.seq_pos,
        planes,
        arena: gs
            .decode_arena
            .as_ref()
            .map_or(String::new(), |a| h(a.slab())),
        fa2: (h(&gs.fa2_lse), h(&gs.fa2_oacc)),
        ledger,
    }
}

/// First differing site of `want` (hipcc) vs `got` (PM), logits first.
fn compare_full(want: &Full, got: &Full, deep: bool) -> Option<String> {
    if want.logits.len() != got.logits.len() {
        return Some(format!(
            "logits length {} vs {}",
            want.logits.len(),
            got.logits.len()
        ));
    }
    if let Some(i) = want
        .logits
        .iter()
        .zip(&got.logits)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Some(format!(
            "logits[{i}]: hipcc {:#010x} vs pm {:#010x}",
            want.logits[i].to_bits(),
            got.logits[i].to_bits()
        ));
    }
    if want.ledger.len() != got.ledger.len() {
        return Some(format!(
            "ledger length {} vs {} occurrences",
            want.ledger.len(),
            got.ledger.len()
        ));
    }
    for (i, (a, b)) in want.ledger.iter().zip(&got.ledger).enumerate() {
        if (a.mode, &a.code, a.rows, a.n) != (b.mode, &b.code, b.rows, b.n) {
            return Some(format!(
                "occurrence {i}: call differs ({} {} vs {} {})",
                a.mode, a.code, b.mode, b.code
            ));
        }
        if a.digest != b.digest {
            return Some(format!(
                "occurrence {i} ({} {} rows {} n {}): output digest hipcc {:?} vs pm {:?}",
                a.mode, a.code, a.rows, a.n, a.digest, b.digest
            ));
        }
    }
    if want.seq_pos != got.seq_pos {
        return Some(format!("seq_pos {} vs {}", want.seq_pos, got.seq_pos));
    }
    if want.caps != got.caps {
        return Some(format!("visit_cap {:?} vs {:?}", want.caps, got.caps));
    }
    if let Some(v) = (0..want.tags.len()).find(|&v| want.tags[v] != got.tags[v]) {
        return Some(format!("visit {v} ring tags differ"));
    }
    if let Some(v) = (0..want.conv.len()).find(|&v| want.conv[v] != got.conv[v]) {
        return Some(format!("visit {v} conv history differs"));
    }
    if deep {
        if let Some(p) = (0..want.planes.len()).find(|&p| want.planes[p] != got.planes[p]) {
            return Some(format!(
                "visit {} {} plane {} (whole plane, incl. untouched rows) differs",
                p / 16,
                if p % 16 < 8 { "K" } else { "V" },
                p % 8
            ));
        }
        if want.arena != got.arena {
            return Some("decode arena slab (intermediates / banks) differs".into());
        }
        if want.fa2 != got.fa2 {
            return Some("FA2 partial scratch differs".into());
        }
    }
    None
}

fn run_arm(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    body: Body,
    tok: u32,
    pos: usize,
    suspended: bool,
    salt: u32,
    plant: Option<usize>,
) -> Full {
    gpu.lab_inkling2_mix_pm_suspend(suspended).expect("suspend");
    poison(b, gpu, salt);
    gpu.lab_inkling2_mix_pm_ledger_start(true, plant)
        .expect("ledger");
    let logits = match body {
        Body::Stock => forward_decode_gpu(b, gpu, tok, pos).expect("stock decode"),
        Body::Frozen => {
            let mut l = Vec::new();
            forward_decode_frozen(b, gpu, tok, pos, &mut l).expect("frozen decode");
            l
        }
    };
    let ledger = gpu.lab_inkling2_mix_pm_ledger_take();
    gpu.lab_inkling2_mix_pm_suspend(false).expect("unsuspend");
    full_state(b, gpu, logits, ledger)
}

/// The census of a PM arm: every occurrence is bound to a PM object (or explicitly hipcc with its reason), and
/// the hipcc arm's are all the suspended disposition. Returns `(pm, hipcc)` counts and a per-shape table.
fn census(ledger: &[MixPmLedgerRow], pm_arm: bool) -> (usize, usize, Vec<(String, usize)>) {
    let mut shapes: std::collections::BTreeMap<String, usize> = Default::default();
    let (mut pm, mut hip) = (0, 0);
    for r in ledger {
        if r.disposition.starts_with("pm:inkling2_fz_mix_norm_rot_") {
            pm += 1;
            *shapes.entry(format!("{}:{}", r.mode, r.code)).or_default() += 1;
        } else {
            assert!(
                r.disposition.starts_with("hipcc:"),
                "occurrence is neither bound nor explicitly hipcc: {}",
                r.disposition
            );
            hip += 1;
            if !pm_arm {
                assert_eq!(r.disposition, "hipcc:lab_suspended");
            }
        }
        assert_eq!(
            (r.rows, r.n),
            (1, 2304),
            "a decode occurrence is one row of 2304: {r:?}"
        );
    }
    (pm, hip, shapes.into_iter().collect())
}

struct Opts {
    deep: bool,
    witness: bool,
    plant: Option<usize>,
}

/// One paired step; leaves the state post-step. Returns, per body, the PM-arm census `(pm, hipcc, per-shape)`.
fn lockstep(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    tok: u32,
    pos: usize,
    o: &Opts,
    salt: &mut u32,
) -> Result<Vec<(Body, usize, usize, Vec<(String, usize)>)>, String> {
    *salt += 2;
    let (s1, s2) = (*salt, *salt + 1);
    ensure_decode_arena(gpu, b).expect("arena");
    let pre = save_pre(b, gpu, pos);
    let w_pre = o.witness.then(|| witness(b, gpu, pos));
    let mut out = Vec::new();
    for body in [Body::Stock, Body::Frozen] {
        let salt = if body == Body::Stock { s1 } else { s2 };
        restore(b, gpu, &pre);
        let hip = run_arm(b, gpu, body, tok, pos, true, salt, None);
        let hip_post = post_state(b, gpu, pos, hip.logits.clone());
        let w_h = o.witness.then(|| witness(b, gpu, pos));
        restore(b, gpu, &pre);
        let pmf = run_arm(b, gpu, body, tok, pos, false, salt, o.plant);
        let pm_post = post_state(b, gpu, pos, pmf.logits.clone());
        let w_p = o.witness.then(|| witness(b, gpu, pos));
        // The census first: a vacuous comparison (nothing bound) must not pass.
        let (hp, hh, _) = census(&hip.ledger, false);
        let (pp, ph, shapes) = census(&pmf.ledger, true);
        if hp != 0 || pp + ph != hh + hp {
            return Err(format!(
                "pos {pos} {body:?}: census pm {pp} hipcc {ph} vs reference hipcc {hh}"
            ));
        }
        if o.plant.is_none() && (ph != 0 || pp != OCCURRENCES_PER_STEP) {
            return Err(format!(
                "pos {pos} {body:?}: {pp} PM + {ph} hipcc occurrences, wanted {OCCURRENCES_PER_STEP} PM"
            ));
        }
        if let Some(d) = compare_full(&hip, &pmf, o.deep) {
            return Err(format!(
                "MISMATCH pos {pos} {body:?}: first differing site: {d}"
            ));
        }
        // The shared comparator too: logits, write-slot rows of all 16 planes of every visit, conv, tags, caps, cursor.
        if let Some(d) = compare_post(&hip_post, &pm_post) {
            return Err(format!(
                "MISMATCH pos {pos} {body:?} (shared post-state): {d}"
            ));
        }
        if o.witness {
            let (wp, wh, wpm) = (w_pre.clone().unwrap(), w_h.unwrap(), w_p.unwrap());
            if wh != wp || wpm != wp {
                return Err(format!(
                    "pos {pos} {body:?}: a non-write-slot KV row changed (hipcc {} / pm {})",
                    wh != wp,
                    wpm != wp
                ));
            }
        }
        out.push((body, pp, ph, shapes));
    }
    Ok(out)
}

fn bound_gpu() -> Gpu {
    // The load (`upload`) reads HIPFIRE_INKLING2_MIX_PM once and binds; every test asserts it did.
    let gpu = Gpu::init().expect("gpu");
    assert_eq!(gpu.arch, "gfx1151", "the PM family is exact gfx1151");
    gpu
}

fn deep_at(p: usize, max_seq: usize) -> bool {
    p % 16 == 0
        || matches!(p, 1 | 2 | 127 | 128 | 129 | 191 | 192 | 193 | 1022..=1026 | 2046..=2052 | 4094..=4099 | 8184..=8199)
        || p + 12 > max_seq
}

fn wit_at(p: usize) -> bool {
    matches!(
        p,
        1023 | 1024 | 1025 | 2047 | 2048 | 4095 | 4096 | 8191 | 8192 | 8193
    )
}

fn refusals(b: &mut Inkling2Bundle, gpu: &mut Gpu, tok: u32, last_legal: usize) {
    let gs = b.gpu_state.as_ref().unwrap();
    assert_eq!(gs.seq_pos, last_legal + 1);
    let before = (gs.seq_pos, gs.visit_cap.clone(), gs.visit_pos_tags.clone());
    let e = plan_decode_step(b, gpu, last_legal + 1).expect_err("next position past the cap");
    eprintln!("  refused pos {} (cap): {e}", last_legal + 1);
    // The stock body refuses too, with the binding active and suspended, leaving state untouched.
    for suspended in [true, false] {
        gpu.lab_inkling2_mix_pm_suspend(suspended).unwrap();
        let r = forward_decode_gpu(b, gpu, tok, last_legal + 1);
        eprintln!(
            "  stock body at pos {} (suspended={suspended}): {:?}",
            last_legal + 1,
            r.as_ref().map(|_| "ran").map_err(|e| e.clone())
        );
        assert!(
            r.is_err(),
            "past-cap stock decode must refuse (suspended={suspended})"
        );
    }
    gpu.lab_inkling2_mix_pm_suspend(false).unwrap();
    let gs = b.gpu_state.as_ref().unwrap();
    assert_eq!(
        (gs.seq_pos, &gs.visit_cap, &gs.visit_pos_tags),
        (before.0, &before.1, &before.2),
        "a refusal changed the state"
    );
}

fn run_matrix(max_seq: usize, segments: &[(usize, usize)], name: &str) {
    let mut gpu = bound_gpu();
    let mut b = load(&mut gpu, max_seq);
    assert!(
        gpu.inkling2_mix_pm_bound(),
        "run with HIPFIRE_INKLING2_MIX_PM=1 (the load binds the family)"
    );
    let digests = gpu.inkling2_mix_pm_digests();
    eprintln!(
        "{name}: bound objects {}",
        digests
            .iter()
            .map(|d| format!("{}={}", d.0, &d.1[..12]))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let toks = tokens(max_seq + 16);
    let mut salt = 0u32;
    let (mut steps, mut deep_steps, mut occ) = (0usize, 0usize, 0usize);
    let mut shape_census: std::collections::BTreeMap<String, usize> = Default::default();
    for &(s, e) in segments {
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..s]);
        eprintln!("segment {s}..={e}");
        for pos in s..=e {
            let o = Opts {
                deep: deep_at(pos, max_seq) || pos == s,
                witness: wit_at(pos) || pos == s,
                plant: None,
            };
            let rows = lockstep(&mut b, &mut gpu, toks[pos], pos, &o, &mut salt)
                .unwrap_or_else(|e| panic!("{e}"));
            steps += 1;
            deep_steps += o.deep as usize;
            for (body, pp, _, shapes) in rows {
                occ += pp;
                if body == Body::Frozen && pos == s {
                    for (k, v) in shapes {
                        *shape_census.entry(k).or_default() += v;
                    }
                }
            }
            eprintln!("  pos {pos:5} bitwise-equal stock+frozen, {OCCURRENCES_PER_STEP} occurrences x2 bodies{}{}", if o.deep { " full-state" } else { "" }, if o.witness { " witness" } else { "" });
        }
        if e + 1 == max_seq {
            refusals(&mut b, &mut gpu, toks[e + 1], e);
        }
    }
    let st = gpu.inkling2_mix_pm_stats().unwrap();
    eprintln!("{name}: ALL BITWISE-EQUAL: {steps} paired steps ({deep_steps} full-state), {occ} PM occurrences compared; PM launches {} hipcc-at-bound-seam {} (reasons {:?}); first-step per-shape census (frozen body): {shape_census:?}", st.pm_total(), st.hipcc_total(), st.hipcc);
}

#[test]
#[ignore = "needs the typed-XTS artifact on exact gfx1151, HIPFIRE_INKLING2_MIX_PM=1"]
fn mix_pm_vs_hipcc_clipped_2053() {
    run_matrix(
        2053,
        &[(0, 16), (120, 135), (186, 198), (1018, 1030), (2044, 2052)],
        "clipped2053",
    );
}

#[test]
#[ignore = "needs the typed-XTS artifact on exact gfx1151, HIPFIRE_INKLING2_MIX_PM=1"]
fn mix_pm_vs_hipcc_cap_4100() {
    run_matrix(4100, &[(4090, 4099)], "cap4100");
}

#[test]
#[ignore = "needs the typed-XTS artifact on exact gfx1151, HIPFIRE_INKLING2_MIX_PM=1"]
fn mix_pm_vs_hipcc_across_tau_floor_8200() {
    run_matrix(8200, &[(8184, 8199)], "cap8200");
}

/// Planted controls: one corrupted output word of the k-th PM occurrence must be reported (at the first
/// occurrence whose digest differs, and usually in the logits too).
#[test]
#[ignore = "needs the typed-XTS artifact on exact gfx1151, HIPFIRE_INKLING2_MIX_PM=1"]
fn planted_mix_output_word_is_caught() {
    let mut gpu = bound_gpu();
    let mut b = load(&mut gpu, 2053);
    assert!(gpu.inkling2_mix_pm_bound());
    let toks = tokens(2069);
    let mut salt = 0u32;
    let mut logits_hit = 0;
    for (pos, plant) in [(1024usize, 0usize), (1024, 84), (1024, 168), (40, 5)] {
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..pos]);
        let o = Opts {
            deep: true,
            witness: false,
            plant: Some(plant),
        };
        let e = lockstep(&mut b, &mut gpu, toks[pos], pos, &o, &mut salt)
            .expect_err("a planted corrupted mix output word must be caught");
        assert!(e.contains("MISMATCH"), "{e}");
        let at_logits = e.contains("logits[");
        logits_hit += at_logits as usize;
        eprintln!("planted word in PM occurrence {plant} at pos {pos}: caught -> {e}");
    }
    eprintln!("planted controls: 4/4 caught ({logits_hit} already visible in the logits, the rest by the occurrence digests)");
    // And the control is clean without a plant at the same positions (no false positive).
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..1024]);
    let o = Opts {
        deep: true,
        witness: true,
        plant: None,
    };
    lockstep(&mut b, &mut gpu, toks[1024], 1024, &o, &mut salt).unwrap_or_else(|e| panic!("{e}"));
}

/// Q8 KV codec: two sequences over one prefill (hipcc, then PM) with per-step full-state digests.
fn q8_sequences(max_seq: usize, segments: &[(usize, usize)], body: Body) {
    let mut gpu = bound_gpu();
    let mut b = load_kv(&mut gpu, max_seq, Inkling2KvCodec::Q8);
    assert!(
        gpu.inkling2_mix_pm_bound(),
        "run with HIPFIRE_INKLING2_MIX_PM=1"
    );
    let toks = tokens(max_seq + 16);
    let mut salt = 0u32;
    let mut steps = 0;
    for &(s, e) in segments {
        let mut passes: Vec<Vec<Full>> = Vec::new();
        for (pass_ix, suspended) in [true, true, false].into_iter().enumerate() {
            reset(&mut b, &mut gpu);
            prefill(&mut b, &mut gpu, &toks[..s]);
            ensure_decode_arena(&mut gpu, &mut b).expect("arena");
            let mut v = Vec::new();
            for pos in s..=e {
                v.push(run_arm(
                    &mut b,
                    &mut gpu,
                    body,
                    toks[pos],
                    pos,
                    suspended,
                    7 + (pos as u32 % 5),
                    None,
                ));
            }
            // Pass 0 only leaves the rows past each live window in the state both compared passes start from.
            if pass_ix > 0 {
                passes.push(v);
            }
        }
        for (i, (h, p)) in passes[0].iter().zip(&passes[1]).enumerate() {
            let pos = s + i;
            let (pp, ph, _) = census(&p.ledger, true);
            assert!(
                ph == 0 && pp == OCCURRENCES_PER_STEP,
                "q8 {body:?} pos {pos}: {pp} PM + {ph} hipcc occurrences"
            );
            if let Some(d) = compare_full(h, p, true) {
                panic!("MISMATCH (q8 KV, {body:?}) pos {pos}: first differing site: {d}");
            }
            steps += 1;
        }
        eprintln!(
            "q8 KV {body:?} segment {s}..={e}: bitwise-equal ({} steps)",
            e - s + 1
        );
        salt += 1;
    }
    let _ = salt;
    eprintln!("q8 KV {body:?} cap {max_seq}: ALL BITWISE-EQUAL over {steps} steps (full state: logits, all planes, conv, tags, arena, FA2, 169 occurrence digests/step)");
}

#[test]
#[ignore = "needs the typed-XTS artifact on exact gfx1151, HIPFIRE_INKLING2_MIX_PM=1"]
fn mix_pm_vs_hipcc_q8_kv_2053() {
    q8_sequences(2053, &[(120, 135), (1018, 1030), (2044, 2052)], Body::Stock);
    q8_sequences(2053, &[(1020, 1028)], Body::Frozen);
}

#[test]
#[ignore = "needs the typed-XTS artifact on exact gfx1151, HIPFIRE_INKLING2_MIX_PM=1"]
fn mix_pm_vs_hipcc_q8_kv_8200() {
    q8_sequences(8200, &[(8188, 8196)], Body::Stock);
}
