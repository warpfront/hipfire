// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Planted mid-step faults of the stock EAGER decode and prefill (`--features lab`).
//!
//! The eager routes write KV rows and the conv history in place, so a step that fails after its first
//! visit has modified the prefix. The contract proved here, per route (blocked one-row decode, scalar
//! decode, row-exact per-row prefill, blocked chunked prefill), per KV codec:
//!
//! 1. **transactional cursors**: the failed step moved no position tag, no `visit_cap` and not
//!    `seq_pos` (a multi-block prefill keeps exactly the blocks that completed);
//! 2. **latch**: the state is `NeedsReset`; the device was joined; the NEXT step of every eager entry
//!    (`forward_decode_gpu`, `forward_token_gpu`, `forward_prefill_gpu`) and of the frozen decode refuses
//!    with the typed error carrying the first failure, and does no device work (zero launches and
//!    copies);
//! 3. **re-admission**: a session reset plus a re-prefill of the same prefix, then the same step, gives
//!    logits bitwise equal to a run that never faulted, and an identical live state (conv histories, every
//!    live KV row, tags, cursors).
//!
//! The fault is planted with `Inkling2GpuState::lab_plant_eager_fault(pos, visit)`: visit `PLANT_VISIT`
//! of the step covering `pos` fails after the visits before it wrote their KV rows and conv state (the
//! test asserts the first visit's conv history DID change, i.e. the prefix is dirty). Errors raised
//! before any visit began (an out-of-order position) do not latch: the control.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini.mq4-xts HIPFIRE_GRAPH=0 INKLING2_KV=f16|q8 \
//!   cargo test --release --features lab -p hipfire-arch-inkling2 --test eager_tx_plants_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact eager_plants
//! ```
#![cfg(feature = "lab")]

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hip_bridge::memory_effects;
use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::gpu::DecodeHealth;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_frozen, forward_decode_gpu, forward_prefill_gpu,
    forward_prefill_gpu_with, forward_token_gpu, Inkling2KvCodec, PrefillLogits, PrefillMode,
    INKLING2_Q8_ROW_BYTES,
};
use oracle::{f32_bytes, load_kv, prefill, reset, sha, tokens};
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};

const MAX_SEQ: usize = 2053;
/// The visit of the step that fails: after nine visits wrote their rows.
const PLANT_VISIT: usize = 9;

#[derive(Clone, Copy, Debug)]
enum Op {
    /// `forward_decode_gpu`: the blocked body at one row.
    Decode,
    /// `forward_token_gpu`: the scalar one-row visits.
    Scalar,
    /// Row-exact prefill of `n` rows in blocks of `block`.
    RowExact { n: usize, block: usize },
    /// Blocked prefill of `n` rows in blocks of `block`.
    Blocked { n: usize, block: usize },
}

impl Op {
    fn rows(self) -> usize {
        match self {
            Op::Decode | Op::Scalar => 1,
            Op::RowExact { n, .. } | Op::Blocked { n, .. } => n,
        }
    }

    /// The first row of the block that covers `plant` (a one-row step is its own block): the cursor a
    /// failed call leaves.
    fn committed(self, pos0: usize, plant: usize) -> usize {
        match self {
            Op::Decode | Op::Scalar => pos0,
            Op::RowExact { block, .. } | Op::Blocked { block, .. } => {
                pos0 + (plant - pos0) / block * block
            }
        }
    }
}

fn run_op(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    toks: &[u32],
    pos0: usize,
    op: Op,
) -> Result<Vec<f32>, String> {
    match op {
        Op::Decode => forward_decode_gpu(b, gpu, toks[pos0], pos0),
        Op::Scalar => forward_token_gpu(b, gpu, toks[pos0], pos0),
        Op::RowExact { n, block } | Op::Blocked { n, block } => {
            let mode = if matches!(op, Op::Blocked { .. }) {
                PrefillMode::BLOCKED
            } else {
                PrefillMode::ROW_EXACT
            };
            let routes = b.gpu_state.as_ref().unwrap().prefill_routes;
            let mut l = Vec::new();
            forward_prefill_gpu_with(
                b,
                gpu,
                &toks[pos0..pos0 + n],
                pos0,
                PrefillLogits::Last(&mut l),
                mode,
                routes,
                block,
                None,
            )?;
            Ok(l)
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone)]
struct Cursors {
    seq_pos: usize,
    caps: Vec<usize>,
    tags: Vec<Vec<u32>>,
}

fn cursors(b: &Inkling2Bundle) -> Cursors {
    let gs = b.gpu_state.as_ref().unwrap();
    Cursors {
        seq_pos: gs.seq_pos,
        caps: gs.visit_cap.clone(),
        tags: gs.visit_pos_tags.clone(),
    }
}

fn health(b: &Inkling2Bundle) -> DecodeHealth {
    b.gpu_state.as_ref().unwrap().decode_health()
}

/// Everything a step must reproduce after a reset + re-prefill: every conv history, every LIVE KV row
/// (rows past the cursor hold whatever an earlier run left), tags, caps and `seq_pos`.
fn live_digest(b: &Inkling2Bundle, gpu: &Gpu) -> String {
    let gs = b.gpu_state.as_ref().unwrap();
    let q8 = matches!(gs.kv_codec, Inkling2KvCodec::Q8);
    let row = if q8 {
        INKLING2_Q8_ROW_BYTES
    } else {
        b.config.head_dim * 2
    };
    let mut h = Sha256::new();
    for v in 0..gs.k_cache.len() {
        h.update(gpu.download_raw_bytes(&gs.conv[v]).expect("conv"));
        let live = gs.seq_pos.min(gs.visit_rows[v]);
        for pl in gs.k_cache[v].iter().chain(gs.v_cache[v].iter()) {
            let all = gpu.download_raw_bytes(pl).expect("plane");
            h.update(&all[..live * row]);
        }
        for t in &gs.visit_pos_tags[v] {
            h.update(t.to_le_bytes());
        }
        h.update(gs.visit_cap[v].to_le_bytes());
    }
    h.update(gs.seq_pos.to_le_bytes());
    sha(&h.finalize())
}

fn conv0(b: &Inkling2Bundle, gpu: &Gpu) -> Vec<u8> {
    let gs = b.gpu_state.as_ref().unwrap();
    gpu.download_raw_bytes(&gs.conv[0]).expect("conv 0")
}

fn must_refuse(what: &str, r: Result<impl Sized, String>, first_failure: &str) {
    let e = match r {
        Ok(_) => panic!("{what}: a latched state took a step"),
        Err(e) => e,
    };
    assert!(
        e.contains("needs a session reset") && e.contains(first_failure),
        "{what}: not the typed NeedsReset refusal carrying the first failure: `{e}`"
    );
}

fn scenario(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    toks: &[u32],
    name: &str,
    prefix: usize,
    op: Op,
    plant_off: usize,
) -> String {
    let plant = prefix + plant_off;
    assert!(plant_off < op.rows());
    // Reference: a run that never faulted.
    reset(b, gpu);
    prefill(b, gpu, &toks[..prefix]);
    let ref_logits = run_op(b, gpu, toks, prefix, op).expect("the unfaulted reference");
    let ref_digest = live_digest(b, gpu);
    let ref_bits = sha(f32_bytes(&ref_logits));

    // Control: an error before any visit began (out-of-order) does not latch.
    reset(b, gpu);
    prefill(b, gpu, &toks[..prefix]);
    let before = cursors(b);
    let d0 = live_digest(b, gpu);
    run_op(b, gpu, toks, prefix + 1, op).expect_err("out-of-order position");
    assert_eq!(
        health(b),
        DecodeHealth::Usable,
        "{name}: a refusal before the first visit latched the state"
    );
    assert_eq!(cursors(b), before);
    assert_eq!(
        live_digest(b, gpu),
        d0,
        "{name}: a refusal touched the state"
    );

    // The plant.
    let conv_before = conv0(b, gpu);
    b.gpu_state
        .as_mut()
        .unwrap()
        .lab_plant_eager_fault(plant, PLANT_VISIT);
    let e = run_op(b, gpu, toks, prefix, op).expect_err("the planted fault must fail the step");
    assert!(e.contains("planted host fault"), "{name}: {e}");
    assert_eq!(health(b), DecodeHealth::NeedsReset, "{name}: not latched");
    // (1) transactional cursors: nothing moved past the last completed block.
    let done = op.committed(prefix, plant);
    let cur = cursors(b);
    assert_eq!(
        cur.seq_pos, done,
        "{name}: seq_pos moved by the failed step"
    );
    assert!(
        cur.caps.iter().all(|&c| c == done),
        "{name}: a visit cursor moved: {:?}",
        cur.caps
    );
    if done == prefix {
        assert_eq!(cur, before, "{name}: tags/cursors moved by the failed step");
    }
    // The prefix IS dirty: the visits before the plant already ran (their conv history changed), which
    // is why the cursors alone cannot make a retry safe.
    assert_ne!(
        conv0(b, gpu),
        conv_before,
        "{name}: the plant fired before any visit wrote state (not a mid-step fault)"
    );

    // (2) latch: every eager entry and the frozen decode refuse, with no device work.
    ensure_decode_arena(gpu, b).expect("arena");
    let t = toks[done];
    let fx0 = memory_effects::snapshot();
    must_refuse(
        "forward_decode_gpu",
        forward_decode_gpu(b, gpu, t, done),
        "planted host fault",
    );
    must_refuse(
        "forward_token_gpu",
        forward_token_gpu(b, gpu, t, done),
        "planted host fault",
    );
    must_refuse(
        "forward_prefill_gpu",
        forward_prefill_gpu(b, gpu, &toks[done..done + 2], done, PrefillLogits::None),
        "planted host fault",
    );
    let mut l = Vec::new();
    must_refuse(
        "forward_decode_frozen",
        forward_decode_frozen(b, gpu, t, done, &mut l),
        "planted host fault",
    );
    let fx = memory_effects::snapshot().since(fx0);
    assert_eq!(
        (fx.launches, fx.htod, fx.dtod, fx.dtoh, fx.memset),
        (0, 0, 0, 0, 0),
        "{name}: a refused step did device work"
    );
    assert_eq!(cursors(b).seq_pos, done);

    // (3) re-admission: reset + re-prefill, the same step, bitwise the unfaulted run.
    reset(b, gpu);
    assert_eq!(
        health(b),
        DecodeHealth::Usable,
        "{name}: reset did not clear"
    );
    prefill(b, gpu, &toks[..prefix]);
    let l = run_op(b, gpu, toks, prefix, op).expect("the step after reset + re-prefill");
    assert_eq!(
        sha(f32_bytes(&l)),
        ref_bits,
        "{name}: logits after reset differ from the unfaulted run"
    );
    assert_eq!(
        live_digest(b, gpu),
        ref_digest,
        "{name}: live state after reset differs from the unfaulted run"
    );
    format!(
        "{{\"scenario\":\"{name}\",\"prefix\":{prefix},\"plant\":{plant},\"visit\":{PLANT_VISIT},\"cursor_after_fault\":{done},\"latched\":\"NeedsReset\",\"refused_entries\":4,\"logits\":\"{}\",\"state\":\"{}\",\"bitwise_equal_unfaulted\":true}}",
        &ref_bits[..16],
        &ref_digest[..16]
    )
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn eager_plants() {
    let codec = match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    };
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load_kv(&mut gpu, MAX_SEQ, codec);
    let toks = tokens(MAX_SEQ + 16);
    // The scalar and the row-exact routes read through the scalar decode attention, which a Q8 load only
    // has on the FA2 route.
    let scalar_ok = !codec.is_q8() || b.gpu_state.as_ref().unwrap().attn_fa2;
    let mut lines = Vec::new();
    for prefix in [40usize, 1030] {
        lines.push(scenario(
            &mut b,
            &mut gpu,
            &toks,
            "decode_blocked",
            prefix,
            Op::Decode,
            0,
        ));
        if scalar_ok {
            lines.push(scenario(
                &mut b,
                &mut gpu,
                &toks,
                "decode_scalar",
                prefix,
                Op::Scalar,
                0,
            ));
            lines.push(scenario(
                &mut b,
                &mut gpu,
                &toks,
                "prefill_row_exact",
                prefix,
                Op::RowExact { n: 20, block: 8 },
                10,
            ));
        }
        lines.push(scenario(
            &mut b,
            &mut gpu,
            &toks,
            "prefill_blocked",
            prefix,
            Op::Blocked { n: 20, block: 8 },
            10,
        ));
    }
    for l in &lines {
        eprintln!("eager_plants {codec:?}: {l}");
    }
    if let Ok(path) = std::env::var("EAGERTX_OUT") {
        std::fs::write(path, lines.join("\n") + "\n").expect("out");
    }
    eprintln!(
        "eager_plants {codec:?}: {} scenarios PASS (cursors untouched, latched, refused with no device work, reset + re-prefill bitwise == unfaulted)",
        lines.len()
    );
    if let Some(gs) = b.gpu_state.take() {
        gs.free_gpu(&mut gpu);
    }
    if let Some(gw) = b.gpu_weights.take() {
        gw.free_gpu(&mut gpu);
    }
    gpu.drain_pool();
}
