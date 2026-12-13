// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! B3 inventory capture (exact gfx1201, lab): the mixed-profile digest of the program the owned host builds for
//! every bucket of one load, captured from the device. One process is one `(route-row mode, max_seq)` cell of
//! the coverage map `(mode, cap, lo, hi, split_cap[])`; it prepares every bucket of the cell three times:
//!
//! * `first`: the load, the retained-PM4 warm token, then every bucket's program built and profiled;
//! * `reset_reprepare`: the serving state released (the owned host's tables and tape gone), the session reset,
//!   the warm token again, every bucket built again;
//! * `reallocated`: the load's state and weights freed and loaded again (new allocations), warm token, every
//!   bucket built again.
//!
//! Nothing is lowered, attached, leased or submitted and nothing is timed: the capture is a correctness-class job
//! that only builds programs and plans them. The result is one JSON file (`B3_OUT`); `scripts/railgun/b3-inventory.sh`
//! compares the files of several fresh processes and prints the list. The test fails (after writing the file)
//! when any row of any round is missing or refused, so a short row set is never mistaken for a stable one.
//!
//! ```sh
//! HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 INKLING2_MQ4=... INKLING2_KV=q8 \
//!   B3_CAP=4100 B3_PROC=1 B3_OUT=b3-split-c4100-p1.json \
//!   cargo test --release -p hipfire-arch-inkling2 --features lab --test b3_inventory_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact b3_inventory_capture
//! ```
//! `HIPFIRE_LAB_INKLING2_ROUTE_ROW_FUSED=1` selects the fused-route program (1,072 nodes), unset the split one
//! (1,120). `HIPFIRE_GRAPH` must be unset.
#![cfg(feature = "lab")]

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2State;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_replay::pm4_dev_opt_in;
use hipfire_arch_inkling2::decode_serve::{
    install_owned_policy, owned_glue::capture_gfx1201_profiles, owned_registry_prelude, owned_stats,
};
use hipfire_arch_inkling2::gpu::{owned_cap_class, upload, OwnedCapClass};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_gpu, forward_plain_ar_gpu, forward_prefill_gpu,
    release_decode_graph, Inkling2Bundle, Inkling2KvCodec, OwnedDecodePolicy, PrefillLogits,
};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::hfq::HfqFile;
use oracle::{reset, tokens};
use rdna_compute::Gpu;
use serde_json::{json, Value};

/// The per-node and per-boundary components of a profile, only when `B3_DETAIL=1` (the repro diff).
fn detail_value(detail: &[String]) -> Value {
    if std::env::var("B3_DETAIL").as_deref() == Ok("1") {
        json!(detail)
    } else {
        Value::Null
    }
}

fn env_usize(name: &str) -> usize {
    std::env::var(name)
        .unwrap_or_else(|_| panic!("set {name}"))
        .parse()
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn init() -> Gpu {
    assert!(
        std::env::var("HIPFIRE_GRAPH").is_err() && std::env::var("HIPFIRE_AR_GRAPH").is_err(),
        "the serve route needs HIPFIRE_GRAPH / HIPFIRE_AR_GRAPH unset"
    );
    let gpu = Gpu::init().expect("gpu");
    assert!(gpu.arch_caps.is_gfx1201(), "exact gfx1201 only");
    assert!(
        pm4_dev_opt_in(&gpu),
        "needs HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 (the PM4 serve route)"
    );
    assert_eq!(
        hipfire_arch_inkling2::decode_serve::owned_default_policy(&gpu.arch_caps),
        OwnedDecodePolicy::TryQualifiedGfx1201,
        "the owned default is killed (HIPFIRE_INKLING2_OWNED_DECODE=0)"
    );
    owned_registry_prelude(&gpu).expect("owned prelude");
    gpu
}

fn load(gpu: &mut Gpu, max_seq: usize, codec: Inkling2KvCodec) -> Inkling2Bundle {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, gs) = upload(&weights, &cfg, gpu, max_seq, codec).expect("upload");
    Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    }
}

/// The cap class of the load ([`owned_cap_class`]) and what the class promises: the τ table exists exactly when
/// the class is above the floor, and it is an allocation of its own (never a slab view), so the program never
/// names a weight slab for it.
fn class_of(b: &Inkling2Bundle) -> OwnedCapClass {
    let gs = b.gpu_state.as_ref().expect("state");
    let class = owned_cap_class(gs.max_seq, b.config.log_floor);
    assert_eq!(
        gs.tau_table.is_some(),
        class == OwnedCapClass::AboveFloor,
        "tau table presence follows the cap class (max_seq {}, floor {})",
        gs.max_seq,
        b.config.log_floor
    );
    if let Some(t) = &gs.tau_table {
        assert!(!t.buf.is_slab_view(), "the tau table is a weight-slab view");
    }
    class
}

/// The load's warm path: the serving state released, the session reset, the arena present, and ONE served token
/// under the owned gfx1201 policy, which is the retained-PM4 warm token (it compiles the modules the receipt
/// corpus is built from). Whatever the owned host does after that is not run here.
fn warm(b: &mut Inkling2Bundle, gpu: &mut Gpu) {
    assert!(release_decode_graph(b, gpu), "release proves retirement");
    reset(b, gpu);
    ensure_decode_arena(gpu, b).expect("decode arena");
    install_owned_policy(b, OwnedDecodePolicy::TryQualifiedGfx1201).expect("policy");
    let mut logits = Vec::new();
    forward_plain_ar_gpu(b, gpu, tokens(1)[0], 0, &mut logits).expect("warm token");
    assert!(!logits.is_empty());
}

/// The digest the real owned host names for the bucket that starts at key count `lo`: a served run to the first
/// token of that bucket under the owned gfx1201 policy (the first token after the prefix is the retained-PM4
/// warm token, the next one is the owned host's prepare), read from the refusal of its attach. The profile of a
/// bucket is unpinned while it is inventoried, so the attach is refused and nothing is lowered or submitted;
/// when a pin makes it attach, there is no digest to read (`None`, the note says so). Bucket one follows the
/// W10 smoke (prefix 122, warm token at 122, prepare at 123), the others warm at `lo - 2` and prepare at
/// `lo - 1`.
fn witness(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    lo: usize,
    smoke_order: bool,
) -> (Option<String>, String) {
    let (prefix, step) = if lo == 1 {
        (122, 123)
    } else {
        (lo - 2, lo - 1)
    };
    // `smoke_order` (bucket one only): the whole order of the W10 smoke, 12 tokens from 122 through the stock
    // eager decode, the incumbent PM4 arm and the owned arm, so a digest that depends on what ran before it
    // shows up as a difference from the plain witness.
    let last = if smoke_order { prefix + 11 } else { step };
    let toks = tokens(last + 1);
    if smoke_order {
        assert!(release_decode_graph(b, gpu), "release proves retirement");
        reset(b, gpu);
        forward_prefill_gpu(b, gpu, &toks[..prefix], 0, PrefillLogits::None).expect("prefix");
        for p in prefix..=last {
            forward_decode_gpu(b, gpu, toks[p], p).expect("eager token");
        }
        assert!(release_decode_graph(b, gpu), "release proves retirement");
        reset(b, gpu);
        forward_prefill_gpu(b, gpu, &toks[..prefix], 0, PrefillLogits::None).expect("prefix");
        install_owned_policy(b, OwnedDecodePolicy::Incumbent).expect("policy");
        let mut logits = Vec::new();
        for p in prefix..=last {
            forward_plain_ar_gpu(b, gpu, toks[p], p, &mut logits).expect("incumbent token");
        }
    }
    assert!(release_decode_graph(b, gpu), "release proves retirement");
    reset(b, gpu);
    ensure_decode_arena(gpu, b).expect("decode arena");
    if prefix > 0 {
        forward_prefill_gpu(b, gpu, &toks[..prefix], 0, PrefillLogits::None).expect("prefix");
    }
    install_owned_policy(b, OwnedDecodePolicy::TryQualifiedGfx1201).expect("policy");
    let mut logits = Vec::new();
    for p in prefix..=last {
        forward_plain_ar_gpu(b, gpu, toks[p], p, &mut logits)
            .unwrap_or_else(|e| panic!("witness token at {p}: {e}"));
    }
    let s = owned_stats(b).expect("owned stats");
    match s.first_decline {
        Some((scope, reason, _)) => {
            let text = format!("{reason:?}");
            let digest = text.split("[mixed profile ").nth(1).and_then(|r| {
                let d: String = r.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
                (d.len() == 64).then_some(d)
            });
            (digest, format!("declined {scope:?}"))
        }
        None => (None, "no decline: the attach was admitted".into()),
    }
}

fn round(name: &str, b: &mut Inkling2Bundle, gpu: &mut Gpu) -> (Value, usize) {
    class_of(b);
    warm(b, gpu);
    let k0 = b.gpu_state.as_ref().expect("state").k_cache[0][0]
        .buf
        .as_ptr() as u64;
    let rows = capture_gfx1201_profiles(b, gpu).expect("capture");
    let mut bad = 0usize;
    let rows: Vec<Value> = rows
        .into_iter()
        .map(|r| match r {
            Ok(p) => {
                println!(
                    "B3-ROW round {name} {}..{} nodes {} gaps {} digest {}",
                    p.lo,
                    p.hi,
                    p.profile.nodes,
                    p.profile.gaps.len(),
                    p.profile.digest
                );
                json!({
                    "lo": p.lo, "hi": p.hi, "split_cap": p.split_cap, "ok": true,
                    "digest": p.profile.digest,
                    "nodes": p.profile.nodes,
                    "internal": p.profile.internal,
                    "gaps": p.profile.gaps,
                    "inter_node": p.profile.inter_node,
                    "system_positions": p.profile.system_positions,
                    "other": p.profile.other,
                    "head_sites": p.profile.head_sites,
                    "symbols_sha256": p.profile.symbols_sha256,
                    "launch_sha256": p.profile.launch_sha256,
                    "detail": detail_value(&p.profile.detail),
                })
            }
            Err(e) => {
                bad += 1;
                println!("B3-ROW round {name} FAILED {e}");
                json!({ "ok": false, "error": e })
            }
        })
        .collect();
    let mut rows = rows;
    if name == "first" {
        // The same buckets through the real owned host: the digest its refused attach names.
        for row in rows.iter_mut().filter(|r| r["ok"] == true) {
            let lo = row["lo"].as_u64().expect("lo") as usize;
            let (digest, note) = witness(b, gpu, lo, false);
            println!("B3-WITNESS bucket {lo} digest {digest:?} {note}");
            if digest.is_some() && digest.as_deref() != row["digest"].as_str() {
                bad += 1;
            }
            row["witness_digest"] = json!(digest);
            row["witness_note"] = json!(note);
            if lo == 1 {
                let (digest, note) = witness(b, gpu, lo, true);
                println!("B3-WITNESS-SMOKE-ORDER bucket {lo} digest {digest:?} {note}");
                if digest.is_some() && digest.as_deref() != row["digest"].as_str() {
                    bad += 1;
                }
                row["smoke_order_digest"] = json!(digest);
            }
        }
    }
    (
        json!({ "round": name, "k_plane0_base": format!("{k0:#x}"), "rows": rows }),
        bad,
    )
}

#[test]
#[ignore = "needs the typed-XTS artifact, the corpus tool and the R9700 card"]
fn b3_inventory_capture() {
    let cap = env_usize("B3_CAP");
    let proc_no = env_usize("B3_PROC");
    let out = std::env::var("B3_OUT").expect("set B3_OUT to the result file");
    let codec = match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") | Err(_) => Inkling2KvCodec::Q8,
        Ok("f16") => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    };
    let fused = std::env::var("HIPFIRE_LAB_INKLING2_ROUTE_ROW_FUSED").as_deref() == Ok("1");
    let mut gpu = init();
    let mut b = load(&mut gpu, cap, codec);
    let mut rounds = Vec::new();
    let mut bad = 0usize;

    let (r, n) = round("first", &mut b, &mut gpu);
    rounds.push(r);
    bad += n;
    let (r, n) = round("reset_reprepare", &mut b, &mut gpu);
    rounds.push(r);
    bad += n;

    // Free the load (the arch's own free path: the serving state first, then the state and the weights), drain
    // the pool, and load again at the same capacity: every allocation is new.
    assert!(
        release_decode_graph(&mut b, &mut gpu),
        "release proves retirement"
    );
    Box::new(b).free_gpu(&mut gpu);
    gpu.drain_pool();
    let mut b = load(&mut gpu, cap, codec);
    let (r, n) = round("reallocated", &mut b, &mut gpu);
    rounds.push(r);
    bad += n;

    let class = class_of(&b);
    let doc = json!({
        "schema": "b3-inventory-v1",
        "mode": if fused { "fused" } else { "split" },
        "codec": format!("{codec:?}").to_lowercase(),
        "cap": cap,
        "cap_class": class.name(),
        "proc": proc_no,
        "head": std::env::var("B3_HEAD").unwrap_or_else(|_| "unknown".into()),
        "rounds": rounds,
    });
    std::fs::write(&out, serde_json::to_string_pretty(&doc).expect("json")).expect("write result");
    assert_eq!(bad, 0, "{bad} row(s) were refused or failed; see {out}");
    println!(
        "B3-INVENTORY-OK mode {} cap {cap} proc {proc_no}",
        if fused { "fused" } else { "split" }
    );
}
