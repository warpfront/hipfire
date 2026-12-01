// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 1 lab harness: capture the ordered launch occurrences of the REAL frozen one-row decode
//! body (`decode_step::enqueue_decode_body`), per KV codec, capacity and live-context bucket, as raw
//! JSONL for the `ordered_occurrence_v1` manifest (the manifest builder and the coverage classifier
//! are CPU-only scripts).
//!
//! Per capture position (the first and the last key count of every bucket of the load's arena):
//!
//! 1. the body is collected in plan mode (`Gpu::with_plan_sink`, nothing runs): kernel, module,
//!    admitted code-object digest, grid, block, LDS, exact kernarg bytes, and every typed `Copy` /
//!    `Fill`; a plan refusal is recorded verbatim and the capture continues without it;
//! 2. the same step then runs for real (`forward_decode_frozen`) under the G0 observer, which sees
//!    every launch the recorder funnels see (kernel, geometry, exact kernarg bytes), with the
//!    HIP memory-effect counters bracketing it (H2D / D2D / D2H / memset / launches);
//! 3. plan and G0 are compared op for op (a mismatch is a finding, not a panic);
//! 4. every 8-byte kernarg word that resolves to a live device allocation is joined to a named
//!    resource range (arena tensors, KV planes, conv histories, FA2 scratch, tau table, small
//!    weights) or to the allocation `(base, size)`, for the normalized resource bindings.
//!
//! Lab only: product launch routing is untouched; this file is a test.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 \
//!   M4B1_OUT=/path/raw-f16.jsonl INKLING2_KV=f16|q8 INKLING2_CASES=c2053,c4100,c8200 \
//!   cargo test --release -p hipfire-arch-inkling2 --test m4b_occurrence_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact m4b_occurrence_capture
//! ```

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::{
    enqueue_decode_body, ensure_decode_arena, forward_decode_frozen, forward_prefill_gpu,
    plan_decode_step, stage_decode_input, Inkling2KvCodec, PrefillLogits,
};
use oracle::{load_kv, reset, tokens};
use rdna_compute::plan_sink::{PlanSink, PlannedOp};
use rdna_compute::Gpu;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write;

const CASES: &[(&str, usize)] = &[("c2053", 2053), ("c4100", 4100), ("c8200", 8200)];

fn hex(d: impl AsRef<[u8]>) -> String {
    d.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

/// A named device range: `(base, bytes, name)`.
type Named = (u64, u64, String);

fn named_ranges(b: &Inkling2Bundle) -> Vec<Named> {
    let mut v: Vec<Named> = Vec::new();
    let mut add = |name: String, t: &rdna_compute::GpuTensor| {
        v.push((t.buf.as_ptr() as usize as u64, t.buf.size() as u64, name));
    };
    let gs = b.gpu_state.as_ref().unwrap();
    for (vi, (ks, vs)) in gs.k_cache.iter().zip(gs.v_cache.iter()).enumerate() {
        for (p, t) in ks.iter().enumerate() {
            add(format!("kv.k.v{vi}.p{p}"), t);
        }
        for (p, t) in vs.iter().enumerate() {
            add(format!("kv.v.v{vi}.p{p}"), t);
        }
    }
    for (vi, t) in gs.conv.iter().enumerate() {
        add(format!("conv.v{vi}"), t);
    }
    add("fa2.lse".into(), &gs.fa2_lse);
    add("fa2.oacc".into(), &gs.fa2_oacc);
    if let Some(t) = &gs.tau_table {
        add("tau_table".into(), t);
    }
    if let Some(a) = gs.decode_arena.as_ref() {
        for (n, t) in a.named_tensors() {
            add(format!("arena.{n}"), t);
        }
        add("arena.slab".into(), a.slab());
    }
    let gw = b.gpu_weights.as_ref().unwrap();
    add("w.norm".into(), &gw.norm);
    add("w.embed_norm".into(), &gw.embed_norm);
    add("w.output_query".into(), &gw.output_query);
    for (i, t) in gw.cross_pass.iter().enumerate() {
        add(format!("w.cross_pass{i}"), t);
    }
    v
}

/// Resolve every 8-byte-aligned word of a kernarg image that points into a live device allocation.
fn pointer_words(
    gpu: &Gpu,
    named: &[Named],
    cache: &mut BTreeMap<u64, Option<(u64, u64)>>,
    kernarg: &[u8],
) -> Vec<Value> {
    let mut out = Vec::new();
    for (i, w) in kernarg.chunks_exact(8).enumerate() {
        let val = u64::from_le_bytes(w.try_into().unwrap());
        if !(0x1000_0000..(1u64 << 48)).contains(&val) {
            continue;
        }
        let range = *cache.entry(val).or_insert_with(|| {
            gpu.hip
                .mem_get_address_range(val as usize as *mut std::ffi::c_void)
                .ok()
                .map(|(b, s)| (b as usize as u64, s as u64))
        });
        let Some((base, size)) = range else { continue };
        // Narrowest named range containing the address.
        let name = named
            .iter()
            .filter(|(nb, ns, _)| val >= *nb && val < nb + ns)
            .min_by_key(|(_, ns, _)| *ns)
            .map(|(nb, _, n)| (n.clone(), val - nb));
        out.push(json!({
            "off": i * 8,
            "alloc_base": format!("{base:#x}"),
            "alloc_bytes": size,
            "alloc_off": val - base,
            "named": name.as_ref().map(|n| n.0.clone()),
            "named_off": name.as_ref().map(|n| n.1),
        }));
    }
    out
}

struct Capture {
    pos: usize,
    codec: Inkling2KvCodec,
    case: &'static str,
    max_seq: usize,
}

/// One capture: plan collection, the real G0-observed step, the comparison and the JSONL rows.
fn capture(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    cap: &Capture,
    tok: u32,
    full: bool,
    out: &mut std::fs::File,
) {
    ensure_decode_arena(gpu, b).expect("arena");
    let plan = plan_decode_step(b, gpu, cap.pos).expect("plan");
    let bucket = plan.key.bucket;
    let recipe = format!("{:?}", plan.key.recipe);

    // 1. Plan-mode collection of the real body (nothing runs; the staged record is the real input).
    let mut sink = PlanSink::default();
    let plan_status: String = {
        let cfg = &b.config;
        let gw = b.gpu_weights.as_ref().unwrap();
        let gs = b.gpu_state.as_mut().unwrap();
        let mut arena = gs.decode_arena.take().unwrap();
        let r = (|| {
            stage_decode_input(gpu, gw, &mut arena, tok, cap.pos as u32)?;
            gpu.with_plan_sink(&mut sink, |g| {
                enqueue_decode_body(g, cfg, gw, gs, &arena, &plan)
                    .map_err(|e| hip_bridge::HipError::new(0, &e))
            })
            .map_err(|e| format!("{e:?}"))
        })();
        gs.decode_arena = Some(arena);
        match r {
            Ok(()) => "ok".into(),
            Err(e) => format!("refused: {e}"),
        }
    };

    // 2. The real step under the G0 observer and the memory-effect counters.
    gpu.replay.begin_g0_observation().expect("g0 observation");
    let fx0 = hip_bridge::memory_effects::snapshot();
    let mut logits = Vec::new();
    forward_decode_frozen(b, gpu, tok, cap.pos, &mut logits).expect("frozen decode");
    let fx = hip_bridge::memory_effects::snapshot().since(fx0);
    let seen = gpu
        .replay
        .finish_g0_observation()
        .expect("finish observation");
    assert_eq!(
        seen.len() as u64,
        fx.launches,
        "a launch bypassed the recorder funnels"
    );

    // 3. Plan vs G0, op for op.
    let plan_kernels: Vec<_> = sink
        .ops
        .iter()
        .filter_map(|o| match o {
            PlannedOp::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let plan_copies = sink
        .ops
        .iter()
        .filter(|o| matches!(o, PlannedOp::Copy { .. }))
        .count();
    let plan_fills = sink
        .ops
        .iter()
        .filter(|o| matches!(o, PlannedOp::Fill { .. }))
        .count();
    let mut plan_eq = plan_status == "ok" && plan_kernels.len() == seen.len();
    let mut first_diff: Option<String> = None;
    if plan_status == "ok" {
        if plan_kernels.len() != seen.len() {
            first_diff = Some(format!(
                "kernel count plan {} != g0 {}",
                plan_kernels.len(),
                seen.len()
            ));
        }
        for (i, (p, g)) in plan_kernels.iter().zip(seen.iter()).enumerate() {
            if p.symbol != g.kernel
                || p.grid != g.grid
                || p.block != g.block
                || p.dynamic_lds != g.shared_mem
                || p.kernarg != g.kernarg
            {
                plan_eq = false;
                first_diff.get_or_insert(format!("ordinal {i}: {} vs {}", p.symbol, g.kernel));
            }
        }
    }

    // 4. Rows.
    let named = named_ranges(b);
    let mut ptr_cache: BTreeMap<u64, Option<(u64, u64)>> = BTreeMap::new();
    let mut digests: BTreeMap<String, String> = BTreeMap::new();
    let mut modules: BTreeMap<String, String> = BTreeMap::new();
    for (i, g) in seen.iter().enumerate() {
        digests.entry(g.kernel.clone()).or_insert_with(|| {
            gpu.railgun_loaded_digest(&g.kernel)
                .unwrap_or_else(|e| format!("error: {e}"))
        });
        if let Some(p) = plan_kernels.get(i).filter(|_| plan_status == "ok") {
            modules.entry(g.kernel.clone()).or_insert(p.module.clone());
        }
    }
    let header = json!({
        "kind": "capture",
        "arch": gpu.arch,
        "codec": format!("{:?}", cap.codec),
        "case": cap.case,
        "max_seq": cap.max_seq,
        "pos": cap.pos,
        "n_full": cap.pos + 1,
        "bucket_lo": bucket.lo,
        "bucket_hi": bucket.hi,
        "split_cap": bucket.split_cap.iter().copied().take(48).collect::<Vec<_>>(),
        "recipe": recipe,
        "full": full,
        "launches": seen.len(),
        "unique_symbols": digests.len(),
        "fx": {"htod": fx.htod, "dtod": fx.dtod, "dtoh": fx.dtoh, "memset": fx.memset, "launches": fx.launches},
        "plan_status": plan_status,
        "plan_kernels": plan_kernels.len(),
        "plan_copies": plan_copies,
        "plan_fills": plan_fills,
        "plan_equals_g0": plan_eq,
        "plan_first_diff": first_diff,
        "symbol_digest": digests,
        "symbol_module": modules,
        "resources": named.iter().map(|(b, s, n)| json!({"base": format!("{b:#x}"), "bytes": s, "name": n})).collect::<Vec<_>>(),
        "plan_ops_other": sink.ops.iter().enumerate().filter_map(|(i, o)| match o {
            PlannedOp::Copy { dst, src, bytes } => Some(json!({"i": i, "op": "copy", "dst": format!("{dst:#x}"), "src": format!("{src:#x}"), "bytes": bytes})),
            PlannedOp::Fill { dst, value, words } => Some(json!({"i": i, "op": "fill", "dst": format!("{dst:#x}"), "value": value, "words": words})),
            _ => None,
        }).collect::<Vec<_>>(),
    });
    writeln!(out, "{header}").unwrap();
    for (i, g) in seen.iter().enumerate() {
        let mut row = json!({
            "kind": "launch",
            "codec": format!("{:?}", cap.codec),
            "case": cap.case,
            "pos": cap.pos,
            "ordinal": i,
            "symbol": g.kernel,
            "grid": g.grid,
            "block": g.block,
            "lds": g.shared_mem,
            "kernarg_bytes": g.kernarg.len(),
            "kernarg_sha256": hex(Sha256::digest(&g.kernarg)),
        });
        if full {
            row["kernarg_hex"] = json!(hex(&g.kernarg));
            row["ptrs"] = json!(pointer_words(gpu, &named, &mut ptr_cache, &g.kernarg));
        }
        writeln!(out, "{row}").unwrap();
    }
    eprintln!(
        "m4b1 {:?} {} pos {} bucket [{}, {}]: {} launches / {} symbols; fx h2d {} d2d {} d2h {} memset {}; plan {} ({} kernels, {} copies, {} fills) equal={}",
        cap.codec, cap.case, cap.pos, bucket.lo, bucket.hi, seen.len(), digests.len(),
        fx.htod, fx.dtod, fx.dtoh, fx.memset, plan_status, plan_kernels.len(), plan_copies, plan_fills, plan_eq
    );
}

fn run_codec(codec: Inkling2KvCodec, out: &mut std::fs::File, cases: &[String]) {
    let mut gpu = Gpu::init().expect("gpu");
    for &(name, max_seq) in CASES {
        if !cases.iter().any(|c| c == name) {
            continue;
        }
        let mut b = load_kv(&mut gpu, max_seq, codec);
        let toks = tokens(max_seq + 16);
        // Warm: resolve every module and scratch with one real step, then start the state over.
        reset(&mut b, &mut gpu);
        let mut l = Vec::new();
        forward_decode_frozen(&mut b, &mut gpu, toks[0], 0, &mut l).expect("warm");
        reset(&mut b, &mut gpu);
        ensure_decode_arena(&mut gpu, &mut b).expect("arena");
        let buckets: Vec<_> = b
            .gpu_state
            .as_ref()
            .unwrap()
            .decode_arena
            .as_ref()
            .unwrap()
            .buckets()
            .to_vec();
        // First (`lo`) and last (`hi`) key count of every bucket, ascending; the `hi` capture is the
        // full one (kernarg bytes + pointer bindings), the `lo` capture proves bucket invariance by hash.
        let mut targets: Vec<(usize, bool)> = Vec::new();
        for bk in &buckets {
            targets.push((bk.lo as usize - 1, false));
            targets.push((bk.hi as usize - 1, true));
        }
        targets.sort_unstable();
        targets.dedup_by_key(|t| t.0);
        for (pos, full) in targets {
            let seq = b.gpu_state.as_ref().unwrap().seq_pos;
            if pos > seq {
                forward_prefill_gpu(&mut b, &mut gpu, &toks[seq..pos], seq, PrefillLogits::None)
                    .expect("advance prefill");
            }
            assert_eq!(b.gpu_state.as_ref().unwrap().seq_pos, pos, "seq_pos");
            capture(
                &mut b,
                &mut gpu,
                &Capture {
                    pos,
                    codec,
                    case: name,
                    max_seq,
                },
                toks[pos],
                full,
                out,
            );
        }
        // Weight slabs are released only by a drain (a 24 GiB card cannot hold a second copy).
        if let Some(gs) = b.gpu_state.take() {
            gs.free_gpu(&mut gpu);
        }
        if let Some(gw) = b.gpu_weights.take() {
            gw.free_gpu(&mut gpu);
        }
        gpu.drain_pool();
    }
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1100 card"]
fn m4b_occurrence_capture() {
    let path = std::env::var("M4B1_OUT").expect("M4B1_OUT");
    let codec = match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    };
    let cases: Vec<String> = std::env::var("INKLING2_CASES")
        .unwrap_or_else(|_| "c2053,c4100,c8200".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    let mut out = std::fs::File::create(path).expect("out file");
    run_codec(codec, &mut out, &cases);
}
