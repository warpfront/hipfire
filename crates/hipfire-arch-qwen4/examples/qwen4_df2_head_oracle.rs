// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! qwen4_df2_head_oracle: the ranked DFlash2 draft head against the dense one over real windows.
//!
//! Loads the Qwen4-35B-A3B artifact through the production loader, builds the DFlash2
//! speculator over a draft, prefills real prompts and runs greedy windows. At every window the
//! speculator's head hook (`hipfire_runtime::dflash2_spec::set_head_hook`) runs
//! `Qwen4Bundle::dflash_rank_head_probe` on the draft's rows 1..block, which computes BOTH heads
//! over the same hidden rows, and this program compares them per draft row position:
//!
//! - `identical`: the ranked top-K (ids and values, bitwise) equals `topk_values_batched_f32`
//!   over the dense logits (what the selector reads today); `marked`: the ranked head flagged the
//!   row for the dense fallback (a tie among the leading K+1 candidate values), which the
//!   selector then resolves with the dense logits, so it is identical by construction;
//!   `different`: neither, which must stay 0 unless the dense top-K left the ranked set;
//! - `miss16` / `miss17`: the dense top-16 (17) token set is not inside the row's candidates;
//! - `exact_bad`: a candidate whose exact logit differs bitwise from the dense logit of that
//!   token (must be 0: the rescore is the dense dot);
//! - `need`: for each row, the smallest candidate count N (of 16/64/256/512/1024/2048/4096/
//!   8192/16384/all) whose approximate top-N (MQ2 copy order) holds the dense top-16, so the
//!   miss rate at any N is read from the histogram.
//!
//! Build: `cargo build --release --features lab -p hipfire-arch-qwen4 --example
//! qwen4_df2_head_oracle`. Usage: `qwen4_df2_head_oracle --model M.hfq --draft D.hfq
//! --prompt-file P.txt [--prompt-file Q.txt ...] [--tokens 256] [--n-ctx 4096]
//! [--out OUT.json]`. Needs exact gfx1201 and the 35B MQ6-head artifact.

use hipfire_arch_qwen4::bundle::Qwen4Bundle;
use hipfire_arch_qwen4::Qwen4KvBackend;
use hipfire_loader::{load_qwen4_rank, Qwen4RankShared};
use hipfire_runtime::dflash2_spec::{build_dflash2_speculator, set_head_hook};
use hipfire_runtime::loader_api::{ModelSource, SpecLoadCfg};
use hipfire_runtime::tokenizer::Tokenizer;
use rdna_compute::Gpu;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Draft block: 7 draft rows per window, verify rows up to 8.
const BLOCK: usize = 8;
const K: usize = 16;
const NEED_BUCKETS: [usize; 10] = [16, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, usize::MAX];

fn es<E: std::fmt::Display>(error: E) -> String {
    error.to_string()
}

struct Args {
    model: PathBuf,
    draft: PathBuf,
    prompts: Vec<PathBuf>,
    tokens: usize,
    n_ctx: usize,
    out: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        model: PathBuf::new(),
        draft: PathBuf::new(),
        prompts: Vec::new(),
        tokens: 256,
        n_ctx: 4096,
        out: PathBuf::from("df2_head_oracle.json"),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match flag.as_str() {
            "--model" => args.model = PathBuf::from(value("--model")?),
            "--draft" => args.draft = PathBuf::from(value("--draft")?),
            "--prompt-file" => args.prompts.push(PathBuf::from(value("--prompt-file")?)),
            "--tokens" => args.tokens = value("--tokens")?.parse().map_err(es)?,
            "--n-ctx" => args.n_ctx = value("--n-ctx")?.parse().map_err(es)?,
            "--out" => args.out = PathBuf::from(value("--out")?),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if args.model.as_os_str().is_empty() || args.draft.as_os_str().is_empty() {
        return Err("--model and --draft are required".into());
    }
    if args.prompts.is_empty() {
        return Err("at least one --prompt-file is required".into());
    }
    Ok(args)
}

fn load(args: &Args) -> Result<(Gpu, Qwen4Bundle, Tokenizer), String> {
    let model_str = args.model.to_str().ok_or("model path is not UTF-8")?;
    let mut source = ModelSource::from_path(model_str)?;
    let tokenizer = {
        let ModelSource::Hfq(hfq) = &source else {
            return Err("model is not an HFQ artifact".into());
        };
        Tokenizer::from_hfq_metadata(&hfq.metadata_json).map_err(es)?
    };
    hipfire_loader::prepare_host_memory_for(&args.model);
    let mut gpu = Gpu::init().map_err(es)?;
    hipfire_loader::admission::resolve_qwen4_ple_rows(&mut source, model_str, &gpu.arch)?;
    let backend = Qwen4KvBackend::automatic(&gpu);
    let vmm_granularity = match backend {
        Qwen4KvBackend::Vmm => gpu
            .vmm_recommended_granularity()
            .map_err(|e| format!("VMM granularity: {e}"))?,
        Qwen4KvBackend::Legacy => 1,
    };
    let shared = Qwen4RankShared {
        batch: Default::default(),
        path: model_str.to_string(),
        max_seq: args.n_ctx,
        sequence: None,
        vision_reserve_bytes: 0,
        backend,
        vmm_granularity,
        kv_mode: hipfire_runtime::config::get().kv_mode.clone(),
        state_quant: std::env::var("HIPFIRE_STATE_QUANT")
            .ok()
            .filter(|value| !value.is_empty()),
        spec: SpecLoadCfg::default(),
        native_mtp: false,
        max_k: BLOCK - 1,
    };
    let loaded = load_qwen4_rank(&mut gpu, None, &shared, None, None, source)
        .map_err(|e| format!("load_qwen4_rank: {e}"))?;
    Ok((gpu, loaded.bundle, tokenizer))
}

#[derive(Default, Clone)]
struct PosStats {
    rows: u64,
    identical: u64,
    marked: u64,
    different: u64,
    miss16: u64,
    miss17: u64,
    exact_bad: u64,
    exact_checked: u64,
    need: [u64; NEED_BUCKETS.len()],
}

/// (value desc, index asc) order of the `n` best of `values`, as indices.
fn top_by_value(values: &[f32], n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).filter(|&i| !values[i].is_nan()).collect();
    let cmp = |&a: &usize, &b: &usize| {
        values[b]
            .partial_cmp(&values[a])
            .expect("no NaN")
            .then(a.cmp(&b))
    };
    let n = n.min(order.len());
    order.select_nth_unstable_by(n - 1, cmp);
    order.truncate(n);
    order.sort_by(cmp);
    order
}

fn record(stats: &mut [PosStats], probe: &hipfire_arch_qwen4::RankHeadProbe) {
    let (vocab, k, n) = (probe.vocab, probe.k, probe.candidates);
    for row in 0..probe.rows {
        let s = &mut stats[row];
        s.rows += 1;
        let ranked_ids = &probe.ranked_ids[row * k..(row + 1) * k];
        let ranked_vals = &probe.ranked_vals[row * k..(row + 1) * k];
        let dense_ids = &probe.dense_ids[row * k..(row + 1) * k];
        let dense_vals = &probe.dense_vals[row * k..(row + 1) * k];
        if ranked_ids[0] == -1 {
            s.marked += 1;
        } else if ranked_ids == dense_ids
            && ranked_vals
                .iter()
                .zip(dense_vals)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            s.identical += 1;
        } else {
            s.different += 1;
        }
        let dense = &probe.dense[row * vocab..(row + 1) * vocab];
        let approx = &probe.approx[row * vocab..(row + 1) * vocab];
        let cand = &probe.cand[row * n..(row + 1) * n];
        let exact = &probe.exact[row * n..(row + 1) * n];
        let in_cand: std::collections::HashSet<i32> = cand.iter().copied().collect();
        // True top-17 of the dense logits.
        let top17 = top_by_value(dense, K + 1);
        if top17[..K].iter().any(|&i| !in_cand.contains(&(i as i32))) {
            s.miss16 += 1;
        }
        if top17.iter().any(|&i| !in_cand.contains(&(i as i32))) {
            s.miss17 += 1;
        }
        for (c, &token) in cand.iter().enumerate() {
            s.exact_checked += 1;
            if dense[token as usize].to_bits() != exact[c].to_bits() {
                s.exact_bad += 1;
            }
        }
        // Approximate rank of each true top-16 member: the smallest N holding them all.
        let approx_order = top_by_value(approx, vocab.min(16384));
        let mut position = vec![usize::MAX; vocab];
        for (rank, &i) in approx_order.iter().enumerate() {
            position[i] = rank;
        }
        let worst = top17[..K].iter().map(|&i| position[i]).max().unwrap_or(0);
        let bucket = NEED_BUCKETS
            .iter()
            .position(|&limit| worst != usize::MAX && worst < limit)
            .unwrap_or(NEED_BUCKETS.len() - 1);
        s.need[bucket] += 1;
    }
}

fn pos_json(stats: &[PosStats]) -> Vec<Value> {
    stats
        .iter()
        .enumerate()
        .filter(|(_, s)| s.rows > 0)
        .map(|(i, s)| {
            json!({
                "draft_row": i + 1,
                "rows": s.rows,
                "identical": s.identical,
                "marked_dense_fallback": s.marked,
                "different": s.different,
                "miss16": s.miss16,
                "miss16_rate": s.miss16 as f64 / s.rows as f64,
                "miss17": s.miss17,
                "exact_checked": s.exact_checked,
                "exact_bad": s.exact_bad,
                "need_hist": NEED_BUCKETS
                    .iter()
                    .zip(s.need)
                    .map(|(&limit, count)| {
                        let label = if limit == usize::MAX {
                            "over 16384".to_string()
                        } else {
                            format!("< {limit}")
                        };
                        json!({ "approx_rank": label, "rows": count })
                    })
                    .collect::<Vec<_>>(),
            })
        })
        .collect()
}

fn main() -> Result<(), String> {
    let args = parse_args()?;
    let (mut gpu, mut bundle, tokenizer) = load(&args)?;
    let draft = args.draft.to_str().ok_or("draft path is not UTF-8")?;
    let mut spec = build_dflash2_speculator(&mut gpu, draft, &mut bundle, args.n_ctx, BLOCK)?;

    let stats = Arc::new(Mutex::new(vec![PosStats::default(); BLOCK - 1]));
    let windows = Arc::new(Mutex::new(0u64));
    let hook_stats = Arc::clone(&stats);
    let hook_windows = Arc::clone(&windows);
    set_head_hook(Some(Box::new(move |gpu, target, hidden, rows| {
        let bundle = target
            .as_any_mut()
            .downcast_mut::<Qwen4Bundle>()
            .ok_or("the target is not a Qwen4Bundle")?;
        let probe = bundle
            .dflash_rank_head_probe(gpu, hidden, rows, K)
            .map_err(es)?
            .ok_or("the ranked head does not apply (needs exact gfx1201 and the 35B MQ6 head)")?;
        record(&mut hook_stats.lock().unwrap(), &probe);
        *hook_windows.lock().unwrap() += 1;
        Ok(())
    })));

    let never = || false;
    let mut generated = 0usize;
    for prompt_file in &args.prompts {
        let text = std::fs::read_to_string(prompt_file).map_err(es)?;
        let prompt = tokenizer.encode(&text);
        let first = spec
            .prefill(
                &mut gpu,
                &mut bundle,
                &prompt,
                &prompt,
                0,
                false,
                None,
                &never,
            )
            .and_then(|outcome| outcome.into_first_token())?;
        let mut stream = vec![first];
        while stream.len() < args.tokens {
            let position = prompt.len() + stream.len() - 1;
            let seed = *stream.last().expect("non-empty");
            let step = spec.step(
                &mut gpu,
                &mut bundle,
                position,
                seed,
                &stream,
                None,
                0.0,
                args.tokens - stream.len() + 1,
            )?;
            stream.extend_from_slice(&step.emit);
        }
        generated += stream.len();
        eprintln!(
            "{}: {} prompt tokens, {} generated, {} windows so far",
            prompt_file.display(),
            prompt.len(),
            stream.len(),
            *windows.lock().unwrap()
        );
    }
    set_head_hook(None);
    spec.free(&mut gpu);

    let stats = stats.lock().unwrap().clone();
    let total = stats.iter().fold(PosStats::default(), |mut t, s| {
        t.rows += s.rows;
        t.identical += s.identical;
        t.marked += s.marked;
        t.different += s.different;
        t.miss16 += s.miss16;
        t.miss17 += s.miss17;
        t.exact_bad += s.exact_bad;
        t.exact_checked += s.exact_checked;
        for (a, b) in t.need.iter_mut().zip(s.need) {
            *a += b;
        }
        t
    });
    let report = json!({
        "windows": *windows.lock().unwrap(),
        "tokens_generated": generated,
        "candidates": rdna_compute::rank_head::RANK_HEAD_CANDIDATES,
        "k": K,
        "total": pos_json(&[total])[0].clone(),
        "per_draft_row": pos_json(&stats),
    });
    std::fs::write(
        &args.out,
        serde_json::to_string_pretty(&report).map_err(es)?,
    )
    .map_err(es)?;
    println!("{}", serde_json::to_string_pretty(&report).map_err(es)?);
    Ok(())
}
