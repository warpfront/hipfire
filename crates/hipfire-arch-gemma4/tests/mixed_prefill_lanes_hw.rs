// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-1500 hardware E1 exactness gate for:
//! 1. Direct-stride 128-row and 192-row capped prefill against uncapped 256-row prefill
//!    (with KV buffer refill between runs so stale bytes cannot mask a skipped write).
//! 2. Mixed prefill + 4 active AR decode lanes (`128+4`, `192+4`, `256+4`) in one forward:
//!    measures whether rows `0..prompt.len()` Q8 KV bytes (all layers, K & V) and last-row
//!    logits match uncapped prefill, and compares the 4 decode lanes' outputs against
//!    standalone `step_lanes`.
//!
//! `#[ignore]`d: needs gfx1151 and `HIPFIRE_GEMMA4_CACHE_MODEL`. Hold the halo GPU lock.

use hipfire_arch_gemma4::{bundle::Gemma4Bundle, Gemma4Config, Gemma4State, Gemma4Weights};
use hipfire_runtime::{
    device_mesh::DeviceMesh,
    hfq::HfqFile,
    lane_store::stage_lanes,
    mesh_family::{DecodeOut, LanePick, MeshFamily, MeshRunner},
    multi_gpu::Gpus,
    serve_contract::CacheDomain,
    session_cache::{SessionCache, SessionRoute},
    tokenizer::Tokenizer,
};
use rdna_compute::Gpu;

const MAX_SEQ: usize = 4608;
fn hardware_fixture() -> (Gpu, Gemma4Bundle, DeviceMesh, Tokenizer, CacheDomain) {
    let path = std::env::var_os("HIPFIRE_GEMMA4_CACHE_MODEL").unwrap();
    let mut gpu = Gpu::init().unwrap();
    assert!(!gpu.arch.is_empty());
    println!("E1_GPU|arch={}", gpu.arch);
    let hfq = HfqFile::open(std::path::Path::new(&path)).unwrap();
    let cfg = Gemma4Config::from_hfq(&hfq).unwrap();
    let weights = Gemma4Weights::load(&hfq, &cfg, &mut gpu).unwrap();
    let state = Gemma4State::new_with_max_seq(&mut gpu, &cfg, MAX_SEQ).unwrap();
    let bundle = Gemma4Bundle::new(cfg, weights, state, &gpu);
    let mesh = DeviceMesh::single().unwrap();
    let tokenizer = Tokenizer::from_hfq_metadata(&hfq.metadata_json).unwrap();
    let domain = CacheDomain::for_model(&hfq, &tokenizer, None, "gemma4", 0);
    (gpu, bundle, mesh, tokenizer, domain)
}

fn tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed;
    let mut t: Vec<u32> = (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            1000 + ((s >> 33) % 150_000) as u32
        })
        .collect();
    t[0] = 2;
    t
}

/// Fill resident KV buffers with a non-zero sentinel pattern between runs so a
/// skipped KV write cannot silently inherit the previous run's bytes.
fn poison_resident_kv(gpu: &mut Gpu, state: &mut Gemma4State, byte: u8) {
    for kv in [&state.kv_sliding, &state.kv_full] {
        let row_bytes = kv.n_kv_heads * (kv.head_dim / 32) * 34;
        let fill = vec![byte; kv.max_seq * row_bytes];
        for t in kv.k_gpu.iter().chain(&kv.v_gpu) {
            gpu.hip
                .memcpy_htod(&t.buf, &fill[..t.buf.size().min(fill.len())])
                .unwrap();
        }
    }
}

fn kv_rows(gpu: &Gpu, state: &Gemma4State, rows: usize) -> (Vec<u8>, Vec<(String, usize)>) {
    let (mut bytes, mut segments) = (Vec::new(), Vec::new());
    for (name, kv) in [("sliding", &state.kv_sliding), ("full", &state.kv_full)] {
        let row_bytes = kv.n_kv_heads * (kv.head_dim / 32) * 34;
        for (side, tensors) in [("k", &kv.k_gpu), ("v", &kv.v_gpu)] {
            for (layer, t) in tensors.iter().enumerate() {
                bytes.extend_from_slice(&gpu.download_raw_bytes(t).unwrap()[..rows * row_bytes]);
                segments.push((format!("{name}.{side}[{layer}]"), row_bytes));
            }
        }
    }
    (bytes, segments)
}

struct Run {
    rows: usize,
    kv: Vec<u8>,
    segments: Vec<(String, usize)>,
    logits: Vec<f32>,
    chunks: Vec<usize>,
}

fn first_kv_diff(a: &Run, b: &Run) -> Option<(String, usize)> {
    let diff_count = a.kv.iter().zip(&b.kv).filter(|(x, y)| x != y).count();
    if diff_count == 0 {
        return None;
    }
    let at = a.kv.iter().zip(&b.kv).position(|(x, y)| x != y)?;
    let mut base = 0;
    for (name, row_bytes) in &a.segments {
        let size = row_bytes * a.rows;
        if at < base + size {
            return Some((
                format!("{name} row {} byte {}", (at - base) / row_bytes, at - base),
                diff_count,
            ));
        }
        base += size;
    }
    Some((format!("byte {at}"), diff_count))
}

fn logit_stats(a: &[f32], b: &[f32]) -> (bool, usize, f32, f64, bool) {
    let exact = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let mut max_abs = 0.0f32;
    let mut diff_cnt = 0usize;
    for (&x, &y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            diff_cnt += 1;
        }
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
    }
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.total_cmp(y))
            .map(|(i, _)| i)
            .unwrap()
    };
    let top1_eq = argmax(a) == argmax(b);
    let log_softmax = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
        v.iter().map(|&x| x as f64 - lse).collect::<Vec<f64>>()
    };
    let lp = log_softmax(a);
    let lq = log_softmax(b);
    let kld: f64 = lp
        .iter()
        .zip(&lq)
        .map(|(&p, &q)| p.exp() * (p - q))
        .sum::<f64>()
        .max(0.0);
    (exact, diff_cnt, max_abs, kld, top1_eq)
}

fn engine_prefill(
    gpu: &mut Gpu,
    bundle: &mut Gemma4Bundle,
    mesh: &DeviceMesh,
    prompt: &[u32],
    reused: Option<usize>,
    limit: usize,
) -> Result<Run, String> {
    engine_prefill_schedule(gpu, bundle, mesh, prompt, reused, &[limit])
}

fn engine_prefill_schedule(
    gpu: &mut Gpu,
    bundle: &mut Gemma4Bundle,
    mesh: &DeviceMesh,
    prompt: &[u32],
    reused: Option<usize>,
    limits: &[usize],
) -> Result<Run, String> {
    let n_layers = bundle.config.n_layers;
    Gpus::lend_single(gpu, mesh, n_layers, |gpus| {
        let mut runner = MeshRunner::new(mesh.clone())?;
        let request = runner.begin(&*bundle, gpus)?;
        if let Some(reused) = reused {
            bundle.begin_prompt(gpus, prompt, reused)?;
        }
        let (mut start, mut chunks, mut step) = (bundle.position(), Vec::new(), 0usize);
        let logits = loop {
            let limit = limits[step % limits.len()];
            step += 1;
            let (end, logits) = runner.prompt_epoch(&request, &mut *bundle, gpus, prompt, limit)?;
            chunks.push(end - start);
            start = end;
            if let Some(logits) = logits {
                break logits;
            }
        };
        let (kv, segments) = kv_rows(&gpus.devices[0], &bundle.state, prompt.len());
        runner.end(request, gpus)?;
        Ok(Run {
            rows: prompt.len(),
            kv,
            segments,
            logits,
            chunks,
        })
    })
}

fn mixed_prefill_with_lanes(
    gpu: &mut Gpu,
    bundle: &mut Gemma4Bundle,
    mesh: &DeviceMesh,
    prompt: &[u32],
    limit: usize,
    lane_prompts: &[Vec<u32>],
) -> Result<(Run, Vec<Vec<u32>>), String> {
    mixed_prefill_with_lanes_schedule(gpu, bundle, mesh, prompt, &[limit], lane_prompts)
}

fn mixed_prefill_with_lanes_resume(
    gpu: &mut Gpu,
    bundle: &mut Gemma4Bundle,
    mesh: &DeviceMesh,
    prompt: &[u32],
    resume: usize,
    limits: &[usize],
    lane_prompts: &[Vec<u32>],
) -> Result<(Run, Vec<Vec<u32>>), String> {
    let n_layers = bundle.config.n_layers;
    Gpus::lend_single(gpu, mesh, n_layers, |gpus| {
        let mut runner = MeshRunner::new(mesh.clone())?;
        let mut seeds = Vec::with_capacity(lane_prompts.len());
        for (i, lp) in lane_prompts.iter().enumerate() {
            let req = runner.begin(&*bundle, gpus)?;
            bundle.begin_prompt(gpus, lp, 0)?;
            let logits = loop {
                let (_, logits) = runner.prompt_epoch(&req, &mut *bundle, gpus, lp, usize::MAX)?;
                if let Some(l) = logits {
                    break l;
                }
            };
            let first = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(idx, _)| idx as u32)
                .unwrap();
            let tag = (i + 1) as u64;
            bundle
                .mesh_lanes()
                .ok_or("no lanes")?
                .park(gpus, tag, lp, &[], first, 64)
                .map_err(|e| format!("park lane {tag}: {e}"))?;
            seeds.push(first);
            runner.end(req, gpus)?;
        }

        poison_resident_kv(&mut gpus.devices[0], &mut bundle.state, 0xA5);
        if resume > 0 {
            bundle.prefill(&mut gpus.devices[0], &prompt[..resume], 0, SessionRoute::Ar)?;
        }
        let request = runner.begin(&*bundle, gpus)?;
        // `prefill` leaves a live prefix, not a session snapshot for reused>0.
        if resume == 0 {
            bundle.begin_prompt(gpus, prompt, 0)?;
        }
        let mut start = bundle.position();
        if start != resume {
            return Err(format!(
                "E1_MIX_RESUME expected production prefill at {resume}, got {start}"
            ));
        }
        let (mut chunks, mut step) = (Vec::new(), 0usize);
        let mut lane_tokens: Vec<Vec<u32>> = seeds.iter().map(|&s| vec![s]).collect();
        let mut cur_toks = seeds;
        let logits = loop {
            let limit = limits[step % limits.len()];
            step += 1;
            let lane_rows: Vec<(u64, u32, LanePick)> = cur_toks
                .iter()
                .enumerate()
                .map(|(i, &tok)| ((i + 1) as u64, tok, LanePick::Top1))
                .collect();
            let mixed_res = bundle
                .mesh_lanes()
                .ok_or("no lanes")?
                .step_lanes_with_prompt(gpus, &request, prompt, limit, &lane_rows)?;
            let (end, maybe_logits) = if let Some(((end, maybe_logits), outs)) = mixed_res {
                for (i, out) in outs.into_iter().enumerate() {
                    let DecodeOut::Top1(next) = out else {
                        return Err("expected Top1".into());
                    };
                    cur_toks[i] = next;
                    lane_tokens[i].push(next);
                }
                (end, maybe_logits)
            } else {
                runner.prompt_epoch(&request, &mut *bundle, gpus, prompt, limit)?
            };
            chunks.push(end - start);
            start = end;
            if let Some(logits) = maybe_logits {
                break logits;
            }
        };
        let (kv, segments) = kv_rows(&gpus.devices[0], &bundle.state, prompt.len());
        for i in 0..lane_prompts.len() {
            bundle.mesh_lanes().unwrap().free_lane((i + 1) as u64);
        }
        runner.end(request, gpus)?;
        Ok((
            Run {
                rows: prompt.len(),
                kv,
                segments,
                logits,
                chunks,
            },
            lane_tokens,
        ))
    })
}

fn mixed_prefill_with_lanes_schedule(
    gpu: &mut Gpu,
    bundle: &mut Gemma4Bundle,
    mesh: &DeviceMesh,
    prompt: &[u32],
    limits: &[usize],
    lane_prompts: &[Vec<u32>],
) -> Result<(Run, Vec<Vec<u32>>), String> {
    mixed_prefill_with_lanes_resume(gpu, bundle, mesh, prompt, 0, limits, lane_prompts)
}

/// Compare one mixed `P + 4` step with a standalone `LaneRows` step (`4`),
/// replaying the reference lane seeds so both forwards consume identical tokens.
fn one_step_lane_logits(
    gpu: &mut Gpu,
    bundle: &mut Gemma4Bundle,
    mesh: &DeviceMesh,
    lane_prompts: &[Vec<u32>],
    mixed_prompt: Option<(&[u32], usize)>,
    seed_tokens: Option<&[u32]>,
) -> Result<(Vec<Vec<f32>>, Vec<u32>), String> {
    if seed_tokens.is_some_and(|seeds| seeds.len() != lane_prompts.len()) {
        return Err("lane seed count differs from prompt count".into());
    }
    let n_layers = bundle.config.n_layers;
    Gpus::lend_single(gpu, mesh, n_layers, |gpus| {
        let mut runner = MeshRunner::new(mesh.clone())?;
        let mut seeds = Vec::with_capacity(lane_prompts.len());
        for (i, lp) in lane_prompts.iter().enumerate() {
            let req = runner.begin(&*bundle, gpus)?;
            bundle.begin_prompt(gpus, lp, 0)?;
            let logits = loop {
                let (_, logits) = runner.prompt_epoch(&req, &mut *bundle, gpus, lp, usize::MAX)?;
                if let Some(l) = logits {
                    break l;
                }
            };
            let first = match seed_tokens {
                Some(seeds) => seeds[i],
                None => logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(idx, _)| idx as u32)
                    .unwrap(),
            };
            let tag = (i + 1) as u64;
            bundle
                .mesh_lanes()
                .ok_or("no lanes")?
                .park(gpus, tag, lp, &[], first, 64)
                .map_err(|e| format!("park lane {tag}: {e}"))?;
            seeds.push(first);
            runner.end(req, gpus)?;
        }
        let lane_rows: Vec<(u64, u32, LanePick)> = seeds
            .iter()
            .enumerate()
            .map(|(i, &tok)| ((i + 1) as u64, tok, LanePick::GreedyLogits))
            .collect();
        let outs = if let Some((prompt, limit)) = mixed_prompt {
            let req = runner.begin(&*bundle, gpus)?;
            bundle.begin_prompt(gpus, prompt, 0)?;
            let Some((_, outs)) = bundle
                .mesh_lanes()
                .ok_or("no lanes")?
                .step_lanes_with_prompt(gpus, &req, prompt, limit, &lane_rows)?
            else {
                return Err("expected mixed step to admit".into());
            };
            runner.end(req, gpus)?;
            outs
        } else {
            bundle
                .mesh_lanes()
                .ok_or("no lanes")?
                .step_lanes(gpus, &lane_rows)?
        };
        for i in 0..lane_prompts.len() {
            bundle.mesh_lanes().unwrap().free_lane((i + 1) as u64);
        }
        let logits = outs
            .into_iter()
            .map(|out| match out {
                DecodeOut::Logits(v) => Ok(v),
                _ => Err("expected GreedyLogits output".into()),
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok((logits, seeds))
    })
}

fn standalone_lanes_decode(
    gpu: &mut Gpu,
    bundle: &mut Gemma4Bundle,
    mesh: &DeviceMesh,
    lane_prompts: &[Vec<u32>],
    steps: usize,
) -> Result<Vec<Vec<u32>>, String> {
    let n_layers = bundle.config.n_layers;
    Gpus::lend_single(gpu, mesh, n_layers, |gpus| {
        let mut runner = MeshRunner::new(mesh.clone())?;
        let mut cur_toks = Vec::with_capacity(lane_prompts.len());
        for (i, lp) in lane_prompts.iter().enumerate() {
            let req = runner.begin(&*bundle, gpus)?;
            bundle.begin_prompt(gpus, lp, 0)?;
            let logits = loop {
                let (_, logits) = runner.prompt_epoch(&req, &mut *bundle, gpus, lp, usize::MAX)?;
                if let Some(l) = logits {
                    break l;
                }
            };
            let first = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(idx, _)| idx as u32)
                .unwrap();
            let tag = (i + 1) as u64;
            bundle
                .mesh_lanes()
                .ok_or("no lanes")?
                .park(gpus, tag, lp, &[], first, 64)
                .map_err(|e| format!("park lane {tag}: {e}"))?;
            cur_toks.push(first);
            runner.end(req, gpus)?;
        }
        let mut lane_tokens: Vec<Vec<u32>> = cur_toks.iter().map(|&s| vec![s]).collect();
        for _ in 0..steps {
            let lane_rows: Vec<(u64, u32, LanePick)> = cur_toks
                .iter()
                .enumerate()
                .map(|(i, &tok)| ((i + 1) as u64, tok, LanePick::Top1))
                .collect();
            let outs = bundle
                .mesh_lanes()
                .ok_or("no lanes")?
                .step_lanes(gpus, &lane_rows)?;
            for (i, out) in outs.into_iter().enumerate() {
                let DecodeOut::Top1(next) = out else {
                    return Err("expected Top1".into());
                };
                cur_toks[i] = next;
                lane_tokens[i].push(next);
            }
        }
        for i in 0..lane_prompts.len() {
            bundle.mesh_lanes().unwrap().free_lane((i + 1) as u64);
        }
        Ok(lane_tokens)
    })
}

#[test]
#[ignore = "needs gfx1151 and HIPFIRE_GEMMA4_CACHE_MODEL"]
fn e1_separate_128_192_exactness() {
    let (mut gpu, mut bundle, mesh, _, domain) = hardware_fixture();

    // Part 1: Separate capped prefill (128 and 192 direct stride) vs uncapped 256,
    // with KV sentinel poison between runs.
    let plain_cases = [
        ("cold 2330, 26-row tail", 2330, 0),
        ("resume 100 off grid to 2330", 2330, 100),
        ("resume 192 on grid to 2330", 2330, 192),
    ];
    for (idx, (name, len, resume)) in plain_cases.iter().enumerate() {
        let prompt = tokens(1500 + idx as u64, *len);
        let run_one = |gpu: &mut Gpu, bundle: &mut Gemma4Bundle, limit: usize, fill: u8| {
            poison_resident_kv(gpu, &mut bundle.state, fill);
            let reused = if *resume > 0 {
                bundle
                    .prefill(gpu, &prompt[..*resume], 0, SessionRoute::Ar)
                    .unwrap();
                None
            } else {
                Some(0)
            };
            engine_prefill(gpu, bundle, &mesh, &prompt, reused, limit).unwrap()
        };
        let uncapped = run_one(&mut gpu, &mut bundle, usize::MAX, 0x5A);
        for limit in [128usize, 192] {
            let capped = run_one(&mut gpu, &mut bundle, limit, 0xA5);
            let kv_diff = first_kv_diff(&uncapped, &capped);
            let (l_exact, l_diffs, l_max, kld, top1) =
                logit_stats(&uncapped.logits, &capped.logits);
            println!(
                "E1_SEP|{name}|limit={limit}|u_chunks={:?}|c_chunks={:?}|kv_exact={}|kv_diff={:?}|logits_exact={l_exact}|l_diffs={l_diffs}|max_abs={l_max:.3e}|kld={kld:.3e}|top1_eq={top1}",
                uncapped.chunks, capped.chunks, kv_diff.is_none(), kv_diff
            );
            assert!(
                kv_diff.is_none(),
                "{name} limit={limit}: KV diff {kv_diff:?}"
            );
            assert!(l_exact, "{name} limit={limit}: logits diff max={l_max}");
        }
    }

    // Attach session cache and test cached cases for 128 and 192.
    let budget = u64::try_from(8 * bundle.session_snapshot_bytes()).unwrap();
    bundle.attach_session_cache(SessionCache::new(domain, budget));

    for (idx, (name, len)) in [
        ("cached 2062", 2062usize),
        ("cached 2200", 2200),
        ("cached 2262", 2262),
    ]
    .iter()
    .enumerate()
    {
        let prompt = tokens(1600 + idx as u64, *len);
        poison_resident_kv(&mut gpu, &mut bundle.state, 0x5A);
        let uncapped =
            engine_prefill(&mut gpu, &mut bundle, &mesh, &prompt, Some(0), usize::MAX).unwrap();
        for limit in [128usize, 192] {
            poison_resident_kv(&mut gpu, &mut bundle.state, 0xA5);
            let capped =
                engine_prefill(&mut gpu, &mut bundle, &mesh, &prompt, Some(0), limit).unwrap();
            let kv_diff = first_kv_diff(&uncapped, &capped);
            let (l_exact, l_diffs, l_max, kld, top1) =
                logit_stats(&uncapped.logits, &capped.logits);
            println!(
                "E1_SEP|{name}|limit={limit}|u_chunks={:?}|c_chunks={:?}|kv_exact={}|kv_diff={:?}|logits_exact={l_exact}|l_diffs={l_diffs}|max_abs={l_max:.3e}|kld={kld:.3e}|top1_eq={top1}",
                uncapped.chunks, capped.chunks, kv_diff.is_none(), kv_diff
            );
            assert!(
                kv_diff.is_none(),
                "{name} limit={limit}: KV diff {kv_diff:?}"
            );
            assert!(l_exact, "{name} limit={limit}: logits diff max={l_max}");
        }
    }

    // Part 3: Dynamic mid-prompt width switching across the snapshot boundary.
    // The separate-path schedule stays in this default E1 test.
    let dyn_prompt = tokens(4000, 2200);
    poison_resident_kv(&mut gpu, &mut bundle.state, 0x5A);
    let dyn_ref = engine_prefill(
        &mut gpu,
        &mut bundle,
        &mesh,
        &dyn_prompt,
        Some(0),
        usize::MAX,
    )
    .unwrap();

    let sep_schedule = [256usize, 128, 192, 64, 128, 256];
    poison_resident_kv(&mut gpu, &mut bundle.state, 0xA5);
    let sep_dyn = engine_prefill_schedule(
        &mut gpu,
        &mut bundle,
        &mesh,
        &dyn_prompt,
        Some(0),
        &sep_schedule,
    )
    .unwrap();
    let kv_diff = first_kv_diff(&dyn_ref, &sep_dyn);
    let (l_exact, l_diffs, l_max, kld, top1) = logit_stats(&dyn_ref.logits, &sep_dyn.logits);
    println!(
        "E1_SEP_DYN|dyn 2200|schedule={sep_schedule:?}|chunks={:?}|kv_exact={}|kv_diff={:?}|logits_exact={l_exact}|l_diffs={l_diffs}|max_abs={l_max:.3e}|kld={kld:.3e}|top1_eq={top1}",
        sep_dyn.chunks,
        kv_diff.is_none(),
        kv_diff,
    );
    assert!(kv_diff.is_none(), "E1_SEP_DYN KV diff: {kv_diff:?}");
    assert!(l_exact, "E1_SEP_DYN logits diff max={l_max}");
}

#[test]
#[ignore = "experimental fused-only gates; needs gfx1151 and HIPFIRE_GEMMA4_CACHE_MODEL"]
fn e1_experimental_mixed_prefill_lanes_exactness() {
    let (mut gpu, mut bundle, mesh, tokenizer, domain) = hardware_fixture();
    let budget = u64::try_from(8 * bundle.session_snapshot_bytes()).unwrap();
    bundle.attach_session_cache(SessionCache::new(domain, budget));
    // Part 2: Mixed prefill + 4 active AR decode lanes (128+4, 192+4, 256+4),
    // with the session cache attached (so 1024/2048 snapshot boundaries are active!).
    stage_lanes(&mut bundle, &mut gpu, 8, false, None).unwrap();

    let lane_prompts: Vec<Vec<u32>> = (0..4).map(|i| tokens(2000 + i as u64, 48)).collect();
    for (idx, (name, len)) in [("mixed 2062", 2062usize), ("mixed 2200", 2200)]
        .iter()
        .enumerate()
    {
        let prompt = tokens(3000 + idx as u64, *len);
        poison_resident_kv(&mut gpu, &mut bundle.state, 0x5A);
        let uncapped =
            engine_prefill(&mut gpu, &mut bundle, &mesh, &prompt, Some(0), usize::MAX).unwrap();

        for limit in [128usize, 192, 256] {
            let (mixed, mixed_lanes) = mixed_prefill_with_lanes(
                &mut gpu,
                &mut bundle,
                &mesh,
                &prompt,
                limit,
                &lane_prompts,
            )
            .unwrap();
            let kv_diff = first_kv_diff(&uncapped, &mixed);
            let (l_exact, l_diffs, l_max, kld, top1) = logit_stats(&uncapped.logits, &mixed.logits);
            let steps = mixed_lanes[0].len() - 1;
            let standalone =
                standalone_lanes_decode(&mut gpu, &mut bundle, &mesh, &lane_prompts, steps)
                    .unwrap();
            let lane_matches: Vec<usize> = mixed_lanes
                .iter()
                .zip(&standalone)
                .map(|(a, b)| a.iter().zip(b).take_while(|(x, y)| x == y).count())
                .collect();
            println!(
                "E1_MIX|{name}|limit={limit}|chunks={:?}|kv_exact={}|kv_diff={:?}|logits_exact={l_exact}|l_diffs={l_diffs}|max_abs={l_max:.3e}|kld={kld:.3e}|top1_eq={top1}|lane_steps={steps}|lane_match_prefix={lane_matches:?}",
                mixed.chunks,
                kv_diff.is_none(),
                kv_diff,
            );
            assert!(
                kv_diff.is_none(),
                "{name} limit={limit}: mixed prefill KV diff {kv_diff:?}"
            );
            assert!(
                l_exact,
                "{name} limit={limit}: mixed prefill logits diff max={l_max}"
            );
            assert!(
                steps >= mixed.chunks.len() - 1,
                "{name} limit={limit}: expected mixed steps on every multi-row chunk, got {steps} of {}",
                mixed.chunks.len()
            );
            assert!(
                lane_matches.iter().all(|&m| m == steps + 1),
                "{name} limit={limit}: mixed lane tokens diverge from the standalone decode (match prefix {lane_matches:?}, {steps} steps)"
            );
        }
    }

    // Compare the mixed dynamic schedule with a separate uncapped reference.
    let dyn_prompt = tokens(4000, 2200);
    poison_resident_kv(&mut gpu, &mut bundle.state, 0x5A);
    let dyn_ref = engine_prefill(
        &mut gpu,
        &mut bundle,
        &mesh,
        &dyn_prompt,
        Some(0),
        usize::MAX,
    )
    .unwrap();
    let mix_schedule = [192usize, 128, 256, 64, 128, 192];
    let (mix_dyn, mix_dyn_lanes) = mixed_prefill_with_lanes_schedule(
        &mut gpu,
        &mut bundle,
        &mesh,
        &dyn_prompt,
        &mix_schedule,
        &lane_prompts,
    )
    .unwrap();
    let kv_diff = first_kv_diff(&dyn_ref, &mix_dyn);
    let (l_exact, l_diffs, l_max, kld, top1) = logit_stats(&dyn_ref.logits, &mix_dyn.logits);
    let steps = mix_dyn_lanes[0].len() - 1;
    let standalone =
        standalone_lanes_decode(&mut gpu, &mut bundle, &mesh, &lane_prompts, steps).unwrap();
    let lane_matches: Vec<usize> = mix_dyn_lanes
        .iter()
        .zip(&standalone)
        .map(|(a, b)| a.iter().zip(b).take_while(|(x, y)| x == y).count())
        .collect();
    println!(
        "E1_MIX_DYN|dyn 2200|schedule={mix_schedule:?}|chunks={:?}|kv_exact={}|kv_diff={:?}|logits_exact={l_exact}|l_diffs={l_diffs}|max_abs={l_max:.3e}|kld={kld:.3e}|top1_eq={top1}|lane_steps={steps}|lane_match_prefix={lane_matches:?}",
        mix_dyn.chunks,
        kv_diff.is_none(),
        kv_diff,
    );
    assert!(kv_diff.is_none(), "E1_MIX_DYN KV diff: {kv_diff:?}");
    assert!(l_exact, "E1_MIX_DYN logits diff max={l_max}");
    assert!(
        steps >= mix_dyn.chunks.len() - 1,
        "E1_MIX_DYN expected mixed steps on every multi-row chunk, got {steps} of {}",
        mix_dyn.chunks.len()
    );
    assert!(
        lane_matches.iter().all(|&m| m == steps + 1),
        "E1_MIX_DYN: mixed lane tokens diverge from the standalone decode (match prefix {lane_matches:?}, {steps} steps)"
    );

    // Part 4 (N5): Off-grid resume (pos=100 -> 2330) mixed with 4 active AR lanes.
    let offgrid_prompt = tokens(4100, 2330);
    poison_resident_kv(&mut gpu, &mut bundle.state, 0x5A);
    bundle
        .prefill(&mut gpu, &offgrid_prompt[..100], 0, SessionRoute::Ar)
        .unwrap();
    let offgrid_ref = engine_prefill(
        &mut gpu,
        &mut bundle,
        &mesh,
        &offgrid_prompt,
        None,
        usize::MAX,
    )
    .unwrap();
    let (offgrid_mix, offgrid_lanes) = mixed_prefill_with_lanes_resume(
        &mut gpu,
        &mut bundle,
        &mesh,
        &offgrid_prompt,
        100,
        &[128],
        &lane_prompts,
    )
    .unwrap();
    let kv_diff = first_kv_diff(&offgrid_ref, &offgrid_mix);
    let (l_exact, l_diffs, l_max, kld, top1) =
        logit_stats(&offgrid_ref.logits, &offgrid_mix.logits);
    let offgrid_steps = offgrid_lanes[0].len() - 1;
    println!(
        "E1_MIX_OFFGRID|resume 100 to 2330|limit=128|u_chunks={:?}|c_chunks={:?}|kv_exact={}|kv_diff={:?}|logits_exact={l_exact}|l_diffs={l_diffs}|max_abs={l_max:.3e}|kld={kld:.3e}|top1_eq={top1}|lane_steps={offgrid_steps}",
        offgrid_ref.chunks,
        offgrid_mix.chunks,
        kv_diff.is_none(),
        kv_diff,
    );
    assert!(kv_diff.is_none(), "E1_MIX_OFFGRID KV diff: {kv_diff:?}");
    assert!(l_exact, "E1_MIX_OFFGRID logits diff max={l_max}");
    assert!(
        offgrid_steps >= offgrid_mix.chunks.len() - 1,
        "E1_MIX_OFFGRID expected mixed steps on multi-row chunks, got {offgrid_steps}"
    );

    // Part 5 (S3): Assert per-lane logit KLD and top-1 agreement of mixed P+4
    // decode rows against standalone 4-lane decode on 4 real English prompts.
    let real_lane_texts = [
        "Explain the difference between a mutex and a semaphore in one short paragraph.",
        "Write a concise Rust function that computes the greatest common divisor of two u64 integers.",
        "List three reasons why paged KV caches reduce memory fragmentation during LLM serving.",
        "Summarize how rotary position embeddings encode relative token distances in attention.",
    ];
    let real_lane_prompts: Vec<Vec<u32>> = real_lane_texts
        .iter()
        .map(|s| tokenizer.encode(s))
        .collect();
    let (standalone_logits, lane_seeds) =
        one_step_lane_logits(&mut gpu, &mut bundle, &mesh, &real_lane_prompts, None, None).unwrap();
    let real_mix_prompt = tokens(4200, 512);
    for limit in [128usize, 192, 256] {
        let (mixed_logits, mixed_seeds) = one_step_lane_logits(
            &mut gpu,
            &mut bundle,
            &mesh,
            &real_lane_prompts,
            Some((&real_mix_prompt, limit)),
            Some(&lane_seeds),
        )
        .unwrap();
        assert_eq!(
            mixed_seeds, lane_seeds,
            "mixed lanes must replay reference seeds"
        );
        assert_eq!(mixed_logits.len(), standalone_logits.len());
        for (i, (ref_row, mix_row)) in standalone_logits.iter().zip(&mixed_logits).enumerate() {
            let (exact, _diffs, max_abs, lane_kld, lane_top1) = logit_stats(ref_row, mix_row);
            println!(
                "E1_MIX_LANE_LOGITS|limit={limit}|lane={i}|max_abs={max_abs:.3e}|kld={lane_kld:.3e}|top1_eq={lane_top1}"
            );
            assert!(
                lane_top1,
                "E1_MIX_LANE_LOGITS limit={limit} lane={i}: top1 mismatch (max_abs={max_abs:.3e}, kld={lane_kld:.3e})"
            );
            assert!(
                lane_kld <= 1e-2,
                "E1_MIX_LANE_LOGITS limit={limit} lane={i}: KLD {lane_kld:.3e} exceeds 1e-2"
            );
            // HIPF-1611 / HIPF-1837 S2: on gfx1151 the mixed lane logits must
            // be bit-identical to the standalone lane decode. HIPF-1666 made
            // the lane hidden states identical, and the HIPF-1611 batched
            // lane LM head must not move a single logit word. This pins the
            // forward.rs batched arm bit for bit through the real forward
            // path (the op-level pin is tests/lane_head_hw.rs).
            if gpu.arch_caps.is_gfx1151() {
                assert!(
                    exact,
                    "E1_MIX_LANE_LOGITS limit={limit} lane={i}: not bit-identical to standalone on gfx1151 (max_abs={max_abs:.3e}, kld={lane_kld:.3e})"
                );
            }
        }
    }
}
