// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte trace of Gemma 4 AR engine lanes (HIPF-938): `--lanes` requests
//! join at staggered steps and finish at different lengths, so sparse lane
//! sets (for example `{0, 2}` and `{0, 2, 3}`) step too. Each line is one
//! committed row: step, request, position, token and the FNV-1a of its
//! logits row (`-` for a `Top1` pick), and at each request's end the FNV-1a
//! of its lane's K/V rows. Two builds are byte-equal on these lanes when
//! their traces without the `ms` lines are equal. A `ms` line gives the wall
//! time of each lane step (it reads its picks back, so it is synchronized).
//! `serve.batch_exact` comes from `HIPFIRE_QWEN4_LANE_ROW_EXACT`, as on the
//! daemon.
//!
//! Usage: lane_parity_gemma4 --model M.mq4 --lanes 4 --pick top1|logits|mixed
//!        [--max-seq 2048] [--decode 48]
//! `mixed` picks `Top1`, `SampledLogits` and `GreedyLogits` by request.

use hipfire_arch_gemma4::config::Gemma4Config;
use hipfire_arch_gemma4::gemma4::{Gemma4State, Gemma4Weights};
use hipfire_arch_gemma4::Gemma4Bundle;
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, MeshLanes};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::session_cache::SessionRoute;

fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

const CUT: [usize; 8] = [0, 32, 8, 16, 24, 4, 28, 12];

fn validate_schedule(
    lanes: usize,
    decode: usize,
    pick_mode: &str,
    max_seq: usize,
) -> Result<(), &'static str> {
    if !matches!(pick_mode, "top1" | "logits" | "mixed") {
        return Err("--pick must be top1, logits, or mixed");
    }
    if lanes == 0 {
        return Err("--lanes must be positive");
    }
    for &cut in CUT.iter().take(lanes.min(CUT.len())) {
        if !matches!(decode.checked_sub(cut), Some(rows) if rows > 0) {
            return Err("--decode must exceed every active lane cut");
        }
    }
    // The cut table repeats every eight lanes, and later lanes have larger bounds.
    for i in lanes.saturating_sub(CUT.len())..lanes {
        let remaining = decode - CUT[i % CUT.len()];
        let join_step = i.checked_mul(3).ok_or("lane schedule overflows")?;
        let _last_step = join_step
            .checked_add(remaining)
            .ok_or("lane schedule overflows")?;
        let prompt_len = i
            .checked_mul(5)
            .and_then(|n| n.checked_add(12))
            .ok_or("lane prompt length overflows")?;
        let end_position = prompt_len
            .checked_add(remaining)
            .ok_or("lane position overflows")?;
        if end_position > max_seq {
            return Err("lane prompt and decode exceed --max-seq");
        }
    }
    Ok(())
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        argv.iter()
            .position(|a| a == name)
            .map(|i| argv[i + 1].clone())
    };
    let model = arg("--model").expect("--model");
    let lanes: usize = arg("--lanes").map_or(4, |s| s.parse().unwrap());
    let pick_mode = arg("--pick").unwrap_or_else(|| "mixed".into());
    let max_seq: usize = arg("--max-seq").map_or(2048, |s| s.parse().unwrap());
    let decode: usize = arg("--decode").map_or(48, |s| s.parse().unwrap());

    if let Err(error) = validate_schedule(lanes, decode, &pick_mode, max_seq) {
        eprintln!("invalid lane schedule: {error}");
        std::process::exit(2);
    }

    let mut gpu = rdna_compute::Gpu::init().expect("gpu");
    let hfq = HfqFile::open(std::path::Path::new(&model)).expect("open");
    let cfg = Gemma4Config::from_hfq(&hfq).expect("config");
    let weights = Gemma4Weights::load(&hfq, &cfg, &mut gpu).expect("weights");
    let state = Gemma4State::new_with_max_seq(&mut gpu, &cfg, max_seq).expect("state");
    let mut bundle = Gemma4Bundle::new(cfg.clone(), weights, state, &gpu);
    let mut gpus = Gpus::single(gpu, cfg.n_layers);
    ArchModel::stage_engine_lanes(&mut bundle, &mut gpus.devices[0], lanes, true, None)
        .expect("gemma4 stages lanes")
        .expect("stage lanes");

    // Request `i`: a prompt of `12 + 5 i` tokens joins at step `3 i` and
    // decodes `decode` rows, minus a per-request cut (lane 1 ends first).
    let prompt = |i: usize| -> Vec<u32> {
        std::iter::once(cfg.bos_token)
            .chain((1..12 + 5 * i).map(|j| {
                // Reduce the indices first so the token pattern cannot overflow.
                let offset = ((i % 20_000) * 7_919 + (j % 20_000) * 4_729) % 20_000;
                100 + offset as u32
            }))
            .collect()
    };
    let pick = |i: usize| match pick_mode.as_str() {
        "top1" => LanePick::Top1,
        "logits" => LanePick::SampledLogits,
        "mixed" => [
            LanePick::Top1,
            LanePick::SampledLogits,
            LanePick::GreedyLogits,
        ][i % 3],
        _ => unreachable!("pick mode validated before GPU setup"),
    };
    // (tag, next token, remaining rows, position)
    let mut live: Vec<(u64, u32, usize, usize)> = Vec::new();
    let mut joined = 0;
    let mut step = 0;
    while joined < lanes || !live.is_empty() {
        while joined < lanes && joined <= step / 3 {
            let i = joined;
            let prompt = prompt(i);
            let logits = bundle
                .prefill(&mut gpus.devices[0], &prompt, 0, SessionRoute::Ar)
                .expect("prefill");
            let first = argmax(&logits);
            println!(
                "step {step} req {i} prefill {} token {first} logits {:016x}",
                prompt.len(),
                fnv(logits.iter().flat_map(|v| v.to_le_bytes()))
            );
            let remaining = decode - CUT[i % CUT.len()];
            MeshLanes::park(
                &mut bundle,
                &mut gpus,
                i as u64,
                &prompt,
                &[],
                first,
                remaining,
            )
            .expect("park");
            live.push((i as u64, first, remaining, prompt.len()));
            joined += 1;
        }
        let rows: Vec<(u64, u32, LanePick)> = live
            .iter()
            .map(|&(tag, token, ..)| (tag, token, pick(tag as usize)))
            .collect();
        let lanes_in_step: Vec<u64> = rows.iter().map(|r| r.0).collect();
        let t = std::time::Instant::now();
        let outs = MeshLanes::step_lanes(&mut bundle, &mut gpus, &rows).expect("step");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("step {step} lanes {lanes_in_step:?}");
        println!("ms step {step} rows {} {ms:.3}", rows.len());
        for (entry, out) in live.iter_mut().zip(outs) {
            let (token, sha) = match out {
                DecodeOut::Top1(token) => (token, "-".to_string()),
                DecodeOut::Logits(row) => (
                    argmax(&row),
                    format!("{:016x}", fnv(row.iter().flat_map(|v| v.to_le_bytes()))),
                ),
                DecodeOut::Device => panic!("lanes return host rows"),
            };
            println!(
                "step {step} req {} pos {} token {token} logits {sha}",
                entry.0, entry.3
            );
            entry.1 = token;
            entry.2 -= 1;
            entry.3 += 1;
        }
        for &(tag, _, remaining, position) in &live {
            if remaining == 0 {
                let kv = bundle
                    .lab_lane_kv_bytes(&mut gpus.devices[0], tag)
                    .expect("lane kv");
                println!(
                    "step {step} req {tag} done pos {position} kv {} bytes {:016x}",
                    kv.len(),
                    fnv(kv)
                );
                MeshLanes::free_lane(&mut bundle, tag);
            }
        }
        live.retain(|entry| entry.2 > 0);
        step += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::validate_schedule;

    #[test]
    fn rejects_invalid_pick_short_rows_and_overflow() {
        let validate_schedule =
            |lanes, decode, pick| super::validate_schedule(lanes, decode, pick, usize::MAX);
        assert!(validate_schedule(1, 48, "unknown").is_err());
        for decode in [0, 31, 32] {
            assert!(validate_schedule(2, decode, "top1").is_err());
        }
        assert!(validate_schedule(2, 33, "top1").is_ok());
        assert!(validate_schedule(usize::MAX, 48, "top1").is_err());
        assert!(validate_schedule(2, usize::MAX, "top1").is_err());
    }

    #[test]
    fn longest_lane_can_finish_exactly_at_capacity() {
        assert!(validate_schedule(4, 48, "mixed", 60).is_err());
        assert!(validate_schedule(4, 48, "mixed", 62).is_ok());
    }
}
