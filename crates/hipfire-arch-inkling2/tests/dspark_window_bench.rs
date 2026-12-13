// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Draft-window efficiency bench and bit-parity checks for the packed
//! Inkling-2-Mini DSpark body (slice BD): the committed-ingest + draft tower +
//! score window per card, the tower's BF16 GEMM shapes at achieved GB/s, a
//! launch-only loop for `rocprofv3 --kernel-trace`, and the fused tower held
//! bit-equal to the reference launch chain.
//!
//! ```text
//! INKLING_DSPARK_TRUNK=.../inkling2-mini-xts-c.hfq \
//! INKLING_DSPARK_SIDECAR=.../inkling2-mini-xts-c-dspark.hfq \
//! INKLING_DSPARK_GEN=$W/runs/gpu/gen INKLING_BD_RECEIPT=out.json \
//!   cargo test --release -p hipfire-arch-inkling2 --test dspark_window_bench -- --ignored --nocapture
//! ```
//!
//! `dspark_window_bench`, `INKLING_BD_MODE`: `timing` (default: window timing),
//! `gemm` (tower GEMM shapes; needs no trunk or sidecar), `loop`
//! (`INKLING_BD_LOOPS` windows, no timing, for the profiler). `INKLING_BD_ROUTE`
//! (`chain` | `fused`) and `INKLING_BD_GEMMS` (`os,ur;os,ur;os,ur;os,ur` for the
//! qkv, o, gate/up and down GEMMs) pick the tower. `tower_parity`: every fused
//! layout against the chain, bit for bit.

use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::dspark_body::{
    load_packed_body, InklingDsparkBody, TowerGemms, TowerRoute, BLOCK, HIDDEN, TAP_ROW, VOCAB,
};
use hipfire_arch_inkling2::dspark_weights::{
    InklingDsparkSource, InklingDsparkTargetIdentity, InklingDsparkWeights,
};
use hipfire_arch_inkling2::gpu::{upload as upload_trunk, Inkling2GpuWeights, Inkling2KvCodec};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_runtime::dspark_core::DsparkCommittedBody;
use rdna_compute::dspark_tower::DsparkGemmCfg;
use rdna_compute::gemm::Bf16SmallRowsProfile;
use rdna_compute::{DType, Gpu, GpuTensor};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const GEN_SLOTS: usize = 12;
/// Slots of visits 5, 23, 41 and the final normalized state.
const CORRECT_SLOTS: [usize; 4] = [1, 6, 9, 11];

fn env(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

fn env_usize(name: &str, d: usize) -> usize {
    std::env::var(name)
        .ok()
        .map(|v| v.parse().expect(name))
        .unwrap_or(d)
}

fn sync(gpu: &Gpu) {
    gpu.hip.device_synchronize().expect("device sync");
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// `blocks` blocks of `reps` timed runs of `f`, each run bracketed by device
/// syncs. The median of the block medians is the figure; min/max of the block
/// medians is the run-to-run spread (the A/A noise of the measurement).
fn time_ms(gpu: &mut Gpu, blocks: usize, reps: usize, mut f: impl FnMut(&mut Gpu)) -> Value {
    for _ in 0..5 {
        f(gpu);
    }
    let mut meds = Vec::new();
    let mut all = Vec::new();
    for _ in 0..blocks {
        let mut ms = Vec::with_capacity(reps);
        for _ in 0..reps {
            sync(gpu);
            let t = std::time::Instant::now();
            f(gpu);
            sync(gpu);
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        all.extend_from_slice(&ms);
        meds.push(median(&mut ms));
    }
    let lo = meds.iter().cloned().fold(f64::MAX, f64::min);
    let hi = meds.iter().cloned().fold(0.0, f64::max);
    let min = all.iter().cloned().fold(f64::MAX, f64::min);
    json!({"median_ms": median(&mut meds), "block_min_ms": lo, "block_max_ms": hi, "min_ms": min, "blocks": blocks, "reps": reps})
}

fn med(v: &Value) -> f64 {
    v["median_ms"].as_f64().unwrap()
}

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

struct Recorded {
    ids: Vec<u32>,
    /// `[rows][N_TAP][HIDDEN]`.
    taps: Vec<f32>,
    rows: usize,
}

fn load_recorded(dir: &Path, name: &str) -> Recorded {
    let v: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join(format!("{name}.json"))).expect("gen json"),
    )
    .expect("gen json");
    let ids: Vec<u32> = serde_json::from_value(v["ids"].clone()).expect("ids");
    let all = read_f32(&dir.join(format!("{name}.taps")));
    let rows = ids.len() - 1;
    assert_eq!(all.len(), rows * GEN_SLOTS * HIDDEN, "{name}: taps size");
    let mut taps = Vec::with_capacity(rows * TAP_ROW);
    for r in 0..rows {
        for &s in &CORRECT_SLOTS {
            let o = (r * GEN_SLOTS + s) * HIDDEN;
            taps.extend_from_slice(&all[o..o + HIDDEN]);
        }
    }
    Recorded { ids, taps, rows }
}

fn upload(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    gpu.upload_f32(v, &[v.len()]).expect("upload")
}

/// The paired trunk on the device and the packed body bound to it.
struct Rig {
    body: InklingDsparkBody,
    gw: Inkling2GpuWeights,
    trunk: PathBuf,
    sidecar: PathBuf,
    _weights: Inkling2Weights,
}

fn load_rig(gpu: &mut Gpu) -> Rig {
    let trunk = env("INKLING_DSPARK_TRUNK");
    let sidecar = env("INKLING_DSPARK_SIDECAR");
    let max_seq = env_usize("INKLING_DSPARK_MAX_SEQ", 4096);
    let hfq = hipfire_runtime::hfq::HfqFile::open(&trunk).expect("trunk");
    let identity = InklingDsparkTargetIdentity::from_trunk(&hfq, InklingDsparkSource::mini())
        .expect("trunk identity");
    let side_hfq = hipfire_runtime::hfq::HfqFile::open(&sidecar).expect("sidecar");
    let draft = InklingDsparkWeights::load(&side_hfq, &identity).expect("sidecar load");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("trunk weights");
    let (gw, _gs) =
        upload_trunk(&weights, &cfg, gpu, max_seq, Inkling2KvCodec::F16).expect("trunk upload");
    let mut body = unsafe { load_packed_body(gpu, &draft, &gw, 1 << 16) }.expect("packed body");
    apply_env(&mut body);
    Rig {
        body,
        gw,
        trunk,
        sidecar,
        _weights: weights,
    }
}

fn free_rig(gpu: &mut Gpu, rig: Rig) {
    // The body borrows the trunk: free it first.
    Box::new(rig.body).free(gpu);
    rig.gw.free_gpu(gpu);
}

fn apply_env(body: &mut InklingDsparkBody) {
    if std::env::var("INKLING_BD_ROUTE").as_deref() == Ok("chain") {
        body.set_route(TowerRoute::Chain);
    }
    // INKLING_BD_GEMMS: any subset of `key=os,ur` (qkv, o, gu, down, kv, ctx) and
    // `fold=os`, `;`-separated, over the arch default.
    if let Ok(v) = std::env::var("INKLING_BD_GEMMS") {
        let mut g = body.tower_gemms();
        for item in v.split(';').filter(|s| !s.is_empty()) {
            let (key, val) = item.split_once('=').expect("key=value");
            if key == "fold" {
                g.fold_os = val.parse().expect("fold os");
                continue;
            }
            let (a, b) = val.split_once(',').expect("os,ur");
            let pair = (a.parse().expect("os"), b.parse().expect("ur"));
            match key {
                "qkv" => g.qkv = pair,
                "o" => g.o = pair,
                "gu" => g.gu = pair,
                "down" => g.down = pair,
                "kv" => g.kv = pair,
                "ctx" => g.ctx = pair,
                _ => panic!("INKLING_BD_GEMMS: unknown key {key}"),
            }
        }
        body.set_tower_gemms(g);
    }
}

/// One all-accept window: commit `n_ingest` rows after `p`, draft the block at
/// the new anchor, score `k` proposals (the pick readback is the window's one
/// sync), then drop the rows again.
#[allow(clippy::too_many_arguments)]
fn window(
    gpu: &mut Gpu,
    body: &mut InklingDsparkBody,
    rows: &GpuTensor,
    x_head: &GpuTensor,
    anchor: u32,
    p: usize,
    n_ingest: usize,
    k: usize,
) {
    body.ingest_committed(gpu, rows, p, n_ingest).unwrap();
    body.draft_block(gpu, anchor, p + n_ingest, x_head).unwrap();
    body.score_block(gpu, x_head, anchor, k).unwrap();
    body.truncate_committed(gpu, p).unwrap();
}

#[test]
#[ignore = "needs the paired trunk and sidecar, the recorded taps and a GPU"]
fn dspark_window_bench() {
    let mode = std::env::var("INKLING_BD_MODE").unwrap_or_else(|_| "timing".into());
    if mode == "gemm" {
        return gemm_shapes();
    }
    if mode == "qgemm" {
        return qgemm_shapes();
    }
    let gen_dir = env("INKLING_DSPARK_GEN");
    let receipt_path = std::env::var("INKLING_BD_RECEIPT").ok().map(PathBuf::from);
    let blocks = env_usize("INKLING_BD_BLOCKS", 5);
    let reps = env_usize("INKLING_BD_REPS", 21);
    let mut gpu = Gpu::init().expect("gpu init");
    let gpu = &mut gpu;
    let arch = gpu.arch.clone();
    let mut rig = load_rig(gpu);
    let body = &mut rig.body;
    let gemms = body.tower_gemms();

    let long = std::env::var("INKLING_DSPARK_TIMING_SEQ").unwrap_or_else(|_| "native_2048".into());
    let rec = load_recorded(&gen_dir, &long);
    let x_head = gpu.alloc_tensor(&[BLOCK * HIDDEN], DType::F32).unwrap();

    if mode == "loop" {
        let p = 2048usize;
        let anchor = rec.ids[p];
        let prefix = upload(gpu, &rec.taps[..p * TAP_ROW]);
        body.ingest_committed(gpu, &prefix, 0, p).unwrap();
        let _ = gpu.free_tensor(prefix);
        let rows = upload(gpu, &rec.taps[p * TAP_ROW..(p + 8) * TAP_ROW]);
        let loops = env_usize("INKLING_BD_LOOPS", 20);
        let k = env_usize("INKLING_BD_K", 3);
        let n = if k == 3 { 4 } else { 8 };
        for _ in 0..loops {
            window(gpu, body, &rows, &x_head, anchor, p, n, k);
        }
        sync(gpu);
        eprintln!("loop: {loops} windows at K={k} on {arch}");
    } else if mode == "pickstats" {
        // Survivors of the pruned pick's norm bound per step, and the pruned device pick against
        // the host pick over recorded windows (every 8 committed rows of each sequence).
        let names: Vec<String> = std::env::var("INKLING_BD_PARITY_SEQS")
            .unwrap_or_else(|_| {
                "native_2048,code_python,explain_concept,creative_short,stepwise_math,translation"
                    .into()
            })
            .split(',')
            .map(str::to_string)
            .collect();
        let mut counts: Vec<Vec<u32>> = vec![Vec::new(); 7];
        let (mut windows, mut mismatches) = (0usize, 0usize);
        for name in &names {
            let rec = load_recorded(&gen_dir, name);
            body.reset(gpu).unwrap();
            let mut done = 0usize;
            while done + 8 < rec.rows.min(4000) {
                let rows = upload(gpu, &rec.taps[done * TAP_ROW..(done + 8) * TAP_ROW]);
                body.ingest_committed(gpu, &rows, done, 8).unwrap();
                let _ = gpu.free_tensor(rows);
                done += 8;
                let p = done;
                if p < 24 {
                    continue;
                }
                let anchor = rec.ids[p];
                body.draft_block(gpu, anchor, p, &x_head).unwrap();
                let mut dev7 = Vec::new();
                for k in 1..=7usize {
                    let t = body.score_block(gpu, &x_head, anchor, k).unwrap().tokens;
                    counts[k - 1].push(body.last_pick_candidates(gpu).unwrap());
                    if k == 7 {
                        dev7 = t;
                    }
                }
                body.set_host_pick(true);
                let host7 = body.score_block(gpu, &x_head, anchor, 7).unwrap().tokens;
                body.set_host_pick(false);
                windows += 1;
                if host7 != dev7 {
                    mismatches += 1;
                }
            }
        }
        let mut summary = Vec::new();
        for (i, c) in counts.iter_mut().enumerate() {
            c.sort_unstable();
            let q = |f: f64| c[((c.len() - 1) as f64 * f) as usize];
            let mean = c.iter().map(|&x| x as f64).sum::<f64>() / c.len() as f64;
            eprintln!(
                "pickstats {arch} step {}: survivors of {VOCAB}: min {} / median {} / mean {:.0} / p95 {} / max {} over {} windows",
                i + 1, c[0], q(0.5), mean, q(0.95), c[c.len() - 1], c.len()
            );
            summary.push(json!({"step": i + 1, "min": c[0], "median": q(0.5), "mean": mean, "p95": q(0.95), "max": c[c.len() - 1]}));
        }
        eprintln!("pickstats {arch}: pruned device picks != host picks in {mismatches} of {windows} windows");
        if let Some(path) = receipt_path {
            std::fs::write(&path, serde_json::to_string_pretty(&json!({"arch": arch, "windows": windows, "mismatched_windows": mismatches, "survivors": summary})).unwrap() + "\n").expect("write receipt");
        }
        assert_eq!(mismatches, 0, "pruned pick must equal the host pick");
    } else if mode == "sweep" {
        // Layout sweep at P = 2048: the tower per (os, ur) layout, the committed ingest per
        // K/V layout, the score per ctx layout and fold width, one knob at a time over the
        // arch default.
        let p = 2048usize;
        let anchor = rec.ids[p];
        body.reset(gpu).unwrap();
        let prefix = upload(gpu, &rec.taps[..p * TAP_ROW]);
        body.ingest_committed(gpu, &prefix, 0, p).unwrap();
        let _ = gpu.free_tensor(prefix);
        let rows = upload(gpu, &rec.taps[p * TAP_ROW..(p + 8) * TAP_ROW]);
        body.set_route(TowerRoute::Fused);
        let base = body.tower_gemms();
        let (sb, sr) = (3usize, 15usize);
        let mut table = Vec::new();
        let mut knob =
            |gpu: &mut Gpu, body: &mut InklingDsparkBody, name: &str, g: TowerGemms, what: &str| {
                body.set_tower_gemms(g);
                let ms = match what {
                    "draft" => time_ms(gpu, sb, sr, |gg| {
                        body.draft_block(gg, anchor, p, &x_head).unwrap()
                    }),
                    "ingest" => time_ms(gpu, sb, sr, |gg| {
                        body.ingest_committed(gg, &rows, p, 4).unwrap();
                        sync(gg);
                        body.truncate_committed(gg, p).unwrap();
                    }),
                    _ => {
                        body.draft_block(gpu, anchor, p, &x_head).unwrap();
                        time_ms(gpu, sb, sr, |gg| {
                            body.score_block(gg, &x_head, anchor, 7).unwrap();
                        })
                    }
                };
                eprintln!(
                    "sweep {arch} {what:<6} {name:<18} {:.3} ms (block spread {:.3}..{:.3})",
                    med(&ms),
                    ms["block_min_ms"].as_f64().unwrap(),
                    ms["block_max_ms"].as_f64().unwrap()
                );
                table.push(json!({"what": what, "knob": name, "ms": ms}));
            };
        for &(os, ur) in &DsparkGemmCfg::LAYOUTS {
            let n8 = ur.min(8);
            for (key, set) in [
                (
                    "qkv",
                    TowerGemms {
                        qkv: (os, n8),
                        ..base
                    },
                ),
                (
                    "o",
                    TowerGemms {
                        o: (os, ur),
                        ..base
                    },
                ),
                (
                    "gu",
                    TowerGemms {
                        gu: (os, n8),
                        ..base
                    },
                ),
                (
                    "down",
                    TowerGemms {
                        down: (os, ur),
                        ..base
                    },
                ),
            ] {
                knob(
                    gpu,
                    body,
                    &format!(
                        "{key} os{os} ur{}",
                        if key == "o" || key == "down" { ur } else { n8 }
                    ),
                    set,
                    "draft",
                );
            }
            knob(
                gpu,
                body,
                &format!("kv os{os} ur{n8}"),
                TowerGemms {
                    kv: (os, n8),
                    ..base
                },
                "ingest",
            );
            knob(
                gpu,
                body,
                &format!("ctx os{os} ur{ur}"),
                TowerGemms {
                    ctx: (os, ur),
                    ..base
                },
                "score",
            );
        }
        for os in [1usize, 2, 4, 8] {
            knob(
                gpu,
                body,
                &format!("fold os{os}"),
                TowerGemms {
                    fold_os: os,
                    ..base
                },
                "score",
            );
        }
        body.set_tower_gemms(base);
        let _ = gpu.free_tensor(rows);
        if let Some(path) = receipt_path {
            std::fs::write(
                &path,
                serde_json::to_string_pretty(&json!({"arch": arch, "sweep": table})).unwrap()
                    + "\n",
            )
            .expect("write receipt");
        }
    } else {
        // INKLING_BD_ROUTES: `,`-separated tower routes timed in this order in one
        // process (`chain`, `fused`; `a,b,a` makes the repeat the A/A noise).
        let routes = std::env::var("INKLING_BD_ROUTES").unwrap_or_else(|_| "current".into());
        let mut variants = Vec::new();
        for route in routes.split(',') {
            match route {
                "chain" => body.set_route(TowerRoute::Chain),
                "fused" => body.set_route(TowerRoute::Fused),
                _ => {}
            }
            let timing = timing_pass(gpu, body, &rec, &x_head, blocks, reps, &arch, route);
            variants.push(json!({"route": route, "timing": timing}));
        }
        if let Some(path) = receipt_path {
            let receipt = json!({
                "schema": "hipfire.inkling2.dspark_window_bench.v2",
                "arch": arch, "trunk": rig.trunk.display().to_string(),
                "sidecar": rig.sidecar.display().to_string(),
                "gemms": format!("{gemms:?}"), "variants": variants,
            });
            std::fs::write(
                &path,
                serde_json::to_string_pretty(&receipt).unwrap() + "\n",
            )
            .expect("write receipt");
        }
    }
    let _ = gpu.free_tensor(x_head);
    free_rig(gpu, rig);
}

#[allow(clippy::too_many_arguments)]
fn timing_pass(
    gpu: &mut Gpu,
    body: &mut InklingDsparkBody,
    rec: &Recorded,
    x_head: &GpuTensor,
    blocks: usize,
    reps: usize,
    arch: &str,
    label: &str,
) -> Vec<Value> {
    let mut timing = Vec::new();
    for &p in &[128usize, 2048] {
        if rec.rows < p + 8 {
            continue;
        }
        let anchor = rec.ids[p];
        body.reset(gpu).unwrap();
        let prefix = upload(gpu, &rec.taps[..p * TAP_ROW]);
        body.ingest_committed(gpu, &prefix, 0, p).unwrap();
        let _ = gpu.free_tensor(prefix);
        let rows = upload(gpu, &rec.taps[p * TAP_ROW..(p + 8) * TAP_ROW]);
        let draft_ms = time_ms(gpu, blocks, reps, |g| {
            body.draft_block(g, anchor, p, x_head).unwrap();
        });
        body.draft_block(gpu, anchor, p, x_head).unwrap();
        let mut score = serde_json::Map::new();
        for &k in &[3usize, 7] {
            score.insert(
                format!("K{k}"),
                time_ms(gpu, blocks, reps, |g| {
                    body.score_block(g, x_head, anchor, k).unwrap();
                }),
            );
        }
        let mut ingest = serde_json::Map::new();
        for &n in &[1usize, 4, 8] {
            ingest.insert(
                format!("{n}_rows"),
                time_ms(gpu, blocks, reps, |g| {
                    body.ingest_committed(g, &rows, p, n).unwrap();
                    sync(g);
                    body.truncate_committed(g, p).unwrap();
                }),
            );
        }
        // The window as the driver runs it: one stream, one sync.
        let mut win = serde_json::Map::new();
        for &(k, n) in &[(3usize, 4usize), (7, 8)] {
            win.insert(
                format!("K{k}"),
                time_ms(gpu, blocks, reps, |g| {
                    window(g, body, &rows, x_head, anchor, p, n, k);
                }),
            );
        }
        let _ = gpu.free_tensor(rows);
        let parts = |k: usize, n: usize| {
            med(&draft_ms) + med(&score[&format!("K{k}")]) + med(&ingest[&format!("{n}_rows")])
        };
        eprintln!(
            "timing {arch} [{label}] P={p}: draft {:.2} ms, score K3 {:.2} / K7 {:.2} ms, ingest 1 {:.2} / 4 {:.2} / 8 {:.2} ms; window (sum of parts) K3 {:.2} / K7 {:.2}; window (one stream) K3 {:.2} / K7 {:.2} ms (block spread K3 {:.2}..{:.2})",
            med(&draft_ms),
            med(&score["K3"]),
            med(&score["K7"]),
            med(&ingest["1_rows"]),
            med(&ingest["4_rows"]),
            med(&ingest["8_rows"]),
            parts(3, 4),
            parts(7, 8),
            med(&win["K3"]),
            med(&win["K7"]),
            win["K3"]["block_min_ms"].as_f64().unwrap(),
            win["K3"]["block_max_ms"].as_f64().unwrap(),
        );
        timing.push(json!({
            "context_rows": p, "draft_block": draft_ms, "score": score, "ingest": ingest,
            "window_one_stream": win,
            "window_sum_of_parts": {"K3": parts(3, 4), "K7": parts(7, 8)},
        }));
    }
    timing
}

/// Everything one window produces, as bits.
#[derive(PartialEq, Debug)]
struct Snap {
    x_head: Vec<u32>,
    frnn: Vec<u32>,
    states: Vec<Vec<u32>>,
    logits: Vec<Vec<u32>>,
    tokens_host: Vec<u32>,
    tokens_dev: Vec<u32>,
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Ingest the prefix (a bulk pass, then a 3-row and a 2-row pass, so the wide
/// and the small-row ingest and the tap ring all run), draft the block and
/// score seven proposals both ways.
fn snap(
    gpu: &mut Gpu,
    body: &mut InklingDsparkBody,
    rec: &Recorded,
    p: usize,
    x_head: &GpuTensor,
) -> Snap {
    let anchor = rec.ids[p];
    body.reset(gpu).unwrap();
    let bulk = p - 5;
    let prefix = upload(gpu, &rec.taps[..bulk * TAP_ROW]);
    body.ingest_committed(gpu, &prefix, 0, bulk).unwrap();
    let _ = gpu.free_tensor(prefix);
    for (a, b) in [(bulk, bulk + 3), (bulk + 3, p)] {
        let rows = upload(gpu, &rec.taps[a * TAP_ROW..b * TAP_ROW]);
        body.ingest_committed(gpu, &rows, a, b - a).unwrap();
        let _ = gpu.free_tensor(rows);
    }
    // Poison the output so an unwritten element cannot pass as equal.
    let nan = upload(gpu, &vec![f32::NAN; BLOCK * HIDDEN]);
    gpu.memcpy_dtod_at_auto(&x_head.buf, 0, &nan.buf, 0, BLOCK * HIDDEN * 4)
        .unwrap();
    let _ = gpu.free_tensor(nan);
    body.draft_block(gpu, anchor, p, x_head).unwrap();
    let x = bits(&gpu.download_f32(x_head).unwrap());
    body.set_trace(true);
    let tokens_host = body.score_block(gpu, x_head, anchor, 7).unwrap().tokens;
    let t = body.trace().clone();
    body.set_trace(false);
    let tokens_dev = body.score_block(gpu, x_head, anchor, 7).unwrap().tokens;
    Snap {
        x_head: x,
        frnn: bits(&t.frnn),
        states: t.states.iter().map(|s| bits(s)).collect(),
        logits: t.logits.iter().map(|s| bits(s)).collect(),
        tokens_host,
        tokens_dev,
    }
}

fn diff_words(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

/// The fused draft, in every GEMM layout, equals the reference chain bit for
/// bit: the block's `x_head` (tower and committed ingest), f_rnn, every Markov
/// state and every softcapped logit row, and the host and device picks, over
/// local-window and global-layer contexts.
#[test]
#[ignore = "needs the paired trunk and sidecar, the recorded taps and a GPU"]
fn tower_parity() {
    let gen_dir = env("INKLING_DSPARK_GEN");
    let mut gpu = Gpu::init().expect("gpu init");
    let gpu = &mut gpu;
    let mut rig = load_rig(gpu);
    let body = &mut rig.body;
    let x_head = gpu.alloc_tensor(&[BLOCK * HIDDEN], DType::F32).unwrap();
    let names: Vec<String> = std::env::var("INKLING_BD_PARITY_SEQS")
        .unwrap_or_else(|_| "native_2048,code_python,explain_concept".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let mut layouts: Vec<(String, TowerGemms)> = vec![("default".into(), body.tower_gemms())];
    for &(os, ur) in &DsparkGemmCfg::LAYOUTS {
        // K = 2304 admits up to a 9 x 8-step unroll; the wider K the full set.
        let narrow = ur.min(8);
        layouts.push((
            format!("os{os}/ur{ur}"),
            TowerGemms {
                qkv: (os, narrow),
                o: (os, ur),
                gu: (os, narrow),
                down: (os, ur),
                kv: (os, narrow),
                ctx: (os, ur),
                fold_os: os,
            },
        ));
    }
    let mut checked = 0usize;
    let mut fails: Vec<String> = Vec::new();
    for name in &names {
        let rec = load_recorded(&gen_dir, name);
        for &p in &[40usize, 130, 520, 1100, 1900] {
            if rec.rows < p + 8 {
                continue;
            }
            body.set_route(TowerRoute::Chain);
            let want = snap(gpu, body, &rec, p, &x_head);
            assert_eq!(
                want.tokens_host, want.tokens_dev,
                "{name} P={p}: chain host vs device picks"
            );
            body.set_route(TowerRoute::Fused);
            for (label, g) in &layouts {
                body.set_tower_gemms(*g);
                let got = snap(gpu, body, &rec, p, &x_head);
                checked += 1;
                if got == want {
                    continue;
                }
                fails.push(format!(
                    "{name} P={p} {label}: x_head {} words, f_rnn {}, states {:?}, logits {:?}, host picks {}, device picks {}",
                    diff_words(&got.x_head, &want.x_head),
                    diff_words(&got.frnn, &want.frnn),
                    got.states.iter().zip(&want.states).map(|(a, b)| diff_words(a, b)).collect::<Vec<_>>(),
                    got.logits.iter().zip(&want.logits).map(|(a, b)| diff_words(a, b)).collect::<Vec<_>>(),
                    got.tokens_host == want.tokens_host,
                    got.tokens_dev == want.tokens_dev,
                ));
            }
        }
    }
    for f in &fails {
        eprintln!("FAIL {f}");
    }
    let _ = gpu.free_tensor(x_head);
    free_rig(gpu, rig);
    assert!(
        fails.is_empty(),
        "{} of {checked} cells differ from the chain",
        fails.len()
    );
    eprintln!("tower parity: fused == chain bit for bit in {checked} (context, layout) cells");
}

/// The tower's BF16 GEMM shapes against rotating weight copies (so the 64-96
/// MB infinity cache never serves a repeat): µs per launch and achieved GB/s
/// per route.
fn gemm_shapes() {
    let mut gpu = Gpu::init().expect("gpu init");
    let gpu = &mut gpu;
    let arch = gpu.arch.clone();
    // (name, M, K, N)
    let shapes: &[(&str, usize, usize, usize)] = &[
        ("qkv", 5120, HIDDEN, BLOCK),
        ("q_proj", 3072, HIDDEN, BLOCK),
        ("k_proj / v_proj", 1024, HIDDEN, BLOCK),
        ("o_proj", HIDDEN, 3072, BLOCK),
        ("gate+up", 18432, HIDDEN, BLOCK),
        ("gate / up", 9216, HIDDEN, BLOCK),
        ("down", HIDDEN, 9216, BLOCK),
        ("fold (N=1)", VOCAB, 256, 1),
        ("rnn ctx (N=3)", 768, 2 * HIDDEN, 3),
        ("rnn rec (N=1)", 768, 512, 1),
    ];
    let pool_bytes = 768usize << 20;
    let pool = gpu
        .zeros(&[pool_bytes / 2], DType::BF16)
        .expect("weight pool");
    let mut rows = Vec::new();
    for &(name, m, k, n) in shapes {
        let wbytes = m * k * 2;
        let slots = pool_bytes / wbytes;
        let x = gpu.zeros(&[n * k], DType::F32).expect("x");
        let y = gpu.zeros(&[n * m], DType::F32).expect("y");
        let mut routes = serde_json::Map::new();
        let mut names: Vec<String> = [
            "batched",
            "tiled_rows",
            "small_rows_r1",
            "small_rows_r4",
            "small_rows_r8",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        if n == BLOCK {
            for (os, ur) in DsparkGemmCfg::LAYOUTS {
                if k % (32 * ur) == 0 {
                    names.push(format!("tower_o{os}_u{ur}"));
                }
            }
        }
        for route in names {
            if route.starts_with("small_rows") && k % 512 != 0 {
                continue;
            }
            let wv = |i: usize| GpuTensor {
                buf: pool.buf.byte_view((i % slots) * wbytes, wbytes),
                shape: vec![m, k],
                dtype: DType::BF16,
            };
            let mut i = 0usize;
            let mut run = |g: &mut Gpu| {
                let w = wv(i);
                i += 1;
                match route.as_str() {
                    "batched" => g.gemm_bf16_xf32_batched(&w, &x, &y, m, k, n),
                    "tiled_rows" => g.gemm_bf16_xf32_tiled_rows(&w, &x, &y, m, k, n),
                    "small_rows_r1" => {
                        g.gemm_bf16_small_rows(&w, &x, &y, m, k, n, Bf16SmallRowsProfile::Rows1)
                    }
                    "small_rows_r4" => {
                        g.gemm_bf16_small_rows(&w, &x, &y, m, k, n, Bf16SmallRowsProfile::Rows4)
                    }
                    "small_rows_r8" => {
                        g.gemm_bf16_small_rows(&w, &x, &y, m, k, n, Bf16SmallRowsProfile::Rows8)
                    }
                    t => {
                        let (os, ur) = t
                            .trim_start_matches("tower_o")
                            .split_once("_u")
                            .map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap()))
                            .unwrap();
                        g.dspark_gemm(
                            DsparkGemmCfg {
                                os,
                                ur,
                                round_x: false,
                                round_out: true,
                            },
                            &w,
                            &x,
                            [&y, &y, &y],
                            m,
                            k,
                            n,
                            m,
                            m,
                        )
                    }
                }
                .expect("gemm");
            };
            for _ in 0..8 {
                run(gpu);
            }
            sync(gpu);
            let launches = 3 * slots.min(40);
            let t = std::time::Instant::now();
            for _ in 0..launches {
                run(gpu);
            }
            sync(gpu);
            let us = t.elapsed().as_secs_f64() * 1e6 / launches as f64;
            let gbs = wbytes as f64 / (us * 1e-6) / 1e9;
            routes.insert(route.clone(), json!({"us": us, "gbs": gbs}));
            eprintln!("gemm {arch} {name:<16} M={m:<6} K={k:<5} N={n}: {route:<16} {us:>8.1} us {gbs:>7.1} GB/s");
        }
        rows.push(json!({"shape": name, "m": m, "k": k, "n": n, "routes": routes}));
        let _ = gpu.free_tensor(x);
        let _ = gpu.free_tensor(y);
    }
    if let Ok(p) = std::env::var("INKLING_BD_RECEIPT") {
        std::fs::write(
            p,
            serde_json::to_string_pretty(&json!({"arch": arch, "gemm": rows})).unwrap() + "\n",
        )
        .expect("receipt");
    }
    let _ = gpu.free_tensor(pool);
}

fn next_rand(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 24
}

fn rand_unit(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            ((next_rand(seed) as u32 & 0xff_ffff) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn bf16_valued(v: &[f32]) -> Vec<f32> {
    v.iter()
        .map(|&x| f32::from_bits((hipfire_arch_inkling2::dspark_body::bf16_bits(x) as u32) << 16))
        .collect()
}

fn bits_of(v: Vec<f32>) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn first_diff(a: &[u32], b: &[u32]) -> String {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        None => "equal".into(),
        Some(i) => format!(
            "first diff at {i}: {:?} vs {:?} ({} of {} differ)",
            f32::from_bits(a[i]),
            f32::from_bits(b[i]),
            a.iter().zip(b).filter(|(x, y)| x != y).count(),
            a.len()
        ),
    }
}

/// Each fused tower kernel against the launch chain it replaces, on random
/// data (no trunk needed): the GEMM in every layout and activation/result
/// rounding mode, the Q/K post-projection, the add-norm.
#[test]
#[ignore = "needs a GPU"]
fn tower_kernel_parity() {
    let mut gpu = Gpu::init().expect("gpu init");
    let gpu = &mut gpu;
    let mut seed = 0x0BD0_0001u64;
    let mut fails = Vec::new();

    // --- dspark_gemm vs gemm_bf16_xf32_batched (+ the BF16 rounds around it) ---
    for &(m, k, m1, m2) in &[
        (5120usize, HIDDEN, 3072usize, 4096usize),
        (HIDDEN, 3072, HIDDEN, HIDDEN),
        (18432, HIDDEN, 9216, 18432),
        (HIDDEN, 9216, HIDDEN, HIDDEN),
        (768, 512, 768, 768),
        (200, 256, 200, 200),
    ] {
        let w_vals = bf16_valued(&rand_unit(&mut seed, m * k, 0.5));
        let w_bytes: Vec<u8> = w_vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let mut w = gpu.upload_raw(&w_bytes, &[m, k]).unwrap();
        w.dtype = DType::BF16;
        for n in [8usize, 3, 1] {
            let x_host = rand_unit(&mut seed, n * k, 3.0);
            let x = gpu.upload_f32(&x_host, &[n * k]).unwrap();
            let x_r = gpu.upload_f32(&x_host, &[n * k]).unwrap();
            gpu.ffn_round_bf16_f32(&x_r, n * k).unwrap();
            let y_ref = gpu.zeros(&[n * m], DType::F32).unwrap();
            gpu.gemm_bf16_xf32_batched(&w, &x, &y_ref, m, k, n).unwrap();
            let y_ref_r = gpu.zeros(&[n * m], DType::F32).unwrap();
            gpu.gemm_bf16_xf32_batched(&w, &x_r, &y_ref_r, m, k, n)
                .unwrap();
            gpu.ffn_round_bf16_f32(&y_ref_r, n * m).unwrap();
            let want_plain = bits_of(gpu.download_f32(&y_ref).unwrap());
            let want_rounded = bits_of(gpu.download_f32(&y_ref_r).unwrap());
            for &(os, ur) in &DsparkGemmCfg::LAYOUTS {
                if k % (32 * ur) != 0 {
                    continue;
                }
                for (round_x, round_out) in [(false, false), (true, true)] {
                    let y0 = gpu.zeros(&[n * m1.max(1)], DType::F32).unwrap();
                    let y1 = gpu.zeros(&[n * (m2 - m1).max(1)], DType::F32).unwrap();
                    let y2 = gpu.zeros(&[n * (m - m2).max(1)], DType::F32).unwrap();
                    gpu.dspark_gemm(
                        DsparkGemmCfg {
                            os,
                            ur,
                            round_x,
                            round_out,
                        },
                        &w,
                        &x,
                        [&y0, &y1, &y2],
                        m,
                        k,
                        n,
                        m1,
                        m2,
                    )
                    .unwrap();
                    let (a, b, c) = (
                        gpu.download_f32(&y0).unwrap(),
                        gpu.download_f32(&y1).unwrap(),
                        gpu.download_f32(&y2).unwrap(),
                    );
                    let want = if round_out {
                        &want_rounded
                    } else {
                        &want_plain
                    };
                    // Reassemble the split outputs into [n, m] rows.
                    let mut got = vec![0u32; n * m];
                    for j in 0..n {
                        for i in 0..m {
                            let v = if i < m1 {
                                a[j * m1 + i]
                            } else if i < m2 {
                                b[j * (m2 - m1) + (i - m1)]
                            } else {
                                c[j * (m - m2) + (i - m2)]
                            };
                            got[j * m + i] = v.to_bits();
                        }
                    }
                    if &got != want {
                        fails.push(format!(
                            "gemm M={m} K={k} N={n} split ({m1},{m2}) os{os} ur{ur} rx{round_x} ro{round_out}: {}",
                            first_diff(&got, want)
                        ));
                    }
                    for t in [y0, y1, y2] {
                        let _ = gpu.free_tensor(t);
                    }
                }
            }
            for t in [x, x_r, y_ref, y_ref_r] {
                let _ = gpu.free_tensor(t);
            }
        }
        let _ = gpu.free_tensor(w);
    }

    // --- dspark_qk_post vs rmsnorm / round / rope / round / copies ---
    {
        let (rows, nq, nkv) = (BLOCK, 24usize, 8usize);
        let q_host = bf16_valued(&rand_unit(&mut seed, rows * nq * 128, 4.0));
        let k_host = bf16_valued(&rand_unit(&mut seed, rows * nkv * 128, 4.0));
        let v_host = bf16_valued(&rand_unit(&mut seed, rows * nkv * 128, 4.0));
        let qw_host = rand_unit(&mut seed, 128, 2.0);
        let kw_host = rand_unit(&mut seed, 128, 2.0);
        for base_pos in [0i32, 37, 1031, 4093, 60000] {
            let pos: Vec<u8> = (0..rows as i32)
                .flat_map(|r| (base_pos + r).to_le_bytes())
                .collect();
            let positions = gpu.upload_raw(&pos, &[rows * 4]).unwrap();
            let q = gpu.upload_f32(&q_host, &[q_host.len()]).unwrap();
            let k = gpu.upload_f32(&k_host, &[k_host.len()]).unwrap();
            let v = gpu.upload_f32(&v_host, &[v_host.len()]).unwrap();
            let qw = gpu.upload_f32(&qw_host, &[128]).unwrap();
            let kw = gpu.upload_f32(&kw_host, &[128]).unwrap();
            // chain
            let rd = |g: &mut Gpu, t: &GpuTensor, n: usize| g.ffn_round_bf16_f32(t, n).unwrap();
            g_chain_qk(gpu, &q, &k, &qw, &kw, &positions, rows, nq, nkv, &rd);
            let want_q = bits_of(gpu.download_f32(&q).unwrap());
            let want_k = bits_of(gpu.download_f32(&k).unwrap());
            // fused
            let q2 = gpu.upload_f32(&q_host, &[q_host.len()]).unwrap();
            let k2 = gpu.upload_f32(&k_host, &[k_host.len()]).unwrap();
            let k_dst = gpu
                .upload_f32(&vec![f32::NAN; k_host.len()], &[k_host.len()])
                .unwrap();
            let v_dst = gpu
                .upload_f32(&vec![f32::NAN; v_host.len()], &[v_host.len()])
                .unwrap();
            gpu.dspark_qk_post(
                &q2,
                &k2,
                &v,
                &k_dst,
                &v_dst,
                &qw,
                &kw,
                &positions,
                nq,
                nkv,
                rows,
                1e-6,
                1_000_000.0,
            )
            .unwrap();
            let got_q = bits_of(gpu.download_f32(&q2).unwrap());
            let got_k = bits_of(gpu.download_f32(&k_dst).unwrap());
            let got_v = bits_of(gpu.download_f32(&v_dst).unwrap());
            if got_q != want_q {
                fails.push(format!(
                    "qk_post pos {base_pos}: q {}",
                    first_diff(&got_q, &want_q)
                ));
            }
            if got_k != want_k {
                fails.push(format!(
                    "qk_post pos {base_pos}: k {}",
                    first_diff(&got_k, &want_k)
                ));
            }
            if got_v != bits_of(v_host.clone()) {
                fails.push(format!("qk_post pos {base_pos}: v copy"));
            }
            for t in [positions, q, k, v, qw, kw, q2, k2, k_dst, v_dst] {
                let _ = gpu.free_tensor(t);
            }
        }
    }

    // --- dspark_add_norm vs add_f32 / copy / round / rmsnorm / round ---
    {
        let (rows, n) = (BLOCK, HIDDEN);
        let res_host = bf16_valued(&rand_unit(&mut seed, rows * n, 3.0));
        let o_host = bf16_valued(&rand_unit(&mut seed, rows * n, 3.0));
        let w_host = rand_unit(&mut seed, n, 2.0);
        let res = gpu.upload_f32(&res_host, &[rows * n]).unwrap();
        let o = gpu.upload_f32(&o_host, &[rows * n]).unwrap();
        let w = gpu.upload_f32(&w_host, &[n]).unwrap();
        let sum = gpu.zeros(&[rows * n], DType::F32).unwrap();
        let h = gpu.zeros(&[rows * n], DType::F32).unwrap();
        gpu.add_f32(&res, &o, &sum).unwrap();
        let res_chain = gpu.zeros(&[rows * n], DType::F32).unwrap();
        gpu.memcpy_dtod_at_auto(&res_chain.buf, 0, &sum.buf, 0, rows * n * 4)
            .unwrap();
        gpu.ffn_round_bf16_f32(&res_chain, rows * n).unwrap();
        gpu.rmsnorm_batched(&sum, &w, &h, rows, n, 1e-6).unwrap();
        gpu.ffn_round_bf16_f32(&h, rows * n).unwrap();
        let want_res = bits_of(gpu.download_f32(&res_chain).unwrap());
        let want_h = bits_of(gpu.download_f32(&h).unwrap());
        // fused, in place on the residual as the body does
        let res2 = gpu.upload_f32(&res_host, &[rows * n]).unwrap();
        let h2 = gpu
            .upload_f32(&vec![f32::NAN; rows * n], &[rows * n])
            .unwrap();
        gpu.dspark_add_norm(&res2, Some(&o), Some(&res2), &w, &h2, rows, n, 1e-6)
            .unwrap();
        let got_res = bits_of(gpu.download_f32(&res2).unwrap());
        let got_h = bits_of(gpu.download_f32(&h2).unwrap());
        if got_res != want_res {
            fails.push(format!(
                "add_norm residual {}",
                first_diff(&got_res, &want_res)
            ));
        }
        if got_h != want_h {
            fails.push(format!("add_norm h {}", first_diff(&got_h, &want_h)));
        }
        // no-add form: out = bf16(rmsnorm(res))
        let hn = gpu.zeros(&[rows * n], DType::F32).unwrap();
        gpu.rmsnorm_batched(&res, &w, &hn, rows, n, 1e-6).unwrap();
        gpu.ffn_round_bf16_f32(&hn, rows * n).unwrap();
        let h3 = gpu.zeros(&[rows * n], DType::F32).unwrap();
        gpu.dspark_add_norm(&res, None, None, &w, &h3, rows, n, 1e-6)
            .unwrap();
        let (a, b) = (
            bits_of(gpu.download_f32(&h3).unwrap()),
            bits_of(gpu.download_f32(&hn).unwrap()),
        );
        if a != b {
            fails.push(format!("add_norm (no add) {}", first_diff(&a, &b)));
        }
    }
    for f in &fails {
        eprintln!("FAIL {f}");
    }
    assert!(fails.is_empty(), "{} kernel parity failures", fails.len());
    eprintln!("tower kernel parity: gemm (every layout, rounding mode, split), qk_post, add_norm equal the chain bit for bit");
}

/// The chain `block_layer` runs between the Q/K/V GEMM and the attention:
/// norm, round, rotate, round of Q and K (inputs BF16-valued).
#[allow(clippy::too_many_arguments)]
fn g_chain_qk(
    gpu: &mut Gpu,
    q: &GpuTensor,
    k: &GpuTensor,
    qw: &GpuTensor,
    kw: &GpuTensor,
    positions: &GpuTensor,
    rows: usize,
    nq: usize,
    nkv: usize,
    rd: &dyn Fn(&mut Gpu, &GpuTensor, usize),
) {
    gpu.rmsnorm_batched(q, qw, q, rows * nq, 128, 1e-6).unwrap();
    gpu.rmsnorm_batched(k, kw, k, rows * nkv, 128, 1e-6)
        .unwrap();
    rd(gpu, q, rows * nq * 128);
    rd(gpu, k, rows * nkv * 128);
    gpu.rope_batched_f32(q, k, positions, nq, nkv, 128, 1_000_000.0, rows)
        .unwrap();
    rd(gpu, q, rows * nq * 128);
    rd(gpu, k, rows * nkv * 128);
}

// ---- Quantized draft tower: acceptance ------------------------------------------------

/// Round-trip of one `[m, k]` BF16 weight (raw LE bytes) through a quantizer, back to BF16.
/// `q8`: ggml-style Q8_0 (per 32 consecutive k: scale = max|x| / 127 stored as F16, int8 codes).
/// `mq4like`: FWHT-256 rotated 4-bit (a fixed random sign diagonal, the 256-point Hadamard
/// transform, per 128 an affine min/max grid of 16 levels with F16 scale and zero), rotated
/// back: the error profile of MQ4G256V2 without its scale search.
fn fake_quant(bytes: &[u8], k: usize, scheme: &str) -> Vec<u8> {
    let f16r = |x: f32| half::f16::from_f32(x).to_f32();
    let mut v: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
        .collect();
    match scheme {
        "q8" => {
            for g in v.chunks_mut(32) {
                let amax = g.iter().fold(0.0f32, |a, x| a.max(x.abs()));
                let scale = f16r(amax / 127.0);
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                for x in g.iter_mut() {
                    *x = (*x * inv).round().clamp(-128.0, 127.0) * scale;
                }
            }
        }
        "mq4like" => {
            assert!(k % 256 == 0);
            let mut seed = 0x5EED_u64;
            let signs: Vec<f32> = (0..256)
                .map(|_| {
                    if next_rand(&mut seed) & 1 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect();
            let fwht = |a: &mut [f32]| {
                let mut h = 1;
                while h < 256 {
                    for i in (0..256).step_by(2 * h) {
                        for j in i..i + h {
                            let (x, y) = (a[j], a[j + h]);
                            a[j] = x + y;
                            a[j + h] = x - y;
                        }
                    }
                    h *= 2;
                }
                for x in a.iter_mut() {
                    *x *= 1.0 / 16.0;
                }
            };
            for g in v.chunks_mut(256) {
                for (x, s) in g.iter_mut().zip(&signs) {
                    *x *= s;
                }
                fwht(g);
                for h in g.chunks_mut(128) {
                    let (lo, hi) = h
                        .iter()
                        .fold((f32::MAX, f32::MIN), |(l, u), &x| (l.min(x), u.max(x)));
                    let scale = f16r((hi - lo) / 15.0);
                    let zero = f16r(lo);
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    for x in h.iter_mut() {
                        *x = ((*x - zero) * inv).round().clamp(0.0, 15.0) * scale + zero;
                    }
                }
                fwht(g);
                for (x, s) in g.iter_mut().zip(&signs) {
                    *x *= s;
                }
            }
        }
        _ => panic!("scheme {scheme}"),
    }
    v.iter()
        .flat_map(|&x| hipfire_arch_inkling2::dspark_body::bf16_bits(x).to_le_bytes())
        .collect()
}

/// Tower matrices of one draft layer (`k` = their input width).
fn tower_tensor_k(name: &str) -> Option<usize> {
    let rel = name
        .split_once('.')
        .and_then(|(_, r)| r.split_once('.'))
        .map(|(_, r)| r)?;
    if !name.starts_with("layers.") {
        return None;
    }
    match rel {
        "self_attn.q_proj.weight"
        | "self_attn.k_proj.weight"
        | "self_attn.v_proj.weight"
        | "self_attn.k_proj_ctx.weight"
        | "self_attn.v_proj_ctx.weight"
        | "mlp.gate_proj.weight"
        | "mlp.up_proj.weight" => Some(HIDDEN),
        "self_attn.o_proj.weight" => Some(3072),
        "mlp.down_proj.weight" => Some(9216),
        _ => None,
    }
}

/// Acceptance of the draft with its tower weights round-tripped through a quantizer, on the
/// gate's recorded windows (the accept json's `correct` arm positions): proposals of the BF16
/// body vs the quantized body, and each one's accepted prefix against the recorded target ids.
/// `tau(K) = 1 + mean(min(accepted, K))` over the same windows (the static proxy of the gate's
/// moving-window tau; the ratio between bodies is what the report uses).
#[test]
#[ignore = "needs the paired trunk and sidecar, the recorded taps and a GPU"]
fn draft_tau() {
    let gen_dir = env("INKLING_DSPARK_GEN");
    let accept = env("INKLING_DSPARK_ACCEPT");
    let schemes: Vec<String> = std::env::var("INKLING_BD_QUANT")
        .unwrap_or_else(|_| "q8,mq4like".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let trunk_path = env("INKLING_DSPARK_TRUNK");
    let sidecar = env("INKLING_DSPARK_SIDECAR");
    let mut gpu = Gpu::init().expect("gpu init");
    let gpu = &mut gpu;
    let hfq = hipfire_runtime::hfq::HfqFile::open(&trunk_path).expect("trunk");
    let identity = InklingDsparkTargetIdentity::from_trunk(&hfq, InklingDsparkSource::mini())
        .expect("trunk identity");
    let side_hfq = hipfire_runtime::hfq::HfqFile::open(&sidecar).expect("sidecar");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("trunk weights");
    let (gw, _gs) =
        upload_trunk(&weights, &cfg, gpu, 4096, Inkling2KvCodec::F16).expect("trunk upload");
    let accept_json: Value =
        serde_json::from_str(&std::fs::read_to_string(&accept).unwrap()).unwrap();
    let correct = accept_json["results"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["config"] == "correct")
        .expect("correct arm")["sequences"]
        .as_array()
        .unwrap()
        .clone();
    let x_head = gpu.alloc_tensor(&[BLOCK * HIDDEN], DType::F32).unwrap();
    // Proposals (7 per window) of one body over every recorded window.
    let mut run = |gpu: &mut Gpu, draft: &InklingDsparkWeights| -> Vec<(Vec<u32>, usize)> {
        let mut body = unsafe { load_packed_body(gpu, draft, &gw, 1 << 16) }.expect("body");
        let mut out = Vec::new();
        for s in &correct {
            let name = s["name"].as_str().unwrap();
            let rec = load_recorded(&gen_dir, name);
            body.reset(gpu).unwrap();
            for c in s["trace"].as_array().unwrap() {
                let p = c["pos"].as_u64().unwrap() as usize;
                let have = body.committed_len();
                let dev = upload(gpu, &rec.taps[have * TAP_ROW..p * TAP_ROW]);
                body.ingest_committed(gpu, &dev, have, p - have).unwrap();
                let _ = gpu.free_tensor(dev);
                let anchor = rec.ids[p];
                body.draft_block(gpu, anchor, p, &x_head).unwrap();
                let toks = body.score_block(gpu, &x_head, anchor, 7).unwrap().tokens;
                let acc = toks
                    .iter()
                    .zip(&rec.ids[p + 1..])
                    .take_while(|(a, b)| a == b)
                    .count();
                out.push((toks, acc));
            }
        }
        Box::new(body).free(gpu);
        out
    };
    let base = InklingDsparkWeights::load(&side_hfq, &identity).expect("sidecar load");
    let reference = run(gpu, &base);
    let windows = reference.len();
    let stat = |r: &[(Vec<u32>, usize)]| {
        let m = |k: usize| {
            1.0 + r.iter().map(|(_, a)| (*a).min(k) as f64).sum::<f64>() / r.len() as f64
        };
        (m(3), m(7))
    };
    let (t3, t7) = stat(&reference);
    eprintln!("tau bf16: windows {windows}, tau(K=3) {t3:.4}, tau(K=7) {t7:.4}");
    let mut rows = vec![json!({"variant": "bf16", "windows": windows, "tau_k3": t3, "tau_k7": t7})];
    for scheme in &schemes {
        let mut draft = InklingDsparkWeights::load(&side_hfq, &identity).expect("sidecar load");
        let mut max_rel = 0.0f64;
        for (name, t) in draft.tensors.iter_mut() {
            if let Some(k) = tower_tensor_k(name) {
                let q = fake_quant(&t.data, k, scheme);
                let (mut num, mut den) = (0.0f64, 0.0f64);
                for (a, b) in t.data.as_chunks::<2>().0.iter().zip(q.as_chunks::<2>().0) {
                    let x = f32::from_bits((u16::from_le_bytes(*a) as u32) << 16) as f64;
                    let y = f32::from_bits((u16::from_le_bytes(*b) as u32) << 16) as f64;
                    num += (x - y) * (x - y);
                    den += x * x;
                }
                max_rel = max_rel.max((num / den).sqrt());
                t.data = q;
            }
        }
        let got = run(gpu, &draft);
        let (q3, q7) = stat(&got);
        let same_props: usize = got
            .iter()
            .zip(&reference)
            .map(|(a, b)| a.0.iter().zip(&b.0).filter(|(x, y)| x == y).count())
            .sum();
        let same_prefix: usize = got
            .iter()
            .zip(&reference)
            .map(|(a, b)| a.0.iter().zip(&b.0).take_while(|(x, y)| x == y).count())
            .sum();
        eprintln!(
            "tau {scheme}: tau(K=3) {q3:.4} ({:+.4}), tau(K=7) {q7:.4} ({:+.4}); proposals equal to bf16 {same_props}/{}; mean equal prefix {:.2}; worst tensor rel err {max_rel:.4}",
            q3 - t3, q7 - t7, windows * 7, same_prefix as f64 / windows as f64
        );
        rows.push(json!({"variant": scheme, "windows": windows, "tau_k3": q3, "tau_k7": q7,
            "proposals_equal": same_props, "proposals": windows * 7,
            "mean_equal_prefix": same_prefix as f64 / windows as f64, "worst_tensor_rel_err": max_rel}));
    }
    if let Ok(p) = std::env::var("INKLING_BD_RECEIPT") {
        std::fs::write(
            p,
            serde_json::to_string_pretty(&json!({"tau": rows})).unwrap() + "\n",
        )
        .expect("receipt");
    }
    let _ = gpu.free_tensor(x_head);
    gw.free_gpu(gpu);
}

/// The tower's projections as Q8_0 and MQ4G256V2 weights through the runtime's batched GEMM
/// (`weight_gemm`, 8 activation rows; and `weight_gemv_rows_exact` for Q8_0), against rotating
/// copies: µs per launch and GB/s of the quantized bytes. Zero weights: timing only.
fn qgemm_shapes() {
    use hipfire_runtime::llama::{weight_gemm, WeightTensor};
    let mut gpu = Gpu::init().expect("gpu init");
    let gpu = &mut gpu;
    let arch = gpu.arch.clone();
    let shapes: &[(&str, usize, usize)] = &[
        ("qkv", 5120, HIDDEN),
        ("o_proj", HIDDEN, 3072),
        ("gate+up", 18432, HIDDEN),
        ("down", HIDDEN, 9216),
        ("kv_ctx", 2048, HIDDEN),
    ];
    let pool_bytes = 768usize << 20;
    let pool = gpu.zeros(&[pool_bytes], DType::Raw).expect("weight pool");
    let mut rows = Vec::new();
    for &(dtype, label) in &[(DType::Q8_0, "q8_0"), (DType::MQ4G256V2, "mq4v2")] {
        for &(name, m, k) in shapes {
            let wbytes = match dtype {
                DType::Q8_0 => m * (k / 32) * 34,
                _ => m * (k / 256) * 136,
            };
            let slots = pool_bytes / wbytes;
            let x = gpu.zeros(&[BLOCK * k], DType::F32).expect("x");
            let y = gpu.zeros(&[BLOCK * m], DType::F32).expect("y");
            let routes: &[&str] = if dtype == DType::Q8_0 {
                &["weight_gemm", "rows_exact"]
            } else {
                &["weight_gemm"]
            };
            for route in routes {
                let mut i = 0usize;
                let mut run = |g: &mut Gpu| {
                    let w = WeightTensor {
                        buf: GpuTensor {
                            buf: pool.buf.byte_view((i % slots) * wbytes, wbytes),
                            shape: vec![wbytes],
                            dtype,
                        },
                        gpu_dtype: dtype,
                        m,
                        k,
                        row_stride: 0,
                        awq_scale: None,
                        lloyd_lut_e4m3: None,
                        lloyd_lut_f16: None,
                        lloyd_lut_c16: None,
                    };
                    i += 1;
                    if *route == "weight_gemm" {
                        weight_gemm(g, &w, &x, &y, BLOCK).expect("weight_gemm");
                    } else {
                        hipfire_runtime::llama::weight_gemv_rows_exact(g, &w, &x, &y, BLOCK)
                            .expect("rows_exact");
                    }
                };
                for _ in 0..6 {
                    run(gpu);
                }
                sync(gpu);
                let launches = 3 * slots.min(30);
                let t = std::time::Instant::now();
                for _ in 0..launches {
                    run(gpu);
                }
                sync(gpu);
                let us = t.elapsed().as_secs_f64() * 1e6 / launches as f64;
                let gbs = wbytes as f64 / (us * 1e-6) / 1e9;
                eprintln!("qgemm {arch} {label:<6} {name:<8} M={m:<6} K={k:<5} {route:<12} {us:>8.1} us {gbs:>7.1} GB/s ({:.1} MB)", wbytes as f64 / 1e6);
                rows.push(json!({"dtype": label, "shape": name, "m": m, "k": k, "route": route, "us": us, "gbs": gbs, "bytes": wbytes}));
            }
            let _ = gpu.free_tensor(x);
            let _ = gpu.free_tensor(y);
        }
    }
    if let Ok(p) = std::env::var("INKLING_BD_RECEIPT") {
        std::fs::write(
            p,
            serde_json::to_string_pretty(&json!({"arch": arch, "qgemm": rows})).unwrap() + "\n",
        )
        .expect("receipt");
    }
    let _ = gpu.free_tensor(pool);
}
