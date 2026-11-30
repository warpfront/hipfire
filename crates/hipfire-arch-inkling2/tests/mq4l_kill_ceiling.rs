// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Kill-test ceilings for the MQ4L matrix-core decision (perf plan §3, no
//! product code): standalone TFLOP/s of the parent kernels at Mini geometry,
//! before any new kernel is written.
//!
//! - K1: `grouped_qt44_gemm_tier` at A8 (the option-A gather datapath:
//!   generic int8 quantize + `gemm_mq4g256v2_moe_grouped_a8_sym` on gfx1100)
//!   over REAL XTS qt44 experts (same H24/KV8/D128 geometry as the mq4l file),
//!   M = 2304 (gate_up, K = 2304) and M = 2304 (down, K = 1280), at
//!   B in {64, 512, 2048}. Useful TFLOP/s = slots*M*K*2/s; the seat bar is
//!   3.2 (500 tok/s x 6.34 GFLOP/token). Any parent under 3.2 dies here.
//! - K2: Lloyd-codebook premium on the matrix core: dense
//!   `gemm_gate_up_mq4g256v2_wmma_gfx1100_bt_lloyd` (qt52 + LUT, real mq4l
//!   expert bytes) vs its affine twin, same (M, K, batch). A premium much
//!   over ~1.3x kills the option's ceiling below the bar.
//! - K3: the B curve is K1 itself (64/512/2048): prices the grouped padding
//!   waste and validates the C1 <256-row dispatch threshold from measurement.
//!
//! Decode (plan §3.4) is skipped: P2 closed it (C1 serve decode 35 tok/s).
//!
//! `#[ignore]`d: needs the mq4l + XTS artifacts and exact gfx1100. One GPU
//! job, no locks beyond the seat protocol:
//!
//! ```powershell
//! $env:INKLING2_MQ4L = 'D:\hipfire-models\inkling2-mini-mq4l.hfq'
//! $env:INKLING2_XTS = 'C:\Users\Jan\AppData\Local\Temp\opencode\inkling2-beta-models\inkling2-mini.mq4-xts'
//! $env:HIPFIRE_HOME = 'D:\hipfire-models\hipfire-home'
//! $env:HIPFIRE_GRAPH = '0'
//! cargo test --release -p hipfire-arch-inkling2 --test mq4l_kill_ceiling -- --ignored --nocapture
//! ```

use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_dispatch::families::moe::{grouped_moe_m_total_bound, MOE_GROUPED_BLOCK_M};
use hipfire_dispatch::pipeline::{
    grouped_qt44_gemm_tier, GroupedMq4lTables, GroupedQt44Tables,
    PrefillActTier,
};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::lloyd_lut::{
    apply_lloyd_centering, lloyd_levels_from_sidecar, lloyd_lut_c16_from_levels,
    lloyd_luts_from_levels, lloyd_sidecar_name,
};
use rdna_compute::{DType, Gpu, GpuTensor};

const MQ4L_ART: &str = r"D:\hipfire-models\inkling2-mini-mq4l.hfq";
const XTS_ART: &str =
    r"C:\Users\Jan\AppData\Local\Temp\opencode\inkling2-beta-models\inkling2-mini.mq4-xts";

const N_EXP: usize = 128;
const K_TOP: usize = 8;
/// Seat bar: 500 tok/s * 6.34 GFLOP/token of MoE floor.
const BAR_TFLOPS: f64 = 3.2;

fn artifact(var: &str, fallback: &str) -> String {
    std::env::var(var).unwrap_or_else(|_| fallback.to_string())
}

fn ensure_home() {
    if std::env::var("HIPFIRE_HOME").is_err() {
        std::env::set_var("HIPFIRE_HOME", r"D:\hipfire-models\hipfire-home");
    }
}

fn upload_raw(gpu: &mut Gpu, data: &[u8]) -> GpuTensor {
    let t = gpu.alloc_tensor(&[data.len()], DType::Raw).expect("alloc raw");
    gpu.hip.memcpy_htod(&t.buf, data).expect("htod raw");
    t
}

fn upload_i32(gpu: &mut Gpu, data: &[i32]) -> GpuTensor {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    upload_raw(gpu, bytes)
}

fn upload_f32(gpu: &mut Gpu, data: &[f32]) -> GpuTensor {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let t = gpu.alloc_tensor(&[data.len()], DType::F32).expect("alloc f32");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod f32");
    t
}

fn zeros(gpu: &mut Gpu, n: usize) -> GpuTensor {
    upload_i32(gpu, &vec![0i32; n])
}

fn alloc_f32_zeros(gpu: &mut Gpu, n: usize) -> GpuTensor {
    let t = gpu.alloc_tensor(&[n], DType::F32).expect("alloc zeros");
    gpu.hip.memset(&t.buf, 0, n * 4).expect("memset");
    t
}

/// Deterministic pseudo-random F32 in [-0.5, 0.5).
fn rand_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut st = seed;
    (0..n)
        .map(|_| {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// Median seconds of `iters` synchronized launches after `warmup` untimed ones.
fn time_it(gpu: &mut Gpu, warmup: usize, iters: usize, mut f: impl FnMut(&mut Gpu)) -> f64 {
    for _ in 0..warmup {
        f(gpu);
    }
    gpu.hip.device_synchronize().expect("sync");
    let mut dt = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        f(gpu);
        gpu.hip.device_synchronize().expect("sync");
        dt.push(t0.elapsed().as_secs_f64());
    }
    dt.sort_by(|a, b| a.total_cmp(b));
    dt[iters / 2]
}

fn open_cfg_weights(art: &str) -> (Inkling2Config, Inkling2Weights) {
    assert!(std::path::Path::new(art).exists(), "missing artifact {art}");
    let hfq = HfqFile::open(std::path::Path::new(art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("parse config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("index weights");
    (cfg, weights)
}

/// Round-robin top-k: slot s -> experts (s+0..8) mod 128. Balanced, best case
/// for the grouped core (every expert gets slots/128 slots); stated, not hidden.
fn round_robin_topk(slots: usize) -> Vec<i32> {
    (0..slots as i32).map(|s| (s % N_EXP as i32 + N_EXP as i32) % N_EXP as i32).collect()
}
#[test]
#[ignore = "needs the mq4l + XTS artifacts and exact gfx1100"]
fn mq4l_kill_k2_lloyd_wmma_premium() {    ensure_home();
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP — no GPU ({e:?}).");
            return;
        }
    };
    assert_eq!(gpu.arch, "gfx1100", "kill tests run on the admitted card");
    let (_cfg, mq4l) = open_cfg_weights(&artifact("INKLING2_MQ4L", MQ4L_ART));
    let (_xcfg, xts) = open_cfg_weights(&artifact("INKLING2_XTS", XTS_ART));

    // gate_up [2304, 2304] split into gate/up halves [1152, 2304].
    let lloyd_name = "model.llm.layers.0.mlp.experts.0.gate_up_proj.weight";
    let lt = mq4l.get(lloyd_name).expect("mq4l gu");
    assert_eq!(lt.info.quant_type, 52, "mq4l experts must be qt52");
    let side = mq4l.get(&lloyd_sidecar_name(lloyd_name)).expect("lloyd sidecar");
    let levels = lloyd_levels_from_sidecar(side.info.quant_type, &side.info.shape, &side.data)
        .expect("parse levels");
    let (_, lut) = lloyd_luts_from_levels(&levels);
    let half_bytes = 1152 * (2304 / 256) * 136;
    assert_eq!(lt.data.len(), 2 * half_bytes, "stacked gate_up byte size");
    let lloyd_gate = upload_raw(&mut gpu, &lt.data[..half_bytes]);
    let lloyd_up = upload_raw(&mut gpu, &lt.data[half_bytes..]);

    let affine_name = "model.llm.layers.0.mlp.experts.0.gate_up_proj.weight";
    let at = xts.get(affine_name).expect("xts gu");
    assert_eq!(at.info.quant_type, 44, "xts experts must be qt44");
    assert_eq!(at.data.len(), 2 * half_bytes, "stacked gate_up byte size");
    let affine_gate = upload_raw(&mut gpu, &at.data[..half_bytes]);
    let affine_up = upload_raw(&mut gpu, &at.data[half_bytes..]);

    println!("K2: Lloyd-codebook premium on the gfx1100 WMMA datapath (gate_up 1152x2304)");
    for &batch in &[512usize, 2048] {
        let x = upload_f32(&mut gpu, &rand_f32(batch * 2304, 0xABCDE + batch as u64));
        let yg = zeros(&mut gpu, batch * 1152);
        let yu = zeros(&mut gpu, batch * 1152);
        let sec_lloyd = time_it(&mut gpu, 2, 6, |g| {
            g.gemm_gate_up_mq4g256v2_wmma_gfx1100_bt_lloyd(
                &lloyd_gate, &lloyd_up, &x, &yg, &yu, 1152, 1152, 2304, batch, 12, lut, lut,
            )
            .expect("bt_lloyd launch");
        });
        let sec_affine = time_it(&mut gpu, 2, 6, |g| {
            g.gemm_gate_up_mq4g256v2_wmma_gfx1100_bt(
                &affine_gate, &affine_up, &x, &yg, &yu, 1152, 1152, 2304, batch, 12,
            )
            .expect("bt affine launch");
        });
        let premium = sec_lloyd / sec_affine;
        let verdict = if premium <= 1.3 { "PREMIUM-OK" } else { "PREMIUM-KILL" };
        println!(
            "  K2 batch={batch:5}: lloyd {sec_lloyd:.4}s vs affine {sec_affine:.4}s, premium {premium:.2}x [{verdict} vs 1.30x]"
        );
        assert!(premium <= 1.3, "K2: Lloyd premium {premium:.2}x over affine — option B dies here");
    }
}

