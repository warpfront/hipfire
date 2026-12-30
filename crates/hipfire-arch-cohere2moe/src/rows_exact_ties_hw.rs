// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-1999 S3: seal-level row-exactness tie test on gfx1151.
//!
//! Seals the real `LayerRefs::ffn_steps` of the Cohere2-MoE program with the
//! `RowsExact` router policy (through the cfg(test) override in `program.rs`,
//! the same mechanism the HIPF-1283 family binding will use) and compares the
//! top-k expert ids and weights, row by row and bitwise, against the per-row
//! singleton decode seals, on the tied rows of the HIPF-1985 review:
//!
//! - T0: all-zero input rows. The router logits are all 0, the sigmoid scores
//!   all 0.5, so the 128 experts tie. Runs against the real North-Mini-Code
//!   router.
//! - T1: two experts tied for the eighth slot. A synthetic Q8_0 router is
//!   written over one MoE layer (rows 0-6 identical and ahead, rows 7 and 32
//!   identical and tied for eighth, every other row identical and behind; only
//!   dimension 0 of each row is nonzero), so the tie exists by construction
//!   for any nonzero input. The original router bytes are restored after.
//!
//! A control arm (the served `FreshFp16Wmma` binding, batched top-k) must
//! differ from the decode reference on the T0 rows, so the test provably sees
//! the defect it guards against: reverting the per-row top-k loop of
//! `produce_prefill_route` to the batched kernel fails here on hardware.
//!
//! `#[ignore]`d: needs gfx1151 and the North-Mini-Code fixture named by
//! `HIPFIRE_COHERE2MOE_MODEL`. On halo, gfx1151 is device 1. Build first,
//! without the lock (a build must not hold the GPU):
//!
//! ```text
//! cargo test --release -p hipfire-arch-cohere2moe --lib --no-run
//! ```
//!
//! `--no-run` prints the test executable
//! (`target/release/deps/hipfire_arch_cohere2moe-<hash>`); the hold runs
//! THAT binary from the repo root, not `cargo test`, so the hold never
//! starts a build. Then run the test in one hold of `halo-gpu-run` (the old
//! `flock ~/.halo-gpu.lock` path is closed since HIPF-1072 and exits 66).
//! From a multica-wrapped shell, unset the wrapper env first; it segfaulted
//! every GPU process in the unsanitized HIPF-1999 attempts. The hold must
//! also export `HIPFIRE_ROCM_PATH` and `HIPFIRE_HIPCC` pointing at the
//! merged ROCm: without them the resolver walks PATH, finds the nix clr
//! hipcc (`/run/current-system/sw/bin/hipcc`), takes that store as the ROCm
//! root and gpu init fails with a dlopen error (HIPF-2146 S1, the
//! implementor's attempt 1, rc=101):
//!
//! ```text
//! env -u LD_LIBRARY_PATH -u HIP_PATH -u HIPFIRE_HIPCC_EXTRA_FLAGS \
//!   -u NIX_LD -u NIX_LD_LIBRARY_PATH -u ROCM_PATH -u HIP_CLANG_PATH \
//!   -u HSA_PATH -u DEVICE_LIB_PATH \
//!   /run/current-system/sw/bin/bash ~/.local/bin/halo-gpu-run \
//!   --issue HIPF-2152 --class short --device gfx1151 --phase s3-ties -- \
//!   env HIPFIRE_ROCM_PATH=$HOME/.hipfire/rocm-merged \
//!   HIPFIRE_HIPCC=$HOME/.hipfire/rocm-merged/bin/hipcc \
//!   HIPFIRE_COHERE2MOE_MODEL=$HOME/.hipfire/models/north-mini-code-1.0.mq4.hfq \
//!   ./target/release/deps/hipfire_arch_cohere2moe-<hash> \
//!   --ignored --nocapture rows_exact_ties_hw
//! ```
//!
//! The binary is a libtest executable, so its arguments go directly, with
//! the filter last and no `--` separator: a `--` ends libtest option
//! parsing, so `--ignored` and `--nocapture` behind it become name filters,
//! the test stays ignored and the run exits 0 having run nothing (HIPF-2171).
//! Check the output for `1 passed` — a libtest binary returns 0 also when it
//! runs no test.

use crate::cohere2moe::{Cohere2MoeState, Cohere2MoeWeights, Ffn};
use crate::config::Cohere2MoeConfig;
use crate::program::{Bufs, LayerRefs, MoeRow, MoeRows, Route, ROWS_EXACT_POLICY_OVERRIDE};
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::families::moe::MOE_GROUPED_BLOCK_M;
use hipfire_dispatch::pipeline::sealed_moe::checked_grouped_m_total_bound;
use hipfire_dispatch::pipeline::{execute_steps, ProjectLadder};
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::{DType, Gpu, GpuTensor};
use std::sync::atomic::Ordering;

struct Out {
    ids: Vec<i32>,
    w: Vec<f32>,
    h: Vec<f32>,
}

fn put(gpu: &mut Gpu, t: &GpuTensor, v: &[f32]) -> Result<(), String> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
    gpu.memcpy_htod_auto(&t.buf, &bytes)
        .map_err(|e| format!("htod: {e:?}"))
}

/// The top-k ids are stored i32-in-F32 (raw bits in an F32-tagged buffer).
fn ids(v: &[f32]) -> Vec<i32> {
    v.iter().map(|x| x.to_bits() as i32).collect()
}

/// One singleton decode seal of row `x` through the real program: the
/// reference the prefill arms are compared against.
fn decode_row(
    gpu: &mut Gpu,
    cfg: &Cohere2MoeConfig,
    weights: &Cohere2MoeWeights,
    st: &Cohere2MoeState,
    l: usize,
    x: &[f32],
) -> Result<Out, String> {
    put(gpu, &st.normed, x)?;
    put(gpu, &st.h, &vec![0.0; cfg.hidden_size])?;
    {
        let b = Bufs {
            h: &st.h,
            normed: &st.normed,
            fa_q: &st.fa_q,
            fa_k: &st.fa_k,
            fa_v: &st.fa_v,
            attn_out: &st.fa_attn_out,
            proj_out: &st.fa_attn_out,
            dense_gate: &st.dense_gate,
            dense_up: &st.dense_up,
            dense_act: &st.dense_act,
            pos_buf: &st.pos_buf,
            kv: &st.kv,
            flash_partials: &st.flash_partials,
            route: Route::Decode {
                position: 0,
                moe: MoeRow {
                    router_logits: &st.router_logits,
                    topk_indices: &st.topk_indices,
                    topk_weights: &st.topk_weights,
                    x_rot: &st.ffn_x_rot,
                    gate_up: &st.expert_gate_up,
                    act: &st.expert_act,
                    down: &st.expert_down,
                    gate_batch: &st.gate_batch,
                    up_batch: &st.up_batch,
                    rot_batch: &st.rot_batch,
                    down_expanded: &st.down_expanded,
                },
            },
        };
        let refs = LayerRefs::new(&weights.layers[l]);
        let ctx = DispatchCtx::new(gpu);
        let steps = refs.ffn_steps(cfg, &ctx, &b, l)?;
        execute_steps(gpu, &ctx, &steps).map_err(|e| format!("decode ffn: {e:?}"))?;
    }
    Ok(Out {
        ids: ids(&gpu
            .download_f32(&st.topk_indices)
            .map_err(|e| e.to_string())?),
        w: gpu
            .download_f32(&st.topk_weights)
            .map_err(|e| e.to_string())?,
        h: gpu.download_f32(&st.h).map_err(|e| e.to_string())?,
    })
}

/// One prefill seal of `n` rows through the real program, with the router
/// policy selected by `rows_exact` (the cfg(test) override). Returns the
/// top-k output and the post-sigmoid router scores (the score view aliases
/// the logits allocation, so the buffer holds the scores after the run).
#[allow(clippy::too_many_arguments)]
fn prefill(
    gpu: &mut Gpu,
    cfg: &Cohere2MoeConfig,
    weights: &Cohere2MoeWeights,
    st: &Cohere2MoeState,
    l: usize,
    x: &[f32],
    n: usize,
    rows_exact: bool,
) -> Result<(Out, Vec<f32>), String> {
    let (hidden, n_exp, k_top, mi) = (
        cfg.hidden_size,
        cfg.num_experts,
        cfg.num_experts_per_tok,
        cfg.moe_intermediate_size,
    );
    let f32t = |g: &mut Gpu, len: usize| {
        g.alloc_tensor(&[len], DType::F32)
            .map_err(|e| format!("alloc: {e:?}"))
    };
    let raw = |g: &mut Gpu, len: usize| {
        g.alloc_tensor(&[len], DType::Raw)
            .map_err(|e| format!("alloc: {e:?}"))
    };
    let h = f32t(gpu, n * hidden)?;
    let normed = f32t(gpu, n * hidden)?;
    let ffn_x_rot = f32t(gpu, n * hidden)?;
    let router_logits = gpu
        .alloc_tensor(&[n, n_exp], DType::F32)
        .map_err(|e| format!("alloc: {e:?}"))?;
    // Killer K1: a Raw index tensor (the Qwen4 convention, 4 bytes per id) so
    // the S1 call site is exercised: `sub_offset` views would overlap here.
    let topk_idx = raw(gpu, n * k_top * 4)?;
    let topk_w = f32t(gpu, n * k_top)?;
    let gate = f32t(gpu, n * k_top * mi)?;
    let up = f32t(gpu, n * k_top * mi)?;
    let rot = f32t(gpu, n * k_top * mi)?;
    let down_exp = f32t(gpu, n * k_top * hidden)?;
    let total_slots = n * k_top;
    let m_total_max = checked_grouped_m_total_bound(total_slots, n_exp, MOE_GROUPED_BLOCK_M)
        .map_err(|e| format!("grouped bound: {e:?}"))?;
    let etc = raw(gpu, n_exp * 4)?;
    let eoff = raw(gpu, (n_exp + 1) * 4)?;
    let ssi = raw(gpu, m_total_max * 4)?;
    let iperm = raw(gpu, n * k_top * 4)?;
    let etid = raw(gpu, (m_total_max / MOE_GROUPED_BLOCK_M) * 4)?;
    let ygu = f32t(gpu, m_total_max * 2 * mi)?;
    let ydn = f32t(gpu, m_total_max * hidden)?;
    let kmax = hidden.max(cfg.q_dim()).max(cfg.dense_intermediate_size);
    let x_f16 = gpu
        .alloc_tensor(&[n * kmax], DType::F16)
        .map_err(|e| format!("alloc: {e:?}"))?;
    put(gpu, &normed, x)?;
    put(gpu, &h, &vec![0.0; n * hidden])?;
    // Killer K3: sentinels, so a row the top-k loop skips fails by design.
    gpu.memcpy_htod_auto(&topk_idx.buf, &vec![0xFFu8; n * k_top * 4])
        .map_err(|e| format!("htod: {e:?}"))?;
    put(gpu, &topk_w, &vec![f32::NAN; n * k_top])?;
    ROWS_EXACT_POLICY_OVERRIDE.store(rows_exact, Ordering::Relaxed);
    let res = (|| -> Result<(), String> {
        let b = Bufs {
            h: &h,
            normed: &normed,
            fa_q: &st.fa_q,
            fa_k: &st.fa_k,
            fa_v: &st.fa_v,
            attn_out: &st.fa_attn_out,
            proj_out: &st.fa_attn_out,
            dense_gate: &st.dense_gate,
            dense_up: &st.dense_up,
            dense_act: &st.dense_act,
            pos_buf: &st.pos_buf,
            kv: &st.kv,
            flash_partials: &st.flash_partials,
            route: Route::Prefill {
                rows: n,
                positions: &st.normed, // unread by the FFN steps
                max_ctx: n,
                ladder: ProjectLadder::GemmQ8Fp16,
                scratch: &x_f16,
                moe: MoeRows {
                    router_logits: &router_logits,
                    topk_indices: &topk_idx,
                    topk_weights: &topk_w,
                    x_rot: &ffn_x_rot,
                    gate: &gate,
                    up: &up,
                    rot: &rot,
                    down_expanded: &down_exp,
                    expert_token_counts: &etc,
                    expert_offsets: &eoff,
                    sorted_slot_index: &ssi,
                    expert_tile_ids: &etid,
                    inverse_perm: &iperm,
                    y_gate_up_grouped: &ygu,
                    y_down_grouped: &ydn,
                    m_total_max,
                },
            },
        };
        let refs = LayerRefs::new(&weights.layers[l]);
        let ctx = DispatchCtx::new(gpu);
        let steps = refs.ffn_steps(cfg, &ctx, &b, l)?;
        execute_steps(gpu, &ctx, &steps).map_err(|e| format!("prefill ffn: {e:?}"))
    })();
    ROWS_EXACT_POLICY_OVERRIDE.store(false, Ordering::Relaxed);
    res?;
    let out = Out {
        ids: gpu
            .download_raw_bytes(&topk_idx)
            .map_err(|e| e.to_string())?
            .chunks_exact(4)
            .map(|b| i32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        w: gpu.download_f32(&topk_w).map_err(|e| e.to_string())?,
        h: gpu.download_f32(&h).map_err(|e| e.to_string())?,
    };
    let scores = gpu
        .download_f32(&router_logits)
        .map_err(|e| e.to_string())?;
    for t in [
        h,
        normed,
        ffn_x_rot,
        router_logits,
        topk_idx,
        topk_w,
        gate,
        up,
        rot,
        down_exp,
        etc,
        eoff,
        ssi,
        iperm,
        etid,
        ygu,
        ydn,
        x_f16,
    ] {
        gpu.free_tensor(t).ok();
    }
    Ok((out, scores))
}

/// Bitwise diffs of `cand` against the per-row `refs`: (id diffs, weight diffs).
fn compare(refs: &[Out], cand: &Out, k: usize) -> (usize, usize) {
    let (mut di, mut dw) = (0, 0);
    for (r, rf) in refs.iter().enumerate() {
        di += rf
            .ids
            .iter()
            .zip(&cand.ids[r * k..(r + 1) * k])
            .filter(|(a, b)| a != b)
            .count();
        dw +=
            rf.w.iter()
                .zip(&cand.w[r * k..(r + 1) * k])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
    }
    (di, dw)
}

/// Synthetic Q8_0 router payload `[n_exp, hidden]` (packed rows of
/// `hidden / 32` 34-byte blocks: f16 scale + 32 int8). Rows 0..7 are
/// identical and ahead, rows 7 and 32 are identical and tied for the eighth
/// slot, every other row is identical and behind. Only dimension 0 of each
/// row is nonzero (block 0 carries the group value, every other quant byte
/// is 0), so the logits are `group * x[0]` and the tie structure holds by
/// construction for any input with `x[0] != 0`. Every block carries an f16
/// scale of 1.0, so no block has a zero scale.
fn synthetic_t1_router(n_exp: usize, hidden: usize) -> Vec<u8> {
    assert_eq!(hidden % 32, 0, "Q8_0 needs K a multiple of 32");
    let row_bytes = (hidden / 32) * 34;
    let mut payload = vec![0u8; n_exp * row_bytes];
    for e in 0..n_exp {
        let q: i8 = if e < 7 {
            2 // group A: ahead
        } else if e == 7 || e == 32 {
            1 // group B: tied for the eighth slot
        } else {
            -1 // group C: behind
        };
        let row = &mut payload[e * row_bytes..(e + 1) * row_bytes];
        for b in 0..hidden / 32 {
            row[b * 34] = 0x00; // f16 scale 1.0 = 0x3C00, low byte
            row[b * 34 + 1] = 0x3C; // f16 scale 1.0, high byte
        }
        row[2] = q as u8; // q[0] of block 0; every other quant byte stays 0
    }
    payload
}

#[test]
#[ignore = "needs gfx1151 and HIPFIRE_COHERE2MOE_MODEL (North-Mini-Code .hfq)"]
fn seal_rows_exact_matches_per_row_decode_on_tied_rows() {
    // The body runs on an explicit 64 MiB thread as a precaution only: a
    // North load needs more than libtest's default 2 MiB test-thread stack
    // (the repo's own hardware tests set RUST_MIN_STACK=33554432 for model
    // loads, crates/hipfire-arch-qwen4/tests/dev_mtp_hw.rs, and an EP2 load
    // once overflowed 2 MiB worker stacks outright, CHANGELOG Flash-Next
    // EP2). The SIGSEGVs of the HIPF-1999 hardware attempts 1-4 were not a
    // stack overflow: attempt 3 already ran on this 64 MiB thread with
    // RUST_MIN_STACK set and still crashed. The cause was the runtime
    // wrapper's injected environment (LD_LIBRARY_PATH, HIP_PATH,
    // HIPFIRE_HIPCC_EXTRA_FLAGS, NIX_LD), which segfaulted every GPU process
    // in the unsanitized runs, including a known-good control binary; the
    // passing run used a sanitized env (receipt on HIPF-1999, 2026-12-30).
    let handle = std::thread::Builder::new()
        .name("s3-ties".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(seal_rows_exact_matches_per_row_decode_on_tied_rows_body)
        .expect("spawn the s3 body thread");
    match handle.join() {
        Ok(()) => {}
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

fn seal_rows_exact_matches_per_row_decode_on_tied_rows_body() {
    let path = std::env::var_os("HIPFIRE_COHERE2MOE_MODEL")
        .expect("set HIPFIRE_COHERE2MOE_MODEL to the North-Mini-Code .hfq fixture");
    let mut gpu = Gpu::init().expect("gpu init");
    assert!(
        gpu.arch.contains("gfx1151"),
        "this test needs gfx1151 (HIPFIRE_DEVICES=1 on halo), got {}",
        gpu.arch
    );
    eprintln!("[s3] gpu init ok: {}", gpu.arch);
    let t0 = std::time::Instant::now();
    let mut hfq = HfqFile::open(std::path::Path::new(&path)).expect("hfq open");
    eprintln!("[s3] hfq open ok ({:.1}s)", t0.elapsed().as_secs_f64());
    let cfg = Cohere2MoeConfig::from_hfq(&hfq).expect("config");
    eprintln!(
        "[s3] config: hidden={} layers={} n_exp={} k_top={} moe_inter={} max_pos={}",
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_experts,
        cfg.num_experts_per_tok,
        cfg.moe_intermediate_size,
        cfg.max_position_embeddings
    );
    let weights = Cohere2MoeWeights::load(&mut hfq, &cfg, &mut gpu).expect("weights load");
    eprintln!("[s3] weights load ok ({:.1}s)", t0.elapsed().as_secs_f64());
    // Small explicit max_seq: the default (min(500000, 32768) = 32768) sizes
    // the KV cache for a 500k-context model, and a 32768-slot q8 KV cache
    // over 49 layers is the dominant allocation; 256 keeps the state small
    // for this test. This is not a SIGSEGV workaround: the HIPF-1999 attempts
    // died from the wrapper env, not from this allocation (see the thread
    // comment above).
    let max_seq = 256usize;
    let st = Cohere2MoeState::new_with_max_seq(&mut gpu, &cfg, max_seq).expect("state");
    eprintln!(
        "[s3] state ok (max_seq={max_seq}, {:.1}s)",
        t0.elapsed().as_secs_f64()
    );
    let (hidden, n_exp, k_top) = (cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok);
    assert_eq!(k_top, 8, "the T1 case is built for top-8");
    let moe_layers: Vec<usize> = weights
        .layers
        .iter()
        .enumerate()
        .filter(|(_, l)| matches!(l.ffn, Ffn::Moe(_)))
        .map(|(i, _)| i)
        .collect();
    let picks = [moe_layers[0], *moe_layers.last().expect("no MoE layer")];
    let n = 2usize;

    for &l in &picks {
        eprintln!(
            "[s3] layer {l}: T0 start ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
        // ---- T0: all-zero input rows, real router: the 128 experts tie ----
        let x0 = vec![0.0f32; n * hidden];
        let mut refs = Vec::with_capacity(n);
        for r in 0..n {
            refs.push(
                decode_row(
                    &mut gpu,
                    &cfg,
                    &weights,
                    &st,
                    l,
                    &x0[r * hidden..(r + 1) * hidden],
                )
                .expect("decode row"),
            );
        }
        eprintln!(
            "[s3] layer {l}: T0 decode refs done ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
        let (rx, rx_scores) =
            prefill(&mut gpu, &cfg, &weights, &st, l, &x0, n, true).expect("rx prefill");
        eprintln!(
            "[s3] layer {l}: T0 rx prefill done ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
        let (di, dw) = compare(&refs, &rx, k_top);
        assert_eq!(
            (di, dw),
            (0, 0),
            "T0 layer {l}: RowsExact must be bitwise the per-row decode route"
        );
        let row0 = &rx_scores[..n_exp];
        assert!(
            row0.iter().all(|s| s.to_bits() == row0[0].to_bits()),
            "T0 layer {l}: all {n_exp} experts must tie on the zero rows"
        );
        let (ctl, _) =
            prefill(&mut gpu, &cfg, &weights, &st, l, &x0, n, false).expect("ctl prefill");
        eprintln!(
            "[s3] layer {l}: T0 ctl prefill done ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
        let (di_ctl, _) = compare(&refs, &ctl, k_top);
        assert!(
            di_ctl > 0,
            "T0 layer {l}: the control arm (served binding, batched top-k) must differ \
             from the decode reference, or this test sees nothing"
        );

        // ---- T1: two experts tied for the eighth slot, synthetic router ----
        let router_tensor = match &weights.layers[l].ffn {
            Ffn::Moe(m) => &m.router.buf,
            Ffn::Dense(_) => unreachable!("picked a MoE layer"),
        };
        let orig = gpu
            .download_raw_bytes(router_tensor)
            .expect("router download");
        eprintln!(
            "[s3] layer {l}: T1 router downloaded ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
        let payload = synthetic_t1_router(n_exp, hidden);
        assert_eq!(
            payload.len(),
            orig.len(),
            "layer {l}: router byte layout changed (expected packed Q8_0 rows)"
        );
        gpu.memcpy_htod_auto(&router_tensor.buf, &payload)
            .expect("router overwrite");
        eprintln!(
            "[s3] layer {l}: T1 synthetic router written ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
        // One-hot input at dimension 0 (the only nonzero router column), value
        // 2.0: logits are 4 / 2 / -2 per group, clear of sigmoid saturation.
        // The normalization is Provided (no in-program norm), so the input is
        // the router input directly.
        let mut x1 = vec![0.0f32; n * hidden];
        for r in 0..n {
            // Killer K2: distinct rows (2.0, 3.0), so a row mix-up is visible.
            x1[r * hidden] = 2.0 + r as f32;
        }
        let result = (|| -> Result<(), String> {
            let mut refs1 = Vec::with_capacity(n);
            for r in 0..n {
                refs1.push(decode_row(
                    &mut gpu,
                    &cfg,
                    &weights,
                    &st,
                    l,
                    &x1[r * hidden..(r + 1) * hidden],
                )?);
            }
            let (rx1, rx1_scores) = prefill(&mut gpu, &cfg, &weights, &st, l, &x1, n, true)?;
            eprintln!(
                "[s3] layer {l}: T1 refs+rx done ({:.1}s)",
                t0.elapsed().as_secs_f64()
            );
            let (di, dw) = compare(&refs1, &rx1, k_top);
            assert_eq!(
                (di, dw),
                (0, 0),
                "T1 layer {l}: RowsExact must be bitwise the per-row decode route"
            );
            // T1 structure, from the post-sigmoid scores of row 0: exactly
            // k_top - 1 experts strictly above the boundary value and exactly
            // two experts bitwise tied at it.
            let row0 = &rx1_scores[..n_exp];
            let mut sorted = row0.to_vec();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let boundary = sorted[k_top - 1];
            let above = sorted[..k_top - 1]
                .iter()
                .filter(|s| s.to_bits() != boundary.to_bits())
                .count();
            let tied = row0
                .iter()
                .filter(|s| s.to_bits() == boundary.to_bits())
                .count();
            assert_eq!(
                above,
                k_top - 1,
                "T1 layer {l}: exactly {} experts must sit above the boundary",
                k_top - 1
            );
            assert_eq!(
                tied, 2,
                "T1 layer {l}: exactly two experts must tie for the eighth slot"
            );
            let (ctl1, _) = prefill(&mut gpu, &cfg, &weights, &st, l, &x1, n, false)?;
            let (di_ctl1, _) = compare(&refs1, &ctl1, k_top);
            eprintln!("T1 layer {l}: control arm id diffs vs decode: {di_ctl1}");
            // Killer K4: the T1 control must see the eighth-slot tie too.
            assert!(di_ctl1 > 0, "T1 layer {l}: control arm must differ");
            Ok(())
        })();
        // Restore the real router whatever the outcome.
        gpu.memcpy_htod_auto(&router_tensor.buf, &orig)
            .expect("router restore");
        eprintln!(
            "[s3] layer {l}: T1 done, router restored ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
        result.expect("T1 arm");

        // ---- Killer K5: distinct random rows through the real router ----
        // Pele's HIPF-1985 seal_probe measured 0 id/weight/h diffs for
        // RowsExact on random rows at n = 1..16; this case makes the router
        // half (gemv_q8_0_rows_exact) and the FFN output visible.
        let nr = 3usize;
        let mut s = 0x5EED_0000_u64 + l as u64;
        let xr: Vec<f32> = (0..nr * hidden)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        let refs_r: Vec<Out> = (0..nr)
            .map(|r| {
                decode_row(
                    &mut gpu,
                    &cfg,
                    &weights,
                    &st,
                    l,
                    &xr[r * hidden..(r + 1) * hidden],
                )
                .expect("decode row")
            })
            .collect();
        let (rxr, _) =
            prefill(&mut gpu, &cfg, &weights, &st, l, &xr, nr, true).expect("rand prefill");
        let (di, dw) = compare(&refs_r, &rxr, k_top);
        let dh: usize = refs_r
            .iter()
            .enumerate()
            .map(|(r, rf)| {
                rf.h.iter()
                    .zip(&rxr.h[r * hidden..(r + 1) * hidden])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            })
            .sum();
        eprintln!("[s3] layer {l}: rand n={nr} diffs ids {di} w {dw} h {dh}");
        assert_eq!(
            (di, dw, dh),
            (0, 0, 0),
            "rand layer {l}: RowsExact must be bitwise the per-row decode route"
        );

        // ---- S2 (HIPF-2152, fold-in HIPF-2171): a second seeded random
        // block with n = 12 = 8 + 4 rows ----
        // The block adds 8+4 group-offset coverage of
        // `gemv_q8_0_rows_exact`: on gfx1151 that launcher serves at most
        // `few_row_limit` (8) rows per launch, so n = 12 runs one full
        // group plus a 4-row offset group (n = 3 never leaves the first
        // group). The HIPF-2146 mutant R1 (the RowsExact router arm routed
        // to `project_weight`) survived the n = 3 block: on North
        // hidden = K = 2048 > Q8_0_DECODE_WIDE_MAX_K (1536,
        // rdna-compute/src/gemv.rs:373), so for 2..=8 rows
        // `project_weight` reaches the same `gemv_q8_0_rows_exact` kernel
        // as `run_rows_exact` and R1 is an equivalent mutant there. At
        // n = 12 it survives WITHOUT the flag too: the scalar
        // `gemm_q8_0_batched` kernel of `gemm_q8_0_batched_f32_chunked`
        // computes each row bitwise the narrow `gemv_q8_0` on gfx1151
        // (Loki-Opus, HIPF-2169 S2 / HIPF-2176). What kills R1 is the
        // `gpu.qwen4_q8_prefill_wmma` declaration around this prefill
        // below: with it set, R1's `project_weight` sends the 12 router
        // rows (route 12 > few_row_limit 8, the guard at
        // layer_ops.rs:1322) to the F16 WMMA or W8A8 GEMM, which is not
        // row-exact. The head never reads the flag on this path:
        // `run_rows_exact` launches `gemv_q8_0_rows_exact` directly, the
        // flag's only reader is layer_ops.rs:1322, North MoE has
        // `shared: None` and decode is 1 row, so H0 still passes. The
        // HIPF-1985 seal_probe measured 0 id/weight/h diffs for RowsExact
        // at n = 1..16.
        let nr2 = 12usize;
        let mut s2 = 0x5EED_0001_u64 + l as u64;
        let xr2: Vec<f32> = (0..nr2 * hidden)
            .map(|_| {
                s2 = s2
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s2 >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        let refs_r2: Vec<Out> = (0..nr2)
            .map(|r| {
                decode_row(
                    &mut gpu,
                    &cfg,
                    &weights,
                    &st,
                    l,
                    &xr2[r * hidden..(r + 1) * hidden],
                )
                .expect("decode row")
            })
            .collect();
        // HIPF-2171 S2 fold-in: declare the Q8 trunk prefill WMMA route
        // around the n = 12 prefill only, so R1's `project_weight` router
        // arm takes the F16 WMMA / W8A8 GEMM (layer_ops.rs:1322) and dies
        // at the assert below. Restored before the `expect`, so the Err
        // path resets it too (a panic unwinds the whole test thread, so no
        // later code runs with it set); the head's `run_rows_exact` arm
        // never reads the flag.
        gpu.qwen4_q8_prefill_wmma = true;
        let res2 = prefill(&mut gpu, &cfg, &weights, &st, l, &xr2, nr2, true);
        gpu.qwen4_q8_prefill_wmma = false;
        let (rxr2, _) = res2.expect("rand prefill n>8");
        let (di2, dw2) = compare(&refs_r2, &rxr2, k_top);
        let dh2: usize = refs_r2
            .iter()
            .enumerate()
            .map(|(r, rf)| {
                rf.h.iter()
                    .zip(&rxr2.h[r * hidden..(r + 1) * hidden])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            })
            .sum();
        eprintln!("[s3] layer {l}: rand n={nr2} diffs ids {di2} w {dw2} h {dh2}");
        assert_eq!(
            (di2, dw2, dh2),
            (0, 0, 0),
            "rand n>8 layer {l}: RowsExact must be bitwise the per-row decode route"
        );
    }
    eprintln!("[s3] all layers done ({:.1}s)", t0.elapsed().as_secs_f64());
}
