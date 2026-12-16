// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Real-operand oracle (gfx11) for the owned attention-sink projection
//! `Gpu::inkling2_gemm_hilo_f32_r1_owned` against the incumbent sink launch of the REAL frozen
//! one-row decode body.
//!
//! Per capture position of every bucket (first and last key count), the body is collected in plan
//! mode (`Gpu::with_plan_sink`, nothing runs) and then replayed op by op on the Gpu's own stream.
//! At each of the 48 sink launches (`inkling2_gemm_hilo_f32_r1_gfx11`, grid `[2, 1, 1]`) the real
//! weight `W` and the real activation row `X` are copied (device to device, stream ordered) into
//! private tensors before the launch, and the incumbent's real `Y` is copied after it. After the
//! replay each of the 48 captured triples is run through the public incumbent launcher and the
//! owned launcher into poisoned guarded outputs; all three outputs must be bitwise equal.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 INKLING2_KV=f16|q8 \
//!   INKLING2_CASES=c2053,c4100,c8200 \
//!   cargo test --release -p hipfire-arch-inkling2 --test hilo_sink_owned_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact hilo_sink_owned_real_operands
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
use rdna_compute::inkling2_hilo::{Inkling2HiloGemm, INKLING2_HILO_SINK_K, INKLING2_HILO_SINK_M};
use rdna_compute::plan_sink::{PlanSink, PlannedOp};
use rdna_compute::{DType, Gpu, GpuTensor};

const CASES: &[(&str, usize)] = &[("c2053", 2053), ("c4100", 4100), ("c8200", 8200)];
const M: usize = INKLING2_HILO_SINK_M;
const K: usize = INKLING2_HILO_SINK_K;
const GUARD: usize = 64;
const INCUMBENT: &str = "inkling2_gemm_hilo_f32_r1_gfx11";

struct Slot {
    w: GpuTensor,
    x: GpuTensor,
    y_real: GpuTensor,
    ybuf: GpuTensor,
}

#[derive(Default)]
struct Tally {
    positions: usize,
    sinks: usize,
    words: usize,
    nonfinite: usize,
    mismatches: usize,
    guard: usize,
    unwritten: usize,
}

fn rd_u64(k: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(k[off..off + 8].try_into().unwrap())
}

fn bits(gpu: &Gpu, t: &GpuTensor) -> Vec<u32> {
    gpu.hip.device_synchronize().expect("sync");
    gpu.download_f32(t)
        .expect("download")
        .iter()
        .map(|f| f.to_bits())
        .collect()
}

fn poison(gpu: &Gpu, s: &Slot, word: u32) {
    let bytes: Vec<u8> = (0..GUARD + M + GUARD)
        .flat_map(|_| word.to_le_bytes())
        .collect();
    gpu.hip.memcpy_htod(&s.ybuf.buf, &bytes).expect("poison");
}

/// Plan the body at `pos`, replay it, capture the 48 sink triples and check them.
fn check_position(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    slots: &[Slot],
    tok: u32,
    pos: usize,
    tally: &mut Tally,
    label: &str,
) {
    ensure_decode_arena(gpu, b).expect("arena");
    let plan = plan_decode_step(b, gpu, pos).expect("plan");
    let mut sink = PlanSink::default();
    {
        let cfg = &b.config;
        let gw = b.gpu_weights.as_ref().unwrap();
        let gs = b.gpu_state.as_mut().unwrap();
        let mut arena = gs.decode_arena.take().unwrap();
        let r = (|| {
            stage_decode_input(gpu, gw, &mut arena, tok, pos as u32)?;
            gpu.with_plan_sink(&mut sink, |g| {
                enqueue_decode_body(g, cfg, gw, gs, &arena, &plan)
                    .map_err(|e| hip_bridge::HipError::new(0, &e))
            })
            .map_err(|e| format!("{e:?}"))
        })();
        gs.decode_arena = Some(arena);
        r.expect("plan body");
    }
    // Replay on the Gpu's own stream, snapshotting every sink launch.
    let mut n = 0usize;
    for op in &sink.ops {
        match op {
            PlannedOp::Copy { dst, src, bytes } => unsafe {
                gpu.hip
                    .memcpy_dtod_async_raw(
                        *dst as usize as *mut _,
                        *src as usize as *const _,
                        *bytes as usize,
                        gpu.active_stream.as_ref(),
                    )
                    .expect("replay copy");
            },
            PlannedOp::Fill { dst, value, words } => unsafe {
                gpu.hip
                    .memset_d32_async_raw(
                        *dst as usize as *mut _,
                        *value as i32,
                        *words as usize,
                        gpu.active_stream.as_ref(),
                    )
                    .expect("replay fill");
            },
            PlannedOp::Kernel(k) => {
                let is_sink = k.symbol == INCUMBENT && k.grid == [2, 1, 1];
                if is_sink {
                    let ka = &k.kernarg;
                    let (m, kk, nn) = (
                        i32::from_le_bytes(ka[96..100].try_into().unwrap()),
                        i32::from_le_bytes(ka[100..104].try_into().unwrap()),
                        i32::from_le_bytes(ka[104..108].try_into().unwrap()),
                    );
                    assert_eq!((m as usize, kk as usize, nn), (M, K, 1), "sink shape");
                    let s = slots.get(n).expect("more than 48 sinks");
                    unsafe {
                        for (dst, src, bytes) in [
                            (&s.w, rd_u64(ka, 0), M * K * 4),
                            (&s.x, rd_u64(ka, 32), K * 4),
                        ] {
                            gpu.hip
                                .memcpy_dtod_async_raw(
                                    dst.buf.as_ptr() as *mut _,
                                    src as usize as *const _,
                                    bytes,
                                    gpu.active_stream.as_ref(),
                                )
                                .expect("snapshot");
                        }
                    }
                }
                let mut ka = k.kernarg.clone();
                gpu.launch_kernel_blob(&k.symbol, k.grid, k.block, k.dynamic_lds, &mut ka)
                    .expect("replay launch");
                if is_sink {
                    let s = &slots[n];
                    unsafe {
                        gpu.hip
                            .memcpy_dtod_async_raw(
                                s.y_real.buf.as_ptr() as *mut _,
                                rd_u64(&k.kernarg, 64) as usize as *const _,
                                M * 4,
                                gpu.active_stream.as_ref(),
                            )
                            .expect("snapshot y");
                    }
                    n += 1;
                }
            }
        }
    }
    gpu.hip.device_synchronize().expect("sync");
    assert_eq!(n, 48, "{label} pos {pos}: sink launches per token");

    let mut bad = 0usize;
    for (i, s) in slots.iter().enumerate() {
        let real = bits(gpu, &s.y_real);
        let y = s.ybuf.sub_offset(GUARD, M);
        let p = Inkling2HiloGemm {
            w: &s.w,
            x: &s.x,
            y: &y,
        };
        poison(gpu, s, 0xA5A5_A5A5);
        gpu.inkling2_gemm_hilo_f32(
            &[Inkling2HiloGemm {
                w: &s.w,
                x: &s.x,
                y: &y,
            }],
            M,
            K,
            1,
        )
        .expect("incumbent");
        let inc = bits(gpu, &s.ybuf);
        poison(gpu, s, 0x5A5A_5A5A);
        gpu.inkling2_gemm_hilo_f32_r1_owned(&p, M, K, 1)
            .expect("owned");
        let own = bits(gpu, &s.ybuf);
        for (v, pw) in [(&inc, 0xA5A5_A5A5u32), (&own, 0x5A5A_5A5A)] {
            tally.guard += v[..GUARD].iter().filter(|&&x| x != pw).count();
            tally.guard += v[GUARD + M..].iter().filter(|&&x| x != pw).count();
        }
        for j in 0..M {
            let (r, a, o) = (real[j], inc[GUARD + j], own[GUARD + j]);
            if r != a || a != o {
                tally.mismatches += 1;
                bad += 1;
                if bad <= 3 {
                    eprintln!("MISMATCH {label} pos {pos} sink {i} word {j}: real {r:#010x} inc {a:#010x} own {o:#010x}");
                }
            }
            if o == 0x5A5A_5A5A && a != 0xA5A5_A5A5 {
                tally.unwritten += 1;
            }
            if !f32::from_bits(r).is_finite() {
                tally.nonfinite += 1;
            }
        }
        tally.words += M;
    }
    tally.sinks += slots.len();
    tally.positions += 1;
    eprintln!("hilo_sink {label} pos {pos}: 48 sinks, {bad} mismatching words");
    // Leave the state consistent for the next advance (the replay already ran the body).
    let _ = tok;
}

fn run_codec(codec: Inkling2KvCodec, cases: &[String]) {
    let mut gpu = Gpu::init().expect("gpu");
    assert!(
        gpu.arch.starts_with("gfx11"),
        "gfx11 only, not {}",
        gpu.arch
    );
    let slots: Vec<Slot> = (0..48)
        .map(|_| Slot {
            w: gpu.alloc_tensor(&[M * K], DType::F32).unwrap(),
            x: gpu.alloc_tensor(&[K], DType::F32).unwrap(),
            y_real: gpu.alloc_tensor(&[M], DType::F32).unwrap(),
            ybuf: gpu.alloc_tensor(&[GUARD + M + GUARD], DType::F32).unwrap(),
        })
        .collect();
    let mut tally = Tally::default();
    for &(name, max_seq) in CASES {
        if !cases.iter().any(|c| c == name) {
            continue;
        }
        let mut b = load_kv(&mut gpu, max_seq, codec);
        let toks = tokens(max_seq + 16);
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
        let mut targets: Vec<usize> = Vec::new();
        for bk in &buckets {
            targets.push(bk.lo as usize - 1);
            targets.push(bk.hi as usize - 1);
        }
        targets.push(max_seq - 1);
        targets.sort_unstable();
        targets.dedup();
        for pos in targets {
            if pos >= max_seq {
                continue;
            }
            let seq = b.gpu_state.as_ref().unwrap().seq_pos;
            if pos > seq {
                forward_prefill_gpu(&mut b, &mut gpu, &toks[seq..pos], seq, PrefillLogits::None)
                    .expect("advance prefill");
            }
            assert_eq!(b.gpu_state.as_ref().unwrap().seq_pos, pos, "seq_pos");
            check_position(
                &mut b,
                &mut gpu,
                &slots,
                toks[pos],
                pos,
                &mut tally,
                &format!("{codec:?} {name}"),
            );
            // The replay wrote the KV slot and conv histories of this step without the host cursor
            // advancing; a real step would redo identical writes, so the state stays valid.
        }
        if let Some(gs) = b.gpu_state.take() {
            gs.free_gpu(&mut gpu);
        }
        if let Some(gw) = b.gpu_weights.take() {
            gw.free_gpu(&mut gpu);
        }
        gpu.drain_pool();
    }
    println!(
        "hilo_sink_real codec={codec:?} cases={cases:?} positions={} sinks={} words={} nonfinite_words={} mismatches={} guard_violations={} unwritten_words={}",
        tally.positions, tally.sinks, tally.words, tally.nonfinite, tally.mismatches, tally.guard, tally.unwritten
    );
    assert!(tally.positions > 0);
    assert_eq!(tally.mismatches, 0);
    assert_eq!(tally.guard, 0);
    assert_eq!(tally.unwritten, 0);
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx11 card"]
fn hilo_sink_owned_real_operands() {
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
    run_codec(codec, &cases);
}
