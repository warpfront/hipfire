// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU oracle helpers for Qwen3.5 TP verify capture. The ignored mesh hardware
//! test owns model loading; these helpers reuse its loaded hand-route and mesh
//! arms and compare every verify row.

use super::*;
use crate::mtp_spec::mtp_dn_repair_from_tape;
use crate::qwen35::forward::{forward_prefill_dense_tp_verify_capture, DenseTpSpecCapture};
use crate::speculative::{GdnTape, HiddenStateRingBuffer};
use rdna_compute::GpuTensor;

const VERIFY_TAPE_SENTINEL: f32 = 12_345.25;
const VERIFY_HIDDEN_SENTINEL: f32 = 54_321.5;

#[derive(Debug, PartialEq, Eq)]
struct TapeRows {
    qkv: Vec<Vec<u32>>,
    alpha: Vec<Vec<u32>>,
    beta: Vec<Vec<u32>>,
}

/// Host reference from the hand dense-TP verify forward. The state bytes are
/// captured after repair accepts `rows - 1`, which exercises a strict prefix.
pub(super) struct VerifyReference {
    rows: usize,
    dim: usize,
    hidden: Vec<u32>,
    tapes: Vec<TapeRows>,
    repaired_state: Vec<Vec<Vec<Vec<u8>>>>,
}

fn hip<T>(result: hip_bridge::HipResult<T>) -> std::result::Result<T, String> {
    result.map_err(|error| error.to_string())
}

fn read_f32(gpu: &Gpu, tensor: &GpuTensor) -> std::result::Result<Vec<f32>, String> {
    gpu.bind_thread().map_err(|error| error.to_string())?;
    hip(gpu.hip.device_synchronize())?;
    gpu.download_f32(tensor).map_err(|error| error.to_string())
}

fn fill_f32(gpu: &Gpu, tensor: &GpuTensor, value: f32) -> std::result::Result<(), String> {
    gpu.bind_thread().map_err(|error| error.to_string())?;
    let mut bytes = vec![0; tensor.buf.size()];
    for chunk in bytes.chunks_exact_mut(4) {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }
    hip(gpu.hip.memcpy_htod(&tensor.buf, &bytes))
}

fn read_tape_rows(
    gpu: &Gpu,
    tape: &GdnTape,
    rows: usize,
    check_suffix: bool,
) -> std::result::Result<TapeRows, String> {
    let read =
        |buffers: &[GpuTensor], stride: usize| -> std::result::Result<Vec<Vec<u32>>, String> {
            buffers
                .iter()
                .map(|tensor| {
                    let values = read_f32(gpu, tensor)?;
                    let end = rows * stride;
                    if values.len() != tape.max_n * stride {
                        return Err(format!(
                            "verify tape shape: got {} floats, want {}",
                            values.len(),
                            tape.max_n * stride
                        ));
                    }
                    if check_suffix
                        && values[end..]
                            .iter()
                            .any(|value| value.to_bits() != VERIFY_TAPE_SENTINEL.to_bits())
                    {
                        return Err("verify capture changed the tape suffix".into());
                    }
                    Ok(values[..end].iter().map(|value| value.to_bits()).collect())
                })
                .collect()
        };
    Ok(TapeRows {
        qkv: read(&tape.qkv_bufs, tape.qkv_dim)?,
        alpha: read(&tape.alpha_bufs, tape.n_v_heads)?,
        beta: read(&tape.beta_bufs, tape.n_v_heads)?,
    })
}

fn state_bytes(gpu: &Gpu, state: &DeltaNetState) -> std::result::Result<Vec<Vec<Vec<u8>>>, String> {
    gpu.bind_thread().map_err(|error| error.to_string())?;
    hip(gpu.hip.device_synchronize())?;
    state
        .families()
        .into_iter()
        .map(|family| {
            family
                .iter()
                .map(|tensor| {
                    let mut bytes = vec![0; tensor.buf.size()];
                    hip(gpu.hip.memcpy_dtoh(&mut bytes, &tensor.buf))?;
                    Ok(bytes)
                })
                .collect()
        })
        .collect()
}

fn assert_bits_equal(expected: &[u32], actual: &[f32], label: &str) {
    assert_eq!(expected.len(), actual.len(), "{label}: row count differs");
    if let Some(index) = expected
        .iter()
        .zip(actual)
        .position(|(expected, actual)| *expected != actual.to_bits())
    {
        panic!(
            "{label}: mismatch at flat index {index}: expected {:#010x}, got {:#010x}",
            expected[index],
            actual[index].to_bits()
        );
    }
}

/// Capture the reference while the existing ignored hardware test still owns
/// its hand dense-TP weights, states, and GPU setup.
pub(super) fn capture_hand_reference(
    gpus: &mut hipfire_runtime::multi_gpu::Gpus,
    shard: &hipfire_runtime::tp_shard::ShardConfig,
    weights: &[Qwen35Weights],
    configs: &[Qwen35Config],
    tokens: &[u32],
    kv_caches: &mut [llama::KvCache],
    dn_states: &mut [DeltaNetState],
    scratches: &[Qwen35Scratch],
) -> std::result::Result<VerifyReference, String> {
    let parts = gpus.devices.len();
    let rows = tokens.len();
    if rows < 2
        || weights.len() != parts
        || configs.len() != parts
        || kv_caches.len() != parts
        || dn_states.len() != parts
        || scratches.len() != parts
    {
        return Err("verify oracle needs a non-empty partial prefix and every TP rank".into());
    }
    let dim = configs[0].dim;
    let tape_capacity = rows + 2;
    for rank in 0..parts {
        let gpu = &mut gpus.devices[rank];
        gpu.bind_thread().map_err(|error| error.to_string())?;
        hip(dn_states[rank].reset(gpu))?;
        kv_caches[rank].compact_offset = 0;
    }

    let mut pbs = Vec::with_capacity(parts);
    let mut partials = Vec::with_capacity(parts);
    let mut tapes = Vec::with_capacity(parts);
    let mut hidden = Vec::with_capacity(parts);
    for rank in 0..parts {
        let gpu = &mut gpus.devices[rank];
        hip(gpu.bind_thread())?;
        pbs.push(
            PrefillBatchScratch::new(gpu, &configs[rank], rows)
                .map_err(|error| error.to_string())?,
        );
        partials.push(
            gpu.zeros(&[rows * dim], DType::F32)
                .map_err(|error| error.to_string())?,
        );
        tapes.push(
            GdnTape::new_capture_only(gpu, &configs[rank], tape_capacity)
                .map_err(|error| error.to_string())?,
        );
        hidden.push(
            HiddenStateRingBuffer::new_for_layers(gpu, &[], dim, tape_capacity, rows)
                .map_err(|error| error.to_string())?,
        );
        for tensor in tapes[rank]
            .qkv_bufs
            .iter()
            .chain(&tapes[rank].alpha_bufs)
            .chain(&tapes[rank].beta_bufs)
        {
            fill_f32(gpu, tensor, VERIFY_TAPE_SENTINEL)?;
        }
    }
    hip(gpus.devices[0].bind_thread())?;
    let final_hidden = gpus.devices[0]
        .zeros(&[rows * dim], DType::F32)
        .map_err(|error| error.to_string())?;
    let post_norm = gpus.devices[0]
        .alloc_tensor(&[rows * dim], DType::F32)
        .map_err(|error| error.to_string())?;
    fill_f32(&gpus.devices[0], &post_norm, VERIFY_HIDDEN_SENTINEL)?;

    let pbs_refs: Vec<_> = pbs.iter().collect();
    let partial_refs: Vec<_> = partials.iter().collect();
    let mut captures: Vec<_> = hidden
        .iter_mut()
        .zip(&mut tapes)
        .map(|(hidden, tape)| DenseTpSpecCapture {
            hidden,
            tape: Some(tape),
        })
        .collect();
    forward_prefill_dense_tp_verify_capture(
        gpus,
        shard,
        weights,
        configs,
        tokens,
        0,
        kv_caches,
        dn_states,
        scratches,
        &pbs_refs,
        &partial_refs,
        &mut captures,
        &final_hidden,
        Some(&post_norm),
    )
    .map_err(|error| error.to_string())?;

    let values = read_f32(&gpus.devices[0], &post_norm)?;
    let hidden_bits: Vec<_> = values[..rows * dim]
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let tape_rows = tapes
        .iter()
        .enumerate()
        .map(|(rank, tape)| read_tape_rows(&gpus.devices[rank], tape, rows, true))
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let advance = rows - 1;
    let mut repaired_state = Vec::with_capacity(parts);
    for rank in 0..parts {
        let gpu = &mut gpus.devices[rank];
        hip(gpu.bind_thread())?;
        hip(dn_states[rank].reset(gpu))?;
        mtp_dn_repair_from_tape(
            gpu,
            &weights[rank],
            &configs[rank],
            &mut dn_states[rank],
            &tapes[rank],
            0,
            advance,
        )
        .map_err(|error| error.to_string())?;
        repaired_state.push(state_bytes(gpu, &dn_states[rank])?);
    }

    let reference = VerifyReference {
        rows,
        dim,
        hidden: hidden_bits,
        tapes: tape_rows,
        repaired_state,
    };
    // Keep the output alive only until its host rows are recorded.
    hip(gpus.devices[0].bind_thread())?;
    let _ = gpus.devices[0].free_tensor(final_hidden);
    let _ = gpus.devices[0].free_tensor(post_norm);
    for ((((pbs, partial), tape), hidden), rank) in pbs
        .into_iter()
        .zip(partials)
        .zip(tapes)
        .zip(hidden)
        .zip(0..parts)
    {
        let gpu = &mut gpus.devices[rank];
        hip(gpu.bind_thread())?;
        let _ = pbs.free_gpu(gpu);
        let _ = gpu.free_tensor(partial);
        tape.free_gpu(gpu);
        hidden.free_gpu(gpu);
    }
    Ok(reference)
}

/// Run the executor verify route against `capture_hand_reference`, then replay
/// the same strict tape prefix on both sides and compare every recurrent byte.
pub(super) fn check_mesh_capture(
    gpus: &mut hipfire_runtime::multi_gpu::Gpus,
    ranks: &mut [Qwen35TpRank],
    program: &Qwen35TpProgram,
    plan: &SplitPlan,
    epoch: &ForwardEpoch,
    tokens: &[u32],
    reference: &VerifyReference,
) -> std::result::Result<(), String> {
    let rows = tokens.len();
    if rows != reference.rows || ranks.len() != gpus.devices.len() {
        return Err("verify oracle inputs do not match the hand reference".into());
    }
    let tape_capacity = rows + 2;
    let mut tapes = Vec::with_capacity(ranks.len());
    for (rank, gpu) in ranks.iter_mut().zip(&mut gpus.devices) {
        rank.reset(gpu)?;
        tapes.push(
            GdnTape::new_capture_only(gpu, &rank.config, tape_capacity)
                .map_err(|error| error.to_string())?,
        );
        let tape = tapes.last().unwrap();
        for tensor in tape
            .qkv_bufs
            .iter()
            .chain(&tape.alpha_bufs)
            .chain(&tape.beta_bufs)
        {
            fill_f32(gpu, tensor, VERIFY_TAPE_SENTINEL)?;
        }
    }
    hip(gpus.devices[0].bind_thread())?;
    let post_norm = gpus.devices[0]
        .alloc_tensor(&[reference.rows * reference.dim], DType::F32)
        .map_err(|error| error.to_string())?;
    fill_f32(&gpus.devices[0], &post_norm, VERIFY_HIDDEN_SENTINEL)?;
    // Emulated ranks share rank 0's device, so locality cannot catch a later alias.
    for (index, tape) in tapes.iter().enumerate() {
        if gpus.devices[index].device_id != gpus.devices[0].device_id {
            continue;
        }
        let Some(qkv) = tape.qkv_bufs.first() else {
            continue;
        };
        assert!(ranks
            .iter()
            .all(|rank| rank.position() == epoch.start_position));
        let result = program.run_verify_epoch(gpus, ranks, plan, epoch, tokens, qkv, &tapes);
        assert!(matches!(result, Err(error) if error.contains("post_norm overlaps")));
        assert!(ranks
            .iter()
            .all(|rank| rank.position() == epoch.start_position));
    }
    if let Some((_, tape)) = tapes
        .iter()
        .enumerate()
        .rev()
        .find(|(index, _)| gpus.devices[*index].device_id == gpus.devices[0].device_id)
    {
        for target in [tape.alpha_bufs.last(), tape.beta_bufs.last()]
            .into_iter()
            .flatten()
        {
            assert!(target.buf.size() > 4);
            let shifted = GpuTensor {
                // SAFETY: `target.buf` is a live device allocation larger than 4 bytes;
                // `shifted` is non-owning and lives only for the refusal call below.
                buf: unsafe {
                    hip_bridge::DeviceBuffer::from_raw(
                        (target.buf.as_ptr() as *mut u8).add(4) as *mut std::ffi::c_void,
                        target.buf.size() - 4,
                    )
                },
                shape: vec![(target.buf.size() - 4) / size_of::<f32>()],
                dtype: DType::F32,
            };
            assert!(ranks
                .iter()
                .all(|rank| rank.position() == epoch.start_position));
            let result =
                program.run_verify_epoch(gpus, ranks, plan, epoch, tokens, &shifted, &tapes);
            assert!(matches!(result, Err(error) if error.contains("post_norm overlaps")));
            assert!(ranks
                .iter()
                .all(|rank| rank.position() == epoch.start_position));
        }
    }
    if gpus.devices[0].device_id != gpus.devices[1].device_id {
        tapes.swap(0, 1);
        let result = program.run_verify_epoch(gpus, ranks, plan, epoch, tokens, &post_norm, &tapes);
        assert!(matches!(result, Err(error) if error.contains("not local device memory")));
        tapes.swap(0, 1);
    }
    let ticket = program.run_verify_epoch(gpus, ranks, plan, epoch, tokens, &post_norm, &tapes)?;
    gpus.drain_mesh_epoch(ticket)?;
    assert!(ranks
        .iter()
        .all(|rank| rank.position() == epoch.start_position + rows));

    let actual = read_f32(&gpus.devices[0], &post_norm)?;
    assert_bits_equal(&reference.hidden, &actual, "TP verify post-norm rows");
    let tape_rows = tapes
        .iter()
        .enumerate()
        .map(|(rank, tape)| read_tape_rows(&gpus.devices[rank], tape, rows, true))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(reference.tapes, tape_rows, "TP verify GDN tape prefix");

    for rank in 0..ranks.len() {
        let gpu = &mut gpus.devices[rank];
        let rank_state = &mut ranks[rank];
        rank_state.reset(gpu)?;
        let (weights, config, dn) = (&rank_state.weights, &rank_state.config, &mut rank_state.dn);
        mtp_dn_repair_from_tape(gpu, weights, config, dn, &tapes[rank], 0, rows - 1)
            .map_err(|error| error.to_string())?;
        assert_eq!(
            reference.repaired_state[rank],
            state_bytes(gpu, dn)?,
            "TP verify tape-prefix repair rank {rank}"
        );
    }

    // Empty tape input is the supported no-capture verify path.
    for (rank, gpu) in ranks.iter_mut().zip(&mut gpus.devices) {
        rank.reset(gpu)?;
    }
    let mut no_capture_epoch = *epoch;
    no_capture_epoch.op_id = no_capture_epoch.op_id.wrapping_add(1);
    hip(gpus.devices[0].bind_thread())?;
    let no_capture = gpus.devices[0]
        .alloc_tensor(&[reference.rows * reference.dim], DType::F32)
        .map_err(|error| error.to_string())?;
    fill_f32(&gpus.devices[0], &no_capture, VERIFY_HIDDEN_SENTINEL)?;
    let ticket = program.run_verify_epoch(
        gpus,
        ranks,
        plan,
        &no_capture_epoch,
        tokens,
        &no_capture,
        &[],
    )?;
    gpus.drain_mesh_epoch(ticket)?;
    let actual = read_f32(&gpus.devices[0], &no_capture)?;
    assert_bits_equal(&reference.hidden, &actual, "TP verify without tape capture");

    let _ = gpus.devices[0].free_tensor(post_norm);
    let _ = gpus.devices[0].free_tensor(no_capture);
    for (rank, (gpu, tape)) in gpus.devices.iter_mut().zip(tapes).enumerate() {
        hip(gpu.bind_thread())?;
        tape.free_gpu(gpu);
        ranks[rank].reset(gpu)?;
    }
    Ok(())
}
