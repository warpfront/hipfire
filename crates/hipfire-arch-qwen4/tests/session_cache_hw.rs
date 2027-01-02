// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Session-cache restores on Flash-Next are byte-identical to a cold prefill.
//!
//! `#[ignore]`d: it needs a real HIP GPU and the canonical
//! `qwen3.8-flash-next-gptq3.mq4` artifact named by
//! `HIPFIRE_SESSION_CACHE_MODEL`.
//!
//! Prompt A (three chunks and a tail) is prefilled cold, capturing a chain of
//! delta snapshots at its three chunk boundaries. Prompt B shares only A's
//! first chunk and is also prefilled cold, so its two-chunk snapshot is a
//! delta over A's first (asserted through the stored bytes). A is then
//! restored through its three-link chain and B through the shared root.
//!
//! Each restored prefill must leave the live state byte-equal to its cold
//! prefill: a SHA-256 of every state part (metadata, every fixed part and the
//! valid rows of every row stream) is compared, so a wrong byte in rows that
//! attention never selects still fails. The AR leg also compares the final
//! logits and 16 greedy ids; the MTP leg repeats the chain and branch on the
//! native MTP route (target plus draft head and its policy) and compares the
//! seed token.
//!
//! `retired_turn_commits_live_on_flash_next` (`--features lab` only) checks
//! that a native MTP turn the AR floor retired still ends with its head at
//! the target and commits live for the conversation's next turn.
//!
//! `terminal_stop_inside_window_repairs_live_on_flash_next` (`--features lab`
//! only) checks that a terminal stop inside a committed MTP window restores
//! the retained pre-window state, replays only the consumed prefix and
//! commits live.
//!
//! `dflash2_terminal_stop_inside_window_repairs_on_flash_next` checks the same
//! repair on the DFlash2 route (draft named by
//! `HIPFIRE_SESSION_CACHE_DFLASH2_DRAFT`): every keep inside a fully accepted
//! window leaves the state byte-equal to the same history as AR decodes it
//! and continues with AR's tokens.
//!
//! `dflash2_lane_terminal_stop_inside_window_repairs_on_flash_next` checks the
//! same on an engine-loop DFlash2 lane: the lane trims its window to the stop
//! and its record continues on the resident state.
//!
//! Each test loads Flash-Next (tens of GiB of pinned host memory), so run them
//! one per process thread and only inside a fabric hold that declares that
//! memory and holds the Flash-Next host lock, e.g. on an R9700:
//!
//! ```text
//! fabric-run.sh --class correct --card B --mem-gb 30 --hostmem-gb 50 --hostmem-lock \
//!   --max-secs 3600 -- session_cache_hw --ignored --test-threads=1 --exact <test>
//! ```
//!
//! (Halo: `--card halo --mem-gb 120 --hostmem-lock`.) [`load`] refuses to run
//! outside such a hold, naming the processes that hold the host lock, and
//! without `--test-threads=1`.
//!
//! # GDN state mode
//!
//! `HIPFIRE_GDN_TEST_STATE_QUANT=q8|fp32` picks the GDN recurrent-state format
//! the loaded bundle runs under (unset = `q8`, the historical fixture; `q8_ef`
//! is reserved and refuses with "not available in this build" until Track B
//! lands; anything else is refused). [`load`] passes it as `state_request` to
//! `resolve_state_format` and fails unless the resolved `GdnStateFormat` is the
//! requested one; the product's `HIPFIRE_STATE_QUANT` is never read. After the
//! load, every GDN layer's recurrent tensor must have that format's dtype and
//! `GdnStateFormat::state_bytes`, and the bundle's session-cache scope must
//! carry the resolved state format and not the other format's (so Q8 and F32
//! snapshots never alias a domain); `load` prints the request, resolved
//! format, per-layer recurrent bytes and scope as its evidence line. Every
//! state digest also checks that its recurrent parts are those tensors, so the
//! compared bytes are the resolved format's. Example (inside a hold):
//! `HIPFIRE_GDN_TEST_STATE_QUANT=fp32 HIPFIRE_SESSION_CACHE_MODEL=$M <test-bin> --ignored --test-threads=1 --exact restored_prefill_matches_cold_on_flash_next`.

use hipfire_arch_qwen4::bundle::{session_snapshot_bytes, Qwen4Bundle};
use hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter;
use hipfire_arch_qwen4::{admit_hfqm_artifact, GdnStateFormat, Qwen4KvBackend, Qwen4StateFormat};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::batch_exact::RequestClass;
use hipfire_runtime::device_mesh::DeviceMesh;
use hipfire_runtime::hfq::{HfqFile, HfqModelSource};
use hipfire_runtime::mesh_family::{LaneWindow, MeshLanes};
use hipfire_runtime::model_source::SourcePayload;
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::serve_contract::CacheDomain;
use hipfire_runtime::session_cache::{SessionCache, SessionRoute, SessionState, SnapshotParts};
use hipfire_runtime::spec::{MtpDrafter, SpecAdvance, SpecStep, SpecTarget, Speculator};
use hipfire_runtime::tokenizer::Tokenizer;
use hipfire_runtime::weight_store::{fulfill_manifest_from_payloads, WeightOrigin};
use rdna_compute::gdn_stream::GdnScanAlgorithm;
use rdna_compute::{DType, Gpu, GpuTensor};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

#[path = "common/hw_identity.rs"]
mod hw_identity;

const MODEL_ENV: &str = "HIPFIRE_SESSION_CACHE_MODEL";
const MAX_SEQ: usize = 32768;
const DECODE: usize = 16;

fn prompt(seed: u64, len: usize) -> Vec<u32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (1000 + (state >> 33) % 99_000) as u32
        })
        .collect()
}

/// The loaded bundle's GDN recurrent state is the format the test mode
/// requested: every layer's recurrent tensor has that format's dtype and
/// `GdnStateFormat::state_bytes`, and the session-cache scope names the
/// resolved state format (so it differs from the other format's scope).
/// Prints the evidence line.
fn assert_resolved_gdn_state(bundle: &Qwen4Bundle, request: &str, state_format: Qwen4StateFormat) {
    let config = &bundle.config;
    let want = state_format.gdn.state_bytes(
        config.linear_num_value_heads,
        config.linear_key_head_dim,
        config.linear_value_head_dim,
    );
    assert!(!bundle.state.gdn.is_empty(), "no GDN layers loaded");
    for (layer, state) in bundle.state.gdn.iter().enumerate() {
        assert_eq!(
            state.recurrent.dtype,
            state_format.gdn.dtype(),
            "GDN layer {layer} recurrent dtype"
        );
        assert_eq!(
            state.recurrent.byte_size(),
            want,
            "GDN layer {layer} recurrent bytes"
        );
        let residual = state_format.gdn.residual_bytes(
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
        );
        match (&state.ef_residual, state_format.gdn.has_residual()) {
            (None, false) => {}
            (Some(ef), true) => {
                assert_eq!(ef.dtype, DType::F16, "GDN layer {layer} residual dtype");
                assert_eq!(ef.byte_size(), residual, "GDN layer {layer} residual bytes");
            }
            (have, want) => panic!(
                "GDN layer {layer}: residual present={} but format {:?} wants {want}",
                have.is_some(),
                state_format.gdn
            ),
        }
    }
    let scope = SessionState::snapshot_scope(bundle, SessionRoute::Ar).expect("session scope");
    let other = Qwen4StateFormat {
        gdn: match state_format.gdn {
            GdnStateFormat::F32 => GdnStateFormat::Q8,
            GdnStateFormat::Q8 => GdnStateFormat::F32,
            GdnStateFormat::Q8Ef => GdnStateFormat::Q8,
        },
        ..state_format
    };
    assert!(
        scope.contains(&format!("{state_format:?}")),
        "session scope {scope:?} does not carry the resolved state format {state_format:?}"
    );
    assert!(
        !scope.contains(&format!("{other:?}")),
        "session scope {scope:?} carries the other GDN format {other:?}"
    );
    println!(
        "{} state_quant={request} gdn_format={} gdn_layers={} recurrent_bytes_per_layer={want} scope={scope}",
        hw_identity::GDN_TEST_STATE_QUANT_ENV,
        state_format.gdn.name(),
        bundle.state.gdn.len()
    );
}

/// SHA-256 of every part of the live state at `position` on `route`: the
/// metadata, each fixed part, then the valid rows of each row stream. A GDN
/// stream carry's pending tiles digest only their first `pending_rows` rows:
/// the rows past them are dead (whatever an earlier forward left there) and
/// never read before they are rewritten.
fn state_digests(
    bundle: &mut Qwen4Bundle,
    gpu: &mut Gpu,
    route: SessionRoute,
    position: usize,
) -> Vec<[u8; 32]> {
    // Per GDN layer: its first fixed part (the recurrent state) and size, and
    // the live byte ranges of its carry's pending tiles, by buffer.
    let mut first_part = 0;
    let mut recurrent = Vec::new();
    let mut live_ranges = Vec::new();
    for layer in &bundle.state.gdn {
        recurrent.push((first_part, layer.recurrent.byte_size()));
        first_part += 2 + usize::from(layer.ef_residual.is_some());
        if let Some(carry) = &layer.carry {
            // tile_entry, pending_conv, pending_params.
            first_part += 3;
            // The WY16 tiles are row-major `[micro_rows, ..]` (conv) and
            // `[2, micro_rows, ..]` (gate rows, then beta rows); other scan
            // layouts digest whole.
            if carry.plan.algorithm != GdnScanAlgorithm::Wy16 {
                continue;
            }
            let tile = carry.plan.micro_rows;
            let rows = carry.meta().pending_rows as usize;
            let conv_row = carry.pending_conv.byte_size() / tile;
            live_ranges.push((
                std::ptr::from_ref(&carry.pending_conv.buf),
                vec![(0, rows * conv_row)],
            ));
            let half = carry.pending_params.byte_size() / 2;
            let params_row = half / tile;
            live_ranges.push((
                std::ptr::from_ref(&carry.pending_params.buf),
                vec![(0, rows * params_row), (half, rows * params_row)],
            ));
        }
    }
    let SnapshotParts { meta, layout } =
        SessionState::snapshot_parts(bundle, route, position).expect("state parts");
    // The digested recurrent bytes are exactly the resolved format's state.
    for (layer, &(part, bytes)) in recurrent.iter().enumerate() {
        assert_eq!(
            layout.fixed[part].bytes, bytes,
            "snapshot part {part} is not GDN layer {layer}'s recurrent state"
        );
    }
    gpu.hip.device_synchronize().expect("sync");
    let mut digests = vec![Sha256::digest(&meta).into()];
    let ranges = layout
        .fixed
        .iter()
        .map(|part| (part.buf, part.offset, part.bytes))
        .chain(
            layout
                .rows
                .iter()
                .map(|stream| (stream.buf, 0, stream.rows * stream.row_bytes)),
        );
    for (buf, offset, bytes) in ranges {
        let whole = [(offset, bytes)];
        let spans = live_ranges
            .iter()
            .find(|(live, _)| std::ptr::eq(*live, buf))
            .map_or(&whole[..], |(_, spans)| &spans[..]);
        let mut hash = Sha256::new();
        for &(offset, bytes) in spans {
            let mut host = vec![0u8; bytes];
            if bytes > 0 {
                gpu.hip
                    .memcpy_dtoh_at(&mut host, buf, offset)
                    .expect("download state part");
            }
            hash.update(&host);
        }
        digests.push(hash.finalize().into());
    }
    digests
}

/// Fail with the index of the first state part a restore got wrong.
fn assert_same_state(name: &str, cold: &[[u8; 32]], warm: &[[u8; 32]]) {
    assert_eq!(cold.len(), warm.len(), "{name}: state part count");
    if let Some(part) = (0..cold.len()).find(|&i| cold[i] != warm[i]) {
        panic!(
            "{name}: state part {part} of {} differs from cold (0 = metadata)",
            cold.len()
        );
    }
}

/// Prefill `tokens` reusing `reused` cached tokens and commit. Returns the
/// state digests, the final logits bytes and `DECODE` greedy ids.
fn run(
    bundle: &mut Qwen4Bundle,
    gpu: &mut Gpu,
    logits: &GpuTensor,
    tokens: &[u32],
    reused: usize,
) -> (Vec<[u8; 32]>, Vec<u8>, Vec<u32>) {
    bundle
        .prefill_final(gpu, tokens, reused, logits)
        .expect("prefill");
    let digests = state_digests(bundle, gpu, SessionRoute::Ar, tokens.len());
    bundle.session_commit();
    let mut bytes = vec![0u8; logits.byte_size()];
    gpu.hip.device_synchronize().expect("sync");
    gpu.hip
        .memcpy_dtoh(&mut bytes, &logits.buf)
        .expect("download logits");
    let ids = (0..DECODE)
        .map(|_| {
            bundle
                .forward_token_or_argmax(gpu, None, logits)
                .expect("decode")
        })
        .collect();
    (digests, bytes, ids)
}

/// Native MTP prefill of `tokens` reusing `reused` cached tokens, then
/// commit. Returns the state digests (target and draft head) and the seed.
fn run_mtp(
    bundle: &mut Qwen4Bundle,
    gpu: &mut Gpu,
    drafter: &mut Qwen4MtpDrafter,
    tokens: &[u32],
    reused: usize,
) -> (Vec<[u8; 32]>, u32) {
    let seed = drafter
        .mtp_prefill(
            gpu,
            bundle,
            tokens,
            &tokens[reused..],
            reused,
            reused > 0,
            &|| false,
        )
        .and_then(|outcome| outcome.into_first_token())
        .expect("MTP prefill");
    let digests = state_digests(bundle, gpu, SessionRoute::Mtp, tokens.len());
    bundle.session_commit();
    (digests, seed)
}

fn stored_bytes(bundle: &Qwen4Bundle) -> u64 {
    bundle
        .session_cache()
        .expect("session cache")
        .stored_bytes()
}

/// Four standalone Qwen4 snapshots: A at `1*chunk`, `2*chunk`, `3*chunk` and
/// B at `2*chunk` (all stored standalone with full rows `[0, p)` and zero
/// parent pins).
fn assert_four_standalone(route: &str, stored: u64, expected: u64) {
    println!("{route}: {stored} bytes stored, expected {expected} bytes");
    assert_eq!(
        stored, expected,
        "{route}: expected four standalone snapshots ({stored} bytes, expected {expected})"
    );
}

/// The Flash-Next host lock fabric takes with `--hostmem-lock` (shared for
/// correct, exclusive for timing holds).
const HOSTMEM_LOCK: &str = "hostmem-flashnext.lock";

/// `/proc/<pid>/stat` fields after the command: 1 = ppid, 19 = starttime.
fn proc_stat(pid: u32, index: usize) -> Option<u64> {
    let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    raw.get(raw.rfind(')')? + 2..)?
        .split_whitespace()
        .nth(index)?
        .parse()
        .ok()
}

/// Granted flocks on files named [`HOSTMEM_LOCK`] that `pids` hold, read from
/// `/proc/locks` through each process's open files: `(pid, mode)`.
fn hostmem_lock_holders(pids: impl Iterator<Item = u32>) -> Vec<(u32, String)> {
    use std::os::unix::fs::MetadataExt;
    let locks = std::fs::read_to_string("/proc/locks").unwrap_or_default();
    let mut held = Vec::new();
    for pid in pids {
        let Ok(fds) = std::fs::read_dir(format!("/proc/{pid}/fd")) else {
            continue;
        };
        for fd in fds.flatten() {
            let Ok(target) = std::fs::read_link(fd.path()) else {
                continue;
            };
            if target.file_name().and_then(|n| n.to_str()) != Some(HOSTMEM_LOCK) {
                continue;
            }
            let Ok(meta) = std::fs::metadata(&target) else {
                continue;
            };
            let inode = format!(":{}", meta.ino());
            for line in locks.lines() {
                let f: Vec<&str> = line.split_whitespace().collect();
                if f.len() >= 6
                    && !f.contains(&"->")
                    && f[1] == "FLOCK"
                    && f[4] == pid.to_string()
                    && f[5].ends_with(&inode)
                    && !held.iter().any(|(p, _): &(u32, String)| *p == pid)
                {
                    held.push((pid, f[3].to_string()));
                }
            }
        }
    }
    held
}

/// Why a Flash-Next load must not run here, or `None` inside its own hold:
/// the harness runs one test at a time (two loads in one process exhaust
/// host memory), `chain` (this process, then its ancestors) contains the live
/// fabric wrapper `FABRIC_JOB` names (`pid:starttime:cards`), and a process
/// on the chain up to that wrapper holds [`HOSTMEM_LOCK`].
fn hold_refusal(
    threads_one: bool,
    marker: &str,
    chain: &[u32],
    start_of: impl Fn(u32) -> Option<u64>,
    holds_lock: impl Fn(&[u32]) -> bool,
) -> Option<String> {
    if !threads_one {
        return Some("each test loads Flash-Next: run with --test-threads=1".into());
    }
    let mut parts = marker.splitn(3, ':');
    let wrapper = parts.next().and_then(|p| p.parse::<u32>().ok());
    let start = parts.next().and_then(|s| s.parse::<u64>().ok());
    let Some((wrapper, start)) = wrapper.zip(start) else {
        return Some("no fabric hold (FABRIC_JOB unset)".into());
    };
    let Some(depth) = chain.iter().position(|&pid| pid == wrapper) else {
        return Some(format!(
            "fabric wrapper {wrapper} is not an ancestor of this process"
        ));
    };
    if start_of(wrapper) != Some(start) {
        return Some(format!(
            "fabric wrapper {wrapper} is gone (stale FABRIC_JOB)"
        ));
    }
    if !holds_lock(&chain[..=depth]) {
        return Some(format!(
            "fabric job {marker} does not hold {HOSTMEM_LOCK} (no --hostmem-lock)"
        ));
    }
    None
}

/// Panic before a Flash-Next load outside its own fabric hold
/// ([`hold_refusal`]), naming the processes that hold the host lock.
fn require_fabric_hold() {
    let args: Vec<String> = std::env::args().collect();
    let threads_one = std::env::var("RUST_TEST_THREADS").is_ok_and(|v| v == "1")
        || args.iter().any(|a| a == "--test-threads=1")
        || args
            .windows(2)
            .any(|w| w[0] == "--test-threads" && w[1] == "1");
    let mut chain = vec![std::process::id()];
    while let Some(ppid) = proc_stat(*chain.last().unwrap(), 1).filter(|&p| p > 1) {
        chain.push(ppid as u32);
    }
    let marker = std::env::var("FABRIC_JOB").unwrap_or_default();
    let refusal = hold_refusal(
        threads_one,
        &marker,
        &chain,
        |pid| proc_stat(pid, 19),
        |pids| !hostmem_lock_holders(pids.iter().copied()).is_empty(),
    );
    if let Some(why) = refusal {
        let all = std::fs::read_dir("/proc")
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok());
        panic!(
            "refusing to load Flash-Next: {why}. {HOSTMEM_LOCK} holders (pid, mode): {:?}. Run \
             inside `fabric-run.sh ... --hostmem-gb <true peak> --hostmem-lock -- session_cache_hw \
             --ignored --test-threads=1 ...` (see the module docs)",
            hostmem_lock_holders(all)
        );
    }
}

#[test]
fn fabric_hold_guard_refuses_loads_outside_a_hold() {
    let chain = [30, 20, 10];
    let start = |pid| (pid == 20).then_some(77);
    let refusal = |threads, marker: &str, holds: bool| {
        hold_refusal(threads, marker, &chain, start, |pids: &[u32]| {
            holds && pids.contains(&20)
        })
    };
    assert!(refusal(false, "20:77:B", true)
        .unwrap()
        .contains("--test-threads=1"));
    assert!(refusal(true, "", true)
        .unwrap()
        .contains("FABRIC_JOB unset"));
    assert!(refusal(true, "40:77:B", true)
        .unwrap()
        .contains("not an ancestor"));
    assert!(refusal(true, "20:78:B", true).unwrap().contains("stale"));
    assert!(refusal(true, "20:77:B", false)
        .unwrap()
        .contains("--hostmem-lock"));
    assert_eq!(refusal(true, "20:77:B", true), None);
}

/// The holder scan finds a real shared flock on a file named like the host
/// lock, held by a child `flock(1)` process, and nothing for this process.
#[test]
fn hostmem_lock_holders_reads_proc_locks() {
    let dir = std::env::temp_dir().join(format!("session-cache-hw-lock-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lock = dir.join(HOSTMEM_LOCK);
    std::fs::write(&lock, b"").unwrap();
    // `flock` holds the lock while its `cat` child waits on our stdin pipe,
    // which closing below ends.
    let Ok(mut child) = std::process::Command::new("flock")
        .arg("-s")
        .arg(&lock)
        .arg("cat")
        .stdin(std::process::Stdio::piped())
        .spawn()
    else {
        eprintln!("skip: flock(1) unavailable");
        return;
    };
    let pid = child.id();
    let mut held = Vec::new();
    for _ in 0..100 {
        held = hostmem_lock_holders(std::iter::once(pid));
        if !held.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(hostmem_lock_holders(std::iter::once(std::process::id())).is_empty());
    drop(child.stdin.take());
    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(held, vec![(pid, "READ".to_string())]);
}

/// A loaded Flash-Next bundle with the session cache attached.
struct Loaded {
    bundle: Qwen4Bundle,
    gpu: Gpu,
    tokenizer: Tokenizer,
    state_format: Qwen4StateFormat,
    vocab: usize,
    backend: Qwen4KvBackend,
}

/// Load the model named by `HIPFIRE_SESSION_CACHE_MODEL` and attach the
/// forward and a session cache of `budget` bytes, with a disk tier in `disk`
/// when given. `turn_snapshots` sets message-end snapshots explicitly,
/// whatever `HIPFIRE_QWEN4_TURN_SNAPSHOTS` says (the `<|im_end|>` token is
/// still the caller's `set_turn_end_token`).
fn load(turn_snapshots: bool, budget: u64, disk: Option<&Path>) -> Loaded {
    require_fabric_hold();
    let model = std::env::var_os(MODEL_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{MODEL_ENV} must name qwen3.8-flash-next-gptq3.mq4"));
    let mut hfq = HfqFile::open(&model).expect("open model");
    let tokenizer = Tokenizer::from_hfq_metadata(&hfq.metadata_json).expect("tokenizer");
    let mut gpu = Gpu::init().expect("GPU");
    // A split base (mq4-xts) keeps its PLE rows in a `.ple-q4` / `.ple-q8`
    // sidecar beside it; an embedded-rows base resolves to itself.
    hipfire_runtime::ple_sidecar::resolve_and_attach_ple_rows(
        &mut hfq,
        &model,
        hipfire_config::memory::ple_format(),
        &gpu.arch,
        hipfire_runtime::ple_sidecar::ResolvePolicy {
            derive_missing_q4: false,
            progress: None,
        },
    )
    .expect("PLE rows");
    let receipt = admit_hfqm_artifact(&hfq).expect("admission");
    let domain = CacheDomain::for_model(&hfq, &tokenizer, None, "qwen4", gpu.device_id);
    // The loader's forward scratch plan, decided from the actual payload
    // while the mapping is readable.
    let scratch_mode = hipfire_arch_qwen4::artifact::source_forward_scratch_mode(
        &gpu,
        &hfq,
        &receipt.config,
        &receipt.manifest,
    )
    .expect("scratch plan");
    if gpu.is_uma() {
        hfq.drop_mmap();
    }
    let mesh = DeviceMesh::single().expect("mesh");
    let expected = WeightOrigin::for_single(&mesh, &gpu);
    let source = HfqModelSource::from_hfq(hfq);
    let transaction = fulfill_manifest_from_payloads(
        &receipt.manifest.weights,
        &mesh,
        receipt.config.num_hidden_layers,
        &mut gpu,
        expected,
        |entry| {
            source
                .tensor_range(&entry.name)
                .map_err(|e| e.to_string())?
                .map(SourcePayload::Range)
                .ok_or_else(|| format!("missing tensor '{}'", entry.name))
        },
    )
    .expect("weights");
    let (state_request, state_format) = hw_identity::resolve_gdn_test_state_format(
        &hipfire_runtime::config::get().kv_mode,
        &gpu,
        &receipt.config,
    )
    .expect("state format");
    let vocab = receipt.config.vocab_size;
    let backend = Qwen4KvBackend::automatic(&gpu);
    let mut bundle = Qwen4Bundle::assemble_with_ple_rows(
        receipt.config,
        &receipt.manifest.identity.recipe,
        transaction,
        &receipt.placements,
        &mut gpu,
        MAX_SEQ,
        receipt.ple,
        receipt.ple_rows,
        state_format,
        backend,
        None,
    )
    .expect("assemble");
    bundle.set_turn_snapshots(turn_snapshots);
    bundle
        .attach_forward(&mut gpu, MAX_SEQ, scratch_mode)
        .expect("forward");
    assert_resolved_gdn_state(&bundle, state_request, state_format);
    let cache = SessionCache::new(domain, budget);
    bundle.attach_session_cache(match disk {
        Some(dir) => cache.with_disk(dir, 1 << 40),
        None => cache,
    });
    Loaded {
        bundle,
        gpu,
        tokenizer,
        state_format,
        vocab,
        backend,
    }
}

#[test]
#[ignore = "needs a HIP GPU and HIPFIRE_SESSION_CACHE_MODEL"]
fn restored_prefill_matches_cold_on_flash_next() {
    let Loaded {
        mut bundle,
        mut gpu,
        state_format,
        vocab,
        backend,
        ..
    } = load(false, u64::MAX >> 1, None);
    let chunk = bundle.spec_chunk_rows().expect("chunk rows");
    let logits = gpu.zeros(&[vocab], DType::F32).expect("logits");
    let a = prompt(0xa, 3 * chunk + 300);
    let mut b = a[..chunk].to_vec();
    b.extend(prompt(0xb, chunk + 200));
    println!(
        "chunk={chunk} state={state_format:?} backend={}",
        backend.name()
    );

    let expected_four = |mtp| {
        let snap = |rows| {
            session_snapshot_bytes(&bundle.config, state_format, mtp, rows).expect("snapshot bytes")
        };
        snap(chunk) + 2 * snap(2 * chunk) + snap(3 * chunk)
    };
    let (four_ar, four_mtp) = (expected_four(false), expected_four(true));

    let cold_a = run(&mut bundle, &mut gpu, &logits, &a, 0);
    let cold_b = run(&mut bundle, &mut gpu, &logits, &b, 0);
    assert_four_standalone("AR", stored_bytes(&bundle), four_ar);
    for (name, tokens, cold, links) in [("A", &a, &cold_a, 3), ("B", &b, &cold_b, 2)] {
        let reused = bundle.session_plan(tokens, SessionRoute::Ar);
        assert_eq!(
            reused,
            links * chunk,
            "plan must offer {name}'s {links}-chunk snapshot"
        );
        let (digests, warm_logits, warm_ids) = run(&mut bundle, &mut gpu, &logits, tokens, reused);
        println!(
            "AR {name} cold ids {:?}\nAR {name} warm ids {warm_ids:?}",
            cold.2
        );
        assert_same_state(&format!("AR {name}"), &cold.0, &digests);
        assert!(
            warm_logits == cold.1,
            "AR {name}: restored final logits differ from cold"
        );
        assert_eq!(warm_ids, cold.2, "AR {name}");
    }

    bundle.attach_mtp(&mut gpu, MAX_SEQ).expect("MTP head");
    let mut drafter = Qwen4MtpDrafter::new(3, MAX_SEQ, None);
    let before = stored_bytes(&bundle);
    let cold_a = run_mtp(&mut bundle, &mut gpu, &mut drafter, &a, 0);
    let cold_b = run_mtp(&mut bundle, &mut gpu, &mut drafter, &b, 0);
    assert_four_standalone("MTP", stored_bytes(&bundle) - before, four_mtp);
    for (name, tokens, cold, links) in [("A", &a, &cold_a, 3), ("B", &b, &cold_b, 2)] {
        let reused = bundle.session_plan(tokens, SessionRoute::Mtp);
        assert_eq!(
            reused,
            links * chunk,
            "MTP plan must offer {name}'s {links}-chunk snapshot"
        );
        let (digests, seed) = run_mtp(&mut bundle, &mut gpu, &mut drafter, tokens, reused);
        println!("MTP {name} seed cold {} warm {seed}", cold.1);
        assert_same_state(&format!("MTP {name}"), &cold.0, &digests);
        assert_eq!(seed, cold.1, "MTP {name} seed");
    }

    gpu.free_tensor(logits).expect("free logits");
    bundle.free_gpu(&mut gpu).expect("free bundle");
}

/// The resident snapshot alone, as for a 192K prompt past an 8 GiB pool: with
/// a budget no pool snapshot fits, a prompt sharing three chunks with the
/// previous one restores them over the rows the live state still holds
/// (rows above them belong to another prompt) and must match its cold
/// prefill byte for byte, on AR and on native MTP.
#[test]
#[ignore = "needs a HIP GPU and HIPFIRE_SESSION_CACHE_MODEL"]
fn resident_restore_matches_cold_on_flash_next() {
    let Loaded {
        mut bundle,
        mut gpu,
        vocab,
        ..
    } = load(false, 0, None);
    let chunk = bundle.spec_chunk_rows().expect("chunk rows");
    let logits = gpu.zeros(&[vocab], DType::F32).expect("logits");
    let a = prompt(0xa, 3 * chunk + 300);
    let mut a2 = a[..3 * chunk + 100].to_vec();
    a2.extend(prompt(0xc, 150));

    let cold = run(&mut bundle, &mut gpu, &logits, &a2, 0);
    run(&mut bundle, &mut gpu, &logits, &a, 0);
    assert_eq!(stored_bytes(&bundle), 0, "no pool snapshot fits the budget");
    let reused = bundle.session_plan(&a2, SessionRoute::Ar);
    assert_eq!(reused, 3 * chunk, "plan must offer the resident snapshot");
    let (digests, warm_logits, warm_ids) = run(&mut bundle, &mut gpu, &logits, &a2, reused);
    assert_same_state("AR resident", &cold.0, &digests);
    assert!(
        warm_logits == cold.1,
        "AR resident: restored final logits differ from cold"
    );
    assert_eq!(warm_ids, cold.2, "AR resident");
    // A reset outside the cache rewrites the live rows' meaning: dropped.
    bundle.reset(&mut gpu).expect("reset");
    assert_eq!(bundle.session_plan(&a2, SessionRoute::Ar), 0);

    bundle.attach_mtp(&mut gpu, MAX_SEQ).expect("MTP head");
    let mut drafter = Qwen4MtpDrafter::new(3, MAX_SEQ, None);
    let cold = run_mtp(&mut bundle, &mut gpu, &mut drafter, &a2, 0);
    run_mtp(&mut bundle, &mut gpu, &mut drafter, &a, 0);
    let reused = bundle.session_plan(&a2, SessionRoute::Mtp);
    assert_eq!(
        reused,
        3 * chunk,
        "MTP plan must offer the resident snapshot"
    );
    let (digests, seed) = run_mtp(&mut bundle, &mut gpu, &mut drafter, &a2, reused);
    assert_same_state("MTP resident", &cold.0, &digests);
    assert_eq!(seed, cold.1, "MTP resident seed");

    gpu.free_tensor(logits).expect("free logits");
    bundle.free_gpu(&mut gpu).expect("free bundle");
}

/// Lever 1: the tail snapshot. A cold prompt A ends with a user message, its
/// final `<|im_end|>` and an assistant header; with the turn end token set
/// (message-end snapshots off) its cold prefill also splits and snapshots at
/// the index BEFORE that final `<|im_end|>`, at least the test's 256-row minimum gap
/// past the previous chunk boundary. Prompt B extends A's last user message
/// (A up to that index, 200 new content tokens, then A's template suffix from
/// the `<|im_end|>` on, so B's last `<|im_end|>` is at `tail + 200`) and must
/// plan exactly A's index. B's own tail split is skipped: 200 rows past the
/// restored tail is under that 256-row gap (and a turn restored from a tail
/// never splits again). The tail schedule is
/// session-exact, not cold-exact, so the restored B is compared with a cold B
/// split manually at the same index (chunk boundary, then the index, then the
/// rest as a live continuation), never with the unsplit cold schedule. A
/// restore after the tail adds nothing to the pool. Runs with the tail
/// snapshot (always on) and the thresholds lowered to a 256-row gap and no
/// minimum prompt (`set_tail_snapshot_limits`).
#[test]
#[ignore = "needs a HIP GPU and HIPFIRE_SESSION_CACHE_MODEL"]
fn tail_snapshot_restore_matches_split_cold_on_flash_next() {
    let Loaded {
        mut bundle,
        mut gpu,
        tokenizer,
        vocab,
        ..
    } = load(false, u64::MAX >> 1, None);
    let im_end = tokenizer
        .special_token_id("<|im_end|>")
        .expect("tokenizer has <|im_end|>");
    bundle.set_turn_end_token(Some(im_end));
    // The production thresholds (1024-row gap, 16384-token prompt) would skip
    // a split this short; keep the test prompts small.
    bundle.set_tail_snapshot_limits(256, 0);
    assert!(
        !bundle.turn_snapshots_active(),
        "message-end snapshots must stay off: only the tail splits"
    );
    let chunk = bundle.spec_chunk_rows().expect("chunk rows");
    assert!(chunk >= 1024, "test needs B to end before the second chunk");
    let logits = gpu.zeros(&[vocab], DType::F32).expect("logits");

    // The tail index sits 300 rows past the chunk boundary (test minimum
    // gap 256) and A ends in the same chunk. Neither prompt has an earlier
    // `<|im_end|>`.
    let tail = chunk + 300;
    let mut a = prompt(0xa7, tail);
    a.push(im_end);
    a.extend(prompt(0xa8, 40));
    assert_eq!(a.iter().rposition(|&t| t == im_end), Some(tail));
    assert_eq!(a.iter().filter(|&&t| t == im_end).count(), 1);
    // B continues A's last user message with new content and keeps A's
    // template suffix, so its last `<|im_end|>` is 200 rows past the tail; it
    // stays below the second chunk boundary.
    let mut b = a[..tail].to_vec();
    b.extend(prompt(0xb7, 200));
    b.extend_from_slice(&a[tail..]);
    assert_eq!(b.iter().rposition(|&t| t == im_end), Some(tail + 200));
    assert_eq!(b.iter().filter(|&&t| t == im_end).count(), 1);
    assert!(b.len() < 2 * chunk);
    // The gap from the restored tail (200) is under the test minimum
    // (256): B's own tail split is skipped, so B has no boundary after the
    // restore.
    assert_eq!(
        SessionState::lineage_boundary(&bundle, &b, tail, b.len()),
        None
    );

    assert_eq!(bundle.session_plan(&a, SessionRoute::Ar), 0);
    run(&mut bundle, &mut gpu, &logits, &a, 0);
    let stored = stored_bytes(&bundle);
    assert!(stored > 0, "cold A published no snapshot");

    // B plans exactly A's tail index, past A's chunk snapshot.
    let reused = bundle.session_plan(&b, SessionRoute::Ar);
    assert_eq!(reused, tail, "plan must offer A's tail snapshot");
    let warm = run(&mut bundle, &mut gpu, &logits, &b, reused);
    assert_eq!(
        stored_bytes(&bundle),
        stored,
        "a restore after the tail must not publish to the pool"
    );

    // Cold B split manually at A's tail index: the cold prefix up to it, kept
    // live, then the rest continuing in place (no capture, no tail).
    bundle
        .prefill_final(&mut gpu, &b[..tail], 0, &logits)
        .expect("split prefix prefill");
    bundle.session_commit_live(&b[..tail]);
    assert_eq!(
        bundle.session_plan(&b, SessionRoute::Ar),
        tail,
        "the split reference continues the live prefix"
    );
    let cold = run(&mut bundle, &mut gpu, &logits, &b, tail);
    println!(
        "AR tail split-cold ids {:?}\nAR tail warm ids {:?}",
        cold.2, warm.2
    );
    assert_same_state("AR tail", &cold.0, &warm.0);
    assert!(
        warm.1 == cold.1,
        "tail-restored final logits differ from the same-split cold prefill"
    );
    assert_eq!(warm.2, cold.2, "AR tail ids");

    gpu.free_tensor(logits).expect("free logits");
    bundle.free_gpu(&mut gpu).expect("free bundle");
}

const DISK_WRITE_PHASE: &str = "HIPFIRE_SESSION_CACHE_DISK_WRITE_PHASE";

fn snap_files(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter(|e| {
                    e.as_ref()
                        .is_ok_and(|e| e.path().extension() == Some("snap".as_ref()))
                })
                .count()
        })
        .unwrap_or(0)
}

/// Snapshots demoted to the disk tier at unload restore in a new process (a
/// daemon restart of the same build) byte-equal to a cold prefill. The write
/// phase runs in a child process: one process cannot load the model twice,
/// because unloading does not return the weight memory to the system.
#[test]
#[ignore = "needs a HIP GPU and HIPFIRE_SESSION_CACHE_MODEL"]
fn disk_snapshots_restore_after_restart_on_flash_next() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("qwen4-session-disk");
    let Loaded {
        mut bundle,
        mut gpu,
        vocab,
        ..
    } = if std::env::var_os(DISK_WRITE_PHASE).is_some() {
        // Child: prefill A, then unload, which demotes its three snapshots.
        let mut loaded = load(false, u64::MAX >> 1, Some(&dir));
        let chunk = loaded.bundle.spec_chunk_rows().expect("chunk rows");
        let a = prompt(0xa, 3 * chunk + 300);
        let logits = loaded
            .gpu
            .zeros(&[loaded.vocab], DType::F32)
            .expect("logits");
        run(&mut loaded.bundle, &mut loaded.gpu, &logits, &a, 0);
        loaded.gpu.free_tensor(logits).expect("free logits");
        loaded
            .bundle
            .free_gpu(&mut loaded.gpu)
            .expect("free bundle");
        return;
    } else {
        let _ = std::fs::remove_dir_all(&dir);
        let status = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--ignored",
                "--exact",
                "disk_snapshots_restore_after_restart_on_flash_next",
            ])
            .args(["--nocapture", "--test-threads", "1"])
            .env(DISK_WRITE_PHASE, "1")
            .status()
            .expect("spawn write phase");
        assert!(status.success(), "write phase failed: {status}");
        assert_eq!(
            snap_files(&dir),
            3,
            "unload must demote A's three snapshots"
        );
        load(false, u64::MAX >> 1, Some(&dir))
    };
    let chunk = bundle.spec_chunk_rows().expect("chunk rows");
    let a = prompt(0xa, 3 * chunk + 300);
    let logits = gpu.zeros(&[vocab], DType::F32).expect("logits");
    let reused = bundle.session_plan(&a, SessionRoute::Ar);
    assert_eq!(reused, 3 * chunk, "plan must offer A's disk snapshot");
    let (digests, warm_logits, warm_ids) = run(&mut bundle, &mut gpu, &logits, &a, reused);
    assert_eq!(snap_files(&dir), 0, "restore must promote all three links");
    let cold = run(&mut bundle, &mut gpu, &logits, &a, 0);
    assert_same_state("disk A", &cold.0, &digests);
    assert!(
        warm_logits == cold.1,
        "disk A: restored final logits differ from cold"
    );
    assert_eq!(warm_ids, cold.2, "disk A");
    gpu.free_tensor(logits).expect("free logits");
    bundle.free_gpu(&mut gpu).expect("free bundle");
    let _ = std::fs::remove_dir_all(&dir);
}

/// P1b: message-end snapshots (`HIPFIRE_QWEN4_TURN_SNAPSHOTS`, forced on through
/// `set_turn_snapshots`). A prompt with two message ends below one chunk is
/// prefilled cold and committed; a second prompt extending the first message
/// ends plans exactly the deepest of them. Message-end snapshots are
/// cold-schedule split at the message ends, so the restored prefill is
/// compared with (a) a second restore of the same snapshot and (b) a cold
/// prefill of the second prompt with the same flag on, which splits at the
/// same message ends by construction. It is NOT compared with the chunk-only
/// cold schedule.
#[test]
#[ignore = "needs a HIP GPU and HIPFIRE_SESSION_CACHE_MODEL"]
fn message_end_snapshots_restore_on_flash_next() {
    let Loaded {
        mut bundle,
        mut gpu,
        tokenizer,
        vocab,
        ..
    } = load(true, u64::MAX >> 1, None);
    let im_end = tokenizer
        .special_token_id("<|im_end|>")
        .expect("tokenizer has <|im_end|>");
    bundle.set_turn_end_token(Some(im_end));
    assert!(bundle.turn_snapshots_active());
    let chunk = bundle.spec_chunk_rows().expect("chunk rows");
    assert!(chunk >= 128, "test needs message ends below one chunk");
    let logits = gpu.zeros(&[vocab], DType::F32).expect("logits");

    // Two messages (message ends at u + 1 and 2u + 2) and a 40-token tail, all
    // below one chunk.
    let u = chunk / 4;
    let mut first = prompt(0x1, u);
    first.push(im_end);
    first.extend(prompt(0x2, u));
    first.push(im_end);
    let (end_a, end_b) = (u + 1, 2 * u + 2);
    assert_eq!(first.len(), end_b);
    let mut s1 = first.clone();
    s1.extend(prompt(0x3, 40));
    assert!(s1.len() < chunk);
    // Extends the message-end prefix with different content.
    let mut s2 = first.clone();
    s2.extend(prompt(0x4, 70));

    assert_eq!(bundle.session_plan(&s1, SessionRoute::Ar), 0);
    run(&mut bundle, &mut gpu, &logits, &s1, 0);
    assert!(stored_bytes(&bundle) > 0, "message ends were not published");
    // The first prompt itself reuses its deepest message end, and one that
    // only passes the first message reuses that one.
    assert_eq!(bundle.session_plan(&s1, SessionRoute::Ar), end_b);
    let mut one_message = s1[..end_a].to_vec();
    one_message.extend(prompt(0x5, 30));
    assert_eq!(bundle.session_plan(&one_message, SessionRoute::Ar), end_a);

    // The second prompt plans exactly the deepest shared message end.
    let reused = bundle.session_plan(&s2, SessionRoute::Ar);
    assert_eq!(reused, end_b, "plan must offer the message-end snapshot");

    // Flag off scopes to chunk multiples only: nothing is offered.
    bundle.set_turn_snapshots(false);
    assert_eq!(bundle.session_plan(&s2, SessionRoute::Ar), 0);
    bundle.set_turn_snapshots(true);
    assert_eq!(bundle.session_plan(&s2, SessionRoute::Ar), end_b);

    let warm = run(&mut bundle, &mut gpu, &logits, &s2, reused);
    let again = run(&mut bundle, &mut gpu, &logits, &s2, reused);
    assert_same_state("restore twice", &warm.0, &again.0);
    assert!(warm.1 == again.1, "same snapshot restored twice: logits");
    assert_eq!(warm.2, again.2, "same snapshot restored twice: ids");

    // Cold with the same split (flag on): message ends at u + 1 and 2u + 2.
    let cold = run(&mut bundle, &mut gpu, &logits, &s2, 0);
    println!(
        "AR message-end cold ids {:?}\nAR message-end warm ids {:?}",
        cold.2, warm.2
    );
    assert_same_state("AR message-end", &cold.0, &warm.0);
    assert!(
        warm.1 == cold.1,
        "message-end restored final logits differ from the same-split cold prefill"
    );
    assert_eq!(warm.2, cold.2, "AR message-end ids");

    gpu.free_tensor(logits).expect("free logits");
    bundle.free_gpu(&mut gpu).expect("free bundle");
}

/// A native MTP turn the AR floor retired still commits live. Retired AR
/// windows (`lab_ar_window(.., false)`, the floor's head-free route) advance
/// the target alone and owe their head rows; the terminal flush of the
/// pending token (`mtp_forced_advance`) appends them teacher-forced first, so
/// head and target end together, `session_commit_live` keeps the state and
/// the conversation's next turn prefills only its suffix in place. Before
/// the fix the flush advanced the target alone and the head stayed behind,
/// so the commit dropped the live state and the next turn restored a chunk
/// snapshot instead. One owed row takes the per-row Append, more take the
/// batched decode fill (where it runs). The caught-up state (target and
/// head) must equal the same tokens teacher-forced with the head synced
/// throughout, and both must continue the next turn to the same seed.
///
/// Built only with `--features lab` (`lab_ar_window`):
/// `cargo test -p hipfire-arch-qwen4 --release --features lab --test
/// session_cache_hw -- --ignored retired_turn_commits_live_on_flash_next`.
#[cfg(feature = "lab")]
#[test]
#[ignore = "needs a HIP GPU and HIPFIRE_SESSION_CACHE_MODEL; build with --features lab"]
fn retired_turn_commits_live_on_flash_next() {
    use hipfire_runtime::spec::SpecRequestConfig;
    let Loaded {
        mut bundle,
        mut gpu,
        ..
    } = load(false, u64::MAX >> 1, None);
    bundle.attach_mtp(&mut gpu, MAX_SEQ).expect("MTP head");
    let mut drafter = Qwen4MtpDrafter::new(3, MAX_SEQ, None);
    let never = || false;
    let a = prompt(0x7e7, 1500);
    let mut mismatches = Vec::new();
    for owed in [1usize, 2, 37] {
        // The retired turn: cold prefill, `owed` head-free AR windows, then
        // the terminal flush of the pending token.
        MtpDrafter::configure_request(&mut drafter, SpecRequestConfig::default());
        let seed = drafter
            .mtp_prefill(&mut gpu, &mut bundle, &a, &a, 0, false, &never)
            .and_then(|outcome| outcome.into_first_token())
            .expect("MTP prefill");
        let mut emitted = vec![seed];
        for i in 0..owed {
            let window = drafter
                .lab_ar_window(&mut gpu, &mut bundle, a.len() + i, emitted[i], false)
                .expect("retired AR window");
            emitted.extend(window.committed);
            assert_eq!(
                SessionState::live_position(&bundle, SessionRoute::Mtp),
                None,
                "owed {owed}: the head lags while it owes rows"
            );
        }
        assert_eq!(
            emitted.len(),
            owed + 1,
            "owed {owed}: one token per AR window"
        );
        let flushed = MtpDrafter::mtp_forced_advance(
            &mut drafter,
            &mut gpu,
            &mut bundle,
            &emitted[owed..],
            a.len() + owed,
            &never,
        )
        .expect("terminal flush");
        assert!(
            flushed,
            "owed {owed}: the drafter advances the retired flush itself"
        );
        let consumed: Vec<u32> = a.iter().chain(&emitted).copied().collect();
        assert_eq!(
            SessionState::live_position(&bundle, SessionRoute::Mtp),
            Some(consumed.len()),
            "owed {owed}: head and target end at the consumed history"
        );
        let retired = state_digests(&mut bundle, &mut gpu, SessionRoute::Mtp, consumed.len());
        let next: Vec<u32> = consumed.iter().copied().chain(prompt(0x2e7, 64)).collect();
        bundle.session_commit_live(&consumed);
        assert_eq!(
            bundle.session_plan(&next, SessionRoute::Mtp),
            consumed.len(),
            "owed {owed}: the next turn continues live"
        );
        let live_seed = drafter
            .mtp_prefill(
                &mut gpu,
                &mut bundle,
                &next,
                &next[consumed.len()..],
                consumed.len(),
                true,
                &never,
            )
            .and_then(|outcome| outcome.into_first_token())
            .expect("live prefill after the retired turn");
        bundle.session_commit();

        // Reference: the same tokens teacher-forced with the head synced.
        MtpDrafter::configure_request(&mut drafter, SpecRequestConfig::default());
        let reference_seed = drafter
            .mtp_prefill(&mut gpu, &mut bundle, &a, &a, 0, false, &never)
            .and_then(|outcome| outcome.into_first_token())
            .expect("reference MTP prefill");
        assert_eq!(reference_seed, seed, "owed {owed}: cold seed");
        assert!(
            MtpDrafter::mtp_forced_advance(
                &mut drafter,
                &mut gpu,
                &mut bundle,
                &emitted,
                a.len(),
                &never
            )
            .expect("teacher-forced reference"),
            "owed {owed}: the reference advance runs on the drafter"
        );
        let reference = state_digests(&mut bundle, &mut gpu, SessionRoute::Mtp, consumed.len());
        bundle.session_commit_live(&consumed);
        assert_eq!(
            bundle.session_plan(&next, SessionRoute::Mtp),
            consumed.len(),
            "owed {owed}: the reference continues live"
        );
        let reference_live_seed = drafter
            .mtp_prefill(
                &mut gpu,
                &mut bundle,
                &next,
                &next[consumed.len()..],
                consumed.len(),
                true,
                &never,
            )
            .and_then(|outcome| outcome.into_first_token())
            .expect("live prefill after the reference turn");
        bundle.session_commit();

        let parts: Vec<usize> = (0..reference.len().max(retired.len()))
            .filter(|&i| reference.get(i) != retired.get(i))
            .collect();
        println!(
            "owed {owed}: consumed {} live seeds retired {live_seed} reference {reference_live_seed}; \
             state parts differing from the reference: {parts:?} of {}",
            consumed.len(),
            reference.len()
        );
        if !parts.is_empty() || live_seed != reference_live_seed {
            mismatches.push((owed, parts, live_seed, reference_live_seed));
        }
    }
    assert!(
        mismatches.is_empty(),
        "caught-up retired turns differ from the teacher-forced reference \
         (owed, differing state parts (0 = metadata), live seed, reference live seed): {mismatches:?}"
    );
    bundle.free_gpu(&mut gpu).expect("free bundle");
}

/// A terminal stop inside a committed window (a stop sequence the emitter
/// observes after the window committed more rows than it consumed) is
/// repaired in place and commits live. The window is an n-gram takeover over
/// the target's own greedy continuation, so it accepts every candidate and
/// commits four tokens; the emitter consumes only the first `n` of them.
/// `Speculator::repair_terminal_prefix` restores the pre-window target and head
/// tickets the window retained and replays the seed plus the first `n - 1`
/// consumed tokens; the pending token is then flushed as the caller does. The
/// conversation must continue live (no re-prefill), and its next turn must
/// seed exactly as the same tokens teacher-forced do.
///
/// `stop_sequences` is set, so `HIPFIRE_MTP_INCREMENTAL=1` runs the same test
/// on the interleaved takeover route (which snapshots only then); the default
/// runs the batched takeover. Built only with `--features lab`
/// (`lab_ar_window` gives the greedy stream):
/// `cargo test -p hipfire-arch-qwen4 --release --features lab --test
/// session_cache_hw -- --ignored terminal_stop_inside_window_repairs_live_on_flash_next`.
#[cfg(feature = "lab")]
#[test]
#[ignore = "needs a HIP GPU and HIPFIRE_SESSION_CACHE_MODEL; build with --features lab"]
fn terminal_stop_inside_window_repairs_live_on_flash_next() {
    use hipfire_runtime::spec::SpecRequestConfig;
    let Loaded {
        mut bundle,
        mut gpu,
        ..
    } = load(false, u64::MAX >> 1, None);
    bundle.attach_mtp(&mut gpu, MAX_SEQ).expect("MTP head");
    let mut drafter = Qwen4MtpDrafter::new(3, MAX_SEQ, None);
    let never = || false;
    let cfg = SpecRequestConfig {
        stop_sequences: true,
        ..SpecRequestConfig::default()
    };
    let a = prompt(0x7e7, 1500);

    // The target's greedy continuation: the seed and four more tokens, from
    // head-free AR windows.
    MtpDrafter::configure_request(&mut drafter, cfg);
    let seed = drafter
        .mtp_prefill(&mut gpu, &mut bundle, &a, &a, 0, false, &never)
        .and_then(|outcome| outcome.into_first_token())
        .expect("MTP prefill");
    let mut stream = vec![seed];
    for i in 0..4 {
        let window = drafter
            .lab_ar_window(&mut gpu, &mut bundle, a.len() + i, stream[i], false)
            .expect("AR window");
        stream.extend(window.committed);
    }
    assert_eq!(stream.len(), 5);

    let mut mismatches = Vec::new();
    for n in 1..=3usize {
        MtpDrafter::configure_request(&mut drafter, cfg);
        let cold_seed = drafter
            .mtp_prefill(&mut gpu, &mut bundle, &a, &a, 0, false, &never)
            .and_then(|outcome| outcome.into_first_token())
            .expect("MTP prefill");
        assert_eq!(cold_seed, seed, "n {n}: cold seed");
        let window = drafter
            .mtp_takeover_step(
                &mut gpu,
                &mut bundle,
                a.len(),
                seed,
                &[seed],
                &stream[1..4],
                u32::MAX,
            )
            .expect("takeover window");
        assert_eq!(
            window.committed,
            stream[1..5].to_vec(),
            "n {n}: the window accepts the whole greedy continuation"
        );
        let consumed = &window.committed[..n];
        let repaired = MtpDrafter::mtp_repair_terminal_prefix(
            &mut drafter,
            &mut gpu,
            &mut bundle,
            a.len(),
            seed,
            consumed,
        )
        .expect("terminal repair");
        assert!(repaired, "n {n}: the retained window repairs the stop");
        assert!(
            MtpDrafter::mtp_forced_advance(
                &mut drafter,
                &mut gpu,
                &mut bundle,
                &consumed[n - 1..],
                a.len() + n,
                &never
            )
            .expect("terminal flush"),
            "n {n}: the drafter advances the flush itself"
        );
        let history: Vec<u32> = a.iter().chain(&[seed]).chain(consumed).copied().collect();
        assert_eq!(
            SessionState::live_position(&bundle, SessionRoute::Mtp),
            Some(history.len()),
            "n {n}: head and target end at the consumed history"
        );
        let repaired_state = state_digests(&mut bundle, &mut gpu, SessionRoute::Mtp, history.len());
        let next: Vec<u32> = history.iter().copied().chain(prompt(0x2e7, 64)).collect();
        bundle.session_commit_live(&history);
        assert_eq!(
            bundle.session_plan(&next, SessionRoute::Mtp),
            history.len(),
            "n {n}: the next turn continues live"
        );
        let live_seed = drafter
            .mtp_prefill(
                &mut gpu,
                &mut bundle,
                &next,
                &next[history.len()..],
                history.len(),
                true,
                &never,
            )
            .and_then(|outcome| outcome.into_first_token())
            .expect("live prefill after the repaired turn");
        bundle.session_commit();

        // Reference: the same history teacher-forced.
        MtpDrafter::configure_request(&mut drafter, SpecRequestConfig::default());
        drafter
            .mtp_prefill(&mut gpu, &mut bundle, &a, &a, 0, false, &never)
            .expect("reference MTP prefill");
        let forced: Vec<u32> = std::iter::once(seed)
            .chain(consumed.iter().copied())
            .collect();
        assert!(
            MtpDrafter::mtp_forced_advance(
                &mut drafter,
                &mut gpu,
                &mut bundle,
                &forced,
                a.len(),
                &never
            )
            .expect("teacher-forced reference"),
            "n {n}: the reference advance runs on the drafter"
        );
        let reference = state_digests(&mut bundle, &mut gpu, SessionRoute::Mtp, history.len());
        bundle.session_commit_live(&history);
        let reference_seed = drafter
            .mtp_prefill(
                &mut gpu,
                &mut bundle,
                &next,
                &next[history.len()..],
                history.len(),
                true,
                &never,
            )
            .and_then(|outcome| outcome.into_first_token())
            .expect("live prefill after the reference turn");
        bundle.session_commit();

        let parts: Vec<usize> = (0..reference.len().max(repaired_state.len()))
            .filter(|&i| reference.get(i) != repaired_state.get(i))
            .collect();
        println!(
            "n {n}: history {} live seeds repaired {live_seed} reference {reference_seed}; \
             state parts differing from the teacher-forced reference: {parts:?} of {}",
            history.len(),
            reference.len()
        );
        if live_seed != reference_seed {
            mismatches.push((n, parts, live_seed, reference_seed));
        }
    }
    assert!(
        mismatches.is_empty(),
        "a repaired terminal differs from the teacher-forced reference \
         (n, differing state parts (0 = metadata), live seed, reference live seed): {mismatches:?}"
    );
    bundle.free_gpu(&mut gpu).expect("free bundle");
}

/// The DFlash2 draft the DFlash2 terminal-repair test loads
/// (`qwen38-flash-next-dflash2.mq4v2.hfq`).
const DFLASH2_DRAFT_ENV: &str = "HIPFIRE_SESSION_CACHE_DFLASH2_DRAFT";

/// Cold DFlash2 prefill of `prompt`, then greedy windows until `pick(index,
/// window)` holds (at most 64). Returns the window's index, the generated
/// tokens before it (ending with its seed) and the window.
fn dflash2_window(
    spec: &mut dyn Speculator,
    bundle: &mut Qwen4Bundle,
    gpu: &mut Gpu,
    prompt: &[u32],
    pick: impl Fn(usize, &SpecStep) -> bool,
) -> (usize, Vec<u32>, SpecStep) {
    let never = || false;
    let first = spec
        .prefill(gpu, bundle, prompt, prompt, 0, false, None, &never)
        .and_then(|outcome| outcome.into_first_token())
        .expect("DFlash2 prefill");
    let mut stream = vec![first];
    for index in 0..64 {
        let position = prompt.len() + stream.len() - 1;
        let seed = *stream.last().unwrap();
        let window = spec
            .step(gpu, bundle, position, seed, &stream, None, 0.0, usize::MAX)
            .expect("DFlash2 window");
        if pick(index, &window) {
            return (index, stream, window);
        }
        stream.extend_from_slice(&window.emit);
    }
    panic!("no DFlash2 window in 64 matched");
}

/// A terminal stop inside a fully accepted DFlash2 window on Qwen4
/// (`Speculator::repair_terminal_prefix`: the target keeps the seed plus the
/// first `n - 1` consumed tokens of the retained window, from the verify's
/// captured rows; the caller flushes the `n`-th) leaves the target state
/// byte-identical to the same history as AR decodes it (every generated row
/// through the target's decode route, the stop row through the same forced
/// advance), for every keep `n` from the first row to the whole window, and
/// the live continuation of the next turn (seed and first window) emits AR's
/// tokens. It
/// also checks the ticket's lifetime: a drafter refusal keeps it, a repair
/// runs once, a forced advance or a target reset ends it (the target refuses
/// and is unchanged), and the next window replaces it.
///
/// `cargo test -p hipfire-arch-qwen4 --release --test session_cache_hw --
/// --ignored dflash2_terminal_stop_inside_window_repairs_on_flash_next`
/// with `HIPFIRE_SESSION_CACHE_DFLASH2_DRAFT` naming the DFlash2 draft.
#[test]
#[ignore = "needs a HIP GPU, HIPFIRE_SESSION_CACHE_MODEL and HIPFIRE_SESSION_CACHE_DFLASH2_DRAFT"]
fn dflash2_terminal_stop_inside_window_repairs_on_flash_next() {
    let draft = std::env::var(DFLASH2_DRAFT_ENV)
        .unwrap_or_else(|_| panic!("{DFLASH2_DRAFT_ENV} must name the Flash-Next DFlash2 draft"));
    let Loaded {
        mut bundle,
        mut gpu,
        tokenizer,
        vocab,
        ..
    } = load(false, u64::MAX >> 1, None);
    let mut speculator = hipfire_runtime::dflash2_spec::build_dflash2_speculator(
        &mut gpu,
        &draft,
        &mut bundle,
        MAX_SEQ,
        8,
    )
    .expect("DFlash2 speculator");
    let spec = speculator.as_mut();
    let never = || false;
    // Counting text: the draft accepts whole windows. About 9.1K tokens, long
    // enough that the windowed draft has trimmed its leading feature rows
    // (`host_base` 6144) when the repair truncates them.
    let text: Vec<String> = (1..=1700).map(|i| i.to_string()).collect();
    let a = tokenizer.encode(&text.join(", "));
    let suffix = tokenizer.encode(" And now count backwards from 50:");

    let (k, before, window) = dflash2_window(spec, &mut bundle, &mut gpu, &a, |_, w| {
        w.proposed >= 2 && w.accepted == w.proposed
    });
    let start = a.len() + before.len() - 1;
    let seed = *before.last().unwrap();
    let emit = window.emit.to_vec();
    println!("window {k} at {start}: seed {seed}, emit {emit:?}");
    let rerun = |spec: &mut dyn Speculator, bundle: &mut Qwen4Bundle, gpu: &mut Gpu| {
        let (_, again, w) = dflash2_window(spec, bundle, gpu, &a, |i, _| i == k);
        assert_eq!(
            (again.as_slice(), w.emit.as_slice()),
            (before.as_slice(), emit.as_slice()),
            "the rerun reproduces the window"
        );
    };

    // Ticket lifetime.
    rerun(spec, &mut bundle, &mut gpu);
    let wrong = spec.repair_terminal_prefix(&mut gpu, &mut bundle, start + 1, seed, &emit[..1]);
    assert!(
        !wrong.expect("wrong-start repair"),
        "a wrong start repairs nothing"
    );
    let once = spec.repair_terminal_prefix(&mut gpu, &mut bundle, start, seed, &emit[..1]);
    assert!(once.expect("repair"), "a drafter refusal keeps the ticket");
    let twice = spec.repair_terminal_prefix(&mut gpu, &mut bundle, start, seed, &emit[..1]);
    assert!(!twice.expect("second repair"), "a repair runs once");
    // `SpecTarget::repair_committed_prefix` is valid only before the next
    // advance or reset: the target refuses and is left unchanged. Both pass
    // the drafter's host-token check, so only the target guards them.
    let target_state = |bundle: &mut Qwen4Bundle, gpu: &mut Gpu| {
        let position =
            SessionState::live_position(bundle, SessionRoute::Ar).expect("live position");
        (
            position,
            state_digests(bundle, gpu, SessionRoute::Ar, position),
        )
    };
    let end = start + emit.len();
    rerun(spec, &mut bundle, &mut gpu);
    assert!(spec
        .on_forced_advance(&mut gpu, &mut bundle, &emit[emit.len() - 1..], end, &never)
        .expect("advance past the window"));
    let advanced = target_state(&mut bundle, &mut gpu);
    let after_advance = spec.repair_terminal_prefix(&mut gpu, &mut bundle, start, seed, &emit[..1]);
    assert!(
        !after_advance.expect("repair after an advance"),
        "a forced advance ends the window"
    );
    assert!(
        target_state(&mut bundle, &mut gpu) == advanced,
        "a refused repair leaves the target unchanged (advance)"
    );
    rerun(spec, &mut bundle, &mut gpu);
    let window_history: Vec<u32> = a
        .iter()
        .chain(&before)
        .chain(&emit[..emit.len() - 1])
        .copied()
        .collect();
    SpecTarget::spec_advance(
        &mut bundle,
        &mut gpu,
        &window_history,
        0,
        true,
        &never,
        None,
    )
    .expect("target reset to the window end");
    let reset = target_state(&mut bundle, &mut gpu);
    let after_reset = spec.repair_terminal_prefix(&mut gpu, &mut bundle, start, seed, &emit[..1]);
    assert!(
        !after_reset.expect("repair after a target reset"),
        "a target reset ends the window"
    );
    assert!(
        target_state(&mut bundle, &mut gpu) == reset,
        "a refused repair leaves the target unchanged (reset)"
    );
    dflash2_window(spec, &mut bundle, &mut gpu, &a, |i, _| i == k + 1);
    let stale = spec.repair_terminal_prefix(&mut gpu, &mut bundle, start, seed, &emit[..1]);
    assert!(
        !stale.expect("stale repair"),
        "the next window replaces the ticket"
    );

    let logits = gpu.alloc_tensor(&[vocab], DType::F32).expect("AR logits");
    let mut mismatches = Vec::new();
    for n in 1..=emit.len() {
        rerun(spec, &mut bundle, &mut gpu);
        let repaired = spec
            .repair_terminal_prefix(&mut gpu, &mut bundle, start, seed, &emit[..n])
            .expect("terminal repair");
        assert!(repaired, "n {n}: the retained window repairs the stop");
        assert!(
            spec.on_forced_advance(&mut gpu, &mut bundle, &emit[n - 1..n], start + n, &never)
                .expect("terminal flush"),
            "n {n}: the drafter advances the flush itself"
        );
        let turn = DflashTurn {
            prompt: &a,
            before: &before,
            window: &emit,
            suffix: &suffix,
        };
        if let Some(mismatch) = turn.against_ar(spec, &mut bundle, &mut gpu, &logits, n) {
            mismatches.push((n, mismatch));
        }
    }
    assert!(
        mismatches.is_empty(),
        "a repaired DFlash2 terminal differs from AR \
         (n, differing state parts (0 = metadata), repaired next, AR next): {mismatches:?}"
    );
    gpu.free_tensor(logits).expect("free logits");
    speculator.free(&mut gpu);
    bundle.free_gpu(&mut gpu).expect("free bundle");
}

/// A DFlash2 turn that generated `before` (ending with the window's seed)
/// after `prompt`, then the greedy `window`; the next turn sends `suffix`.
struct DflashTurn<'a> {
    prompt: &'a [u32],
    before: &'a [u32],
    window: &'a [u32],
    suffix: &'a [u32],
}

/// The differing state parts (0 = metadata), the live next turn (seed and
/// first window) and the reference's next turn.
type TurnMismatch = (Vec<usize>, (u32, Vec<u32>), (u32, Vec<u32>));

/// The state digests of a turn and its next turn (seed and first window).
type TurnEnd = (Vec<[u8; 32]>, (u32, Vec<u32>));

impl DflashTurn<'_> {
    /// The turn's history through `window[n - 1]`.
    fn history(&self, n: usize) -> Vec<u32> {
        self.prompt
            .iter()
            .chain(self.before)
            .chain(&self.window[..n])
            .copied()
            .collect()
    }

    /// The turn stopped on `window[n - 1]` and the resident state holds its
    /// history live: its state digests, then the next turn continued live
    /// with `suffix`.
    fn live(
        &self,
        spec: &mut dyn Speculator,
        bundle: &mut Qwen4Bundle,
        gpu: &mut Gpu,
        n: usize,
    ) -> TurnEnd {
        let never = || false;
        let history = self.history(n);
        let got = state_digests(bundle, gpu, SessionRoute::Ar, history.len());
        let next: Vec<u32> = history.iter().chain(self.suffix).copied().collect();
        let seed = spec
            .prefill(
                gpu,
                bundle,
                &next,
                self.suffix,
                history.len(),
                true,
                None,
                &never,
            )
            .and_then(|outcome| outcome.into_first_token())
            .expect("live continuation");
        let w = spec
            .step(
                gpu,
                bundle,
                next.len(),
                seed,
                &[seed],
                None,
                0.0,
                usize::MAX,
            )
            .expect("continuation window");
        (got, (seed, w.emit.to_vec()))
    }

    /// `None` when `got` and `want` agree; prints the comparison.
    fn compare(&self, n: usize, got: TurnEnd, want: TurnEnd) -> Option<TurnMismatch> {
        let parts: Vec<usize> = (0..want.0.len().max(got.0.len()))
            .filter(|&i| want.0.get(i) != got.0.get(i))
            .collect();
        println!(
            "n {n}: history {} differing state parts {parts:?} of {}; next repaired {:?} \
             reference {:?}",
            self.history(n).len(),
            want.0.len(),
            got.1,
            want.1
        );
        (!parts.is_empty() || got.1 != want.1).then_some((parts, got.1, want.1))
    }

    /// [`Self::live`] against the same history as AR decodes it. `None`:
    /// byte-identical state and AR's next tokens.
    fn against_ar(
        &self,
        spec: &mut dyn Speculator,
        bundle: &mut Qwen4Bundle,
        gpu: &mut Gpu,
        logits: &GpuTensor,
        n: usize,
    ) -> Option<TurnMismatch> {
        let never = || false;
        let history = self.history(n);
        let got = self.live(spec, bundle, gpu, n);
        // Reference: the same history as AR decodes it. The prompt prefill is
        // the run's own; every generated row goes through the target's decode
        // route one at a time (the DFlash2 verify's armed rows and the
        // repair's captured-row rollback reproduce it row by row) and the stop
        // row through the target's forced advance, the route the run's flush
        // takes. Rows teacher-forced through the drafter are no AR reference:
        // on gfx11 they take the canonical GDN prefill stream, not decode.
        spec.prefill(
            gpu,
            bundle,
            self.prompt,
            self.prompt,
            0,
            false,
            None,
            &never,
        )
        .expect("reference prefill");
        for &token in self.before.iter().chain(&self.window[..n - 1]) {
            bundle
                .forward_token(gpu, token, logits, None)
                .expect("AR row");
        }
        SpecTarget::spec_advance(
            bundle,
            gpu,
            &self.window[n - 1..n],
            history.len() - 1,
            false,
            &never,
            None,
        )
        .expect("reference stop row");
        let want = state_digests(bundle, gpu, SessionRoute::Ar, history.len());
        // Greedy speculative decoding emits AR's tokens: the same continuation
        // as AR decodes it on the target alone. The suffix runs through the
        // target's own forced advance (the route the drafter's continuation
        // prefill runs it on), its pick is the seed, then greedy decode rows.
        let seed = match SpecTarget::spec_advance(
            bundle,
            gpu,
            self.suffix,
            history.len(),
            false,
            &never,
            None,
        )
        .expect("AR continuation prefill")
        {
            SpecAdvance::Ready { last_argmax, .. } => last_argmax,
            SpecAdvance::Aborted => panic!("AR continuation prefill aborted"),
        };
        bundle
            .forward_token(gpu, seed, logits, None)
            .expect("AR continuation seed row");
        let tokens: Vec<u32> = (0..got.1 .1.len())
            .map(|_| {
                bundle
                    .forward_token_or_argmax(gpu, None, logits)
                    .expect("AR continuation row")
            })
            .collect();
        let want_next = (seed, tokens);
        self.compare(n, got, (want, want_next))
    }
}

/// The engine-loop lane variant of
/// `dflash2_terminal_stop_inside_window_repairs_on_flash_next`: the request
/// runs its DFlash2 windows in an engine lane ([`MeshLanes::park_window`],
/// [`MeshLanes::step_windows`]). A stop on the `n`-th token of a full window
/// trims the lane ([`MeshLanes::trim_window`], for every token but the last),
/// and the record continues on the resident state ([`MeshLanes::unpark`],
/// which flushes the stop row through the drafter's forced advance). For
/// every `n` the state is byte-identical to the same history run through a
/// lane window that ends at the stop (`n - 1` drafts), and the next turn's
/// seed and first window are the same: the bytes do not depend on the window
/// grouping. A lane row is not AR's decode row (`serve.batch_exact` off), so
/// the full window's distance from AR is printed for reference only.
///
/// `cargo test -p hipfire-arch-qwen4 --release --test session_cache_hw --
/// --ignored dflash2_lane_terminal_stop_inside_window_repairs_on_flash_next`
/// with `HIPFIRE_SESSION_CACHE_DFLASH2_DRAFT` naming the DFlash2 draft.
/// The control `HIPFIRE_SESSION_CACHE_LANE_TRIM=off` skips the trim and must
/// fail.
#[test]
#[ignore = "needs a HIP GPU, HIPFIRE_SESSION_CACHE_MODEL and HIPFIRE_SESSION_CACHE_DFLASH2_DRAFT"]
fn dflash2_lane_terminal_stop_inside_window_repairs_on_flash_next() {
    check_full_lane_window(false);
}

/// A full commit crosses the draft's 4096-row eviction threshold. A stop
/// after one token and a one-token follow-up still need feature row 2048.
#[test]
#[ignore = "needs a HIP GPU, HIPFIRE_SESSION_CACHE_MODEL and HIPFIRE_SESSION_CACHE_DFLASH2_DRAFT"]
fn dflash2_lane_terminal_stop_preserves_live_draft_at_eviction_boundary() {
    check_full_lane_window(true);
}

fn check_full_lane_window(at_eviction: bool) {
    let draft = std::env::var(DFLASH2_DRAFT_ENV)
        .unwrap_or_else(|_| panic!("{DFLASH2_DRAFT_ENV} must name the Flash-Next DFlash2 draft"));
    let trim = std::env::var("HIPFIRE_SESSION_CACHE_LANE_TRIM").as_deref() != Ok("off");
    let Loaded {
        mut bundle,
        gpu,
        tokenizer,
        vocab,
        ..
    } = load(false, u64::MAX >> 1, None);
    let mut gpus = Gpus::single(gpu, bundle.config.num_hidden_layers);
    let mut speculator = hipfire_runtime::dflash2_spec::build_dflash2_speculator(
        &mut gpus.devices[0],
        &draft,
        &mut bundle,
        MAX_SEQ,
        8,
    )
    .expect("DFlash2 speculator");
    // The daemon's staging: one draft block per lane window.
    let rows = speculator
        .block_size()
        .min(hipfire_arch_qwen4::gpu_forward_lanes::LANE_MAX_ROWS);
    bundle
        .stage_lanes_external(
            &mut gpus.devices[0],
            1,
            1,
            rows,
            tokenizer.special_token_id("<|im_end|>"),
        )
        .expect("DFlash2 lanes");
    let spec = speculator.as_mut();
    let never = || false;
    // The text and continuation of the singleton test.
    let text: Vec<String> = (1..=1700).map(|i| i.to_string()).collect();
    let a = tokenizer.encode(&text.join(", "));
    let a = if at_eviction {
        &a[a.len() - 4093..]
    } else {
        &a[..]
    };
    let suffix = tokenizer.encode(" And now count backwards from 50:");
    let suffix = if at_eviction {
        &suffix[..1]
    } else {
        &suffix[..]
    };

    // The request's prompt on the resident state, then its windows in lane
    // `tag`, window `i` with at most `cap(i)` drafts, until `pick`: the
    // window's index, the generated tokens before it (ending with its seed)
    // and its committed tokens.
    let lane_window = |spec: &mut dyn Speculator,
                       bundle: &mut Qwen4Bundle,
                       gpus: &mut Gpus,
                       tag: u64,
                       cap: &dyn Fn(usize) -> usize,
                       pick: &dyn Fn(usize, &LaneWindow) -> bool| {
        let first = spec
            .prefill(&mut gpus.devices[0], bundle, a, a, 0, false, None, &never)
            .and_then(|outcome| outcome.into_first_token())
            .expect("DFlash2 prefill");
        MeshLanes::park_window(
            bundle,
            gpus,
            tag,
            a,
            &[first],
            spec,
            512,
            RequestClass::Greedy,
        )
        .expect("lane park");
        spec.reset(&mut gpus.devices[0])
            .expect("parked drafter reset");
        let mut stream = vec![first];
        for index in 0..64 {
            let window = MeshLanes::step_windows(bundle, gpus, &[(tag, cap(index))])
                .expect("lane window")
                .pop()
                .expect("one lane window");
            if pick(index, &window) {
                return (index, stream, window.committed);
            }
            stream.extend_from_slice(&window.committed);
        }
        panic!("no DFlash2 lane window in 64 matched");
    };
    let whole = |_: usize| usize::MAX;

    // A full window: every draft accepted.
    let (k, before, window) = lane_window(spec, &mut bundle, &mut gpus, 0, &whole, &|_, w| {
        w.committed.len() == rows
    });
    MeshLanes::free_lane(&mut bundle, 0);
    println!(
        "lane window {k} at {}: seed {}, committed {window:?}, trim {trim}",
        a.len() + before.len() - 1,
        before.last().unwrap()
    );
    let turn = DflashTurn {
        prompt: a,
        before: &before,
        window: &window,
        suffix,
    };
    let mut mismatches = Vec::new();
    if at_eviction {
        assert_eq!(
            (k, window.len()),
            (0, 8),
            "the first commit must cross 4096"
        );
    }
    let last = if at_eviction { 1 } else { window.len() };
    for n in 1..=last {
        if n == window.len() {
            // No stop inside: nothing to trim, the run is its own reference.
            // Its distance from AR (a lane row is not AR's decode row) is
            // printed only.
            let tag = 2 * n as u64;
            let (_, again, w) =
                lane_window(spec, &mut bundle, &mut gpus, tag, &whole, &|i, _| i == k);
            assert_eq!((again, w), (before.clone(), window.clone()));
            println!("n {n}: no trim; the lane route against AR (informational):");
            MeshLanes::unpark(
                &mut bundle,
                &mut gpus,
                tag,
                &turn.history(n),
                Some(&mut *spec),
            )
            .expect("full window record");
            let logits = gpus.devices[0]
                .alloc_tensor(&[vocab], DType::F32)
                .expect("AR logits");
            let _ = turn.against_ar(spec, &mut bundle, &mut gpus.devices[0], &logits, n);
            gpus.devices[0].free_tensor(logits).expect("free logits");
            continue;
        }
        // Run window `k` in lane `tag` with at most `drafts` drafts; its
        // record then continues on the resident state with the first `n`
        // committed tokens.
        let mut lane_turn = |tag: u64, drafts: usize, trim_to: Option<usize>| {
            let cap = |i: usize| if i == k { drafts } else { usize::MAX };
            let (_, again, w) =
                lane_window(spec, &mut bundle, &mut gpus, tag, &cap, &|i, _| i == k);
            assert_eq!(
                (again.as_slice(), w.as_slice()),
                (
                    before.as_slice(),
                    &window[..drafts.min(window.len() - 1) + 1]
                ),
                "the rerun reproduces the window"
            );
            if let Some(kept) = trim_to {
                MeshLanes::trim_window(&mut bundle, &mut gpus, tag, kept).expect("terminal trim");
            }
            let history = turn.history(n);
            MeshLanes::unpark(&mut bundle, &mut gpus, tag, &history, Some(&mut *spec))
                .map(|()| turn.live(spec, &mut bundle, &mut gpus.devices[0], n))
                .map_err(|error| {
                    MeshLanes::free_lane(&mut bundle, tag);
                    format!("unpark: {error:?}")
                })
        };
        // The engine trims a full window that the request stops inside.
        let got = match lane_turn(2 * n as u64, usize::MAX, trim.then_some(n)) {
            Ok(got) => got,
            Err(error) => {
                println!("n {n}: the record does not continue: {error}");
                mismatches.push((n, error));
                continue;
            }
        };
        let want = lane_turn(2 * n as u64 + 1, n - 1, None).expect("reference lane window");
        if let Some(mismatch) = turn.compare(n, got, want) {
            mismatches.push((n, format!("{mismatch:?}")));
        }
    }
    assert!(
        mismatches.is_empty(),
        "a trimmed DFlash2 lane terminal differs from a lane window that ends at the stop \
         (n, differing state parts (0 = metadata), repaired next, reference next): {mismatches:?}"
    );
    let gpu = &mut gpus.devices[0];
    speculator.free(gpu);
    bundle.free_gpu(gpu).expect("free bundle");
}

/// `dflash2_lane_terminal_stop_inside_window_repairs_on_flash_next` on the
/// paths a stop sequence takes in production: a partially accepted window
/// (the commit rolls back to the consumed rows, then the trim rolls back
/// again to the kept rows) on the second of two lanes in one epoch (its
/// rows start at `row_begin > 0`), at window index 2 or later. For every
/// keep `n` in `1..consumed` the trimmed lane's record continues with the
/// same state and next turn as the same epoch with that lane's window capped
/// to `n - 1` drafts (a window that ends at the stop). The control
/// `HIPFIRE_SESSION_CACHE_LANE_TRIM=off` must fail.
#[cfg(feature = "lab")]
#[test]
#[ignore = "needs a HIP GPU, HIPFIRE_SESSION_CACHE_MODEL and HIPFIRE_SESSION_CACHE_DFLASH2_DRAFT"]
fn dflash2_lane_terminal_stop_partial_window_second_lane_on_flash_next() {
    let draft = std::env::var(DFLASH2_DRAFT_ENV)
        .unwrap_or_else(|_| panic!("{DFLASH2_DRAFT_ENV} must name the Flash-Next DFlash2 draft"));
    let trim = std::env::var("HIPFIRE_SESSION_CACHE_LANE_TRIM").as_deref() != Ok("off");
    let Loaded {
        mut bundle,
        gpu,
        tokenizer,
        ..
    } = load(false, u64::MAX >> 1, None);
    let mut gpus = Gpus::single(gpu, bundle.config.num_hidden_layers);
    let mut speculator = hipfire_runtime::dflash2_spec::build_dflash2_speculator(
        &mut gpus.devices[0],
        &draft,
        &mut bundle,
        MAX_SEQ,
        8,
    )
    .expect("DFlash2 speculator");
    let rows = speculator
        .block_size()
        .min(hipfire_arch_qwen4::gpu_forward_lanes::LANE_MAX_ROWS);
    let eos = tokenizer
        .special_token_id("<|im_end|>")
        .expect("Flash-Next EOS");
    bundle
        .stage_lanes_external(&mut gpus.devices[0], 2, 2, rows, Some(eos))
        .expect("DFlash2 lanes");
    let spec = speculator.as_mut();
    let never = || false;
    // Lane 0 counts (whole windows); lane 1 writes prose (partial windows).
    let count: Vec<String> = (1..=300).map(|i| i.to_string()).collect();
    let prompts = [
        tokenizer.encode(&count.join(", ")),
        tokenizer.encode(
            "Write a detailed essay about the history of the printing press in Europe, \
             its inventors, the spread of printed books and its effect on science and religion.\n\n",
        ),
    ];
    let suffix = tokenizer.encode(" Now summarize that in one sentence:");

    // Find a rejected draft on lane 1, or replay that epoch with a draft cap.
    // Return the epoch, both streams through their seeds and the two windows.
    type Picked = (usize, Vec<Vec<u32>>, Vec<Vec<u32>>);
    let epochs = |spec: &mut dyn Speculator,
                  bundle: &mut Qwen4Bundle,
                  gpus: &mut Gpus,
                  tags: [u64; 2],
                  replay: Option<(usize, usize)>|
     -> Picked {
        let mut streams = Vec::new();
        for (prompt, &tag) in prompts.iter().zip(&tags) {
            let first = spec
                .prefill(
                    &mut gpus.devices[0],
                    bundle,
                    prompt,
                    prompt,
                    0,
                    false,
                    None,
                    &never,
                )
                .and_then(|outcome| outcome.into_first_token())
                .expect("DFlash2 prefill");
            MeshLanes::park_window(
                bundle,
                gpus,
                tag,
                prompt,
                &[first],
                spec,
                2048,
                RequestClass::Greedy,
            )
            .expect("lane park");
            spec.reset(&mut gpus.devices[0])
                .expect("parked drafter reset");
            streams.push(vec![first]);
        }
        for index in 0..256 {
            let drafts = match replay {
                Some((epoch, cap)) if epoch == index => cap,
                _ => usize::MAX,
            };
            let windows =
                MeshLanes::step_windows(bundle, gpus, &[(tags[0], usize::MAX), (tags[1], drafts)])
                    .expect("lane epoch");
            // A short proposal can be fully accepted. Only a shorter commit
            // without EOS proves that a rejected draft caused the first rollback.
            let picked = match replay {
                Some((epoch, _)) => index == epoch,
                None => {
                    index >= 2
                        && !windows[1].committed.contains(&eos)
                        && bundle
                            .lab_retained_window_rows(tags[1])
                            .is_some_and(|(begin, width)| {
                                begin > 0 && (3..width).contains(&windows[1].committed.len())
                            })
                }
            };
            if picked {
                return (
                    index,
                    streams,
                    windows.into_iter().map(|w| w.committed).collect(),
                );
            }
            for (stream, w) in streams.iter_mut().zip(windows) {
                stream.extend_from_slice(&w.committed);
            }
        }
        panic!("no DFlash2 lane epoch in 256 matched");
    };
    let (k, before, windows) = epochs(spec, &mut bundle, &mut gpus, [0, 1], None);
    let (row_begin, verified_rows) = bundle.lab_retained_window_rows(1).expect("retained verify");
    let window = &windows[1];
    assert!(row_begin > 0 && window.len() < verified_rows);
    println!(
        "epoch {k}: lane 1 at {}: seed {}, row_begin {row_begin}, committed {window:?} of {verified_rows} verified rows, trim {trim}",
        prompts[1].len() + before[1].len() - 1,
        before[1].last().unwrap()
    );
    MeshLanes::free_lane(&mut bundle, 0);
    MeshLanes::free_lane(&mut bundle, 1);
    let turn = DflashTurn {
        prompt: &prompts[1],
        before: &before[1],
        window,
        suffix: &suffix,
    };
    let mut mismatches = Vec::new();
    let mut tag = 2;
    for n in 1..window.len() {
        // The epoch `k` with lane 1 capped to `drafts`; lane 1's record then
        // continues on the resident state with the first `n` tokens.
        let mut lane_turn = |drafts: usize, trim_to: Option<usize>| {
            let tags = [tag, tag + 1];
            tag += 2;
            let (_, again, w) = epochs(spec, &mut bundle, &mut gpus, tags, Some((k, drafts)));
            assert_eq!(again, before, "the rerun reproduces the history");
            if trim_to.is_some() {
                assert_eq!(
                    bundle.lab_retained_window_rows(tags[1]),
                    Some((row_begin, verified_rows))
                );
            }
            assert_eq!(
                (w[0].as_slice(), w[1].as_slice()),
                (
                    windows[0].as_slice(),
                    &window[..drafts.min(window.len() - 1) + 1]
                ),
                "the rerun reproduces the epoch"
            );
            if let Some(kept) = trim_to {
                MeshLanes::trim_window(&mut bundle, &mut gpus, tags[1], kept)
                    .expect("terminal trim");
            }
            let history = turn.history(n);
            let live =
                MeshLanes::unpark(&mut bundle, &mut gpus, tags[1], &history, Some(&mut *spec))
                    .map(|()| turn.live(spec, &mut bundle, &mut gpus.devices[0], n))
                    .map_err(|error| {
                        MeshLanes::free_lane(&mut bundle, tags[1]);
                        format!("unpark: {error:?}")
                    });
            MeshLanes::free_lane(&mut bundle, tags[0]);
            live
        };
        let got = match lane_turn(usize::MAX, trim.then_some(n)) {
            Ok(got) => got,
            Err(error) => {
                println!("n {n}: the record does not continue: {error}");
                mismatches.push((n, error));
                continue;
            }
        };
        let want = lane_turn(n - 1, None).expect("reference lane window");
        if let Some(mismatch) = turn.compare(n, got, want) {
            mismatches.push((n, format!("{mismatch:?}")));
        }
    }
    assert!(
        mismatches.is_empty(),
        "a trimmed partial DFlash2 lane window differs from a lane window that ends at the stop \
         (n, differing state parts (0 = metadata), repaired next, reference next): {mismatches:?}"
    );
    let gpu = &mut gpus.devices[0];
    speculator.free(gpu);
    bundle.free_gpu(gpu).expect("free bundle");
}

#[cfg(feature = "reference-parity")]
#[path = "common/slowlink_receipt.rs"]
mod slowlink_receipt;

/// S1 slow-link layer-major prefill: the session-cache chain and branch of
/// `restored_prefill_matches_cold_on_flash_next`, with the loader's
/// admission-first placement (the S1 profile's joint placement: the largest
/// resident layer count that actually fits, ten preferred but never a floor,
/// the rest host-mapped) and the route forced through the
/// production switch
/// (`HIPFIRE_QWEN4_SLOWLINK_PREFILL=1`). Every cold and restored prefill must
/// carry a valid S1 route receipt (a call of at most one tile may be an
/// explicit named bypass), A is restored through its three-link chain and B
/// through the shared root (a divergent continuation), and each restored
/// state, final logits and greedy ids must equal the same-route cold prefill
/// byte for byte. Needs `--features reference-parity`.
#[cfg(feature = "reference-parity")]
#[test]
#[ignore = "needs a HIP GPU, a narrow-link host, HIPFIRE_SESSION_CACHE_MODEL and --features reference-parity"]
fn slowlink_restored_prefill_matches_cold_layer_major_on_flash_next() {
    use hipfire_arch_qwen4::state_parity::{slowlink_load_bundle, SlowlinkLoaded};
    use slowlink_receipt::{
        admission_actual, admission_witness, admission_witness_problems, validate,
        validate_forced_short, Expect, Limits, MAX_TILE_ROWS,
    };

    require_fabric_hold();
    match std::env::var("HIPFIRE_QWEN4_SLOWLINK_PREFILL") {
        Ok(v) => assert_eq!(v, "1", "the layer-major restore test forces the route on"),
        Err(_) => std::env::set_var("HIPFIRE_QWEN4_SLOWLINK_PREFILL", "1"),
    }
    let model = std::env::var_os(MODEL_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{MODEL_ENV} must name qwen3.8-flash-next-gptq3.mq4"));
    let mut gpu = Gpu::init().expect("GPU");
    let SlowlinkLoaded {
        mut bundle,
        vocab,
        resident_layers,
        num_layers,
        placement,
        slowlink_profile,
        ..
    } = slowlink_load_bundle(
        &mut gpu,
        &model,
        MAX_SEQ,
        Some(u64::MAX >> 1),
        hipfire_arch_qwen4::slowlink_admission::AdmissionPurpose::Product,
    )
    .expect("slowlink load");
    assert!(
        slowlink_profile,
        "the forced route was not admitted (placement {placement}, resident layers {resident_layers})"
    );
    // No resident floor: the actual count must be a maximal-fits proof
    // (selected fits, one more does not, a host layer remains).
    {
        let profile = bundle.slowlink_profile().expect("an admitted S1 profile");
        let witness = admission_witness(profile);
        let bad = admission_witness_problems(
            Some(&witness),
            &admission_actual(Some(profile), resident_layers, num_layers),
        );
        assert!(
            bad.is_empty(),
            "the admission is not a maximal-fits proof: {bad:?}\nwitness: {witness}"
        );
    }
    let chunk = bundle.spec_chunk_rows().expect("chunk rows");
    let logits = gpu.zeros(&[vocab], DType::F32).expect("logits");
    let a = prompt(0xa, 3 * chunk + 300);
    let mut b = a[..chunk].to_vec();
    b.extend(prompt(0xb, chunk + 200));
    println!("S1 layer-major restore: chunk={chunk} resident layers={resident_layers} placement={placement}");

    let check_route = |bundle: &Qwen4Bundle, rows: usize, what: &str| {
        let receipt = bundle.slowlink_receipt();
        let limits = Limits::default();
        let problems = if rows as u64 > MAX_TILE_ROWS {
            validate(receipt.as_ref(), Expect::LayerMajor, &limits)
        } else {
            validate_forced_short(receipt.as_ref(), &limits)
        };
        assert!(
            problems.is_empty(),
            "{what}: route receipt problems {problems:?}\n{receipt:?}"
        );
    };

    let cold_a = run(&mut bundle, &mut gpu, &logits, &a, 0);
    check_route(&bundle, a.len(), "cold A");
    let cold_b = run(&mut bundle, &mut gpu, &logits, &b, 0);
    check_route(&bundle, b.len(), "cold B");
    for (name, tokens, cold, links) in [("A", &a, &cold_a, 3), ("B", &b, &cold_b, 2)] {
        let reused = bundle.session_plan(tokens, SessionRoute::Ar);
        assert_eq!(
            reused,
            links * chunk,
            "plan must offer {name}'s {links}-chunk snapshot"
        );
        let (digests, warm_logits, warm_ids) = run(&mut bundle, &mut gpu, &logits, tokens, reused);
        check_route(&bundle, tokens.len() - reused, &format!("restored {name}"));
        assert_same_state(&format!("S1 AR {name}"), &cold.0, &digests);
        assert!(
            warm_logits == cold.1,
            "S1 AR {name}: restored final logits differ from cold"
        );
        assert_eq!(warm_ids, cold.2, "S1 AR {name}");
    }
    gpu.free_tensor(logits).expect("free logits");
    bundle.free_gpu(&mut gpu).expect("free bundle");
}
