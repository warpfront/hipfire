// SPDX-License-Identifier: MIT
// Copyright (c) 2026 alpineq
// hipfire — see LICENSE and NOTICE in the project root.

//! Multi-GPU pipeline-parallel orchestration. Layer bands, boundary copy,
//! peer-access plumbing.
//!
//! # Threading invariant
//!
//! hipfire engine is **single-threaded for HIP work**. All `Gpu::*` methods
//! must be called from the same OS thread for the lifetime of the daemon
//! process. The `bind_thread()` helper assumes this.
//!
//! NOT supported in v1:
//! - Calling `Gpu::*` from rayon/tokio worker threads.
//! - HIP stream callbacks (`hipStreamAddCallback`) that touch `Gpu`.
//!
//! Future features adding background workers MUST:
//! 1. Add `gpu.bind_thread()?;` as the FIRST statement on entry.
//! 2. Run debug builds to catch silent mis-binds via the bind_thread invariant.
//! 3. Pass the multi-GPU coherence gate.

pub mod executor;
pub mod tp_exchange;
mod tp_peer_push;
pub mod transport;
use std::collections::BTreeSet;
use std::ffi::c_void;

use crate::device_mesh::{DeviceMesh, DimKind};
use hip_bridge::{
    DeviceBuffer, Event, HipError, HipResult, HipRuntime, RcclComms,
    HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED, HIP_ERROR_PEER_ACCESS_UNSUPPORTED,
    HIP_EVENT_DISABLE_TIMING, HIP_EVENT_RELEASE_TO_SYSTEM, HIP_HOST_MALLOC_MAPPED,
};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Stream-event handoff returned by `Gpus::boundary_copy`. On the both-active-
/// streams path, `completion` holds a HIP event recorded on the destination
/// stream after the async peer copy; `Gpus::wait_boundary` makes the dst stream
/// wait on it. When only the source has an active stream, `completion` is still
/// recorded after the async peer copy (on the source stream) and
/// `wait_boundary` host-synchronizes when the destination has no stream. When
/// the source has no active stream, the sync `memcpy_peer` already serializes
/// the copy on the host and `completion` is `None` — `wait_boundary` returns
/// immediately in that case.
///
/// The `Option` is consumed (set to `None`) by `wait_boundary`; if a
/// `BoundaryEvent` with `completion: Some` is dropped without going through
/// `wait_boundary`, the `Drop` impl logs a leak warning. The HIP event
/// handle leaks in that case — destroying it requires a runtime reference
/// we don't store here.
pub struct BoundaryEvent {
    pub dst_dev: usize,
    completion: Option<Event>,
}

impl Drop for BoundaryEvent {
    fn drop(&mut self) {
        if self.completion.is_some() {
            eprintln!(
                "WARN: BoundaryEvent for dst_dev={} dropped without wait_boundary — \
                 HIP event handle leaked. Always pair boundary_copy with wait_boundary.",
                self.dst_dev,
            );
        }
    }
}

/// Opaque unique non-clone peer-reduce scratch lease.
///
/// Exactly `N-1` buffers per rank are allocated under this lease; `N=4`
/// yields 3 per rank and 12 total. Acquisition is exclusive — a second
/// owner is rejected. The lease never clones/copies; ownership is
/// transferred by move. Validation of id/rank_count/bytes is performed on
/// every leased reduce/release.
pub struct PeerReduceScratchLease {
    id: u64,
    bytes: usize,
    rank_count: usize,
    _private: (),
}

impl std::fmt::Debug for PeerReduceScratchLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PeerReduceScratchLease")
            .field("id", &self.id)
            .field("bytes", &self.bytes)
            .field("rank_count", &self.rank_count)
            .finish()
    }
}

/// Pure helper: per-device peer scratch bytes for `rank_count` ranks and
/// `requested_bytes` per reduction. Returns `None` on overflow or
/// zero ranks. For `N=4`, per-rank is `3*requested_bytes` and total is
/// `12*requested_bytes`.
#[inline]
pub fn peer_reduce_scratch_bytes_per_rank(
    rank_count: usize,
    requested_bytes: usize,
) -> Option<usize> {
    if rank_count == 0 {
        return None;
    }
    let per_rank = rank_count.checked_sub(1)?.checked_mul(requested_bytes)?;
    Some(per_rank)
}

/// Pure helper: total peer scratch bytes across all ranks.
#[inline]
pub fn peer_reduce_scratch_total_bytes(rank_count: usize, requested_bytes: usize) -> Option<usize> {
    let per_rank = peer_reduce_scratch_bytes_per_rank(rank_count, requested_bytes)?;
    rank_count.checked_mul(per_rank)
}

/// Internal active lease record stored inside `Gpus` while a lease is live.
#[derive(Debug)]
struct ActivePeerLease {
    id: u64,
    bytes: usize,
    rank_count: usize,
}

pub struct Gpus {
    /// RCCL communicators (one per rank), lazily initialized on the first
    /// `all_reduce_sum_*` call. Declared BEFORE `devices` so `Drop` tears
    /// down comms (via `ncclCommDestroy`) before the underlying HIP
    /// devices, which RCCL relies on. `None` means RCCL hasn't been used
    /// or `HIPFIRE_TP_USE_RCCL=0` forced the opt-out.
    rccl_comms: Option<RcclComms>,
    pub devices: Vec<Gpu>,
    /// Pure logical device topology (PP/TP/EP axes). Carries no GPU handles,
    /// carrier policy, or allocation state.
    pub mesh: DeviceMesh,
    /// Per-layer device id, length = n_layers.
    pub layer_to_device: Vec<u8>,
    /// Index of the first layer of each band, length = n_devices.
    pub band_starts: Vec<usize>,
    pub peer_access_enabled: bool,
    /// Ordered physical HIP `(src_device_id, dst_device_id)` pairs that support
    /// bidirectional peer access (`src_id != dst_id`, both `can_access_peer`
    /// directions succeeded, and `enable_peer_all`, if called, did not mark the
    /// pair unsupported). Keyed by physical `device_id` rather than slice index
    /// so reordering `self.devices` preserves peer truth. Pairs absent from this
    /// set use explicit host staging in `boundary_copy` instead of
    /// `hipMemcpyPeer*`.
    peer_capable_pairs: BTreeSet<(i32, i32)>,
    /// Variant 2 (Megatron/DeepSpeed/vLLM convention): `output_norm + lm_head`
    /// live on `dev_last`, not on dev_0. Removes the final `s.x` cross-device
    /// copy after the layer loop.
    pub output_device: usize,
    /// Per-device replicas of asym{2,3,4} KV rotation tables. Empty until
    /// the KV cache constructor (Stage 5) populates them.
    pub givens_cos_per_dev: Vec<GpuTensor>,
    pub givens_sin_per_dev: Vec<GpuTensor>,
    /// Peer-direct all-reduce scratch: `peer_ar_tmp[r][slot]` is a buffer on
    /// device `r` holding one OTHER rank's partial during
    /// [`Gpus::all_reduce_sum_f32_peer`]. Lazily allocated / grown to the largest
    /// `count` seen. Explicitly reclaimed via [`Gpus::free_peer_reduce_scratch`].
    peer_ar_tmp: Vec<Vec<DeviceBuffer>>,
    peer_ar_tmp_bytes: usize,
    /// 16-bit TP exchange pack buffers (`HIPFIRE_TP_EXCHANGE`): one device
    /// buffer per rank holding two slots of `tp_exch16_slot_bytes` each. A
    /// rank packs its f32 partial into its own buffer; peers read it. Lazily
    /// allocated / grown, reclaimed by [`Gpus::free_peer_reduce_scratch`].
    tp_exch16: Vec<DeviceBuffer>,
    tp_exch16_slot_bytes: usize,
    /// Persistent pageable host staging for the fallback host all-reduce
    /// ([`Gpus::all_reduce_sum_f32_host`]). Outer vec is per-rank, inner vec
    /// is `count` f32 per rank. Grown to the largest `count` seen and reused
    /// without reallocation on steady state; drops normally.
    host_ar_tmp: Vec<Vec<f32>>,
    /// Unique peer-rooted scratch lease (TP4 EP). `None` when no lease is
    /// active. When `Some`, `peer_lease_buffers[r]` holds `N-1` buffers per
    /// rank at least `peer_lease.bytes` and leased reduces must use that
    /// buffer set without allocation/growth. A failed release quarantines
    /// the scratch so no future owner can use a partially freed set.
    active_peer_lease: Option<ActivePeerLease>,
    peer_lease_buffers: Vec<Vec<DeviceBuffer>>,
    peer_lease_next_id: u64,
    peer_lease_quarantined: bool,
    /// One process-lifetime dependency event per rank for peer-consumer
    /// collectives. Re-recording avoids 86 create/destroy pairs per DS4 token.
    rank_barrier_events: Vec<Event>,
    /// Second process-lifetime dependency event per rank. The ordinary
    /// symmetric direct-peer-read allreduce uses it as `E_done[r]`, recorded
    /// after rank r's peer-read consumer. The alternating-buffer variant uses
    /// the two event pools as independent producer-ready generations, one per
    /// partial-buffer slot. The two protocols are never active concurrently.
    rank_done_events: Vec<Event>,
    /// One 8-byte system-visible epoch per rank for the exact-gated graph
    /// routes (homogeneous gfx1100 or gfx1201 TP2 whole-token, gfx1201
    /// TP3/TP4). Each captured barrier advances the epoch.
    tp_graph_signals: Vec<DeviceBuffer>,
    /// System-visible payload exchange for homogeneous gfx1100/gfx1201 TP2
    /// whole-token graphs: one rank-local alias per rank of a single
    /// host-mapped allocation of
    /// `2 ranks x 2 slots` segments. Ordinary peer VRAM can remain stale
    /// across captured graph replays.
    tp_graph_payloads: Vec<DeviceBuffer>,
    tp_graph_payload_host: Option<usize>,
    /// Segment stride in bytes (256-byte aligned).
    tp_graph_payload_bytes: usize,
    tp_graph_barrier_count: usize,
    tp_graph_capture_epoch: usize,
    /// gfx1201 TP2 tagged peer-VRAM reduction (mailboxes, generations,
    /// qualification verdict); `None` when not requested or not admitted.
    tp_peer_push: Option<tp_peer_push::TpPeerPush>,
    /// Default-off generic mesh leases; legacy PP/TP/EP never populate this.
    mesh_execution: executor::MeshExecutionState,
}

const DEFAULT_VRAM_TOLERANCE_GB: f64 = 2.0;
/// `hipErrorInvalidDevice`: ROCm 7.2 returns this on `hipDeviceEnablePeerAccess`
/// for an asymmetric dGPU/iGPU pair whose reverse `hipDeviceCanAccessPeer` is 0.
const HIP_ERROR_INVALID_DEVICE: u32 = 101;

/// Architecture defaults for the homogeneous TP2 whole-token decode graph.
/// Both admitted exact architectures have an independent hardware receipt.
///
/// gfx1100: 2x W7900, Qwen3.8-27B mq4-xts, 3 fresh processes per arm,
/// 47.8 -> 53.2 tok/s median (+11.30%); 100 exact graph replays and six
/// byte-identical product transcripts (3,072 generated tokens per arm).
const GFX1100_TP2_WHOLE_TOKEN_GRAPH_DEFAULT: bool = true;
/// gfx1201: 2x R9700, Qwen3.8-27B mq4-xts, 3 fresh processes per arm,
/// 19.99 -> 18.55 ms/token at ctx 128 and 20.59 -> 18.97 ms/token at ctx 8192;
/// rank-0 logits byte-identical on every token.
const GFX1201_TP2_WHOLE_TOKEN_GRAPH_DEFAULT: bool = true;
/// gfx1201 TP4 (bf16 peer-push exchange): whole-token graph default.
const GFX1201_TPN_WHOLE_TOKEN_GRAPH_DEFAULT: bool = true;

/// The exact homogeneous TP2 meshes the whole-token graph route admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tp2GraphTopology {
    Gfx1100,
    Gfx1201,
}

/// Pure topology check: exactly two ranks, both `gfx1100` or both `gfx1201`.
/// Any other rank count, arch, or mixed pair is refused (`None`).
fn tp2_graph_topology<'a>(
    mut arches: impl ExactSizeIterator<Item = &'a str>,
) -> Option<Tp2GraphTopology> {
    if arches.len() != 2 {
        return None;
    }
    match (arches.next()?, arches.next()?) {
        ("gfx1100", "gfx1100") => Some(Tp2GraphTopology::Gfx1100),
        ("gfx1201", "gfx1201") => Some(Tp2GraphTopology::Gfx1201),
        _ => None,
    }
}

/// Whole-token graph request for a TP2 mesh: the architecture default on an
/// admitted homogeneous pair, off otherwise.
fn tp_full_graph_requested(topology: Option<Tp2GraphTopology>) -> bool {
    match topology {
        Some(Tp2GraphTopology::Gfx1100) => GFX1100_TP2_WHOLE_TOKEN_GRAPH_DEFAULT,
        Some(Tp2GraphTopology::Gfx1201) => GFX1201_TP2_WHOLE_TOKEN_GRAPH_DEFAULT,
        None => false,
    }
}

/// Alternating-partial producer-only synchronization for the TP2
/// direct-peer reduction ([`Gpus::all_reduce_sum_f32_peer_direct_add_alternating`]).
/// `HIPFIRE_TP_PEER_ALTERNATING=1` (`FeatureFlags::tp_peer_alternating`
/// `Some(true)`) enables it and `0` disables it (and with
/// it the whole-token graph, whose captured reduction is this protocol).
/// Unset follows the mesh's effective whole-token graph request
/// ([`tp_full_graph_requested`]): off by default, on whenever the graph is
/// effectively requested for this mesh's arch.
fn tp_peer_alternating_requested(explicit: Option<bool>, full_graph: bool) -> bool {
    explicit.unwrap_or(full_graph)
}

/// Effective alternating decision for a mesh: resolves the whole-token graph
/// request for the mesh's topology, then lets an unset alternating knob
/// follow it.
fn tp_peer_alternating_for_mesh<'a>(
    alternating: Option<bool>,
    arches: impl ExactSizeIterator<Item = &'a str>,
) -> bool {
    tp_peer_alternating_requested(
        alternating,
        tp_full_graph_requested(tp2_graph_topology(arches)),
    )
}

// Defer snapshot reads until earlier opt-ins pass, just like the decode gate.
fn tp2_whole_token_graph_admitted<'a>(
    full_graph: bool,
    peer_alternating: impl FnOnce() -> bool,
    arches: impl ExactSizeIterator<Item = &'a str>,
) -> bool {
    full_graph && peer_alternating() && tp2_graph_topology(arches).is_some()
}

fn tp_graph_payload_layout(bytes: usize) -> Option<(usize, usize)> {
    // Two consuming ranks, each with two slots; segment bases are float4-aligned.
    let segment = bytes.checked_next_multiple_of(256)?;
    Some((segment, segment.checked_mul(4)?))
}

fn tp_graph_payload_offset(segment: usize, rank: usize, slot: usize) -> usize {
    (rank * 2 + slot) * segment
}

/// Which cross-rank protocol a whole-token graph captures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WholeTokenGraph {
    /// Exact gfx1100/gfx1201 pair: signal barrier + coherent payload exchange.
    Tp2,
    /// gfx1201 TP4: bf16 peer-push mailboxes.
    PeerPush,
}

/// What [`Gpus::tp2_whole_token_graph_forward`] did for one token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpGraphStep {
    /// Direct warmup token; no graph was captured or replayed.
    Direct,
    /// Captured one graph per rank, then launched them.
    Captured,
    /// Replayed the existing rank graphs.
    Replayed,
}

/// Validate lease identity and reduction geometry without touching GPU state.
/// The returned byte count is zero for the existing singleton lease identity
/// case, which intentionally accepts any reduction count because no peer
/// scratch is used.
fn validate_peer_reduce_lease_metadata(
    active: Option<&ActivePeerLease>,
    lease: &PeerReduceScratchLease,
    ranks: usize,
    buffers: usize,
    count: usize,
) -> HipResult<usize> {
    let active = active.ok_or_else(|| {
        HipError::new(0, "all_reduce_sum_f32_peer_rooted_leased: no active lease")
    })?;
    if active.id != lease.id {
        return Err(HipError::new(
            0,
            &format!(
                "leased reduce: lease id {} != active {}",
                lease.id, active.id
            ),
        ));
    }
    if active.bytes != lease.bytes || active.rank_count != lease.rank_count {
        return Err(HipError::new(
            0,
            "leased reduce: lease bytes/rank_count mismatch vs active record",
        ));
    }
    if lease.rank_count != ranks {
        return Err(HipError::new(
            0,
            &format!(
                "leased reduce: lease rank_count {} != n_devices {}",
                lease.rank_count, ranks
            ),
        ));
    }
    if buffers != ranks {
        return Err(HipError::new(
            0,
            &format!(
                "all_reduce_sum_f32_peer_rooted_leased: buffers.len()={} != n_devices={ranks}",
                buffers
            ),
        ));
    }
    if ranks == 1 {
        return Ok(0);
    }
    let bytes = count
        .checked_mul(4)
        .ok_or_else(|| HipError::new(0, "leased reduce: count overflow"))?;
    if bytes > lease.bytes {
        return Err(HipError::new(
            0,
            &format!(
                "leased reduce: count*4 {} > lease.bytes {}",
                bytes, lease.bytes
            ),
        ));
    }
    if bytes > active.bytes {
        return Err(HipError::new(
            0,
            "leased reduce: count*4 exceeds active lease bytes",
        ));
    }
    Ok(bytes)
}

impl Gpus {
    /// Construct `n_devices` `Gpu` instances bound to logical IDs derived from
    /// synchronized `hardware.devices` visibility (or the first N visible if
    /// unset). Layers are split
    /// uniformly: max-min ≤ 1 layer per band. Pre-flight VRAM check enforces
    /// arch match and bounded VRAM delta (override
    /// `HIPFIRE_UNIFORM_VRAM_TOLERANCE_GB`, default 2 GiB).
    pub fn init_uniform(n_devices: usize, n_layers: usize) -> HipResult<Self> {
        if n_devices == 0 {
            return Err(HipError::new(0, "init_uniform: n_devices must be >= 1"));
        }
        if n_layers < n_devices {
            return Err(HipError::new(
                0,
                &format!(
                    "init_uniform: n_layers ({n_layers}) < n_devices ({n_devices}) — \
                     each device must own at least one layer",
                ),
            ));
        }
        let device_ids = resolve_device_ids(n_devices)?;
        let devices = construct_devices(&device_ids)?;
        preflight_vram_with_opts(&devices, /*check_vram_delta=*/ true)?;
        let per_device = uniform_split_counts(n_devices, n_layers);
        Self::from_parts(devices, per_device, n_layers)
    }

    /// Explicit escape hatch for asymmetric VRAM / hand-tuned splits.
    /// Keeps arch-mismatch and per-device bind/free pre-flight checks, but
    /// skips the uniform VRAM-delta gate. `per_device` length determines
    /// `n_devices`; sum determines `n_layers`.
    pub fn init_layers(per_device: &[usize]) -> HipResult<Self> {
        let n_devices = per_device.len();
        if n_devices == 0 {
            return Err(HipError::new(
                0,
                "init_layers: per_device must be non-empty",
            ));
        }
        if per_device.contains(&0) {
            return Err(HipError::new(
                0,
                "init_layers: each device must own ≥1 layer",
            ));
        }
        let n_layers: usize = per_device.iter().sum();
        let device_ids = resolve_device_ids(n_devices)?;
        let devices = construct_devices(&device_ids)?;
        // init_layers is the documented escape hatch for asymmetric VRAM
        // splits — the caller has declared the per-device counts, so skip
        // the VRAM-delta check (which would otherwise reject 32 GB MI50 +
        // 12 GB 6700 XT pairs out of the box). Arch-mismatch + per-device
        // bind+free probe still run.
        preflight_vram_with_opts(&devices, /*check_vram_delta=*/ false)?;
        Self::from_parts(devices, per_device.to_vec(), n_layers)
    }

    /// PP=1 back-compat path: wrap an existing single `Gpu` into a `Gpus`
    /// with all layers on dev 0. `output_device = 0`.
    pub fn single(gpu: Gpu, n_layers: usize) -> Self {
        Self {
            rccl_comms: None,
            devices: vec![gpu],
            mesh: DeviceMesh::single().expect("single-device mesh cannot overflow"),
            layer_to_device: vec![0; n_layers],
            band_starts: vec![0],
            peer_access_enabled: false,
            peer_capable_pairs: BTreeSet::new(),
            output_device: 0,
            givens_cos_per_dev: Vec::new(),
            givens_sin_per_dev: Vec::new(),
            peer_ar_tmp: Vec::new(),
            peer_ar_tmp_bytes: 0,
            tp_exch16: Vec::new(),
            tp_exch16_slot_bytes: 0,
            host_ar_tmp: Vec::new(),
            active_peer_lease: None,
            peer_lease_buffers: Vec::new(),
            peer_lease_next_id: 0,
            peer_lease_quarantined: false,
            rank_barrier_events: Vec::new(),
            rank_done_events: Vec::new(),
            tp_graph_signals: Vec::new(),
            tp_graph_payloads: Vec::new(),
            tp_graph_payload_host: None,
            tp_graph_payload_bytes: 0,
            tp_graph_barrier_count: 0,
            tp_graph_capture_epoch: 0,
            tp_peer_push: None,
            mesh_execution: Default::default(),
        }
    }

    /// Lend a borrowed `gpu` to a one-owner `mesh` for `body`, then give it
    /// back. For a caller that owns its `Gpu` by reference (the daemon) and
    /// must still run on the mesh executor; `mesh` is the caller's persistent
    /// one-device topology, so plans made against it stay valid across lends.
    /// `body` must leave exactly the lent device in `devices`. A panic inside
    /// aborts the process: unwinding would leave `gpu` moved out.
    pub fn lend_single<R>(
        gpu: &mut Gpu,
        mesh: &DeviceMesh,
        n_layers: usize,
        body: impl FnOnce(&mut Gpus) -> R,
    ) -> R {
        assert_eq!(mesh.n_devices(), 1, "lend_single: a one-device mesh");
        struct AbortOnUnwind;
        impl Drop for AbortOnUnwind {
            fn drop(&mut self) {
                eprintln!("Gpus::lend_single: panic while the device was lent; aborting");
                std::process::abort();
            }
        }
        // Locals drop in reverse declaration order: `gpus` is declared before
        // the guard, so on an unwind the guard drops first and aborts before
        // the copy's `Gpu::drop` can run. The guard is alive from the read on.
        let mut gpus;
        let guard = AbortOnUnwind;
        // SAFETY: the value is written back below before `gpu` is observable
        // again; any unwind in between aborts instead of dropping it twice.
        gpus = Self::single(unsafe { std::ptr::read(gpu) }, n_layers);
        gpus.mesh = mesh.clone();
        // A quarantine leaves the device here, so it always goes back.
        gpus.mesh_execution.lent = true;
        let result = body(&mut gpus);
        // Check before the device leaves `gpus`: a local declared after the
        // guard would drop before it.
        assert_eq!(
            gpus.devices.len(),
            1,
            "lend_single: body changed the device set"
        );
        let lent = gpus.devices.pop().expect("one device");
        // SAFETY: `gpu` still holds the moved-out bits; overwrite without dropping.
        unsafe { std::ptr::write(gpu, lent) };
        std::mem::forget(guard);
        result
    }

    /// Tensor-parallel constructor: bring up `tp_size` devices that each run
    /// **every** layer (PP=1), sharded within-layer per a `ShardConfig`.
    ///
    /// Distinct from `init_uniform` (which bands layers across devices for
    /// pipeline parallelism): here `layer_to_device = [0; n_layers]` and
    /// `band_starts = [0, n_layers, …]` (device 0 "owns" all layers in the
    /// PP sense; bands ≥1 are empty) so PP-oriented helpers stay well-defined,
    /// while the TP forward path ignores the layer-band map and dispatches
    /// every layer on every rank. `output_device = 0` — the replicated
    /// lm_head lives on every rank and sampling reads rank 0 by convention
    /// (TP plan §3.5 / Stage 7).
    ///
    /// The Q/KV-head divisibility check lives on `ShardConfig::validate`
    /// (called at model load once head counts are known); this constructor
    /// only validates the device count. Pre-flight runs the arch-match +
    /// VRAM-delta gate (TP ranks are identical cards, so the uniform delta
    /// check applies).
    pub fn init_tp(tp_size: usize, n_layers: usize) -> HipResult<Self> {
        if tp_size == 0 {
            return Err(HipError::new(0, "init_tp: tp_size must be >= 1"));
        }
        if n_layers == 0 {
            return Err(HipError::new(0, "init_tp: n_layers must be >= 1"));
        }
        let device_ids = resolve_device_ids(tp_size)?;
        let devices = construct_devices(&device_ids)?;
        preflight_vram_with_opts(&devices, /*check_vram_delta=*/ true)?;
        let band_starts = tp_band_starts(tp_size, n_layers);
        let peer_capable_pairs = query_pair_peer_capable(&devices)?;

        // PP=1 TP topology: every device runs every layer. Encode the layer
        // map so PP helpers see device 0 owning all layers and devices ≥1
        // owning empty bands.
        Ok(Self {
            rccl_comms: None,
            devices,
            layer_to_device: vec![0u8; n_layers],
            band_starts,
            mesh: DeviceMesh::rect(&[(DimKind::Tp, tp_size)]).expect("tp mesh cannot overflow"),
            peer_access_enabled: false,
            peer_capable_pairs,
            output_device: 0,
            givens_cos_per_dev: Vec::new(),
            givens_sin_per_dev: Vec::new(),
            peer_ar_tmp: Vec::new(),
            peer_ar_tmp_bytes: 0,
            tp_exch16: Vec::new(),
            tp_exch16_slot_bytes: 0,
            host_ar_tmp: Vec::new(),
            active_peer_lease: None,
            peer_lease_buffers: Vec::new(),
            peer_lease_next_id: 0,
            peer_lease_quarantined: false,
            rank_barrier_events: Vec::new(),
            rank_done_events: Vec::new(),
            tp_graph_signals: Vec::new(),
            tp_graph_payloads: Vec::new(),
            tp_graph_payload_host: None,
            tp_graph_payload_bytes: 0,
            tp_graph_barrier_count: 0,
            tp_graph_capture_epoch: 0,
            tp_peer_push: None,
            mesh_execution: Default::default(),
        })
    }

    /// Expert-parallel constructor: bring up `ep_size` devices that each run
    /// **every** layer (PP=1), with routed experts sharded across ranks per an
    /// expert assignment (e.g. `ExpertAssign::Stride`).
    ///
    /// Layout-identical to [`Gpus::init_tp`]: same device set, streams,
    /// pre-flight VRAM gate, and PP=1 layer-band map (`tp_band_starts` is
    /// layout-generic despite the name). Only the recorded [`DeviceMesh`]
    /// axis differs — `Ep` instead of `Tp` — so `mesh.size_of(Ep)` reports
    /// the rank count after an EP load instead of collapsing to the
    /// absent-axis default of 1.
    pub fn init_ep(ep_size: usize, n_layers: usize) -> HipResult<Self> {
        if ep_size == 0 {
            return Err(HipError::new(0, "init_ep: ep_size must be >= 1"));
        }
        if n_layers == 0 {
            return Err(HipError::new(0, "init_ep: n_layers must be >= 1"));
        }
        let device_ids = resolve_device_ids(ep_size)?;
        let devices = construct_devices(&device_ids)?;
        preflight_vram_with_opts(&devices, /*check_vram_delta=*/ true)?;
        let band_starts = tp_band_starts(ep_size, n_layers);
        let peer_capable_pairs = query_pair_peer_capable(&devices)?;

        // PP=1 EP topology: every device runs every layer. Encode the layer
        // map exactly as init_tp does so PP helpers stay well-defined,
        // while the EP forward path dispatches every layer on every rank.
        Ok(Self {
            rccl_comms: None,
            devices,
            layer_to_device: vec![0u8; n_layers],
            band_starts,
            mesh: DeviceMesh::rect(&[(DimKind::Ep, ep_size)]).expect("ep mesh cannot overflow"),
            peer_access_enabled: false,
            peer_capable_pairs,
            output_device: 0,
            givens_cos_per_dev: Vec::new(),
            givens_sin_per_dev: Vec::new(),
            peer_ar_tmp: Vec::new(),
            peer_ar_tmp_bytes: 0,
            tp_exch16: Vec::new(),
            tp_exch16_slot_bytes: 0,
            host_ar_tmp: Vec::new(),
            active_peer_lease: None,
            peer_lease_buffers: Vec::new(),
            peer_lease_next_id: 0,
            peer_lease_quarantined: false,
            rank_barrier_events: Vec::new(),
            rank_done_events: Vec::new(),
            tp_graph_signals: Vec::new(),
            tp_graph_payloads: Vec::new(),
            tp_graph_payload_host: None,
            tp_graph_payload_bytes: 0,
            tp_graph_barrier_count: 0,
            tp_graph_capture_epoch: 0,
            tp_peer_push: None,
            mesh_execution: Default::default(),
        })
    }

    /// Query whether every directed device pair supports peer access.
    /// Does not enable peer access or mutate peer state. Use when partial
    /// activation is unsafe (ROCm does not map later allocations).
    pub fn can_access_peer_all(&self) -> HipResult<bool> {
        let n = self.devices.len();
        if n <= 1 {
            return Ok(true);
        }
        for i in 0..n {
            self.devices[i].bind_thread()?;
            for j in 0..n {
                if i == j {
                    continue;
                }
                if !self.devices[i]
                    .hip
                    .can_access_peer(self.devices[i].device_id, self.devices[j].device_id)?
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// True when the ordered device pair `(src_dev, dst_dev)` supports
    /// bidirectional peer access (`can_access_peer` in both directions and not
    /// marked unsupported by `enable_peer_all`). Lookup uses physical
    /// `device_id` values so reordering `self.devices` remains accurate. Pairs
    /// returning `false` use explicit host staging in [`Self::boundary_copy`].
    #[inline]
    pub fn pair_peer_capable(&self, src_dev: usize, dst_dev: usize) -> bool {
        let n = self.devices.len();
        if src_dev >= n || dst_dev >= n || src_dev == dst_dev {
            return false;
        }
        let src_id = self.devices[src_dev].device_id;
        let dst_id = self.devices[dst_dev].device_id;
        src_id != dst_id && self.peer_capable_pairs.contains(&(src_id, dst_id))
    }

    #[inline]
    fn all_pairs_peer_capable(&self) -> bool {
        let n = self.devices.len();
        if n <= 1 {
            return true;
        }
        for i in 0..n {
            for j in (i + 1)..n {
                if !self.pair_peer_capable(i, j) {
                    return false;
                }
            }
        }
        true
    }

    /// Bidirectional `hipDeviceEnablePeerAccess` between every pair of
    /// devices. Returns `Ok(true)` if every leg succeeded; `Ok(false)` if
    /// any pair reports `hipDeviceCanAccessPeer = 0`,
    /// `hipErrorPeerAccessUnsupported = 217`, or `hipErrorInvalidDevice = 101`
    /// — `boundary_copy` uses explicit host staging for non-peer pairs.
    /// PP=1 short-circuits to `Ok(true)`.
    ///
    /// Only enables peer access on undirected pairs `(i, j)` where BOTH
    /// `can_access_peer(i, j)` and `can_access_peer(j, i)` are true, so an
    /// asymmetric pair (for example MI50 gfx906 -> gfx1151 UMA true, reverse
    /// false) is never left half-enabled.
    ///
    /// **MUST be called AFTER all peer-accessible allocations are live.**
    /// On ROCm 6.4.3 / gfx1100 we observed that `hipDeviceEnablePeerAccess`
    /// does not retroactively map allocations made after the enable call:
    /// `hipMemcpyPeer` then silently returns `hipSuccess` while writing
    /// nothing to dst. The supported flow is: `init_uniform` → load weights
    /// → KV-cache alloc → `enable_peer_all` → forward.
    pub fn enable_peer_all(&mut self) -> HipResult<bool> {
        let n = self.devices.len();
        if n <= 1 {
            self.peer_access_enabled = true;
            self.peer_capable_pairs.clear();
            return Ok(true);
        }
        let devices = &self.devices;
        let device_ids: Vec<i32> = devices.iter().map(|d| d.device_id).collect();
        let (all_ok, bidir) = enable_peer_pairs_with(
            &device_ids,
            |i, j| {
                devices[i].bind_thread()?;
                devices[i]
                    .hip
                    .can_access_peer(devices[i].device_id, devices[j].device_id)
            },
            |i, j| {
                devices[i].bind_thread()?;
                devices[i].hip.enable_peer_access(devices[j].device_id)
            },
        )?;
        self.peer_capable_pairs = bidir;
        self.peer_access_enabled = all_ok;
        if all_ok {
            self.qualify_tp_peer_push();
        }
        Ok(all_ok)
    }

    #[inline]
    pub fn device_for_layer(&self, layer_idx: usize) -> usize {
        self.layer_to_device[layer_idx] as usize
    }

    /// True when the layer at `layer_idx + 1` lives on a different device
    /// than `layer_idx`. False at the last layer (no successor).
    #[inline]
    pub fn is_band_boundary(&self, layer_idx: usize) -> bool {
        let next = layer_idx + 1;
        next < self.layer_to_device.len()
            && self.layer_to_device[next] != self.layer_to_device[layer_idx]
    }

    #[inline]
    pub fn output_device(&self) -> usize {
        self.output_device
    }

    /// Cross-device copy between `src_dev` and `dst_dev`.
    ///
    /// When [`Self::pair_peer_capable`] is true, enqueues `hipMemcpyPeerAsync`
    /// and records a completion event the caller awaits via `wait_boundary`
    /// before issuing the next dispatch on `dst_dev`. On the both-active-streams
    /// peer path, the copy is destination-owned (the dst stream waits on a
    /// source-ready event, then copies) and a completion wait is queued back
    /// onto the source stream before returning, so later source-stream work
    /// cannot reuse or overwrite the source while the copy reads it; the normal
    /// peer path never host-synchronizes, and post-submit failures synchronize
    /// the affected queue while preserving the first error.
    ///
    /// When bidirectional peer access is absent (for example asymmetric dGPU +
    /// iGPU pairs under ROCm 7.2 where `hipMemcpyPeer*` segfaults or writes
    /// zeros), falls back to explicit stream-ordered host staging
    /// (`memcpy_dtoh[_async]` + sync + `memcpy_htod[_async]` + sync). That
    /// host-staged path performs two host synchronizations (once on `src`, once
    /// on `dst`) and returns `BoundaryEvent { completion: None }`.
    pub fn boundary_copy(
        &self,
        src_dev: usize,
        dst_dev: usize,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        n_bytes: usize,
    ) -> HipResult<BoundaryEvent> {
        if src_dev == dst_dev {
            return Err(HipError::new(
                0,
                "boundary_copy: src_dev == dst_dev (use memcpy_dtod instead)",
            ));
        }
        if src_dev >= self.devices.len() || dst_dev >= self.devices.len() {
            return Err(HipError::new(
                0,
                &format!(
                    "boundary_copy: src_dev={src_dev} or dst_dev={dst_dev} out of \
                     range (n_devices={})",
                    self.devices.len(),
                ),
            ));
        }
        if n_bytes > src.size() || n_bytes > dst.size() {
            return Err(HipError::new(
                0,
                &format!(
                    "boundary_copy: n_bytes={n_bytes} exceeds buffer capacity \
                     (src={}, dst={})",
                    src.size(),
                    dst.size(),
                ),
            ));
        }
        if n_bytes == 0 {
            return Ok(BoundaryEvent {
                dst_dev,
                completion: None,
            });
        }

        if !self.pair_peer_capable(src_dev, dst_dev) {
            return self.boundary_copy_host_staged(src_dev, dst_dev, src, dst, n_bytes);
        }

        let src_gpu = &self.devices[src_dev];
        let dst_gpu = &self.devices[dst_dev];
        let src_dev_id = src_gpu.device_id;
        let dst_dev_id = dst_gpu.device_id;

        match (
            src_gpu.active_stream.as_ref(),
            dst_gpu.active_stream.as_ref(),
        ) {
            (Some(src_stream), Some(dst_stream)) => {
                // Destination-owned peer copy: source system-release ready
                // event -> dst wait -> peer copy on dst stream -> dst completion.
                src_gpu.bind_thread()?;
                let source_ready = src_gpu.hip.event_create_with_flags(
                    HIP_EVENT_DISABLE_TIMING | HIP_EVENT_RELEASE_TO_SYSTEM,
                )?;
                if let Err(e) = src_gpu.hip.event_record(&source_ready, Some(src_stream)) {
                    let _ = src_gpu.hip.event_destroy(source_ready);
                    return Err(e);
                }

                dst_gpu.bind_thread()?;
                let dest_completion = match dst_gpu
                    .hip
                    .event_create_with_flags(HIP_EVENT_DISABLE_TIMING)
                {
                    Ok(ev) => ev,
                    Err(e) => {
                        let _ = src_gpu.bind_thread();
                        let _ = src_gpu.hip.event_destroy(source_ready);
                        return Err(e);
                    }
                };

                // Both event handles allocated before any copy submission.
                if let Err(e) = dst_gpu.hip.stream_wait_event(dst_stream, &source_ready) {
                    let _ = dst_gpu.hip.event_destroy(dest_completion);
                    let _ = src_gpu.bind_thread();
                    let _ = src_gpu.hip.event_destroy(source_ready);
                    return Err(e);
                }

                if let Err(e) = dst_gpu
                    .hip
                    .memcpy_peer_async(dst, dst_dev_id, src, src_dev_id, n_bytes, dst_stream)
                {
                    let _ = dst_gpu.hip.event_destroy(dest_completion);
                    let _ = src_gpu.bind_thread();
                    let _ = src_gpu.hip.event_destroy(source_ready);
                    return Err(e);
                }

                if let Err(e) = dst_gpu.hip.event_record(&dest_completion, Some(dst_stream)) {
                    // Post-submit failure: the peer copy is already queued on
                    // the destination stream. Drain that queue before dropping
                    // resources so no in-flight copy outlives this call; the
                    // record error is preserved as the first error.
                    let _ = dst_gpu.hip.stream_synchronize(dst_stream);
                    let _ = dst_gpu.hip.event_destroy(dest_completion);
                    let _ = src_gpu.bind_thread();
                    let _ = src_gpu.hip.event_destroy(source_ready);
                    return Err(e);
                }

                // Completion dependency back onto the source stream: later
                // source-stream work (buffer reuse/overwrite) must not run
                // until the destination-owned peer copy has finished reading
                // the source. Enqueued before returning so any subsequently
                // enqueued source work is ordered after the copy. Destination
                // FIFO order is untouched (record-after-copy above).
                if let Err(e) = src_gpu
                    .bind_thread()
                    .and_then(|()| src_gpu.hip.stream_wait_event(src_stream, &dest_completion))
                {
                    // Post-submit failure: same drain as above; the bind/wait
                    // error is preserved as the first error.
                    let _ = dst_gpu.bind_thread();
                    let _ = dst_gpu.hip.stream_synchronize(dst_stream);
                    let _ = dst_gpu.hip.event_destroy(dest_completion);
                    let _ = src_gpu.bind_thread();
                    let _ = src_gpu.hip.event_destroy(source_ready);
                    return Err(e);
                }

                // Both waits already enqueued; HIP retains the underlying
                // dependency past event destruction.
                let _ = src_gpu.bind_thread();
                let _ = src_gpu.hip.event_destroy(source_ready);

                Ok(BoundaryEvent {
                    dst_dev,
                    completion: Some(dest_completion),
                })
            }
            (Some(stream), None) => {
                // Source-stream async + host wait when dst has no active stream.
                // The completion event is preallocated BEFORE submission so a
                // post-submit record failure can drain the affected queue
                // without leaking the handle.
                src_gpu.bind_thread()?;
                let event = src_gpu.hip.event_create()?;
                if let Err(e) = src_gpu
                    .hip
                    .memcpy_peer_async(dst, dst_dev_id, src, src_dev_id, n_bytes, stream)
                {
                    let _ = src_gpu.hip.event_destroy(event);
                    return Err(e);
                }
                if let Err(e) = src_gpu.hip.event_record(&event, Some(stream)) {
                    // Post-submit failure: the copy is already queued on the
                    // source stream. Drain that queue before dropping the
                    // event; the record error is preserved as the first error.
                    let _ = src_gpu.hip.stream_synchronize(stream);
                    let _ = src_gpu.hip.event_destroy(event);
                    return Err(e);
                }
                Ok(BoundaryEvent {
                    dst_dev,
                    completion: Some(event),
                })
            }
            (None, _) => {
                // Sync path: memcpy_peer blocks on host until the copy
                // lands. No event needed — recording into the HIP null
                // stream is fragile across ROCm versions; skip it and
                // signal "already done" via completion: None.
                src_gpu.bind_thread()?;
                src_gpu
                    .hip
                    .memcpy_peer(dst, dst_dev_id, src, src_dev_id, n_bytes)?;
                Ok(BoundaryEvent {
                    dst_dev,
                    completion: None,
                })
            }
        }
    }

    /// Explicit stream-ordered host-staged copy for device pairs without
    /// bidirectional peer access (for example MI50 gfx906 + gfx1151 UMA under
    /// ROCm 7.2, where `hipMemcpyPeer*` segfaults or silently writes zeros).
    /// Synchronizes `src` before returning so subsequent source-stream writes
    /// cannot race the read, and synchronizes `dst` before dropping the host
    /// buffer so subsequent destination-stream work observes the copied bytes.
    fn boundary_copy_host_staged(
        &self,
        src_dev: usize,
        dst_dev: usize,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        n_bytes: usize,
    ) -> HipResult<BoundaryEvent> {
        let src_gpu = &self.devices[src_dev];
        let dst_gpu = &self.devices[dst_dev];
        let mut host_buf = vec![0u8; n_bytes];

        src_gpu.bind_thread()?;
        if let Some(src_stream) = src_gpu.active_stream.as_ref() {
            src_gpu
                .hip
                .memcpy_dtoh_async(&mut host_buf, src, Some(src_stream))?;
            if let Err(err) = src_gpu.hip.stream_synchronize(src_stream) {
                if src_gpu.hip.device_synchronize().is_err() {
                    // Keep staging buffer alive if DMA could not be proven idle.
                    std::mem::forget(host_buf);
                }
                return Err(err);
            }
        } else {
            src_gpu.hip.memcpy_dtoh(&mut host_buf, src)?;
        }

        dst_gpu.bind_thread()?;
        if let Some(dst_stream) = dst_gpu.active_stream.as_ref() {
            dst_gpu.hip.memcpy_htod_async(dst, &host_buf, dst_stream)?;
            if let Err(err) = dst_gpu.hip.stream_synchronize(dst_stream) {
                if dst_gpu.hip.device_synchronize().is_err() {
                    // Keep staging buffer alive if DMA could not be proven idle.
                    std::mem::forget(host_buf);
                }
                return Err(err);
            }
        } else {
            dst_gpu.hip.memcpy_htod(dst, &host_buf)?;
        }

        Ok(BoundaryEvent {
            dst_dev,
            completion: None,
        })
    }

    /// Stream-event handoff: makes dst's active stream (or null) wait on
    /// the completion event recorded by `boundary_copy`. Consumes the
    /// `BoundaryEvent` and destroys the underlying HIP event regardless
    /// of the wait result. If `completion` is `None` (sync copy already
    /// serialized on host), returns immediately without touching HIP.
    pub fn wait_boundary(&self, mut evt: BoundaryEvent) -> HipResult<()> {
        if evt.dst_dev >= self.devices.len() {
            return Err(HipError::new(
                0,
                &format!(
                    "wait_boundary: dst_dev={} out of range (n_devices={})",
                    evt.dst_dev,
                    self.devices.len(),
                ),
            ));
        }
        let Some(event) = evt.completion.take() else {
            return Ok(());
        };
        let dst_gpu = &self.devices[evt.dst_dev];
        dst_gpu.bind_thread()?;
        let wait_result = if let Some(stream) = dst_gpu.active_stream.as_ref() {
            dst_gpu.hip.stream_wait_event(stream, &event)
        } else {
            // No dst stream: host-block on the event so the next null-stream
            // dispatch on dst is ordered after the peer copy.
            dst_gpu.hip.event_synchronize(&event)
        };
        let destroy_result = dst_gpu.hip.event_destroy(event);
        wait_result.and(destroy_result)
    }

    /// Ensure process-lifetime `rank_barrier_events` covers every device.
    ///
    /// Creates the full pool with system-release + disable-timing flags, or
    /// validates an existing pool length. Partial create/bind failures keep
    /// every successfully created handle reachable, drain active streams, bind
    /// each owner, destroy the partial set, and never install a truncated pool.
    fn ensure_rank_barrier_events(&mut self) -> HipResult<()> {
        let n = self.devices.len();
        if !self.rank_barrier_events.is_empty() {
            if self.rank_barrier_events.len() != n {
                return Err(HipError::new(
                    0,
                    &format!(
                        "ensure_rank_barrier_events: event count {} != device count {n}",
                        self.rank_barrier_events.len()
                    ),
                ));
            }
            return Ok(());
        }

        let mut events = Vec::with_capacity(n);
        let mut init_error: Option<HipError> = None;
        for rank in 0..n {
            let gpu = &self.devices[rank];
            if let Err(error) = gpu.bind_thread() {
                init_error = Some(error);
                break;
            }
            match gpu
                .hip
                .event_create_with_flags(HIP_EVENT_DISABLE_TIMING | HIP_EVENT_RELEASE_TO_SYSTEM)
            {
                Ok(event) => events.push(event),
                Err(error) => {
                    init_error = Some(error);
                    break;
                }
            }
        }

        if let Some(error) = init_error {
            // Quiesce before destroy so any in-flight work cannot race teardown.
            for rank in 0..n {
                let gpu = &self.devices[rank];
                let _ = gpu.bind_thread();
                if let Some(stream) = gpu.active_stream.as_ref() {
                    let _ = gpu.hip.stream_synchronize(stream);
                }
            }
            for (owner, event) in events.drain(..).enumerate() {
                let _ = self.devices[owner].bind_thread();
                let _ = self.devices[owner].hip.event_destroy(event);
            }
            debug_assert!(
                self.rank_barrier_events.is_empty(),
                "failed ensure_rank_barrier_events must not install a partial pool"
            );
            return Err(error);
        }

        self.rank_barrier_events = events;
        Ok(())
    }

    /// Ensure process-lifetime `rank_done_events` covers every device.
    ///
    /// Same lifetime-pool contract as [`Self::ensure_rank_barrier_events`]:
    /// creates the full pool with system-release + disable-timing flags, or
    /// validates an existing pool length. Partial create/bind failures keep
    /// every successfully created handle reachable, drain active streams, bind
    /// each owner, destroy the partial set, and never install a truncated pool.
    fn ensure_rank_done_events(&mut self) -> HipResult<()> {
        let n = self.devices.len();
        if !self.rank_done_events.is_empty() {
            if self.rank_done_events.len() != n {
                return Err(HipError::new(
                    0,
                    &format!(
                        "ensure_rank_done_events: event count {} != device count {n}",
                        self.rank_done_events.len()
                    ),
                ));
            }
            return Ok(());
        }

        let mut events = Vec::with_capacity(n);
        let mut init_error: Option<HipError> = None;
        for rank in 0..n {
            let gpu = &self.devices[rank];
            if let Err(error) = gpu.bind_thread() {
                init_error = Some(error);
                break;
            }
            match gpu
                .hip
                .event_create_with_flags(HIP_EVENT_DISABLE_TIMING | HIP_EVENT_RELEASE_TO_SYSTEM)
            {
                Ok(event) => events.push(event),
                Err(error) => {
                    init_error = Some(error);
                    break;
                }
            }
        }

        if let Some(error) = init_error {
            // Quiesce before destroy so any in-flight work cannot race teardown.
            for rank in 0..n {
                let gpu = &self.devices[rank];
                let _ = gpu.bind_thread();
                if let Some(stream) = gpu.active_stream.as_ref() {
                    let _ = gpu.hip.stream_synchronize(stream);
                }
            }
            for (owner, event) in events.drain(..).enumerate() {
                let _ = self.devices[owner].bind_thread();
                let _ = self.devices[owner].hip.event_destroy(event);
            }
            debug_assert!(
                self.rank_done_events.is_empty(),
                "failed ensure_rank_done_events must not install a partial pool"
            );
            return Err(error);
        }

        self.rank_done_events = events;
        Ok(())
    }

    /// Enqueue an all-rank producer barrier using process-lifetime events.
    ///
    /// Each rank records its event after producing a peer-visible tensor, then
    /// every other rank waits before launching its fused peer consumer. Events
    /// are deliberately reused: HIP wait semantics bind to the most recent
    /// record visible when the wait is enqueued, and each next record follows
    /// the prior consumer on the same FIFO stream.
    pub fn barrier_rank_streams_reuse(&mut self) -> HipResult<()> {
        if self.tp_graph_signals.len() == self.devices.len()
            && self.tp_graph_signal_topology_supported()
            && self.devices.iter().all(|device| device.graphs.capture_mode)
        {
            return self.capture_tp_graph_barrier();
        }

        let n = self.devices.len();
        self.ensure_rank_barrier_events()?;

        for rank in 0..n {
            let gpu = &self.devices[rank];
            gpu.bind_thread()?;
            let stream = gpu.active_stream.as_ref().ok_or_else(|| {
                HipError::new(
                    0,
                    &format!("barrier_rank_streams_reuse: device {rank} has no active_stream"),
                )
            })?;
            gpu.hip
                .event_record(&self.rank_barrier_events[rank], Some(stream))?;
        }

        for destination in 0..n {
            let gpu = &self.devices[destination];
            gpu.bind_thread()?;
            let stream = gpu.active_stream.as_ref().expect("validated above");
            for source in 0..n {
                if source != destination {
                    gpu.hip
                        .stream_wait_event(stream, &self.rank_barrier_events[source])?;
                }
            }
        }
        Ok(())
    }

    /// One-way stream-event handoff from a rank that produced peer-visible
    /// state to every other rank that will consume it next.
    ///
    /// Unlike [`Self::barrier_rank_streams_reuse`], this does not wait for the
    /// destination ranks and therefore can be inserted between an owner-first
    /// producer launch and the remaining peer consumers without deadlocking.
    /// The event uses a system-scope release and is reused with FIFO stream
    /// ordering, matching the full-rank barrier's lifetime contract.
    pub fn handoff_rank_stream_reuse(&mut self, source: usize) -> HipResult<()> {
        let n = self.devices.len();
        if source >= n {
            return Err(HipError::new(
                0,
                &format!("handoff_rank_stream_reuse: source={source} out of range (n_devices={n})"),
            ));
        }
        self.ensure_rank_barrier_events()?;

        let producer = &self.devices[source];
        producer.bind_thread()?;
        let producer_stream = producer.active_stream.as_ref().ok_or_else(|| {
            HipError::new(
                0,
                &format!("handoff_rank_stream_reuse: source device {source} has no active_stream"),
            )
        })?;
        producer
            .hip
            .event_record(&self.rank_barrier_events[source], Some(producer_stream))?;

        for destination in 0..n {
            if destination == source {
                continue;
            }
            let consumer = &self.devices[destination];
            consumer.bind_thread()?;
            let consumer_stream = consumer.active_stream.as_ref().ok_or_else(|| {
                HipError::new(
                    0,
                    &format!(
                        "handoff_rank_stream_reuse: destination device {destination} has no active_stream"
                    ),
                )
            })?;
            consumer
                .hip
                .stream_wait_event(consumer_stream, &self.rank_barrier_events[source])?;
        }
        Ok(())
    }

    fn tp_graph_signal_topology_supported(&self) -> bool {
        tp2_graph_topology(self.devices.iter().map(|device| device.arch.as_str())).is_some()
            || (matches!(self.devices.len(), 3 | 4)
                && self
                    .devices
                    .iter()
                    .all(|device| device.arch_caps.is_gfx1201()))
    }

    /// Allocate one fixed graph epoch before peer access is enabled. The
    /// admitted topologies are homogeneous gfx1100 or gfx1201 TP2 and gfx1201
    /// TP3/TP4. ROCm signal
    /// memory accepts the proven 8-byte allocation; a monotonically increasing
    /// epoch reuses it for every layer boundary.
    pub fn prepare_tp_graph_signals(&mut self, barriers: usize) -> HipResult<()> {
        if !self.tp_graph_signal_topology_supported() {
            return Err(HipError::new(
                0,
                "prepare_tp_graph_signals requires homogeneous gfx1100/gfx1201 TP2 or gfx1201 TP3/TP4",
            ));
        }
        if barriers == 0 {
            return Err(HipError::new(
                0,
                "prepare_tp_graph_signals requires at least one barrier",
            ));
        }
        if !self.tp_graph_signals.is_empty() {
            return if self.tp_graph_barrier_count == barriers {
                Ok(())
            } else {
                Err(HipError::new(
                    0,
                    "prepare_tp_graph_signals cannot resize a live signal tape",
                ))
            };
        }

        let bytes = std::mem::size_of::<u64>();
        let n = self.devices.len();
        if n == 2 {
            let exchange = tp_exchange::tp_exchange_format();
            for gpu in &mut self.devices {
                gpu.ensure_tp_graph_signal_gfx1100_kernels()?;
                // The 16-bit twin is first launched inside graph capture,
                // where JIT compilation is not safe.
                if let Some(fmt) = exchange {
                    gpu.ensure_tp_graph_signal_reduce16_gfx1100_kernel(fmt)?;
                }
            }
        }
        // Every barrier kernel takes its rank's bounded-wait error block, and
        // the barriers are first launched inside relaxed graph capture, where
        // allocation is not safe. Allocate them all here, at load.
        for gpu in &mut self.devices {
            gpu.ensure_device_wait_block()?;
        }
        let mut signals = Vec::with_capacity(n);
        for rank in 0..n {
            let gpu = &self.devices[rank];
            gpu.bind_thread()?;
            match gpu.hip.malloc_signal(bytes) {
                Ok(signal) => {
                    if let Err(error) = gpu.hip.memset(&signal, 0, bytes) {
                        let _ = gpu.hip.free(signal);
                        for (owner, allocated) in signals.drain(..).enumerate() {
                            let _ = self.devices[owner].hip.free(allocated);
                        }
                        return Err(error);
                    }
                    signals.push(signal);
                }
                Err(error) => {
                    for (owner, allocated) in signals.drain(..).enumerate() {
                        let _ = self.devices[owner].hip.free(allocated);
                    }
                    return Err(error);
                }
            }
        }
        self.tp_graph_signals = signals;
        self.tp_graph_barrier_count = barriers;
        self.tp_graph_capture_epoch = 0;
        Ok(())
    }

    /// Reserve the homogeneous gfx1100/gfx1201 TP2 whole-token graph payload
    /// exchange before
    /// capture: one host-mapped, system-coherent segment of `bytes` per
    /// (consuming rank, partial slot). Graph replay publishes each rank's
    /// partial into its peer's segment, then reads only its own segment and
    /// local VRAM; captured peer-VRAM reads can observe stale partials on
    /// gfx1100 (the gfx1201 TP2 route reuses the same protocol). Two slots
    /// match the alternating partial protocol, so a
    /// segment is never overwritten while the peer may still read it.
    pub fn prepare_tp_graph_peer_shadows(&mut self, bytes: usize) -> HipResult<()> {
        if tp2_graph_topology(self.devices.iter().map(|device| device.arch.as_str())).is_none() {
            return Err(HipError::new(
                0,
                "prepare_tp_graph_peer_shadows requires homogeneous gfx1100/gfx1201 TP2",
            ));
        }
        if bytes == 0 {
            return Err(HipError::new(
                0,
                "prepare_tp_graph_peer_shadows requires a non-zero payload",
            ));
        }
        if !self.tp_graph_payloads.is_empty() {
            return if self.tp_graph_payloads.len() == self.devices.len()
                && self.tp_graph_payload_bytes >= bytes
            {
                Ok(())
            } else {
                Err(HipError::new(
                    0,
                    "prepare_tp_graph_peer_shadows cannot resize live payloads",
                ))
            };
        }

        let (segment, total_bytes) = tp_graph_payload_layout(bytes)
            .ok_or_else(|| HipError::new(0, "TP graph payload size overflow"))?;
        self.devices[0].bind_thread()?;
        let host = self.devices[0]
            .hip
            .host_malloc(total_bytes, HIP_HOST_MALLOC_MAPPED)?;
        // One host allocation is mapped separately into each device context;
        // graph kernels use their rank-local alias to the same coherent pages.
        let mut payloads = Vec::with_capacity(self.devices.len());
        for rank in 0..self.devices.len() {
            let gpu = &self.devices[rank];
            gpu.bind_thread()?;
            let dev_ptr = match gpu.hip.host_get_device_pointer(host, 0) {
                Ok(ptr) => ptr,
                Err(error) => {
                    self.devices[0].bind_thread()?;
                    let _ = self.devices[0].hip.host_free(host);
                    return Err(error);
                }
            };
            // SAFETY: `host` remains owned by `tp_graph_payload_host` until
            // every captured graph has been destroyed and the views cleared.
            payloads.push(unsafe { DeviceBuffer::from_raw(dev_ptr, total_bytes) });
        }
        self.devices[0].bind_thread()?;
        if let Err(error) = self.devices[0].hip.memset(&payloads[0], 0, total_bytes) {
            let _ = self.devices[0].hip.host_free(host);
            return Err(error);
        }
        self.tp_graph_payloads = payloads;
        self.tp_graph_payload_host = Some(host as usize);
        self.tp_graph_payload_bytes = segment;
        // Peer-VRAM mailboxes for the gfx1201 pair must exist before peer
        // access is enabled; best effort, the shadow protocol above remains.
        self.prepare_tp_peer_push(bytes);
        Ok(())
    }

    /// Reset every captured producer epoch before launching any rank graph.
    pub fn reset_tp_graph_signals(&mut self) -> HipResult<()> {
        if self.tp_graph_signals.len() != self.devices.len() || self.tp_graph_barrier_count == 0 {
            return Err(HipError::new(0, "TP graph signal tape is not prepared"));
        }
        let bytes = std::mem::size_of::<u64>();
        for rank in 0..self.devices.len() {
            let gpu = &self.devices[rank];
            gpu.bind_thread()?;
            gpu.hip.memset(&self.tp_graph_signals[rank], 0, bytes)?;
        }
        self.reset_tp_peer_push()
    }

    /// Fail if a bounded device wait on any rank stopped on its deadline
    /// since the last check (`rdna_compute::device_wait`), clearing every
    /// rank's record. Call once the step's work has completed. A recorded
    /// timeout means a peer rank stalled, so this step's results are invalid.
    ///
    /// On a timeout, every rank is synchronized and the TP graph signals are
    /// zeroed before the error returns, so the next step starts from a known
    /// tape whatever the stalled rank left behind.
    pub fn take_device_wait_errors(&mut self) -> HipResult<()> {
        // A non-finite router row (`rdna_compute::router_fault`) invalidates the step
        // like a stalled wait does, but leaves the TP barrier tape intact.
        let router_faults: Vec<String> = self
            .devices
            .iter()
            .filter_map(|gpu| gpu.take_router_fault())
            .map(|fault| fault.to_string())
            .collect();
        let timeouts: Vec<String> = self
            .devices
            .iter()
            .filter_map(|gpu| gpu.take_device_wait_timeout())
            .map(|timeout| timeout.to_string())
            .collect();
        // Timeouts a `download_*` reader already consumed on its own rank (rank 0
        // reads the logits) still invalidate the step and desynchronize the TP
        // generations, so they take the reset path below too.
        let consumed_elsewhere = self
            .devices
            .iter()
            .map(|gpu| gpu.take_unreported_device_wait_timeouts() as usize)
            .sum::<usize>()
            .saturating_sub(timeouts.len());
        if timeouts.is_empty() && consumed_elsewhere == 0 {
            return if router_faults.is_empty() {
                Ok(())
            } else {
                Err(HipError::new(0, &router_faults.join("; ")))
            };
        }
        let timeouts = if timeouts.is_empty() {
            vec![format!(
                "{consumed_elsewhere} device wait timeout(s) were consumed by an earlier read of this step"
            )]
        } else {
            timeouts
        };
        let mut message = timeouts
            .into_iter()
            .chain(router_faults)
            .collect::<Vec<_>>()
            .join("; ");
        let signals_ready =
            self.tp_graph_signals.len() == self.devices.len() && self.tp_graph_barrier_count > 0;
        if !signals_ready && self.tp_peer_push.is_some() {
            // TP4 peer push has no signal tape; its generations and
            // mailboxes restart together after every rank drained.
            let reset = self
                .devices
                .iter()
                .try_for_each(|gpu| {
                    gpu.bind_thread()?;
                    gpu.hip.device_synchronize()
                })
                .and_then(|()| self.reset_tp_peer_push());
            if let Err(error) = reset {
                message.push_str(&format!(
                    "; TP peer-push generation reset after the timeout failed: {error}"
                ));
            }
        }
        if signals_ready {
            let reset = self
                .devices
                .iter()
                .try_for_each(|gpu| {
                    gpu.bind_thread()?;
                    gpu.hip.device_synchronize()
                })
                .and_then(|()| self.reset_tp_graph_signals());
            if let Err(error) = reset {
                message.push_str(&format!(
                    "; TP graph signal reset after the timeout failed: {error}"
                ));
            }
        }
        // A stalled rank resumes after its peers gave up and runs its remaining
        // waits into the deadline too; the resets above drained every rank, so
        // those late records exist now. Clear them here so they cannot fail the
        // next request.
        for gpu in &self.devices {
            let _ = gpu.take_device_wait_timeout();
            let _ = gpu.take_unreported_device_wait_timeouts();
        }
        Err(HipError::new(0, &message))
    }

    /// Rewind the capture-time barrier cursor. The next 86 DS4 boundaries map
    /// deterministically to signal slots 0..85 in every rank graph.
    pub fn begin_tp_graph_signal_capture(&mut self) -> HipResult<()> {
        if self.tp_graph_signals.len() != self.devices.len() || self.tp_graph_barrier_count == 0 {
            return Err(HipError::new(0, "TP graph signal tape is not prepared"));
        }
        self.tp_graph_capture_epoch = 0;
        Ok(())
    }

    pub fn tp_graph_captured_signal_count(&self) -> usize {
        self.tp_graph_capture_epoch
    }

    /// The epoch (gfx1201 TP3/TP4) or generation (TP2 gfx1100/gfx1201) each
    /// rank last published on its TP graph signal. Synchronous read; for
    /// checks after a step.
    pub fn tp_graph_signal_epochs(&self) -> HipResult<Vec<u32>> {
        if self.tp_graph_signals.len() != self.devices.len() {
            return Err(HipError::new(0, "TP graph signal tape is not prepared"));
        }
        let mut epochs = Vec::with_capacity(self.devices.len());
        for (gpu, signal) in self.devices.iter().zip(&self.tp_graph_signals) {
            gpu.bind_thread()?;
            let mut bytes = [0u8; 4];
            gpu.hip.memcpy_dtoh(&mut bytes, signal)?;
            epochs.push(u32::from_ne_bytes(bytes));
        }
        Ok(epochs)
    }

    pub fn tp_graph_signals_ready(&self, barriers: usize) -> bool {
        self.tp_graph_signals.len() == self.devices.len()
            && self.tp_graph_signal_topology_supported()
            && self.tp_graph_barrier_count == barriers
    }

    /// Whole-token graph request for this mesh: the per-arch default.
    fn tp_full_graph_effective(&self) -> bool {
        let topology = tp2_graph_topology(self.devices.iter().map(|device| device.arch.as_str()));
        tp_full_graph_requested(topology)
    }

    /// Effective `HIPFIRE_TP_PEER_ALTERNATING` for this mesh: an unset knob
    /// follows [`Self::tp_full_graph_effective`].
    fn tp_peer_alternating_effective(&self) -> bool {
        tp_peer_alternating_for_mesh(
            rdna_compute::FeatureFlags::process().tp_peer_alternating,
            self.devices.iter().map(|device| device.arch.as_str()),
        )
    }

    fn tp2_whole_token_graph_requested(&self) -> bool {
        tp2_whole_token_graph_admitted(
            self.tp_full_graph_effective(),
            || self.tp_peer_alternating_effective(),
            self.devices.iter().map(|device| device.arch.as_str()),
        )
    }

    /// Load-time half of the homogeneous gfx1100/gfx1201 TP2 whole-token
    /// decode graph (on for exact gfx1100 and gfx1201 TP2 pairs).
    /// Call before [`Self::enable_peer_all`], as
    /// for the gfx1201 signal tape. Returns `Ok(false)` and touches nothing
    /// unless the graph is requested, the alternating
    /// protocol is enabled, and the mesh is exactly two gfx1100 ranks or
    /// exactly two gfx1201 ranks.
    /// Otherwise prepares `barriers` signal generations (resolving the signal
    /// kernels now, since JIT is not capture-safe) and the coherent payload
    /// exchange for `payload_bytes` per rank and slot.
    pub fn prepare_tp2_whole_token_graph(
        &mut self,
        barriers: usize,
        payload_bytes: usize,
    ) -> HipResult<bool> {
        if !self.tp2_whole_token_graph_requested() {
            return Ok(false);
        }
        self.prepare_tp_graph_signals(barriers)?;
        self.prepare_tp_graph_peer_shadows(payload_bytes)?;
        Ok(true)
    }

    /// Whether this mesh of four gfx1201 ranks takes the whole-token graph
    /// ([`GFX1201_TPN_WHOLE_TOKEN_GRAPH_DEFAULT`]).
    fn tp_push_whole_token_graph_requested(&self) -> bool {
        let n = self.devices.len();
        if n != 4 || self.devices.iter().any(|gpu| !gpu.arch_caps.is_gfx1201()) {
            return false;
        }
        GFX1201_TPN_WHOLE_TOKEN_GRAPH_DEFAULT
    }

    /// Load-time half of the gfx1201 TP4 whole-token decode graph: when
    /// requested (unless `HIPFIRE_TP_PEER_PUSH` is `0`) allocate the peer-VRAM
    /// mailboxes and resolve the kernel. Call before peer access is enabled.
    /// Returns whether the route is prepared; qualification runs in
    /// [`Self::enable_peer_all`].
    pub fn prepare_tp_push_whole_token_graph(&mut self, payload_bytes: usize) -> bool {
        if !self.tp_push_whole_token_graph_requested() {
            return false;
        }
        self.prepare_tp_peer_push(payload_bytes);
        self.tp_peer_push.is_some()
    }

    /// Decode-time admission of the TP4 whole-token graph: requested,
    /// peer access enabled, mailboxes prepared and qualified.
    pub fn tp_push_whole_token_graph_ready(&self) -> bool {
        self.tp_push_whole_token_graph_requested()
            && self.peer_access_enabled
            && self.tp_peer_pushn_active()
    }

    /// Decode-time admission of the homogeneous gfx1100/gfx1201 TP2
    /// whole-token graph: the load
    /// half prepared `barriers` generations and the payload exchange, the
    /// request still holds, and peer access is enabled.
    pub fn tp2_whole_token_graph_ready(&self, barriers: usize) -> bool {
        self.tp2_whole_token_graph_requested()
            && self.peer_access_enabled
            && self.tp_graph_signals_ready(barriers)
            && self.tp_graph_payloads.len() == self.devices.len()
    }

    /// Run one dense-TP decode token on the homogeneous gfx1100/gfx1201 TP2
    /// whole-token graph.
    ///
    /// `forward` enqueues the whole token on every rank stream and reduces
    /// through [`Self::all_reduce_sum_f32_peer_add_routed`] with alternating
    /// slots, `barriers` reductions per token. A rank with dirty kernels runs
    /// one direct token and discards any earlier capture, keeping lazy JIT
    /// and allocation outside capture. The next token captures one graph per
    /// rank; later tokens replay them. Cross-rank dependencies inside the
    /// graphs are device-resident signal generations, and rank streams stay
    /// FIFO, so replay needs no host drain or signal reset between tokens.
    pub fn tp2_whole_token_graph_forward(
        &mut self,
        barriers: usize,
        forward: impl FnOnce(&mut Gpus) -> HipResult<()>,
    ) -> HipResult<TpGraphStep> {
        self.whole_token_graph_forward_impl(WholeTokenGraph::Tp2, barriers, forward)
    }

    /// Run one dense-TP decode token on the gfx1201 TP4 whole-token graph:
    /// the same capture/replay lifecycle as the TP2 graph, with every
    /// collective a bf16 peer-push kernel per rank (device-resident
    /// generations, no events, no host waits) in place of the event/copy
    /// route. See [`Self::prepare_tp_push_whole_token_graph`].
    pub fn tp_push_whole_token_graph_forward(
        &mut self,
        barriers: usize,
        forward: impl FnOnce(&mut Gpus) -> HipResult<()>,
    ) -> HipResult<TpGraphStep> {
        self.whole_token_graph_forward_impl(WholeTokenGraph::PeerPush, barriers, forward)
    }

    fn whole_token_graph_forward_impl(
        &mut self,
        kind: WholeTokenGraph,
        barriers: usize,
        forward: impl FnOnce(&mut Gpus) -> HipResult<()>,
    ) -> HipResult<TpGraphStep> {
        if self
            .devices
            .iter()
            .any(|gpu| gpu.graphs.ar_forward_kernel_dirty)
        {
            self.drop_rank_graphs(false);
            forward(self)?;
            for gpu in &mut self.devices {
                gpu.graphs.ar_forward_kernel_dirty = false;
                gpu.graphs.ar_forward_replay_enabled = false;
            }
            return Ok(TpGraphStep::Direct);
        }

        let n = self.devices.len();
        let captured = self
            .devices
            .iter()
            .filter(|gpu| gpu.graphs.graph_exec.is_some())
            .count();
        if captured != 0 && captured != n {
            self.drop_rank_graphs(true);
            return Err(HipError::new(
                0,
                &format!("whole-token graph state is partial: {captured}/{n}"),
            ));
        }
        let step = if captured == 0 {
            self.capture_whole_token_graph(kind, barriers, forward)?;
            TpGraphStep::Captured
        } else {
            TpGraphStep::Replayed
        };
        if kind == WholeTokenGraph::PeerPush {
            self.tp_peer_push_inject_fault()?;
        }
        for (rank, gpu) in self.devices.iter().enumerate() {
            let stream = gpu.active_stream.as_ref().ok_or_else(|| {
                HipError::new(
                    0,
                    &format!("whole-token graph rank {rank} has no active stream"),
                )
            })?;
            gpu.graphs.graph_launch(&gpu.hip, gpu.device_id, stream)?;
        }
        Ok(step)
    }

    fn capture_whole_token_graph(
        &mut self,
        kind: WholeTokenGraph,
        barriers: usize,
        forward: impl FnOnce(&mut Gpus) -> HipResult<()>,
    ) -> HipResult<()> {
        let no_stream = |rank: usize| {
            HipError::new(
                0,
                &format!("whole-token graph rank {rank} has no active stream"),
            )
        };
        self.drop_rank_graphs(false);
        match kind {
            WholeTokenGraph::Tp2 => self.begin_tp_graph_signal_capture()?,
            WholeTokenGraph::PeerPush => self.begin_tp_peer_push_capture()?,
        }
        for rank in 0..self.devices.len() {
            let begin = {
                let gpu = &mut self.devices[rank];
                match gpu.active_stream.as_ref() {
                    Some(stream) => {
                        gpu.graphs
                            .begin_graph_capture_relaxed(&gpu.hip, gpu.device_id, stream)
                    }
                    None => Err(no_stream(rank)),
                }
            };
            if let Err(error) = begin {
                self.abort_rank_graph_captures();
                return Err(error);
            }
        }
        if let Err(error) = forward(self) {
            self.abort_rank_graph_captures();
            return Err(error);
        }
        let recorded = match kind {
            WholeTokenGraph::Tp2 => self.tp_graph_captured_signal_count(),
            WholeTokenGraph::PeerPush => self.tp_peer_push_captured_count(),
        };
        if recorded != barriers {
            self.abort_rank_graph_captures();
            return Err(HipError::new(
                0,
                &format!("whole-token graph captured {recorded} barriers, expected {barriers}"),
            ));
        }
        for rank in 0..self.devices.len() {
            let end = {
                let gpu = &mut self.devices[rank];
                match gpu.active_stream.as_ref() {
                    Some(stream) => gpu
                        .graphs
                        .end_graph_capture(&gpu.hip, gpu.device_id, stream),
                    None => Err(no_stream(rank)),
                }
            };
            if let Err(error) = end {
                self.abort_rank_graph_captures();
                return Err(error);
            }
        }
        for gpu in &mut self.devices {
            gpu.graphs.ar_forward_replay_enabled = true;
        }
        Ok(())
    }

    /// Discard every rank's captured AR graph and graph segments and leave
    /// capture mode. `mark_dirty` forces one direct token before the next
    /// capture.
    pub fn drop_rank_graphs(&mut self, mark_dirty: bool) {
        for gpu in &mut self.devices {
            gpu.graphs.drop_captured_graph(&gpu.hip, gpu.device_id);
            gpu.graphs.capture_mode = false;
            gpu.graphs.capture_blobs.clear();
            gpu.graphs.ar_forward_replay_enabled = false;
            if mark_dirty {
                gpu.graphs.ar_forward_kernel_dirty = true;
            }
        }
    }

    /// End any rank captures that started, discard every captured graph and
    /// segment, and force one direct token before another capture attempt.
    pub fn abort_rank_graph_captures(&mut self) {
        for gpu in &mut self.devices {
            if gpu.graphs.capture_mode {
                if let Some(stream) = gpu.active_stream.as_ref() {
                    gpu.graphs
                        .abort_graph_capture(&gpu.hip, gpu.device_id, stream);
                } else {
                    gpu.graphs.capture_mode = false;
                    gpu.graphs.capture_blobs.clear();
                }
            }
        }
        self.drop_rank_graphs(true);
    }

    /// Free the exact-gated TP4 signal tape after every captured rank graph has
    /// been invalidated. Idempotent so failed-load and ordinary unload paths can
    /// share it.
    pub fn free_tp_graph_signals(&mut self) -> HipResult<()> {
        let signals = std::mem::take(&mut self.tp_graph_signals);
        self.tp_graph_payloads.clear();
        let payload_host = self.tp_graph_payload_host.take();
        let mut first_error = None;
        for (rank, signal) in signals.into_iter().enumerate() {
            if let Err(error) = self.devices[rank]
                .bind_thread()
                .and_then(|_| self.devices[rank].hip.free(signal))
            {
                first_error.get_or_insert(error);
            }
        }
        if let Some(host) = payload_host {
            if let Err(error) = self.devices[0]
                .bind_thread()
                .and_then(|_| self.devices[0].hip.host_free(host as *mut c_void))
            {
                first_error.get_or_insert(error);
            }
        }
        if let Err(error) = self.free_tp_peer_push() {
            first_error.get_or_insert(error);
        }
        self.tp_graph_payload_bytes = 0;
        self.tp_graph_barrier_count = 0;
        self.tp_graph_capture_epoch = 0;
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn capture_tp_graph_barrier(&mut self) -> HipResult<()> {
        let epoch_index = self.tp_graph_capture_epoch;
        if epoch_index >= self.tp_graph_barrier_count {
            return Err(HipError::new(
                0,
                &format!(
                    "TP graph barrier epoch {epoch_index} exceeds prepared capacity {}",
                    self.tp_graph_barrier_count
                ),
            ));
        }
        let signals = &self.tp_graph_signals;
        let devices = &mut self.devices;
        let n = devices.len();
        if n == 2 {
            for rank in 0..n {
                devices[rank]
                    .tp_graph_signal_barrier_gfx1100(&signals[rank], &signals[1 - rank])?;
            }
            self.tp_graph_capture_epoch += 1;
            return Ok(());
        }
        let epoch = u32::try_from(epoch_index + 1)
            .map_err(|_| HipError::new(0, "TP graph barrier epoch exceeds u32"))?;
        for rank in 0..n {
            devices[rank].tp_graph_signal_store_gfx1201(&signals[rank], epoch)?;
        }
        for destination in 0..n {
            let peers: Vec<&DeviceBuffer> = (0..n)
                .filter(|&source| source != destination)
                .map(|source| &signals[source])
                .collect();
            if n == 3 {
                devices[destination].tp_graph_signal_wait2_gfx1201([peers[0], peers[1]], epoch)?;
            } else {
                devices[destination]
                    .tp_graph_signal_wait3_gfx1201([peers[0], peers[1], peers[2]], epoch)?;
            }
        }
        self.tp_graph_capture_epoch += 1;
        Ok(())
    }

    fn from_parts(devices: Vec<Gpu>, per_device: Vec<usize>, n_layers: usize) -> HipResult<Self> {
        debug_assert_eq!(per_device.iter().sum::<usize>(), n_layers);
        debug_assert_eq!(per_device.len(), devices.len());
        let n_devices = devices.len();
        let mut layer_to_device = Vec::with_capacity(n_layers);
        let mut band_starts = Vec::with_capacity(n_devices);
        let mut cursor = 0;
        for (dev_idx, &count) in per_device.iter().enumerate() {
            band_starts.push(cursor);
            for _ in 0..count {
                layer_to_device.push(dev_idx as u8);
            }
            cursor += count;
        }
        let peer_capable_pairs = query_pair_peer_capable(&devices)?;
        Ok(Self {
            rccl_comms: None,
            devices,
            layer_to_device,
            band_starts,
            mesh: DeviceMesh::rect(&[(DimKind::Pp, n_devices)]).expect("pp mesh cannot overflow"),
            peer_access_enabled: false,
            peer_capable_pairs,
            output_device: n_devices - 1,
            givens_cos_per_dev: Vec::new(),
            givens_sin_per_dev: Vec::new(),
            peer_ar_tmp: Vec::new(),
            peer_ar_tmp_bytes: 0,
            tp_exch16: Vec::new(),
            tp_exch16_slot_bytes: 0,
            host_ar_tmp: Vec::new(),
            active_peer_lease: None,
            peer_lease_buffers: Vec::new(),
            peer_lease_next_id: 0,
            peer_lease_quarantined: false,
            rank_barrier_events: Vec::new(),
            rank_done_events: Vec::new(),
            tp_graph_signals: Vec::new(),
            tp_graph_payloads: Vec::new(),
            tp_graph_payload_host: None,
            tp_graph_payload_bytes: 0,
            tp_graph_barrier_count: 0,
            tp_graph_capture_epoch: 0,
            tp_peer_push: None,
            mesh_execution: Default::default(),
        })
    }

    // ──────────────────────────────────────────────────────────────────
    // Tensor-parallel collectives (RCCL-backed). See
    // docs/plans/multi-gpu-tp-a3b.md §3.3 and the comm baseline at
    // docs/investigations/2026-05-28-tp-comm-baseline-hiptrx.md.
    // ──────────────────────────────────────────────────────────────────

    /// Lazily initialize RCCL communicators across all devices owned by
    /// this `Gpus`. Cached for process lifetime; subsequent calls are
    /// no-ops. `HIPFIRE_TP_USE_RCCL=0` short-circuits with a clear
    /// error so callers can fall through to a host-driven path (not
    /// yet implemented — Stage 2 follow-up).
    pub fn ensure_rccl(&mut self) -> HipResult<()> {
        if self.rccl_comms.is_some() {
            return Ok(());
        }
        if matches!(crate::config::get().tp_use_rccl, Some(false)) {
            return Err(HipError::new(
                0,
                "ensure_rccl: HIPFIRE_TP_USE_RCCL=0 — RCCL path opted out. \
                 Host-driven all-reduce fallback is not yet implemented \
                 (Stage 2 follow-up; see docs/plans/multi-gpu-tp-a3b.md).",
            ));
        }
        let device_ids: Vec<i32> = self.devices.iter().map(|d| d.device_id).collect();
        let comms = RcclComms::init_all(&device_ids).map_err(|e| {
            HipError::new(
                0,
                &format!(
                    "RcclComms::init_all(devices={:?}) failed: {}. \
                     Is librccl.so installed? On Debian/Ubuntu: \
                     `apt install rccl`; on ROCm install: \
                     `/opt/rocm/lib/librccl.so.1` must be present.",
                    device_ids, e
                ),
            )
        })?;
        self.rccl_comms = Some(comms);
        Ok(())
    }

    /// All-reduce-sum of f32 buffers across all ranks. `buffers[r]` must
    /// be a device pointer on `devices[r]` holding `count` f32 elements;
    /// after this call, each buffer holds the element-wise sum across
    /// all ranks. In-place (send == recv) — saves a memcpy and matches
    /// how the TP forward path uses the result.
    ///
    /// Requires each device to have an `active_stream` set (the stream
    /// the collective runs on). Synchronization is the caller's
    /// responsibility: this call enqueues the collective and returns
    /// immediately; the buffers are valid only after a subsequent
    /// `stream_synchronize` (or a downstream dispatch that's already
    /// ordered behind the same stream).
    pub fn all_reduce_sum_f32(&mut self, buffers: &[&DeviceBuffer], count: usize) -> HipResult<()> {
        if buffers.len() != self.devices.len() {
            return Err(HipError::new(
                0,
                &format!(
                    "all_reduce_sum_f32: buffers.len()={} != n_devices={}",
                    buffers.len(),
                    self.devices.len()
                ),
            ));
        }
        // Single-rank (TP=1) degenerate case: the all-reduce-sum over one
        // buffer is the identity — the buffer already holds the only rank's
        // partial. Short-circuit so the TP=1 EP path is a pure single-GPU
        // reference that exercises the full EP executor WITHOUT requiring
        // librccl (a 1-rank communicator would also work, but skipping it
        // keeps TP=1 dependency-free and the parity baseline trivially exact).
        if self.devices.len() == 1 {
            return Ok(());
        }
        self.ensure_rccl()?;

        // Borrow-check note: `self.rccl_comms.as_ref()` projects through
        // a single field, leaving `self.devices` independently
        // borrow-able for the per-rank stream lookup below.
        let rccl = self.rccl_comms.as_ref().expect("ensure_rccl populated it");

        rccl.group_start()
            .map_err(|e| HipError::new(0, &format!("ncclGroupStart: {e}")))?;
        for (r, buf) in buffers.iter().enumerate() {
            let dev = &self.devices[r];
            dev.bind_thread()?;
            let stream = dev.active_stream.as_ref().ok_or_else(|| {
                HipError::new(
                    0,
                    &format!(
                        "all_reduce_sum_f32: device {r} has no active_stream — \
                         set `gpus.devices[r].active_stream = Some(stream)` before calling.",
                    ),
                )
            })?;
            // SAFETY: `buf` is a live device buffer of `count` f32 on device
            // `r`, and `stream` is that device's active stream.
            unsafe {
                rccl.all_reduce_sum_f32(
                    r,
                    buf.as_ptr() as *const f32,
                    buf.as_ptr() as *mut f32,
                    count,
                    stream.raw_ptr(),
                )
            }
            .map_err(|e| HipError::new(0, &format!("ncclAllReduce rank={r}: {e}")))?;
        }
        rccl.group_end()
            .map_err(|e| HipError::new(0, &format!("ncclGroupEnd: {e}")))?;
        Ok(())
    }

    /// Host-staged all-reduce-sum of f32 buffers across all ranks. No
    /// cross-device HIP copy or RCCL is used — this is the correctness-first
    /// fallback for mixed dense TP topologies where peer access is asymmetric
    /// (e.g. physical GPU2 unreachable). Each rank's `active_stream` is
    /// explicitly synchronized so the producer's partial is visible, then
    /// `memcpy_dtoh` downloads each partial into persistent pageable host
    /// staging (`host_ar_tmp`), an exact left-associated sum
    /// `rank0+rank1+...` is reduced into row 0, and the resulting bytes are
    /// synchronously `memcpy_htod`-uploaded to every rank buffer. On steady
    /// state after the maximum `count` has been seen, no allocation occurs:
    /// the outer vec is sized to `N` and each row is `resize`-grown only when
    /// `count` exceeds its current length.
    pub fn all_reduce_sum_f32_host(
        &mut self,
        buffers: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        let n = self.devices.len();
        if buffers.len() != n {
            return Err(HipError::new(
                0,
                &format!(
                    "all_reduce_sum_f32_host: buffers.len()={} != n_devices={n}",
                    buffers.len()
                ),
            ));
        }
        if n == 1 {
            return Ok(());
        }
        let bytes = count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| HipError::new(0, "all_reduce_sum_f32_host: count overflow"))?;
        for (rank, buffer) in buffers.iter().enumerate() {
            if buffer.size() < bytes {
                return Err(HipError::new(
                    0,
                    &format!(
                        "all_reduce_sum_f32_host: rank {rank} buffer bytes {} < required {bytes}",
                        buffer.size()
                    ),
                ));
            }
        }
        // Persistent pageable host staging: grow outer to N, each row to at
        // least `count` f32. Steady state after max count does no alloc.
        if self.host_ar_tmp.len() != n {
            self.host_ar_tmp.resize_with(n, Vec::new);
        }
        for row in &mut self.host_ar_tmp {
            if row.len() < count {
                row.resize(count, 0.0);
            }
        }
        if bytes == 0 {
            return Ok(());
        }
        // D2H: synchronize producer stream, then download into row's prefix.
        // Preserve first error immediately — no partial-success claim.
        // Bounded sync: a hung producer stream becomes a reportable error
        // naming the last kernel launched on that device instead of hanging
        // the collective forever. Every other sync in this file keeps its
        // existing unbounded semantics.
        // On `Err` the producer work is STILL OUTSTANDING (the deadline only
        // stops waiting, it never cancels the GPU): `?` aborts the collective
        // here, skipping the download below, so we never read a buffer its
        // kernel may still be writing. The device must be treated as suspect
        // by the caller — no retry on this stream without a reset path.
        for r in 0..n {
            let dev = &self.devices[r];
            dev.bind_thread()?;
            if dev.active_stream.is_none() {
                return Err(HipError::new(
                    0,
                    &format!(
                        "all_reduce_sum_f32_host: device {r} has no active_stream — \
                         set `gpus.devices[r].active_stream = Some(stream)` before calling.",
                    ),
                ));
            }
            dev.sync_with_deadline(Gpu::GPU_SYNC_DEADLINE)?;
            // SAFETY: row.len() >= count ensured above, so first `count` f32
            // (bytes) lie within the Vec's initialized length. The derived
            // `[u8]` slice is exactly `bytes` and is bounded to that prefix.
            let dst: &mut [u8] = unsafe {
                let ptr = self.host_ar_tmp[r].as_mut_ptr() as *mut u8;
                std::slice::from_raw_parts_mut(ptr, bytes)
            };
            dev.hip.memcpy_dtoh(dst, buffers[r])?;
        }
        // Exact left-associated reduction into row 0: rank0+rank1+...
        Self::host_reduce_rows(&mut self.host_ar_tmp, count);
        // H2D: synchronously upload row0's summed prefix to every rank.
        // SAFETY: row0.len() >= count, bytes bounded to first count f32.
        let src: &[u8] = unsafe {
            let ptr = self.host_ar_tmp[0].as_ptr() as *const u8;
            std::slice::from_raw_parts(ptr, bytes)
        };
        for r in 0..n {
            let dev = &self.devices[r];
            dev.bind_thread()?;
            dev.hip.memcpy_htod(buffers[r], src)?;
        }
        Ok(())
    }

    /// Pure left-associated host reduction for `all_reduce_sum_f32_host`.
    /// Sums rows 1..N element-wise into row 0 in rank order:
    /// `row0 = ((row0 + row1) + row2) + ...` over the first `count` f32.
    /// Tail beyond `count` is untouched (count-prefix behavior). No HIP.
    fn host_reduce_rows(rows: &mut [Vec<f32>], count: usize) {
        if rows.len() <= 1 || count == 0 {
            return;
        }
        // Clamp count to each row's actual length (callers guarantee len >= count).
        let count = count.min(rows[0].len());
        let (first, rest) = rows.split_at_mut(1);
        let acc = &mut first[0][..count];
        for other in rest.iter_mut() {
            let src = &other[..count];
            for i in 0..count {
                // Left-associated: acc accumulates in rank order.
                acc[i] += src[i];
            }
        }
    }

    /// Allocate unleased peer-rooted all-reduce scratch before enabling peer
    /// access. ROCm does not retroactively map allocations made after
    /// `hipDeviceEnablePeerAccess`, so callers that may use this scratch on
    /// peer-capable links must reserve their maximum reduction size first.
    pub fn reserve_peer_reduce_scratch(&mut self, bytes: usize) -> HipResult<()> {
        self.ensure_peer_ar_tmp(bytes)
    }

    /// Free unleased peer-rooted all-reduce scratch on owning devices.
    ///
    /// Idempotent: empty scratch zeroes `peer_ar_tmp_bytes` and returns `Ok`.
    /// Refuses while a unique peer lease is active or retained lease buffers
    /// remain.
    ///
    /// Safety order: bind + `device_synchronize` every owning device first so
    /// scratch is not in pending GPU work, then free. A bind/sync failure
    /// quarantines and returns the first error **without** freeing — residual
    /// rows and `peer_ar_tmp_bytes` stay intact for a later retry once the
    /// device is bindable/quiescent again. A free-phase failure also
    /// quarantines; any row that could not be taken remains nonempty and
    /// bytes stay nonzero while residual buffers exist.
    pub fn free_peer_reduce_scratch(&mut self) -> HipResult<()> {
        if self.active_peer_lease.is_some() || !self.peer_lease_buffers.is_empty() {
            return Err(HipError::new(
                0,
                "free_peer_reduce_scratch: peer scratch is leased — refuse free while a lease lives",
            ));
        }
        self.free_tp_exch16()?;
        if self.peer_ar_tmp.is_empty() {
            self.peer_ar_tmp_bytes = 0;
            return Ok(());
        }

        // Phase 1: drain every owning device before any hipFree.
        let mut first_err: Option<HipError> = None;
        let n = self.peer_ar_tmp.len();
        for r in 0..n {
            if let Err(error) = self.devices[r].bind_thread() {
                first_err.get_or_insert(error);
                continue;
            }
            if let Err(error) = self.devices[r].hip.device_synchronize() {
                first_err.get_or_insert(error);
            }
        }
        if let Some(e) = first_err {
            self.peer_lease_quarantined = true;
            // Residual rows + bytes intentionally left for retry.
            return Err(e);
        }

        // Phase 2: free only after all owners are known quiescent.
        for r in 0..n {
            if let Err(error) = self.devices[r].bind_thread() {
                first_err.get_or_insert(error);
                continue;
            }
            for buffer in std::mem::take(&mut self.peer_ar_tmp[r]) {
                if let Err(error) = self.devices[r].hip.free(buffer) {
                    first_err.get_or_insert(error);
                }
            }
        }
        if let Some(e) = first_err {
            self.peer_lease_quarantined = true;
            if self.peer_ar_tmp.iter().all(|row| row.is_empty()) {
                self.peer_ar_tmp.clear();
                self.peer_ar_tmp_bytes = 0;
            }
            return Err(e);
        }
        self.peer_ar_tmp.clear();
        self.peer_ar_tmp_bytes = 0;
        self.peer_lease_quarantined = false;
        Ok(())
    }

    /// Ensure `peer_ar_tmp[r]` holds `n-1` buffers of at least `bytes` on each
    /// device. Lazily allocates; grows (freeing the old set) if `bytes` exceeds
    /// the current size. No-op for `n <= 1`. Fails while a unique peer lease
    /// is active or quarantined — the leased path owns the scratch exclusively.
    fn ensure_peer_ar_tmp(&mut self, bytes: usize) -> HipResult<()> {
        if self.active_peer_lease.is_some()
            || self.peer_lease_quarantined
            || !self.peer_lease_buffers.is_empty()
        {
            return Err(HipError::new(
                0,
                "ensure_peer_ar_tmp: peer scratch is leased — unleased reduce/resize is forbidden while a lease lives",
            ));
        }
        let n = self.devices.len();
        if n <= 1 {
            return Ok(());
        }
        if !self.peer_ar_tmp.is_empty() && self.peer_ar_tmp_bytes >= bytes {
            return Ok(());
        }
        // Free the old (too-small) set via the drain-before-free path so
        // hipFree never races pending GPU work on these buffers.
        if !self.peer_ar_tmp.is_empty() {
            self.free_peer_reduce_scratch()?;
        }

        let mut all = Vec::with_capacity(n);
        for r in 0..n {
            self.devices[r].bind_thread()?;
            let mut row = Vec::with_capacity(n - 1);
            for _ in 0..(n - 1) {
                match self.devices[r].hip.malloc(bytes) {
                    Ok(buf) => row.push(buf),
                    Err(e) => {
                        // Roll back everything allocated so far on its owning device.
                        let mut first_err: Option<HipError> = Some(e);
                        for buf in row {
                            if let Err(fe) = self.devices[r]
                                .bind_thread()
                                .and_then(|_| self.devices[r].hip.free(buf))
                            {
                                first_err.get_or_insert(fe);
                            }
                        }
                        for (rr, rrow) in all.into_iter().enumerate() {
                            let _ = self.devices[rr].bind_thread();
                            for buf in rrow {
                                if let Err(fe) = self.devices[rr].hip.free(buf) {
                                    first_err.get_or_insert(fe);
                                }
                            }
                            let _ = self.devices[rr].hip.device_synchronize();
                        }
                        let _ = self.devices[r].hip.device_synchronize();
                        if first_err.is_some() {
                            self.peer_lease_quarantined = true;
                        }
                        return Err(first_err.unwrap());
                    }
                }
            }
            all.push(row);
        }
        self.peer_ar_tmp = all;
        self.peer_ar_tmp_bytes = bytes;
        Ok(())
    }

    /// Acquire an exclusive peer-rooted scratch lease for `bytes` per reduction.
    ///
    /// Allocates exactly `N` rows of `N-1` buffers (3 per rank, 12 total for
    /// TP4) on their owning devices. Rejects a second concurrent owner and
    /// quarantined state. Partial allocation rolls back on owning devices,
    /// binds/synchronizes owners, attempts every free, and preserves the
    /// first error. The returned `PeerReduceScratchLease` is opaque,
    /// non-Clone/non-Copy, and must be passed to leased reduce/release.
    pub fn acquire_peer_reduce_scratch(
        &mut self,
        bytes: usize,
    ) -> HipResult<PeerReduceScratchLease> {
        if self.peer_lease_quarantined {
            return Err(HipError::new(
                0,
                "acquire_peer_reduce_scratch: scratch is quarantined after a prior free failure",
            ));
        }
        if self.active_peer_lease.is_some() {
            return Err(HipError::new(
                0,
                "acquire_peer_reduce_scratch: a lease is already active — second owner rejected",
            ));
        }
        if !self.peer_ar_tmp.is_empty() {
            return Err(HipError::new(
                0,
                "acquire_peer_reduce_scratch: unleased scratch is live — free it before acquiring a lease",
            ));
        }
        let n = self.devices.len();
        if n <= 1 {
            // Degenerate: still issue a lease but allocate nothing.
            let id = self
                .peer_lease_next_id
                .checked_add(1)
                .ok_or_else(|| HipError::new(0, "lease id overflow"))?;
            self.peer_lease_next_id = id;
            let lease = PeerReduceScratchLease {
                id,
                bytes,
                rank_count: n,
                _private: (),
            };
            self.active_peer_lease = Some(ActivePeerLease {
                id,
                bytes,
                rank_count: n,
            });
            self.peer_lease_buffers = Vec::new();
            return Ok(lease);
        }
        // Validate overflow for diagnostics via shared helper (pure).
        let _per_rank = peer_reduce_scratch_bytes_per_rank(n, bytes).ok_or_else(|| {
            HipError::new(
                0,
                "acquire_peer_reduce_scratch: overflow in per-rank projection",
            )
        })?;
        let mut all: Vec<Vec<DeviceBuffer>> = Vec::with_capacity(n);
        let mut first_err: Option<HipError> = None;
        for r in 0..n {
            if let Err(e) = self.devices[r].bind_thread() {
                first_err.get_or_insert(e);
                break;
            }
            let mut row = Vec::with_capacity(n - 1);
            for _ in 0..(n - 1) {
                match self.devices[r].hip.malloc(bytes) {
                    Ok(buf) => row.push(buf),
                    Err(e) => {
                        first_err.get_or_insert(e);
                        break;
                    }
                }
            }
            if first_err.is_some() {
                all.push(row);
                break;
            }
            all.push(row);
            if all.len() != r + 1 {
                break;
            }
        }
        if let Some(e) = first_err {
            // Roll back every allocated row on its owning device, bind/sync, preserve first error.
            let mut rollback_first: Option<HipError> = Some(e);
            for (rr, rrow) in all.into_iter().enumerate() {
                if let Err(be) = self.devices[rr].bind_thread() {
                    rollback_first.get_or_insert(be);
                    continue;
                }
                for buf in rrow {
                    if let Err(fe) = self.devices[rr].hip.free(buf) {
                        rollback_first.get_or_insert(fe);
                    }
                }
                if let Err(se) = self.devices[rr].hip.device_synchronize() {
                    rollback_first.get_or_insert(se);
                }
            }
            self.peer_lease_quarantined = true;
            return Err(rollback_first.unwrap());
        }
        if all.len() != n {
            // Defensive: ensure we built N rows.
            let mut rb_first: Option<HipError> = None;
            for (rr, rrow) in all.into_iter().enumerate() {
                let _ = self.devices[rr].bind_thread();
                for buf in rrow {
                    if let Err(fe) = self.devices[rr].hip.free(buf) {
                        rb_first.get_or_insert(fe);
                    }
                }
                let _ = self.devices[rr].hip.device_synchronize();
            }
            self.peer_lease_quarantined = true;
            return Err(rb_first.unwrap_or_else(|| {
                HipError::new(0, "acquire_peer_reduce_scratch: incomplete allocation")
            }));
        }
        let id = self
            .peer_lease_next_id
            .checked_add(1)
            .ok_or_else(|| HipError::new(0, "lease id overflow"))?;
        self.peer_lease_next_id = id;
        self.active_peer_lease = Some(ActivePeerLease {
            id,
            bytes,
            rank_count: n,
        });
        self.peer_lease_buffers = all;
        Ok(PeerReduceScratchLease {
            id,
            bytes,
            rank_count: n,
            _private: (),
        })
    }

    /// Release an active peer lease, freeing its scratch on owning devices.
    ///
    /// Binds and synchronizes every owning device, attempts every free,
    /// preserves the first error, and clears the active lease only after
    /// complete success. A failed release quarantines the scratch so no
    /// future owner can use a partially freed set.
    pub fn release_peer_reduce_scratch(&mut self, lease: &PeerReduceScratchLease) -> HipResult<()> {
        let active = self
            .active_peer_lease
            .as_ref()
            .ok_or_else(|| HipError::new(0, "release_peer_reduce_scratch: no active lease"))?;
        if active.id != lease.id {
            return Err(HipError::new(
                0,
                &format!(
                    "release_peer_reduce_scratch: lease id {} != active {}",
                    lease.id, active.id
                ),
            ));
        }
        if active.bytes != lease.bytes || active.rank_count != lease.rank_count {
            return Err(HipError::new(
                0,
                "release_peer_reduce_scratch: lease bytes/rank_count mismatch",
            ));
        }
        if lease.rank_count != self.devices.len() {
            return Err(HipError::new(
                0,
                &format!(
                    "release_peer_reduce_scratch: lease rank_count {} != n_devices {}",
                    lease.rank_count,
                    self.devices.len()
                ),
            ));
        }
        let buffers = std::mem::take(&mut self.peer_lease_buffers);
        let mut first_err: Option<HipError> = None;
        for (r, row) in buffers.into_iter().enumerate() {
            if let Err(e) = self.devices[r].bind_thread() {
                first_err.get_or_insert(e);
                continue;
            }
            for buf in row {
                if let Err(e) = self.devices[r].hip.free(buf) {
                    first_err.get_or_insert(e);
                }
            }
            if let Err(e) = self.devices[r].hip.device_synchronize() {
                first_err.get_or_insert(e);
            }
        }
        if let Some(e) = first_err {
            self.peer_lease_quarantined = true;
            // Keep the active lease so no future acquire can succeed without quarantine clear.
            // Buffers already taken; leave empty to prevent use.
            return Err(e);
        }
        self.active_peer_lease = None;
        self.peer_lease_quarantined = false;
        Ok(())
    }

    /// All-reduce-sum of f32 buffers across all ranks via **direct peer copy +
    /// local add** — bypassing RCCL. On consumer/prosumer RDNA P2P (no xGMI,
    /// e.g. hiptrx 4× gfx1201), `ncclAllReduce` costs ~40 ms/call for these
    /// small/medium messages regardless of NCCL_PROTO/CHANNELS/BUFFSIZE/
    /// SOCKET_IFNAME, while this path is ~1 ms. Used by EP prefill and TP; EP
    /// decode's tiny per-token reduce stays on RCCL (already fast). PP never
    /// all-reduces (it uses `boundary_copy` point-to-point).
    ///
    /// Algorithm (N-rank, race-free): **phase 1** copies every OTHER rank's
    /// ORIGINAL buffer into a local temp (all reads, no writes); a barrier
    /// (`wait_boundary`); **phase 2** adds the peer temps into the local buffer.
    /// All-reads-before-writes ⇒ no cross-device read/write race. `n==1` is the
    /// identity (no-op). Requires peer access (caller's `enable_peer_all`) for
    /// the fast P2P path; without it `boundary_copy` host-stages (slower but
    /// correct). In-place: `buffers[r]` is both input and output.
    pub fn all_reduce_sum_f32_peer(
        &mut self,
        buffers: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        if self.active_peer_lease.is_some()
            || self.peer_lease_quarantined
            || !self.peer_lease_buffers.is_empty()
        {
            return Err(HipError::new(
                0,
                "all_reduce_sum_f32_peer: peer scratch is leased — use leased API or release lease",
            ));
        }
        let n = self.devices.len();
        if buffers.len() != n {
            return Err(HipError::new(
                0,
                &format!(
                    "all_reduce_sum_f32_peer: buffers.len()={} != n_devices={n}",
                    buffers.len()
                ),
            ));
        }
        if n == 1 {
            return Ok(());
        }
        let bytes = count * 4;
        self.ensure_peer_ar_tmp(bytes)?;
        // Phase 1: read every peer's ORIGINAL buffer into a local temp.
        let mut evts = Vec::with_capacity(n * (n - 1));
        for r in 0..n {
            let mut slot = 0usize;
            for j in 0..n {
                if j == r {
                    continue;
                }
                let evt =
                    self.boundary_copy(j, r, buffers[j], &self.peer_ar_tmp[r][slot], bytes)?;
                evts.push(evt);
                slot += 1;
            }
        }
        for evt in evts {
            self.wait_boundary(evt)?;
        }

        // Phase 2: add the peer temps into each rank's buffer.
        for r in 0..n {
            let dst = GpuTensor {
                buf: unsafe { buffers[r].alias() },
                shape: vec![count],
                dtype: DType::F32,
            };
            let srcs: Vec<GpuTensor> = (0..n - 1)
                .map(|slot| GpuTensor {
                    buf: unsafe { self.peer_ar_tmp[r][slot].alias() },
                    shape: vec![count],
                    dtype: DType::F32,
                })
                .collect();
            self.devices[r].bind_thread()?;
            for src in &srcs {
                self.devices[r].add_inplace_f32(&dst, src)?;
            }
        }
        Ok(())
    }

    /// Deterministic rooted peer all-reduce for batched TP activations.
    ///
    /// Every rank observes the exact same left-associated sum
    /// `rank0 + rank1 + ... + rankN`: peer inputs are first copied into
    /// rank 0 scratch, rank 0 accumulates them in rank order, and the result
    /// is broadcast back to every peer. This both avoids rank-dependent
    /// floating-point order and cuts peer traffic from `N * (N - 1)` copies
    /// to `2 * (N - 1)` copies. Buffers are updated in place.
    pub fn all_reduce_sum_f32_peer_rooted(
        &mut self,
        buffers: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        self.reduce_sum_f32_peer_rooted_impl(buffers, None, count, "all_reduce_sum_f32_peer_rooted")
    }

    /// Deterministically reduce rank-local partials, add the completed sum to
    /// rank 0's residual, then broadcast that completed residual to every rank.
    ///
    /// The arithmetic order is `(((partial0 + partial1) + ...) + residual0)`.
    /// Peer residuals are overwritten by the root result, avoiding one local
    /// residual-add kernel on every non-root rank.
    pub fn all_reduce_sum_f32_peer_rooted_add(
        &mut self,
        partials: &[&DeviceBuffer],
        residuals: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        self.reduce_sum_f32_peer_rooted_impl(
            partials,
            Some(residuals),
            count,
            "all_reduce_sum_f32_peer_rooted_add",
        )
    }

    fn reduce_sum_f32_peer_rooted_impl(
        &mut self,
        partials: &[&DeviceBuffer],
        residuals: Option<&[&DeviceBuffer]>,
        count: usize,
        operation: &'static str,
    ) -> HipResult<()> {
        if self.active_peer_lease.is_some()
            || self.peer_lease_quarantined
            || !self.peer_lease_buffers.is_empty()
        {
            return Err(HipError::new(
                0,
                &format!("{operation}: peer scratch is leased — use the leased reduction API"),
            ));
        }
        let n = self.devices.len();
        if partials.len() != n {
            return Err(HipError::new(
                0,
                &format!(
                    "{operation}: partials.len()={} != n_devices={n}",
                    partials.len()
                ),
            ));
        }
        if let Some(outputs) = residuals {
            if outputs.len() != n {
                return Err(HipError::new(
                    0,
                    &format!(
                        "{operation}: residuals.len()={} != n_devices={n}",
                        outputs.len()
                    ),
                ));
            }
        }
        if count == 0 {
            return Ok(());
        }
        let bytes = count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| HipError::new(0, &format!("{operation}: byte count overflow")))?;
        for (rank, buffer) in partials.iter().enumerate() {
            if buffer.size() < bytes {
                return Err(HipError::new(
                    0,
                    &format!(
                        "{operation}: partial rank {rank} has {} bytes, needs {bytes}",
                        buffer.size()
                    ),
                ));
            }
        }
        if let Some(outputs) = residuals {
            for (rank, buffer) in outputs.iter().enumerate() {
                if buffer.size() < bytes {
                    return Err(HipError::new(
                        0,
                        &format!(
                            "{operation}: residual rank {rank} has {} bytes, needs {bytes}",
                            buffer.size()
                        ),
                    ));
                }
            }
        }
        if n == 1 {
            if let Some(outputs) = residuals {
                let partial = GpuTensor {
                    buf: unsafe { partials[0].alias() },
                    shape: vec![count],
                    dtype: DType::F32,
                };
                let residual = GpuTensor {
                    buf: unsafe { outputs[0].alias() },
                    shape: vec![count],
                    dtype: DType::F32,
                };
                self.devices[0].bind_thread()?;
                self.devices[0].add_f32(&residual, &partial, &residual)?;
            }
            return Ok(());
        }
        // Null-stream / mixed-stream / non-peer fallback uses boundary_copy
        // (explicit host staging when bidirectional peer access is absent).
        // The active fast path requires every rank stream and bidirectional peer access.
        let all_active =
            self.all_pairs_peer_capable() && self.devices.iter().all(|d| d.active_stream.is_some());
        if !all_active {
            self.ensure_peer_ar_tmp(bytes)?;

            let mut gather_events = Vec::with_capacity(n - 1);
            for rank in 1..n {
                gather_events.push(self.boundary_copy(
                    rank,
                    0,
                    partials[rank],
                    &self.peer_ar_tmp[0][rank - 1],
                    bytes,
                )?);
            }
            for event in gather_events {
                self.wait_boundary(event)?;
            }

            let root_partial = GpuTensor {
                buf: unsafe { partials[0].alias() },
                shape: vec![count],
                dtype: DType::F32,
            };
            self.devices[0].bind_thread()?;
            for slot in 0..n - 1 {
                let peer = GpuTensor {
                    buf: unsafe { self.peer_ar_tmp[0][slot].alias() },
                    shape: vec![count],
                    dtype: DType::F32,
                };
                self.devices[0].add_inplace_f32(&root_partial, &peer)?;
            }

            let broadcast = if let Some(outputs) = residuals {
                let root_residual = GpuTensor {
                    buf: unsafe { outputs[0].alias() },
                    shape: vec![count],
                    dtype: DType::F32,
                };
                self.devices[0].add_f32(&root_residual, &root_partial, &root_residual)?;
                outputs
            } else {
                partials
            };
            let mut broadcast_events = Vec::with_capacity(n - 1);
            for rank in 1..n {
                broadcast_events.push(self.boundary_copy(
                    0,
                    rank,
                    broadcast[0],
                    broadcast[rank],
                    bytes,
                )?);
            }
            for event in broadcast_events {
                self.wait_boundary(event)?;
            }
            return Ok(());
        }

        // Active-stream fast path: reuse rank_barrier_events, destination-owned
        // peer copies, no per-call event create/destroy and no gather/broadcast Vecs.
        let result = (|| -> HipResult<()> {
            // Scratch + full lifetime event pool before any partial mutation.
            self.ensure_peer_ar_tmp(bytes)?;
            self.ensure_rank_barrier_events()?;

            // 1. Record each non-root E[r] after its local producer.
            //    Root FIFO already orders its own producer work.
            for rank in 1..n {
                let gpu = &self.devices[rank];
                gpu.bind_thread()?;
                let stream = gpu.active_stream.as_ref().ok_or_else(|| {
                    HipError::new(
                        0,
                        &format!("{operation}: device {rank} lost its active_stream"),
                    )
                })?;
                gpu.hip
                    .event_record(&self.rank_barrier_events[rank], Some(stream))?;
            }

            // 2. Root waits each CURRENT E[r], then destination-owned gather
            //    peer copies onto the ROOT stream into peer_ar_tmp[0][r-1].
            let root_dev_id = self.devices[0].device_id;
            for rank in 1..n {
                let src_dev_id = self.devices[rank].device_id;
                self.devices[0].bind_thread()?;
                let root_stream = self.devices[0].active_stream.as_ref().ok_or_else(|| {
                    HipError::new(0, &format!("{operation}: rank 0 lost its active_stream"))
                })?;
                self.devices[0]
                    .hip
                    .stream_wait_event(root_stream, &self.rank_barrier_events[rank])?;
                self.devices[0].hip.memcpy_peer_async(
                    &self.peer_ar_tmp[0][rank - 1],
                    root_dev_id,
                    partials[rank],
                    src_dev_id,
                    bytes,
                    root_stream,
                )?;
            }

            // 3. Unchanged rank-order left fold on root, optional residual-add.
            let root_partial = GpuTensor {
                buf: unsafe { partials[0].alias() },
                shape: vec![count],
                dtype: DType::F32,
            };
            self.devices[0].bind_thread()?;
            for slot in 0..n - 1 {
                let peer = GpuTensor {
                    buf: unsafe { self.peer_ar_tmp[0][slot].alias() },
                    shape: vec![count],
                    dtype: DType::F32,
                };
                self.devices[0].add_inplace_f32(&root_partial, &peer)?;
            }

            let broadcast = if let Some(outputs) = residuals {
                let root_residual = GpuTensor {
                    buf: unsafe { outputs[0].alias() },
                    shape: vec![count],
                    dtype: DType::F32,
                };
                self.devices[0].add_f32(&root_residual, &root_partial, &root_residual)?;
                outputs
            } else {
                partials
            };

            // Root-ready: record E[0] after sum/residual production.
            {
                self.devices[0].bind_thread()?;
                let root_stream = self.devices[0].active_stream.as_ref().ok_or_else(|| {
                    HipError::new(0, &format!("{operation}: rank 0 lost its active_stream"))
                })?;
                self.devices[0]
                    .hip
                    .event_record(&self.rank_barrier_events[0], Some(root_stream))?;
            }

            // 4. Each destination waits CURRENT E[0], peer-copies root result
            //    ON the destination stream, then records E[r] after the copy.
            //    Failures exit before reverse waits so we never wait an
            //    unrecorded broadcast generation.
            let root_dev_id = self.devices[0].device_id;
            for rank in 1..n {
                let dst_gpu = &self.devices[rank];
                let dst_dev_id = dst_gpu.device_id;
                dst_gpu.bind_thread()?;
                let dst_stream = dst_gpu.active_stream.as_ref().ok_or_else(|| {
                    HipError::new(
                        0,
                        &format!("{operation}: device {rank} lost its active_stream"),
                    )
                })?;
                dst_gpu
                    .hip
                    .stream_wait_event(dst_stream, &self.rank_barrier_events[0])?;
                dst_gpu.hip.memcpy_peer_async(
                    broadcast[rank],
                    dst_dev_id,
                    broadcast[0],
                    root_dev_id,
                    bytes,
                    dst_stream,
                )?;
                dst_gpu
                    .hip
                    .event_record(&self.rank_barrier_events[rank], Some(dst_stream))?;
            }

            // 5. Reverse source-reuse: root waits each CURRENT E[r] so later
            //    root overwrites cannot race destination peer reads.
            {
                self.devices[0].bind_thread()?;
                let root_stream = self.devices[0].active_stream.as_ref().ok_or_else(|| {
                    HipError::new(0, &format!("{operation}: rank 0 lost its active_stream"))
                })?;
                for rank in 1..n {
                    self.devices[0]
                        .hip
                        .stream_wait_event(root_stream, &self.rank_barrier_events[rank])?;
                }
            }

            Ok(())
        })();

        if let Err(error) = result {
            // Best-effort drain every active rank stream (caller may already
            // have producer work queued). Never wait unrecorded generations.
            for rank in 0..n {
                let gpu = &self.devices[rank];
                let _ = gpu.bind_thread();
                if let Some(stream) = gpu.active_stream.as_ref() {
                    let _ = gpu.hip.stream_synchronize(stream);
                }
            }
            return Err(error);
        }
        Ok(())
    }

    /// Symmetric direct-peer-read all-reduce with fused residual add.
    ///
    /// Replaces the rooted gather/fold/broadcast for dense TP=2: every rank
    /// reads the peer's partial directly via P2P mapping inside
    /// `add_peer_residual_f32` (`x += p_first + p_second`), so there are no
    /// full-size memcpys, no root bottleneck, and no idle ranks. Designed for
    /// n ranks reading n-1 peers but only enabled for n == 2; anything else,
    /// or any rank without an `active_stream`, falls back to
    /// `reduce_sum_f32_peer_rooted_impl`. The EP leased path is untouched.
    ///
    /// Protocol per rank r (peer q), all on each rank's own `active_stream`:
    /// (a) record `E_prod[r]` after the producer (the caller has already
    ///     enqueued the partial-producing GEMM);
    /// (b) `stream_wait_event(E_prod[q])` so the peer's partial is ready;
    /// (c) launch `add_peer_residual_f32(x_r, p_first, p_second)` where
    ///     p_first is always rank 0's partial and p_second rank 1's, so both
    ///     ranks evaluate `p0 + p1` in rank order — bit-identical to the
    ///     rooted fold and to each other;
    /// (d) record `E_done[r]` after the consumer;
    /// (e) `stream_wait_event(E_done[q])` so rank r does not overwrite `p_r`
    ///     on the next layer while the peer may still be reading it.
    /// No host waits, no memcpy, no root. Validation and error shape match
    /// the rooted impl.
    pub fn all_reduce_sum_f32_peer_direct_add(
        &mut self,
        partials: &[&DeviceBuffer],
        residuals: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        self.all_reduce_sum_f32_peer_direct_add_impl(partials, residuals, count, None)
    }

    /// Symmetric direct-peer-read all-reduce for a caller that alternates two
    /// distinct partial buffers on every invocation.
    ///
    /// `partial_slot` must alternate `0, 1, 0, 1, ...`; slot 0 uses
    /// `rank_barrier_events`, slot 1 uses `rank_done_events`. Because a rank
    /// cannot produce the next slot until its own consumer of the previous
    /// slot has completed, waiting for the peer's next producer event also
    /// proves that the peer has finished reading the previous slot. This
    /// removes the ordinary protocol's per-invocation done-event record and
    /// reverse wait without changing arithmetic or operand order.
    ///
    /// The caller owns the alternation contract. Use
    /// [`Self::all_reduce_sum_f32_peer_direct_add`] when the same partial
    /// buffer may be reused by consecutive calls.
    pub fn all_reduce_sum_f32_peer_direct_add_alternating(
        &mut self,
        partials: &[&DeviceBuffer],
        residuals: &[&DeviceBuffer],
        count: usize,
        partial_slot: usize,
    ) -> HipResult<()> {
        if partial_slot > 1 {
            return Err(HipError::new(
                0,
                "all_reduce_sum_f32_peer_direct_add_alternating: partial_slot must be 0 or 1",
            ));
        }
        self.all_reduce_sum_f32_peer_direct_add_impl(partials, residuals, count, Some(partial_slot))
    }

    /// Row-parallel TP residual reduction over peer access:
    /// `residual[r] += partial[0] + partial[1] + ...` in rank order on every
    /// rank.
    ///
    /// Two ranks take the symmetric direct-peer read
    /// ([`Self::all_reduce_sum_f32_peer_direct_add`]); any other rank count
    /// (or no peer access) uses the rooted
    /// gather/fold/broadcast. `partial_slot` is `Some(0 | 1)` only when the
    /// caller alternates two distinct partial buffers on consecutive calls;
    /// with the alternating protocol effectively enabled for this mesh
    /// (`HIPFIRE_TP_PEER_ALTERNATING`, unset: follows the per-arch graph default)
    /// such calls take [`Self::all_reduce_sum_f32_peer_direct_add_alternating`],
    /// which is also the only reduction the TP2 whole-token graph can
    /// capture. `None`, or the protocol disabled, keeps the ordinary
    /// protocol. Every route computes the same rank-ordered sum.
    ///
    /// `HIPFIRE_TP_EXCHANGE` (see [`tp_exchange`]) selects what the ranks
    /// exchange: 16-bit partials (each rank converts its f32 partial once,
    /// every rank sums the rounded, rank-ordered partials in f32 into its f32
    /// residual) or the f32 partials themselves. The default `auto` picks per
    /// `rows` and rank count ([`tp_exchange::auto_exchange`]); `rows` is the
    /// row count of the reduction (`count` = `rows` x dim). The 16-bit route covers the TP2 direct-peer read,
    /// the TP2 whole-token graph and the rooted TP>2 fold alike, so the hand
    /// and the generic dense TP routes, which both reduce through here and
    /// through `executor::peer_reduce`, add identical bytes.
    pub fn all_reduce_sum_f32_peer_add_routed(
        &mut self,
        partials: &[&DeviceBuffer],
        residuals: &[&DeviceBuffer],
        rows: usize,
        count: usize,
        partial_slot: Option<usize>,
    ) -> HipResult<()> {
        if let Some(fmt) = self.tp_exchange16_for(rows, count) {
            return self.all_reduce_peer_add16(fmt, partials, residuals, count, partial_slot);
        }
        if self.devices.len() != 2 || !self.peer_access_enabled {
            return self.all_reduce_sum_f32_peer_rooted_add(partials, residuals, count);
        }
        match partial_slot {
            Some(slot) if self.tp_peer_alternating_effective() => self
                .all_reduce_sum_f32_peer_direct_add_alternating(partials, residuals, count, slot),
            _ => self.all_reduce_sum_f32_peer_direct_add(partials, residuals, count),
        }
    }

    fn all_reduce_sum_f32_peer_direct_add_impl(
        &mut self,
        partials: &[&DeviceBuffer],
        residuals: &[&DeviceBuffer],
        count: usize,
        alternating_slot: Option<usize>,
    ) -> HipResult<()> {
        let operation = if alternating_slot.is_some() {
            "all_reduce_sum_f32_peer_direct_add_alternating"
        } else {
            "all_reduce_sum_f32_peer_direct_add"
        };
        if self.active_peer_lease.is_some()
            || self.peer_lease_quarantined
            || !self.peer_lease_buffers.is_empty()
        {
            return Err(HipError::new(
                0,
                &format!("{operation}: peer scratch is leased — use the leased reduction API"),
            ));
        }
        let n = self.devices.len();
        if partials.len() != n {
            return Err(HipError::new(
                0,
                &format!(
                    "{operation}: partials.len()={} != n_devices={n}",
                    partials.len()
                ),
            ));
        }
        if residuals.len() != n {
            return Err(HipError::new(
                0,
                &format!(
                    "{operation}: residuals.len()={} != n_devices={n}",
                    residuals.len()
                ),
            ));
        }
        if count == 0 {
            return Ok(());
        }
        let bytes = count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| HipError::new(0, &format!("{operation}: byte count overflow")))?;
        for (rank, buffer) in partials.iter().enumerate() {
            if buffer.size() < bytes {
                return Err(HipError::new(
                    0,
                    &format!(
                        "{operation}: partial rank {rank} has {} bytes, needs {bytes}",
                        buffer.size()
                    ),
                ));
            }
        }
        for (rank, buffer) in residuals.iter().enumerate() {
            if buffer.size() < bytes {
                return Err(HipError::new(
                    0,
                    &format!(
                        "{operation}: residual rank {rank} has {} bytes, needs {bytes}",
                        buffer.size()
                    ),
                ));
            }
        }
        // Only the n == 2 all-active fast path is enabled. The rooted impl
        // covers n == 1, the null/mixed-stream path, and any future n.
        let all_active = self.devices.iter().all(|d| d.active_stream.is_some());
        if n != 2 || !all_active {
            return self.reduce_sum_f32_peer_rooted_impl(
                partials,
                Some(residuals),
                count,
                operation,
            );
        }

        // A whole-token per-rank graph cannot contain cross-device HIP event
        // waits. The alternating-buffer caller instead records one fused
        // system-scope barrier + rank-ordered reduce kernel into each rank
        // graph. Fail closed if capture reached this route without the
        // exact-gated signal tape and payload exchange prepared at load.
        if let Some(slot) = alternating_slot
            .filter(|_| self.devices.iter().all(|device| device.graphs.capture_mode))
        {
            if self.tp_graph_signals.len() != n || !self.tp_graph_signal_topology_supported() {
                return Err(HipError::new(
                    0,
                    &format!("{operation}: graph capture has no admitted TP signal tape"),
                ));
            }
            let epoch_index = self.tp_graph_capture_epoch;
            if epoch_index >= self.tp_graph_barrier_count {
                return Err(HipError::new(
                    0,
                    &format!(
                        "TP graph reduce epoch {epoch_index} exceeds prepared capacity {}",
                        self.tp_graph_barrier_count
                    ),
                ));
            }
            if self.tp_graph_payloads.len() != n || self.tp_graph_payload_bytes < bytes {
                return Err(HipError::new(
                    0,
                    &format!("{operation}: TP graph peer shadows were not prepared before capture"),
                ));
            }
            if self.tp_peer_push_serves(count) {
                // Tagged peer-VRAM granules: one kernel per rank, no coherent
                // host shadow, no fence. Bit-identical `x + (p0 + p1)`.
                self.tp_peer_push_reduce(partials, residuals, count)?;
                self.tp_graph_capture_epoch += 1;
                return Ok(());
            }
            let segment = self.tp_graph_payload_bytes;
            for rank in 0..n {
                let base = self.tp_graph_payloads[rank].as_ptr().cast::<u8>();
                // Segment `consumer * 2 + slot`: each rank writes the segment
                // its peer consumes for this slot and reads its own, through
                // the alias resolved in its own HIP context. One segment per
                // slot means a rank can only overwrite a segment after passing
                // the next slot's barrier, which the peer reaches only after
                // finishing its read of that segment (same argument as the
                // alternating partial buffers).
                let peer_shadow = unsafe {
                    base.add(tp_graph_payload_offset(segment, 1 - rank, slot))
                        .cast::<c_void>()
                };
                let local_shadow = unsafe {
                    base.add(tp_graph_payload_offset(segment, rank, slot))
                        .cast::<c_void>() as *const c_void
                };
                self.devices[rank].tp_graph_signal_reduce_gfx1100(
                    &self.tp_graph_signals[rank],
                    &self.tp_graph_signals[1 - rank],
                    residuals[rank],
                    partials[rank],
                    peer_shadow,
                    local_shadow,
                    rank == 0,
                    count,
                )?;
            }
            self.tp_graph_capture_epoch += 1;
            return Ok(());
        }

        let result = (|| -> HipResult<()> {
            // Both pools exist before any partial mutation. The ordinary
            // protocol uses producer + consumer-complete generations; the
            // alternating protocol uses one producer generation per slot.
            self.ensure_rank_barrier_events()?;
            self.ensure_rank_done_events()?;

            // (a) Record each rank's producer event after its local GEMM.
            for rank in 0..n {
                let gpu = &self.devices[rank];
                gpu.bind_thread()?;
                let stream = gpu.active_stream.as_ref().ok_or_else(|| {
                    HipError::new(
                        0,
                        &format!("{operation}: device {rank} lost its active_stream"),
                    )
                })?;
                let producer_event = if alternating_slot == Some(1) {
                    &self.rank_done_events[rank]
                } else {
                    &self.rank_barrier_events[rank]
                };
                gpu.hip.event_record(producer_event, Some(stream))?;
            }

            // Rank-order operands: p_first is always rank 0's partial and
            // p_second rank 1's, so both ranks evaluate `p0 + p1` exactly as
            // the rooted left fold does. On rank 1 the tensor operand is the
            // P2P-mapped peer buffer and the raw pointer the local partial;
            // peer access is symmetric, so the same two operands serve both
            // ranks with only `x` differing.
            let p_first = GpuTensor {
                buf: unsafe { partials[0].alias() },
                shape: vec![count],
                dtype: DType::F32,
            };
            let p_second_ptr = partials[1].as_ptr() as *const c_void;
            for rank in 0..n {
                let peer = 1 - rank;
                self.devices[rank].bind_thread()?;
                // Scoped immutable borrows: the fused launch below needs
                // `&mut`, so no stream borrow may be live across it.
                {
                    let gpu = &self.devices[rank];
                    let stream = gpu.active_stream.as_ref().ok_or_else(|| {
                        HipError::new(
                            0,
                            &format!("{operation}: device {rank} lost its active_stream"),
                        )
                    })?;
                    let producer_event = if alternating_slot == Some(1) {
                        &self.rank_done_events[peer]
                    } else {
                        &self.rank_barrier_events[peer]
                    };
                    gpu.hip.stream_wait_event(stream, producer_event)?;
                }
                {
                    let x = GpuTensor {
                        buf: unsafe { residuals[rank].alias() },
                        shape: vec![count],
                        dtype: DType::F32,
                    };
                    self.devices[rank].add_peer_residual_f32(&x, &p_first, p_second_ptr, count)?;
                }
                if alternating_slot.is_none() {
                    let gpu = &self.devices[rank];
                    let stream = gpu.active_stream.as_ref().ok_or_else(|| {
                        HipError::new(
                            0,
                            &format!("{operation}: device {rank} lost its active_stream"),
                        )
                    })?;
                    gpu.hip
                        .event_record(&self.rank_done_events[rank], Some(stream))?;
                }
            }

            // (e) Reverse source-reuse: each rank waits the peer's done event
            // so the next layer's producer cannot overwrite the partial the
            // peer may still be reading.
            if alternating_slot.is_none() {
                for rank in 0..n {
                    let peer = 1 - rank;
                    let gpu = &self.devices[rank];
                    gpu.bind_thread()?;
                    let stream = gpu.active_stream.as_ref().ok_or_else(|| {
                        HipError::new(
                            0,
                            &format!("{operation}: device {rank} lost its active_stream"),
                        )
                    })?;
                    gpu.hip
                        .stream_wait_event(stream, &self.rank_done_events[peer])?;
                }
            }

            Ok(())
        })();

        if let Err(error) = result {
            // Best-effort drain every active rank stream (caller may already
            // have producer work queued). Never wait unrecorded generations.
            for rank in 0..n {
                let gpu = &self.devices[rank];
                let _ = gpu.bind_thread();
                if let Some(stream) = gpu.active_stream.as_ref() {
                    let _ = gpu.hip.stream_synchronize(stream);
                }
            }
            return Err(error);
        }
        Ok(())
    }

    /// Validate a leased reduction before any memset, peer copy, or arithmetic
    /// is enqueued. Metadata validation is shared with the leased reducer;
    /// this public seam additionally checks the live scratch rows/capacities.
    pub fn validate_peer_reduce_scratch_lease(
        &self,
        lease: &PeerReduceScratchLease,
        buffers: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        let n = self.devices.len();
        let bytes = validate_peer_reduce_lease_metadata(
            self.active_peer_lease.as_ref(),
            lease,
            n,
            buffers.len(),
            count,
        )?;
        if bytes == 0 {
            return Ok(());
        }
        if self.peer_lease_buffers.len() != n {
            return Err(HipError::new(
                0,
                "leased reduce: peer_lease_buffers row count mismatch",
            ));
        }
        for (r, row) in self.peer_lease_buffers.iter().enumerate() {
            if row.len() != n - 1 {
                return Err(HipError::new(
                    0,
                    &format!("leased reduce: row {r} len {} != N-1 {}", row.len(), n - 1),
                ));
            }
            for buf in row {
                if buf.size() < bytes {
                    return Err(HipError::new(
                        0,
                        "leased reduce: scratch buffer too small for count",
                    ));
                }
            }
        }
        if self.peer_lease_quarantined {
            return Err(HipError::new(0, "leased reduce: scratch is quarantined"));
        }
        Ok(())
    }

    /// Leased variant of the deterministic rooted peer all-reduce. Uses the
    /// scratch allocated under `lease` and never allocates or grows. Validates
    /// lease identity, rank count, `count*4 <= lease.bytes`, row lengths and
    /// capacities. The rooted order is exactly `(((rank0 + rank1)+rank2)+rank3)`.
    pub fn all_reduce_sum_f32_peer_rooted_leased(
        &mut self,
        lease: &PeerReduceScratchLease,
        buffers: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        let n = self.devices.len();
        self.validate_peer_reduce_scratch_lease(lease, buffers, count)?;
        if n == 1 {
            return Ok(());
        }
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| HipError::new(0, "leased reduce: count overflow"))?;
        // Gather N-1 peers into rank-0 lease scratch, never allocating.
        let mut gather_events = Vec::with_capacity(n - 1);
        for rank in 1..n {
            gather_events.push(self.boundary_copy(
                rank,
                0,
                buffers[rank],
                &self.peer_lease_buffers[0][rank - 1],
                bytes,
            )?);
        }
        for event in gather_events {
            self.wait_boundary(event)?;
        }
        let root = GpuTensor {
            buf: unsafe { buffers[0].alias() },
            shape: vec![count],
            dtype: DType::F32,
        };
        self.devices[0].bind_thread()?;
        for slot in 0..n - 1 {
            let peer = GpuTensor {
                buf: unsafe { self.peer_lease_buffers[0][slot].alias() },
                shape: vec![count],
                dtype: DType::F32,
            };
            self.devices[0].add_inplace_f32(&root, &peer)?;
        }
        let mut broadcast_events = Vec::with_capacity(n - 1);
        for rank in 1..n {
            broadcast_events.push(self.boundary_copy(0, rank, buffers[0], buffers[rank], bytes)?);
        }
        for event in broadcast_events {
            self.wait_boundary(event)?;
        }
        Ok(())
    }

    /// Gather rank-local expert rows into rank 0 without changing their global
    /// slot layout. Each element has exactly one non-zero owner; adding the
    /// remaining zero-dummy values therefore preserves the owner's bits.
    ///
    /// `chunk_count` bounds scratch use and is normally one hidden-width row.
    pub fn gather_unique_f32_to_root(
        &mut self,
        lease: Option<&PeerReduceScratchLease>,
        buffers: &[&DeviceBuffer],
        count: usize,
        chunk_count: usize,
    ) -> HipResult<()> {
        let n = self.devices.len();
        if n == 0 || buffers.len() != n || chunk_count == 0 {
            return Err(HipError::new(
                0,
                "gather_unique_f32_to_root: invalid mesh or chunk geometry",
            ));
        }
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| HipError::new(0, "gather_unique_f32_to_root: count overflow"))?;
        for (rank, buffer) in buffers.iter().enumerate() {
            if buffer.size() < bytes {
                return Err(HipError::new(
                    0,
                    &format!(
                        "gather_unique_f32_to_root: rank {rank} has {} bytes, needs {bytes}",
                        buffer.size()
                    ),
                ));
            }
        }
        if n == 1 || count == 0 {
            return Ok(());
        }
        let scratch_count = chunk_count.min(count);
        if let Some(lease) = lease {
            self.validate_peer_reduce_scratch_lease(lease, buffers, scratch_count)?;
        } else {
            self.ensure_peer_ar_tmp(scratch_count * 4)?;
        }

        let mut offset = 0usize;
        while offset < count {
            let width = scratch_count.min(count - offset);
            let root = GpuTensor {
                buf: unsafe { buffers[0].alias() },
                shape: vec![count],
                dtype: DType::F32,
            }
            .sub_offset(offset, width);
            for rank in 1..n {
                let source = GpuTensor {
                    buf: unsafe { buffers[rank].alias() },
                    shape: vec![count],
                    dtype: DType::F32,
                }
                .sub_offset(offset, width);
                let scratch_buffer = if lease.is_some() {
                    &self.peer_lease_buffers[0][rank - 1]
                } else {
                    &self.peer_ar_tmp[0][rank - 1]
                };
                let event = self.boundary_copy(rank, 0, &source.buf, scratch_buffer, width * 4)?;
                self.wait_boundary(event)?;
                let peer = GpuTensor {
                    buf: unsafe { scratch_buffer.alias() },
                    shape: vec![width],
                    dtype: DType::F32,
                };
                self.devices[0].bind_thread()?;
                self.devices[0].add_inplace_f32(&root, &peer)?;
            }
            offset += width;
        }
        Ok(())
    }

    /// Copy a root-combined f32 span byte-for-byte to every non-root rank.
    pub fn broadcast_f32_from_root(
        &mut self,
        buffers: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        let n = self.devices.len();
        if n == 0 || buffers.len() != n {
            return Err(HipError::new(
                0,
                "broadcast_f32_from_root: buffer count disagrees with mesh",
            ));
        }
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| HipError::new(0, "broadcast_f32_from_root: count overflow"))?;
        for (rank, buffer) in buffers.iter().enumerate() {
            if buffer.size() < bytes {
                return Err(HipError::new(
                    0,
                    &format!(
                        "broadcast_f32_from_root: rank {rank} has {} bytes, needs {bytes}",
                        buffer.size()
                    ),
                ));
            }
        }
        for rank in 1..n {
            let event = self.boundary_copy(0, rank, buffers[0], buffers[rank], bytes)?;
            self.wait_boundary(event)?;
        }
        Ok(())
    }
    /// Broadcast root-authoritative EP top-k IDs and weights to every non-root rank.
    ///
    /// `root_ids` / `root_weights` hold `k` i32/f32 values on rank 0 (both stored
    /// in f32-width buffers: `bytes = k * 4`). `bufs_for_rank(r)` returns the
    /// matching pair on rank `r`. Root is authoritative — non-root destination
    /// buffers are overwritten, never merged.
    ///
    /// Uses process-lifetime [`Self::rank_barrier_events`] for an acyclic
    /// dependency chain (no per-copy event churn):
    /// 1. Record `E[0]` with system-release on the **root** stream after the
    ///    producer (root-ready).
    /// 2. For each destination `d`: wait current `E[0]` on **dst** stream,
    ///    enqueue ID then weight `memcpy_peer_async` on **dst** stream, record
    ///    `E[d]` after both.
    /// 3. After every destination completion record succeeds, enqueue waits for
    ///    each current `E[d]` on the **root** stream (reverse source-reuse).
    ///
    /// Consumers queued after this helper on a destination FIFO see the route.
    /// No source-stream copies, no all-to-all completion waits, no host sync on
    /// the normal path. HIP waits capture the current event-record generation,
    /// so reuse alongside existing barrier/handoff is safe under strict host
    /// phase order (record before wait).
    ///
    /// Full preflight (`n`, streams, capacities, `k*4` overflow, event pool)
    /// runs before any GPU mutation of destinations. Any failure — including
    /// preflight, pool create/bind, root-ready record, or post-submission
    /// enqueue — returns only after a best-effort drain of every active rank
    /// stream: the caller may already have root-producer work in flight.
    /// Partial event-pool handles are destroyed only after that quiescence.
    /// Fail-stop never waits an unrecorded `E[d]` (stale prior generation);
    /// the first error is preserved.
    pub fn broadcast_ep_route<'a, F>(
        &mut self,
        root_ids: &'a DeviceBuffer,
        root_weights: &'a DeviceBuffer,
        bufs_for_rank: F,
        k: usize,
    ) -> HipResult<()>
    where
        F: Fn(usize) -> (&'a DeviceBuffer, &'a DeviceBuffer),
    {
        let n = self.devices.len();
        if n == 0 {
            return Err(HipError::new(0, "broadcast_ep_route: no devices"));
        }
        // Pool init failures are cleaned inside ensure_rank_barrier_events
        // (drain + owner-bound destroy, never install partial). Outer drain
        // still covers post-install enqueue failures.

        let result = (|| -> HipResult<()> {
            let bytes = k
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| HipError::new(0, "broadcast_ep_route: k*4 byte count overflow"))?;
            if n == 1 || bytes == 0 {
                return Ok(());
            }

            // ---- Preflight: no destination mutation until every check passes. ----
            if root_ids.size() < bytes {
                return Err(HipError::new(
                    0,
                    &format!(
                        "broadcast_ep_route: root ids have {} bytes, need {bytes}",
                        root_ids.size()
                    ),
                ));
            }
            if root_weights.size() < bytes {
                return Err(HipError::new(
                    0,
                    &format!(
                        "broadcast_ep_route: root weights have {} bytes, need {bytes}",
                        root_weights.size()
                    ),
                ));
            }
            for rank in 0..n {
                if self.devices[rank].active_stream.is_none() {
                    return Err(HipError::new(
                        0,
                        &format!("broadcast_ep_route: device {rank} has no active_stream"),
                    ));
                }
                if rank == 0 {
                    continue;
                }
                let (dst_ids, dst_weights) = bufs_for_rank(rank);
                if dst_ids.size() < bytes {
                    return Err(HipError::new(
                        0,
                        &format!(
                            "broadcast_ep_route: rank {rank} ids have {} bytes, need {bytes}",
                            dst_ids.size()
                        ),
                    ));
                }
                if dst_weights.size() < bytes {
                    return Err(HipError::new(
                        0,
                        &format!(
                            "broadcast_ep_route: rank {rank} weights have {} bytes, need {bytes}",
                            dst_weights.size()
                        ),
                    ));
                }
            }
            if !self.all_pairs_peer_capable() {
                for dst in 1..n {
                    let (dst_ids, dst_weights) = bufs_for_rank(dst);
                    let ev_ids = self.boundary_copy(0, dst, root_ids, dst_ids, bytes)?;
                    self.wait_boundary(ev_ids)?;
                    let ev_weights =
                        self.boundary_copy(0, dst, root_weights, dst_weights, bytes)?;
                    self.wait_boundary(ev_weights)?;
                }
                return Ok(());
            }
            self.ensure_rank_barrier_events()?;

            let root_dev_id = self.devices[0].device_id;

            // ---- Root-ready: record E[0] on the root stream (system-release). ----
            {
                let root = &self.devices[0];
                root.bind_thread()?;
                let root_stream = root.active_stream.as_ref().ok_or_else(|| {
                    HipError::new(0, "broadcast_ep_route: rank 0 lost its active_stream")
                })?;
                root.hip
                    .event_record(&self.rank_barrier_events[0], Some(root_stream))?;
            }

            // ---- Destination-owned copies: wait E[0] -> ID + weight peer async -> E[d]. ----
            // On failure we never wait an unrecorded E[d] (stale prior generation).
            for dst in 1..n {
                let dst_gpu = &self.devices[dst];
                let dst_dev_id = dst_gpu.device_id;
                dst_gpu.bind_thread()?;
                let dst_stream = dst_gpu.active_stream.as_ref().ok_or_else(|| {
                    HipError::new(
                        0,
                        &format!("broadcast_ep_route: device {dst} lost its active_stream"),
                    )
                })?;
                dst_gpu
                    .hip
                    .stream_wait_event(dst_stream, &self.rank_barrier_events[0])?;
                let (dst_ids, dst_weights) = bufs_for_rank(dst);
                dst_gpu.hip.memcpy_peer_async(
                    dst_ids,
                    dst_dev_id,
                    root_ids,
                    root_dev_id,
                    bytes,
                    dst_stream,
                )?;
                dst_gpu.hip.memcpy_peer_async(
                    dst_weights,
                    dst_dev_id,
                    root_weights,
                    root_dev_id,
                    bytes,
                    dst_stream,
                )?;
                dst_gpu
                    .hip
                    .event_record(&self.rank_barrier_events[dst], Some(dst_stream))?;
            }

            // ---- Reverse source-reuse: root waits every current E[d]. ----
            {
                let root = &self.devices[0];
                root.bind_thread()?;
                let root_stream = root.active_stream.as_ref().ok_or_else(|| {
                    HipError::new(0, "broadcast_ep_route: rank 0 lost its active_stream")
                })?;
                for dst in 1..n {
                    root.hip
                        .stream_wait_event(root_stream, &self.rank_barrier_events[dst])?;
                }
            }

            Ok(())
        })();

        if let Err(error) = result {
            // One outer fail-stop boundary: quiesce every active rank stream
            // (root producer may already be queued). Pool init failures are
            // cleaned inside ensure_rank_barrier_events. Never wait unrecorded E[d].
            for rank in 0..n {
                let gpu = &self.devices[rank];
                let _ = gpu.bind_thread();
                if let Some(stream) = gpu.active_stream.as_ref() {
                    let _ = gpu.hip.stream_synchronize(stream);
                }
            }
            return Err(error);
        }

        Ok(())
    }
}

/// Pure-TP PP band metadata: length `tp_size`, rank 0 owns every layer and
/// ranks ≥1 hold empty bands (`[0, n_layers, n_layers, …]`).
fn tp_band_starts(tp_size: usize, n_layers: usize) -> Vec<usize> {
    (0..tp_size)
        .map(|rank| if rank == 0 { 0 } else { n_layers })
        .collect()
}

fn uniform_split_counts(n_devices: usize, n_layers: usize) -> Vec<usize> {
    let base = n_layers / n_devices;
    let rem = n_layers % n_devices;
    (0..n_devices)
        .map(|i| base + if i < rem { 1 } else { 0 })
        .collect()
}

/// Logical -> physical device aliasing for `HIPFIRE_EMULATE_GPUS`: every id
/// wraps modulo the physical device count (`id.rem_euclid(real_count)`);
/// a non-positive count leaves the ids untouched.
pub fn alias_ids(ids: &[i32], real_count: i32) -> Vec<i32> {
    if real_count > 0 {
        ids.iter().map(|&id| id.rem_euclid(real_count)).collect()
    } else {
        ids.to_vec()
    }
}

/// Resolve logical device IDs after `hardware.devices` has been resolved to
/// physical cards and installed as `ROCR_VISIBLE_DEVICES` plus HIP logical
/// `0..N-1`. When unset, take the first `n_devices` visible IDs.
fn resolve_device_ids(n_devices: usize) -> HipResult<Vec<i32>> {
    let ids = if let Some(s) = &crate::config::get().devices {
        let ids: Vec<i32> = s
            .split(',')
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .map(|p| p.parse::<i32>())
            .collect::<Result<_, _>>()
            .map_err(|e| HipError::new(0, &format!("hardware.devices parse: {e}")))?;
        if !ids.is_empty()
            && ids.len() < n_devices
            && crate::config::get().emulate_gpus == Some(n_devices)
        {
            return Ok(ids.into_iter().cycle().take(n_devices).collect());
        }
        if ids.len() < n_devices {
            return Err(HipError::new(
                0,
                &format!(
                    "hardware.devices exposes {} ids but n_devices = {n_devices}",
                    ids.len(),
                ),
            ));
        }
        ids[..n_devices].to_vec()
    } else {
        (0..n_devices as i32).collect()
    };

    if crate::config::get().emulate_gpus.is_some() {
        let real_count = HipRuntime::load()?.device_count()?;
        Ok(alias_ids(&ids, real_count))
    } else {
        Ok(ids)
    }
}

fn construct_devices(ids: &[i32]) -> HipResult<Vec<Gpu>> {
    let mut devices = Vec::with_capacity(ids.len());
    for &id in ids {
        devices.push(Gpu::init_with_device(id)?);
    }
    verify_resolved_devices(&devices)?;
    Ok(devices)
}

/// Abort unless every constructed logical device is the physical card
/// `hardware.devices` resolved for it (HIP `gcnArchName` and PCI bus ID).
fn verify_resolved_devices(devices: &[Gpu]) -> HipResult<()> {
    let Some(active) = hipfire_config::devices::active_devices() else {
        return Ok(());
    };
    let observed = devices
        .iter()
        .map(|gpu| {
            Ok(hipfire_config::devices::ObservedDevice {
                logical: gpu.device_id as usize,
                arch: gpu.hip.get_arch(gpu.device_id)?,
                pci_bus_id: gpu.hip.device_pci_bus_id(gpu.device_id)?,
                uuid: None,
            })
        })
        .collect::<HipResult<Vec<_>>>()?;
    active
        .verify(&observed)
        .map_err(|message| HipError::new(0, &message))?;
    eprintln!(
        "[devices] multi-GPU init verified {}",
        observed
            .iter()
            .map(|seen| format!("logical {}={} {}", seen.logical, seen.arch, seen.pci_bus_id))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(())
}

fn preflight_vram_with_opts(devices: &[Gpu], check_vram_delta: bool) -> HipResult<()> {
    if devices.is_empty() {
        return Ok(());
    }
    let arch0 = devices[0].arch.clone();
    let allow_mixed = crate::config::get().allow_mixed_arch;
    let mut frees = Vec::with_capacity(devices.len());
    for d in devices {
        if d.arch != arch0 {
            if allow_mixed {
                eprintln!(
                    "preflight_vram: mixed-arch detected — dev 0 is {arch0}, dev {} is {}. \
                     Proceeding because HIPFIRE_ALLOW_MIXED_ARCH=1. \
                     Per-arch JIT cache will be populated on first run; boundary_copy uses \
                     explicit host staging when bidirectional peer access is unsupported.",
                    d.device_id, d.arch,
                );
            } else {
                return Err(HipError::new(
                    0,
                    &format!(
                        "preflight_vram: arch mismatch — dev 0 is {arch0}, dev {} is {}. \
                         Mixed GPU architectures are not supported by default; set hardware.allow_mixed_arch = true (HIPFIRE_ALLOW_MIXED_ARCH=1) to allow them, or use matching GPUs.",
                        d.device_id, d.arch,
                    ),
                ));
            }
        }
        d.bind_thread()?;
        // PHYSICAL (raw hipMemGetInfo) per-rank free memory: this uniformity
        // proof compares real cards and is never an emulated capacity. Several
        // devices cannot share a single-device HIPFIRE_EMU budget, so multi-GPU
        // is refused under emulation (Gpu init refuses a second device and
        // HIPFIRE_EMULATE_GPUS); this raw query is unreachable there.
        let (free, _total) = d.hip.get_vram_info()?;
        frees.push(free);
    }
    if !check_vram_delta {
        return Ok(());
    }
    let max_free = *frees.iter().max().unwrap();
    let min_free = *frees.iter().min().unwrap();
    let delta_gb = (max_free - min_free) as f64 / 1e9;
    let tol_gb = crate::config::get()
        .uniform_vram_tolerance_gb
        .map(|t| t as f64)
        .unwrap_or(DEFAULT_VRAM_TOLERANCE_GB);
    if delta_gb > tol_gb {
        return Err(HipError::new(
            0,
            &format!(
                "preflight_vram: free VRAM differs by {:.1} GiB between the GPUs, more than the {:.1} GiB tolerance. \
                 Free memory on the card with less free VRAM, or raise hardware.uniform_vram_tolerance_gb (HIPFIRE_UNIFORM_VRAM_TOLERANCE_GB).",
                delta_gb, tol_gb,
            ),
        ));
    }
    Ok(())
}

/// Lookup helper for `Gpus::pair_peer_capable` over a slice of physical HIP
/// device IDs so unit tests can exercise reorder and boundary cases without
/// constructing live `Gpu` handles.
#[cfg(test)]
fn pair_peer_capable_for_ids(
    device_ids: &[i32],
    peer_capable_pairs: &BTreeSet<(i32, i32)>,
    src_dev: usize,
    dst_dev: usize,
) -> bool {
    let n = device_ids.len();
    if src_dev >= n || dst_dev >= n || src_dev == dst_dev {
        return false;
    }
    let src_id = device_ids[src_dev];
    let dst_id = device_ids[dst_dev];
    src_id != dst_id && peer_capable_pairs.contains(&(src_id, dst_id))
}

#[cfg(test)]
fn all_pairs_peer_capable_for_ids(
    device_ids: &[i32],
    peer_capable_pairs: &BTreeSet<(i32, i32)>,
) -> bool {
    let n = device_ids.len();
    if n <= 1 {
        return true;
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if !pair_peer_capable_for_ids(device_ids, peer_capable_pairs, i, j) {
                return false;
            }
        }
    }
    true
}

/// Build the set of ordered physical `(src_device_id, dst_device_id)` pairs
/// that support bidirectional peer access from a directed probe
/// `directed(src_idx, dst_idx)`. Both `(id_i, id_j)` and `(id_j, id_i)` are
/// inserted only when `i != j`, `device_ids[i] != device_ids[j]`,
/// `directed(i, j) == true`, and `directed(j, i) == true`.
fn bidirectional_peer_pairs(
    device_ids: &[i32],
    mut directed: impl FnMut(usize, usize) -> HipResult<bool>,
) -> HipResult<BTreeSet<(i32, i32)>> {
    let n = device_ids.len();
    let mut raw = vec![false; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j && device_ids[i] != device_ids[j] {
                raw[i * n + j] = directed(i, j)?;
            }
        }
    }
    let mut bidir = BTreeSet::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if device_ids[i] != device_ids[j] && raw[i * n + j] && raw[j * n + i] {
                bidir.insert((device_ids[i], device_ids[j]));
                bidir.insert((device_ids[j], device_ids[i]));
            }
        }
    }
    Ok(bidir)
}

/// Read-only probe of bidirectional `hipDeviceCanAccessPeer` for every device
/// pair. Does not call `hipDeviceEnablePeerAccess` or mutate peer state.
fn query_pair_peer_capable(devices: &[Gpu]) -> HipResult<BTreeSet<(i32, i32)>> {
    if devices.len() <= 1 {
        return Ok(BTreeSet::new());
    }
    let device_ids: Vec<i32> = devices.iter().map(|d| d.device_id).collect();
    bidirectional_peer_pairs(&device_ids, |i, j| {
        devices[i].bind_thread()?;
        devices[i]
            .hip
            .can_access_peer(devices[i].device_id, devices[j].device_id)
    })
}

/// Enable peer access only on undirected pairs `(i, j)` where both directions
/// report `can_access == true`, returning `(all_pairs_enabled, bidir_pairs)`.
/// Asymmetric pairs are never half-enabled. Unsupported peer errors (`217` or
/// `101`) stop enabling that pair and remove it from `bidir_pairs` instead of
/// aborting; unexpected HIP errors propagate.
fn enable_peer_pairs_with(
    device_ids: &[i32],
    mut can_access: impl FnMut(usize, usize) -> HipResult<bool>,
    mut enable: impl FnMut(usize, usize) -> HipResult<()>,
) -> HipResult<(bool, BTreeSet<(i32, i32)>)> {
    let n = device_ids.len();
    if n <= 1 {
        return Ok((true, BTreeSet::new()));
    }
    let mut bidir = bidirectional_peer_pairs(device_ids, &mut can_access)?;
    let mut all_ok = true;
    for i in 0..n {
        for j in (i + 1)..n {
            let pair = (device_ids[i], device_ids[j]);
            if device_ids[i] == device_ids[j] || !bidir.contains(&pair) {
                all_ok = false;
                continue;
            }
            let mut pair_ok = true;
            for (a, b) in [(i, j), (j, i)] {
                match enable(a, b) {
                    Ok(()) => {}
                    // ffi.rs already converts 704 -> Ok(()); belt-and-suspenders
                    // across ROCm versions.
                    Err(e) if e.code == HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED => {}
                    Err(e)
                        if e.code == HIP_ERROR_PEER_ACCESS_UNSUPPORTED
                            || e.code == HIP_ERROR_INVALID_DEVICE =>
                    {
                        pair_ok = false;
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
            if !pair_ok {
                bidir.remove(&(device_ids[i], device_ids[j]));
                bidir.remove(&(device_ids[j], device_ids[i]));
                all_ok = false;
            }
        }
    }
    Ok((all_ok, bidir))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp2_whole_token_graph_requires_all_opt_ins() {
        for full_graph in [false, true] {
            for peer_alternating in [false, true] {
                assert_eq!(
                    tp2_whole_token_graph_admitted(
                        full_graph,
                        || peer_alternating,
                        ["gfx1100", "gfx1100"].into_iter(),
                    ),
                    full_graph && peer_alternating,
                );
            }
        }
    }

    #[test]
    fn tp2_whole_token_graph_short_circuits_disabled_opt_ins() {
        assert!(!tp2_whole_token_graph_admitted(
            false,
            || panic!("alternating flag must not be read when full graph is off"),
            ["gfx1100", "gfx1100"].into_iter(),
        ));
    }

    #[test]
    fn tp2_graph_topology_is_exact_homogeneous_gfx1100_or_gfx1201() {
        assert_eq!(
            tp2_graph_topology(["gfx1100", "gfx1100"].into_iter()),
            Some(Tp2GraphTopology::Gfx1100),
        );
        assert_eq!(
            tp2_graph_topology(["gfx1201", "gfx1201"].into_iter()),
            Some(Tp2GraphTopology::Gfx1201),
        );
        for arches in [
            &[][..],
            &["gfx1100"][..],
            &["gfx1201"][..],
            &["gfx1100", "gfx1100", "gfx1100"][..],
            &["gfx1100", "gfx1100", "gfx1100", "gfx1100"][..],
            &["gfx1201", "gfx1201", "gfx1201"][..],
            &["gfx1201", "gfx1201", "gfx1201", "gfx1201"][..],
            &["gfx1101", "gfx1101"][..],
            &["gfx1100", "gfx1101"][..],
            &["gfx1101", "gfx1100"][..],
            &["gfx1100", "gfx1201"][..],
            &["gfx1201", "gfx1100"][..],
            &["gfx1201", "gfx1200"][..],
        ] {
            assert_eq!(
                tp2_graph_topology(arches.iter().copied()),
                None,
                "must refuse {arches:?}",
            );
            assert!(
                !tp2_whole_token_graph_admitted(true, || true, arches.iter().copied()),
                "must reject {arches:?}",
            );
        }
        for arches in [["gfx1100", "gfx1100"], ["gfx1201", "gfx1201"]] {
            assert!(tp2_whole_token_graph_admitted(
                true,
                || true,
                arches.into_iter(),
            ));
        }
    }

    #[test]
    fn tp_full_graph_defaults_per_topology() {
        assert_eq!(
            tp_full_graph_requested(Some(Tp2GraphTopology::Gfx1100)),
            GFX1100_TP2_WHOLE_TOKEN_GRAPH_DEFAULT,
        );
        assert_eq!(
            tp_full_graph_requested(Some(Tp2GraphTopology::Gfx1201)),
            GFX1201_TP2_WHOLE_TOKEN_GRAPH_DEFAULT,
        );
        assert!(!tp_full_graph_requested(None));
    }

    #[test]
    fn tp2_whole_token_graph_defaults_on_for_admitted_pairs() {
        for (arches, arch_default) in [
            (
                ["gfx1100", "gfx1100"],
                GFX1100_TP2_WHOLE_TOKEN_GRAPH_DEFAULT,
            ),
            (
                ["gfx1201", "gfx1201"],
                GFX1201_TP2_WHOLE_TOKEN_GRAPH_DEFAULT,
            ),
        ] {
            let full_graph = tp_full_graph_requested(tp2_graph_topology(arches.into_iter()));
            assert_eq!(full_graph, arch_default);
            assert!(tp2_whole_token_graph_admitted(
                full_graph,
                || tp_peer_alternating_for_mesh(None, arches.into_iter()),
                arches.into_iter(),
            ));
            assert!(!tp2_whole_token_graph_admitted(
                full_graph,
                || tp_peer_alternating_for_mesh(Some(false), arches.into_iter()),
                arches.into_iter(),
            ));
        }
        // Mixed and 3-rank meshes refuse the graph.
        for arches in [
            &["gfx1100", "gfx1201"][..],
            &["gfx1201", "gfx1201", "gfx1201"][..],
        ] {
            assert!(!tp2_whole_token_graph_admitted(
                tp_full_graph_requested(tp2_graph_topology(arches.iter().copied())),
                || tp_peer_alternating_for_mesh(None, arches.iter().copied()),
                arches.iter().copied(),
            ));
        }
    }

    #[test]
    fn tp_peer_alternating_inherits_graph_unless_explicitly_set() {
        for full_graph in [false, true] {
            assert_eq!(tp_peer_alternating_requested(None, full_graph), full_graph);
            assert!(tp_peer_alternating_requested(Some(true), full_graph));
            assert!(!tp_peer_alternating_requested(Some(false), full_graph));
        }
        assert!(!tp_peer_alternating_requested(None, false));
        assert!(!tp2_whole_token_graph_admitted(
            true,
            || tp_peer_alternating_requested(Some(false), true),
            ["gfx1100", "gfx1100"].into_iter(),
        ));
    }

    #[test]
    fn tp_peer_alternating_follows_effective_full_graph_per_mesh() {
        for arches in [["gfx1100", "gfx1100"], ["gfx1201", "gfx1201"]] {
            // Unset follows the effective (arch-default) graph request.
            assert_eq!(
                tp_peer_alternating_for_mesh(None, arches.into_iter()),
                tp_full_graph_requested(tp2_graph_topology(arches.into_iter())),
            );
            // An explicit alternating knob always wins over the graph request.
            assert!(tp_peer_alternating_for_mesh(Some(true), arches.into_iter()));
            assert!(!tp_peer_alternating_for_mesh(
                Some(false),
                arches.into_iter()
            ));
        }
    }

    #[test]
    fn tp_graph_payload_layout_rounds_segment_stride() {
        for (bytes, expected_segment) in [
            (1, 256),
            (4, 256),
            (255, 256),
            (256, 256),
            (257, 512),
            (511, 512),
            (512, 512),
            (513, 768),
            (4097, 4352),
        ] {
            let (segment, total) = tp_graph_payload_layout(bytes).unwrap();
            assert_eq!(segment, expected_segment);
            assert_eq!(segment % 256, 0);
            assert_eq!(segment % std::mem::size_of::<[f32; 4]>(), 0);
            assert!(segment >= bytes);
            assert_eq!(total, segment * 4);
        }
    }

    #[test]
    fn tp_graph_payload_layout_rejects_rounding_and_total_overflow() {
        assert!(tp_graph_payload_layout(usize::MAX).is_none());
        let aligned_max = usize::MAX - usize::MAX % 256;
        assert!(tp_graph_payload_layout(aligned_max).is_none());
        let max_segment = (usize::MAX / 4) / 256 * 256;
        assert_eq!(
            tp_graph_payload_layout(max_segment),
            Some((max_segment, max_segment * 4)),
        );
        assert!(tp_graph_payload_layout(max_segment + 1).is_none());
    }

    #[test]
    fn tp_graph_payload_segments_are_disjoint_across_ranks_and_slots() {
        let max_segment = (usize::MAX / 4) / 256 * 256;
        for bytes in [1, 256, 257, 4097, max_segment] {
            let (segment, total) = tp_graph_payload_layout(bytes).unwrap();
            let mut ends = [0; 4];
            for rank in 0..2 {
                for slot in 0..2 {
                    let index = rank * 2 + slot;
                    let offset = tp_graph_payload_offset(segment, rank, slot);
                    assert_eq!(offset, index * segment);
                    assert_eq!(offset % 256, 0);
                    assert!(offset + bytes <= total);
                    if index > 0 {
                        assert!(ends[index - 1] <= offset);
                    }
                    ends[index] = offset + segment;
                }
            }
            assert_eq!(ends[3], total);
        }
    }

    #[test]
    fn uniform_split_basic() {
        assert_eq!(uniform_split_counts(2, 24), vec![12, 12]);
        assert_eq!(uniform_split_counts(2, 25), vec![13, 12]);
        assert_eq!(uniform_split_counts(3, 64), vec![22, 21, 21]);
        assert_eq!(uniform_split_counts(4, 7), vec![2, 2, 2, 1]);
    }

    #[test]
    fn alias_ids_wrap_positive_device_counts_and_preserve_invalid_counts() {
        assert_eq!(alias_ids(&[0, 1], 1), vec![0, 0]);
        assert_eq!(alias_ids(&[-1, 0, 1, 2], 2), vec![1, 0, 1, 0]);
        assert_eq!(alias_ids(&[-1, 0, 1], 0), vec![-1, 0, 1]);
        assert_eq!(alias_ids(&[-1, 0, 1], -2), vec![-1, 0, 1]);
    }

    #[test]
    fn tp_band_starts_length_and_values() {
        // TP=1: single entry, rank 0 owns all layers.
        assert_eq!(tp_band_starts(1, 40), vec![0]);
        // TP=4: exactly 4 entries — rank 0 owns [0, n_layers), others empty.
        // Would fail against the old `0..=tp_size` (5-entry) construction.
        assert_eq!(tp_band_starts(4, 40), vec![0, 40, 40, 40]);
        assert_eq!(tp_band_starts(4, 40).len(), 4);
    }

    #[test]
    fn uniform_split_invariants() {
        for n_devices in 1..=6 {
            for n_layers in n_devices..=80 {
                let split = uniform_split_counts(n_devices, n_layers);
                assert_eq!(split.iter().sum::<usize>(), n_layers);
                let mn = *split.iter().min().unwrap();
                let mx = *split.iter().max().unwrap();
                assert!(mx - mn <= 1, "split {split:?} for {n_devices}/{n_layers}");
            }
        }
    }

    #[test]
    fn peer_rooted_projection_n4_buffers_per_device_and_total() {
        // N=4 → N-1 = 3 scratch buffers per device, 12 total.
        let requested = 4096usize;
        let per = peer_reduce_scratch_bytes_per_rank(4, requested).expect("N=4 per-rank");
        let total = peer_reduce_scratch_total_bytes(4, requested).expect("N=4 total");
        assert_eq!(per, 3 * requested, "3 scratch buffers per device");
        assert_eq!(total, 12 * requested, "12 scratch buffers total");
        // Buffer counts implied by the byte projection (one buffer = requested_bytes).
        assert_eq!(per / requested, 3);
        assert_eq!(total / requested, 12);
        assert_eq!(total, 4 * per);
    }

    #[test]
    fn peer_rooted_projection_requested_bytes_multiplication_exact() {
        for &requested in &[0usize, 1, 4, 64, 1024, 4096, 1 << 20] {
            for n in 1usize..=8 {
                let per = peer_reduce_scratch_bytes_per_rank(n, requested)
                    .unwrap_or_else(|| panic!("per-rank None for n={n} req={requested}"));
                let total = peer_reduce_scratch_total_bytes(n, requested)
                    .unwrap_or_else(|| panic!("total None for n={n} req={requested}"));
                assert_eq!(per, (n - 1).checked_mul(requested).unwrap());
                assert_eq!(total, n.checked_mul(per).unwrap());
                assert_eq!(
                    total,
                    n.checked_mul(n - 1)
                        .unwrap()
                        .checked_mul(requested)
                        .unwrap()
                );
            }
        }
        // Zero ranks is rejected (not a projection).
        assert_eq!(peer_reduce_scratch_bytes_per_rank(0, 64), None);
        assert_eq!(peer_reduce_scratch_total_bytes(0, 64), None);
    }

    #[test]
    fn peer_rooted_projection_checked_overflow_returns_error() {
        // per_rank = (n-1) * requested overflows → None.
        let huge = usize::MAX / 2 + 1;
        assert_eq!(
            peer_reduce_scratch_bytes_per_rank(4, huge),
            None,
            "3 * huge must overflow"
        );
        assert_eq!(
            peer_reduce_scratch_total_bytes(4, huge),
            None,
            "total inherits per-rank overflow"
        );

        // per_rank fits but total = n * per_rank overflows → None.
        // For n=4: per = 3 * req; total = 4 * 3 * req = 12 * req.
        // Choose req so 3*req fits but 12*req overflows.
        let req = (usize::MAX / 3).saturating_sub(0);
        // Ensure 3*req is Some (fits) when possible; if 3*req already overflows, still None.
        if let Some(per) = peer_reduce_scratch_bytes_per_rank(4, req) {
            assert!(
                4usize.checked_mul(per).is_none()
                    || peer_reduce_scratch_total_bytes(4, req).is_some(),
                "when total fits, helper must agree"
            );
            if 4usize.checked_mul(per).is_none() {
                assert_eq!(peer_reduce_scratch_total_bytes(4, req), None);
            }
        }

        // Direct total overflow: pick n and req where (n-1)*req fits in usize but n*(n-1)*req does not.
        // n=3 → per = 2*req; total = 3*2*req = 6*req.
        let req2 = usize::MAX / 4; // 2*req2 fits; 6*req2 may overflow
        if let Some(per2) = peer_reduce_scratch_bytes_per_rank(3, req2) {
            if 3usize.checked_mul(per2).is_none() {
                assert_eq!(peer_reduce_scratch_total_bytes(3, req2), None);
            }
        }

        // Maximum multiply that still overflows for N=4 per-rank path.
        assert_eq!(peer_reduce_scratch_bytes_per_rank(4, usize::MAX), None);
        assert_eq!(peer_reduce_scratch_total_bytes(4, usize::MAX), None);
        assert_eq!(peer_reduce_scratch_bytes_per_rank(usize::MAX, 2), None);
        assert_eq!(peer_reduce_scratch_total_bytes(usize::MAX, 2), None);
    }

    #[test]
    fn peer_reduce_lease_metadata_preserves_validation_order() {
        let active = ActivePeerLease {
            id: 41,
            bytes: 64,
            rank_count: 2,
        };
        let lease = PeerReduceScratchLease {
            id: 41,
            bytes: 64,
            rank_count: 2,
            _private: (),
        };
        assert_eq!(
            validate_peer_reduce_lease_metadata(Some(&active), &lease, 2, 2, 16)
                .expect("matching live metadata"),
            64
        );

        let released = validate_peer_reduce_lease_metadata(None, &lease, 2, 2, 16)
            .expect_err("released lease must be rejected");
        assert!(released.to_string().contains("no active lease"));

        let wrong_id = PeerReduceScratchLease { id: 42, ..lease };
        let wrong_id = validate_peer_reduce_lease_metadata(Some(&active), &wrong_id, 2, 2, 16)
            .expect_err("wrong lease identity must be rejected");
        assert!(wrong_id.to_string().contains("lease id 42 != active 41"));

        let wrong_rank = ActivePeerLease {
            id: 41,
            bytes: 64,
            rank_count: 3,
        };
        let wrong_rank_lease = PeerReduceScratchLease {
            id: 41,
            bytes: 64,
            rank_count: 3,
            _private: (),
        };
        let wrong_rank =
            validate_peer_reduce_lease_metadata(Some(&wrong_rank), &wrong_rank_lease, 2, 2, 16)
                .expect_err("wrong rank count must be rejected");
        assert!(wrong_rank
            .to_string()
            .contains("lease rank_count 3 != n_devices 2"));

        let undersized = PeerReduceScratchLease {
            id: 41,
            bytes: 8,
            rank_count: 2,
            _private: (),
        };
        let undersized_active = ActivePeerLease {
            id: 41,
            bytes: 8,
            rank_count: 2,
        };
        let undersized =
            validate_peer_reduce_lease_metadata(Some(&undersized_active), &undersized, 2, 2, 3)
                .expect_err("reduction larger than lease must be rejected");
        assert!(undersized
            .to_string()
            .contains("count*4 12 > lease.bytes 8"));

        let singleton = ActivePeerLease {
            id: 9,
            bytes: 0,
            rank_count: 1,
        };
        let singleton_lease = PeerReduceScratchLease {
            id: 9,
            bytes: 0,
            rank_count: 1,
            _private: (),
        };
        assert_eq!(
            validate_peer_reduce_lease_metadata(
                Some(&singleton),
                &singleton_lease,
                1,
                1,
                usize::MAX,
            )
            .expect("singleton identity bypasses scratch geometry"),
            0
        );
    }

    #[test]
    fn host_reduce_rows_left_associated_and_count_prefix() {
        // Rank-ordered left-associated sum: row0 = ((row0+row1)+row2)+...
        let mut rows = vec![
            vec![1.0_f32, 2.0, 3.0, 99.0],
            vec![10.0, 20.0, 30.0, 88.0],
            vec![100.0, 200.0, 300.0, 77.0],
        ];
        Gpus::host_reduce_rows(&mut rows, 3);
        assert_eq!(rows[0][0], 111.0);
        assert_eq!(rows[0][1], 222.0);
        assert_eq!(rows[0][2], 333.0);
        // Count-prefix: tail beyond count untouched, and other rows unchanged.
        assert_eq!(rows[0][3], 99.0);
        assert_eq!(rows[1], vec![10.0, 20.0, 30.0, 88.0]);
        assert_eq!(rows[2], vec![100.0, 200.0, 300.0, 77.0]);

        // Count smaller than row length: only first `count` elements summed.
        let mut rows2 = vec![vec![1.0_f32, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0]];
        Gpus::host_reduce_rows(&mut rows2, 2);
        assert_eq!(rows2[0][0], 11.0);
        assert_eq!(rows2[0][1], 22.0);
        assert_eq!(rows2[0][2], 3.0);
        assert_eq!(rows2[0][3], 4.0);

        // Count zero is no-op.
        let mut rows3 = vec![vec![5.0_f32, 6.0], vec![7.0, 8.0]];
        Gpus::host_reduce_rows(&mut rows3, 0);
        assert_eq!(rows3[0], vec![5.0, 6.0]);
    }
    #[test]
    fn device_mesh_pp_projection_matches_uniform_split_banding() {
        // The pure DeviceMesh PP projection must agree with the banding used
        // by `uniform_split_counts` (the layer→stage map behind `from_parts`)
        // on every layer, so the topology field and the legacy maps cannot
        // drift apart.
        fn stage_implied_by_split(split: &[usize], layer: usize) -> usize {
            let mut start = 0;
            for (stage, &count) in split.iter().enumerate() {
                if layer < start + count {
                    return stage;
                }
                start += count;
            }
            split.len() - 1
        }

        for n_devices in 1..=3 {
            for n_layers in [n_devices, n_devices + 3] {
                let mesh = DeviceMesh::rect(&[(DimKind::Pp, n_devices)])
                    .expect("small pp mesh must construct");
                let split = uniform_split_counts(n_devices, n_layers);
                let placement = crate::mesh_placement::BandPlacement::uniform(&mesh, n_layers)
                    .expect("uniform placement over a small pp mesh");
                assert_eq!(split.len(), n_devices);
                for layer in 0..n_layers {
                    assert_eq!(
                        placement.stage_of_layer(layer),
                        stage_implied_by_split(&split, layer),
                        "layer {layer} of {n_layers} over {n_devices} devices"
                    );
                }
            }
        }
    }

    #[test]
    fn device_mesh_tp_group_and_single_topology() {
        // TP=2: the sole Tp axis groups both devices for the given row.
        let tp = DeviceMesh::rect(&[(DimKind::Tp, 2)]).unwrap();
        assert_eq!(tp.group_along(DimKind::Tp, &[0]).unwrap(), vec![0, 1]);
        assert_eq!(tp.n_devices(), 2);

        // Single-device topology: one device and no named axes.
        let single = DeviceMesh::single().unwrap();
        assert_eq!(single.n_devices(), 1);
        assert!(single.axes().is_empty());
    }

    #[test]
    fn device_mesh_ep_group_and_tp_absent() {
        // EP=4: the mesh `Gpus::init_ep` records. The Ep axis groups all
        // four devices; the absent Tp axis reads back as 1 (the `size_of`
        // default), so an EP load is never mistaken for TP.
        let ep = DeviceMesh::rect(&[(DimKind::Ep, 4)]).unwrap();
        assert_eq!(ep.group_along(DimKind::Ep, &[0]).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(ep.n_devices(), 4);
        assert_eq!(ep.size_of(DimKind::Ep), 4);
        assert_eq!(ep.size_of(DimKind::Tp), 1);

        // Symmetric check on the mesh `Gpus::init_tp` records.
        let tp = DeviceMesh::rect(&[(DimKind::Tp, 4)]).unwrap();
        assert_eq!(tp.size_of(DimKind::Tp), 4);
        assert_eq!(tp.size_of(DimKind::Ep), 1);
    }

    /// 2-GPU `boundary_copy` source-reuse race: large peer copy still in flight
    /// when a tiny source overwrite is enqueued on the source stream with no
    /// host sync. Without the completion wait queued back onto the source
    /// stream, the poison would land before the peer read finishes.
    ///
    /// Run serialized under the GPU lock:
    /// ```sh
    /// HIP_VISIBLE_DEVICES=0,1 flock -w 3600 /tmp/hipfire-gpu.lock \
    /// cargo test -p hipfire-runtime --locked --lib multi_gpu -- \
    /// --ignored --exact --test-threads=1 multi_gpu::tests::boundary_copy_source_reuse_race_2gpu
    /// ```
    #[test]
    #[ignore]
    fn boundary_copy_source_reuse_race_2gpu() {
        const RACE_BYTES: usize = 64 << 20;
        const POISON_BYTES: usize = 4096;

        let mut gpus =
            Gpus::init_ep(2, 1).expect("init_ep(2,1) — run with HIP_VISIBLE_DEVICES=0,1");
        assert_eq!(gpus.devices.len(), 2);

        for rank in 0..2 {
            gpus.devices[rank].bind_thread().expect("bind stream");
            let stream = gpus.devices[rank]
                .hip
                .stream_create()
                .expect("stream_create");
            gpus.devices[rank].active_stream = Some(stream);
        }

        gpus.devices[1].bind_thread().expect("bind race alloc");
        let race_src = gpus.devices[1]
            .hip
            .malloc(RACE_BYTES)
            .expect("malloc race src");
        gpus.devices[0].bind_thread().expect("bind race dst alloc");
        let race_dst = gpus.devices[0]
            .hip
            .malloc(RACE_BYTES)
            .expect("malloc race dst");
        let pattern: Vec<u8> = (0..RACE_BYTES).map(|i| (i & 0xFF) as u8).collect();
        gpus.devices[1].bind_thread().expect("bind race htod");
        gpus.devices[1]
            .hip
            .memcpy_htod(&race_src, &pattern)
            .expect("htod race src");
        let race_evt = gpus
            .boundary_copy(1, 0, &race_src, &race_dst, RACE_BYTES)
            .expect("race boundary_copy");
        let poison_head = vec![0x5Au8; POISON_BYTES];
        gpus.devices[1].bind_thread().expect("bind race poison");
        {
            let dev1 = &gpus.devices[1];
            let stream = dev1.active_stream.as_ref().expect("rank 1 stream");
            let poison_view = race_src.byte_view(0, poison_head.len());
            dev1.hip
                .memcpy_htod_async(&poison_view, &poison_head, stream)
                .expect("race poison src head");
        }
        gpus.wait_boundary(race_evt).expect("race wait");
        for rank in 0..2 {
            gpus.devices[rank].bind_thread().expect("bind sync race");
            gpus.devices[rank]
                .hip
                .device_synchronize()
                .expect("sync after race");
        }
        let mut race_got = vec![0u8; RACE_BYTES];
        gpus.devices[0].bind_thread().expect("bind dtoh race");
        gpus.devices[0]
            .hip
            .memcpy_dtoh(&mut race_got, &race_dst)
            .expect("dtoh race");
        assert_eq!(
            race_got, pattern,
            "dst must hold pre-overwrite source bytes: source reuse overtook the copy"
        );
        gpus.devices[1].bind_thread().expect("bind free race src");
        let _ = gpus.devices[1].hip.free(race_src);
        gpus.devices[0].bind_thread().expect("bind free race dst");
        let _ = gpus.devices[0].hip.free(race_dst);

        for rank in 0..2 {
            gpus.devices[rank]
                .bind_thread()
                .expect("bind stream destroy");
            if let Some(stream) = gpus.devices[rank].active_stream.take() {
                gpus.devices[rank]
                    .hip
                    .stream_destroy(stream)
                    .expect("stream_destroy");
            }
        }
    }

    /// 2-GPU root-authoritative EP route broadcast: IDs + weights.
    ///
    /// Observes the real contract of [`Gpus::broadcast_ep_route`]:
    /// - both route buffers land on the non-root rank byte-for-byte;
    /// - process-lifetime `rank_barrier_events` are shared with
    ///   [`Gpus::handoff_rank_stream_reuse`] / [`Gpus::barrier_rank_streams_reuse`]
    ///   across repeated broadcasts (no per-copy event churn);
    /// - immediate root source-overwrite on the root stream after each
    ///   broadcast cannot race the destination-owned peer reads (reverse
    ///   source-reuse waits);
    /// - destination GPU-stream D2D snapshot (not host readback) is the
    ///   first consumer, so a cache-visibility miss cannot hide behind a
    ///   CPU-side flush.
    ///
    /// Run serialized under the GPU lock:
    /// ```sh
    /// HIP_VISIBLE_DEVICES=0,1 flock -w 3600 /tmp/hipfire-gpu.lock \
    /// cargo test -p hipfire-runtime --locked --lib multi_gpu -- \
    /// --ignored --exact --test-threads=1 multi_gpu::tests::ep_route_broadcast_2gpu
    /// ```
    #[test]
    #[ignore]
    fn ep_route_broadcast_2gpu() {
        // Large enough that a root poison after enqueue can win a race if the
        // reverse source-reuse wait is missing (same idea as the 64 MiB race
        // in `boundary_copy_source_reuse_race_2gpu`).
        const K: usize = 1 << 20; // 4 MiB of f32-width slots
        const BYTES: usize = K * 4;

        fn pattern_bytes(tag: u32, kind: u8) -> Vec<u8> {
            let mut out = vec![0u8; BYTES];
            for i in 0..K {
                let v = tag
                    .wrapping_mul(1_000_003)
                    .wrapping_add(i as u32)
                    .wrapping_add(u32::from(kind) << 24);
                out[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
            out
        }

        let mut gpus =
            Gpus::init_ep(2, 1).expect("init_ep(2,1) — run with HIP_VISIBLE_DEVICES=0,1");
        assert_eq!(gpus.devices.len(), 2);

        for rank in 0..2 {
            gpus.devices[rank].bind_thread().expect("bind stream");
            let stream = gpus.devices[rank]
                .hip
                .stream_create()
                .expect("stream_create");
            gpus.devices[rank].active_stream = Some(stream);
        }

        // Seed the process-lifetime event pool via the existing handoff
        // helper so later broadcasts must reuse (not re-create) it.
        gpus.handoff_rank_stream_reuse(0)
            .expect("seed rank_barrier_events via handoff");
        assert_eq!(gpus.rank_barrier_events.len(), 2);

        let mut id_bufs = Vec::with_capacity(2);
        let mut weight_bufs = Vec::with_capacity(2);
        let mut snap_ids = Vec::with_capacity(2);
        let mut snap_weights = Vec::with_capacity(2);
        for rank in 0..2 {
            gpus.devices[rank].bind_thread().expect("bind alloc");
            id_bufs.push(gpus.devices[rank].hip.malloc(BYTES).expect("malloc ids"));
            weight_bufs.push(
                gpus.devices[rank]
                    .hip
                    .malloc(BYTES)
                    .expect("malloc weights"),
            );
            snap_ids.push(
                gpus.devices[rank]
                    .hip
                    .malloc(BYTES)
                    .expect("malloc snap ids"),
            );
            snap_weights.push(
                gpus.devices[rank]
                    .hip
                    .malloc(BYTES)
                    .expect("malloc snap weights"),
            );
        }

        let sentinel = vec![0x3Cu8; BYTES];
        let poison = vec![0xA5u8; BYTES];

        // Two rounds with distinct patterns: proves event-record generation
        // reuse across broadcasts interleaved with barrier/handoff.
        for round in 0u32..2 {
            let want_ids = pattern_bytes(round + 1, 1);
            let want_weights = pattern_bytes(round + 1, 2);

            gpus.devices[0].bind_thread().expect("bind htod root");
            gpus.devices[0]
                .hip
                .memcpy_htod(&id_bufs[0], &want_ids)
                .expect("htod root ids");
            gpus.devices[0]
                .hip
                .memcpy_htod(&weight_bufs[0], &want_weights)
                .expect("htod root weights");
            gpus.devices[1].bind_thread().expect("bind htod sentinel");
            gpus.devices[1]
                .hip
                .memcpy_htod(&id_bufs[1], &sentinel)
                .expect("htod dst id sentinel");
            gpus.devices[1]
                .hip
                .memcpy_htod(&weight_bufs[1], &sentinel)
                .expect("htod dst weight sentinel");

            let events_before = gpus.rank_barrier_events.len();
            gpus.broadcast_ep_route(
                &id_bufs[0],
                &weight_bufs[0],
                |r| (&id_bufs[r], &weight_bufs[r]),
                K,
            )
            .unwrap_or_else(|e| panic!("broadcast_ep_route round {round}: {e}"));
            assert_eq!(
                gpus.rank_barrier_events.len(),
                events_before,
                "broadcast must reuse process-lifetime events, not grow them"
            );

            // Immediate ROOT source overwrite on the root stream — ordered
            // after the helper's reverse source-reuse waits. Without those
            // waits the destination-owned peer read can observe poison.
            gpus.devices[0].bind_thread().expect("bind root poison");
            {
                let root = &gpus.devices[0];
                let stream = root.active_stream.as_ref().expect("root stream");
                root.hip
                    .memcpy_htod_async(&id_bufs[0], &poison, stream)
                    .expect("poison root ids");
                root.hip
                    .memcpy_htod_async(&weight_bufs[0], &poison, stream)
                    .expect("poison root weights");
            }

            // Destination GPU-stream consume BEFORE any host sync: D2D
            // snapshot on the same FIFO that received the peer copies. A
            // cache-visibility hole would snapshot stale sentinels; a
            // source-reuse race would snapshot poison.
            gpus.devices[1].bind_thread().expect("bind dst snap");
            {
                let dst = &gpus.devices[1];
                let stream = dst.active_stream.as_ref().expect("dst stream");
                dst.hip
                    .memcpy_dtod_async_at(&snap_ids[1], 0, &id_bufs[1], 0, BYTES, stream)
                    .expect("dst snap ids");
                dst.hip
                    .memcpy_dtod_async_at(&snap_weights[1], 0, &weight_bufs[1], 0, BYTES, stream)
                    .expect("dst snap weights");
            }

            for rank in 0..2 {
                gpus.devices[rank].bind_thread().expect("bind sync");
                gpus.devices[rank]
                    .hip
                    .device_synchronize()
                    .expect("sync after route broadcast");
            }

            let mut got_ids = vec![0u8; BYTES];
            let mut got_weights = vec![0u8; BYTES];
            gpus.devices[1].bind_thread().expect("bind dtoh snap");
            gpus.devices[1]
                .hip
                .memcpy_dtoh(&mut got_ids, &snap_ids[1])
                .expect("dtoh snap ids");
            gpus.devices[1]
                .hip
                .memcpy_dtoh(&mut got_weights, &snap_weights[1])
                .expect("dtoh snap weights");
            assert_eq!(
                got_ids, want_ids,
                "round {round}: dst ID snapshot must equal pre-poison root IDs"
            );
            assert_eq!(
                got_weights, want_weights,
                "round {round}: dst weight snapshot must equal pre-poison root weights"
            );
            assert_ne!(
                got_ids, poison,
                "round {round}: dst IDs must not observe root poison"
            );
            assert_ne!(
                got_weights, poison,
                "round {round}: dst weights must not observe root poison"
            );
            assert_ne!(
                got_ids, sentinel,
                "round {round}: dst IDs must not remain sentinel"
            );

            // Interleave the full-rank barrier so the next broadcast shares
            // the same event generation machinery under a different producer
            // pattern (all ranks record, then cross-wait).
            gpus.barrier_rank_streams_reuse()
                .expect("barrier between route broadcasts");
            assert_eq!(
                gpus.rank_barrier_events.len(),
                2,
                "barrier must keep the same process-lifetime event pool"
            );
        }

        for (rank, buf) in id_bufs.into_iter().enumerate() {
            gpus.devices[rank].bind_thread().expect("bind free ids");
            let _ = gpus.devices[rank].hip.free(buf);
        }
        for (rank, buf) in weight_bufs.into_iter().enumerate() {
            gpus.devices[rank].bind_thread().expect("bind free weights");
            let _ = gpus.devices[rank].hip.free(buf);
        }
        for (rank, buf) in snap_ids.into_iter().enumerate() {
            gpus.devices[rank]
                .bind_thread()
                .expect("bind free snap ids");
            let _ = gpus.devices[rank].hip.free(buf);
        }
        for (rank, buf) in snap_weights.into_iter().enumerate() {
            gpus.devices[rank]
                .bind_thread()
                .expect("bind free snap weights");
            let _ = gpus.devices[rank].hip.free(buf);
        }
        for rank in 0..2 {
            gpus.devices[rank]
                .bind_thread()
                .expect("bind stream destroy");
            if let Some(stream) = gpus.devices[rank].active_stream.take() {
                gpus.devices[rank]
                    .hip
                    .stream_destroy(stream)
                    .expect("stream_destroy");
            }
        }
    }

    /// 4-GPU rooted peer reduce reuse: left-fold, residual-add, source reuse,
    /// and shared `rank_barrier_events` interleaving with `broadcast_ep_route`.
    ///
    /// Fixture partials `[1e20, -1e20, 3, 4]` distinguish the contracted left
    /// fold `(((a+b)+c)+d) = 7` from alternate associations that lose the
    /// small terms into the large cancelling pair.
    ///
    /// Run serialized under the GPU lock:
    /// ```sh
    /// HIP_VISIBLE_DEVICES=0,1,2,3 flock -w 3600 /tmp/hipfire-gpu.lock \
    /// cargo test -p hipfire-runtime --locked --lib multi_gpu -- \
    /// --ignored --exact --test-threads=1 multi_gpu::tests::peer_rooted_reduce_reuse_4gpu
    /// ```
    #[test]
    #[ignore]
    fn peer_rooted_reduce_reuse_4gpu() {
        const N: usize = 4;
        const COUNT: usize = 4;
        const BYTES: usize = COUNT * 4;
        // Left fold: ((1e20 + -1e20) + 3) + 4 = 7. Alternate orders drop 3/4.
        const PARTIALS: [f32; N] = [1.0e20, -1.0e20, 3.0, 4.0];
        const EXPECT_SUM: f32 = 7.0;
        const RESIDUAL0: f32 = 10.0;
        const EXPECT_RESIDUAL: f32 = 17.0;
        const ROUTE_K: usize = 1024;
        const ROUTE_BYTES: usize = ROUTE_K * 4;

        let mut gpus =
            Gpus::init_ep(N, 1).expect("init_ep(4,1) — run with HIP_VISIBLE_DEVICES=0,1,2,3");
        assert_eq!(gpus.devices.len(), N);

        for rank in 0..N {
            gpus.devices[rank].bind_thread().expect("bind stream");
            let stream = gpus.devices[rank]
                .hip
                .stream_create()
                .expect("stream_create");
            gpus.devices[rank].active_stream = Some(stream);
        }

        // Seed the process-lifetime event pool so later reduce/route must reuse it.
        gpus.handoff_rank_stream_reuse(0)
            .expect("seed rank_barrier_events via handoff");
        assert_eq!(gpus.rank_barrier_events.len(), N);
        let pool_len = gpus.rank_barrier_events.len();

        let mut partial_bufs = Vec::with_capacity(N);
        let mut residual_bufs = Vec::with_capacity(N);
        let mut snap_bufs = Vec::with_capacity(N);
        let mut route_ids = Vec::with_capacity(N);
        let mut route_weights = Vec::with_capacity(N);
        for rank in 0..N {
            gpus.devices[rank].bind_thread().expect("bind alloc");
            partial_bufs.push(
                gpus.devices[rank]
                    .hip
                    .malloc(BYTES)
                    .expect("malloc partial"),
            );
            residual_bufs.push(
                gpus.devices[rank]
                    .hip
                    .malloc(BYTES)
                    .expect("malloc residual"),
            );
            snap_bufs.push(gpus.devices[rank].hip.malloc(BYTES).expect("malloc snap"));
            route_ids.push(
                gpus.devices[rank]
                    .hip
                    .malloc(ROUTE_BYTES)
                    .expect("malloc route ids"),
            );
            route_weights.push(
                gpus.devices[rank]
                    .hip
                    .malloc(ROUTE_BYTES)
                    .expect("malloc route weights"),
            );
        }

        let poison = vec![f32::NAN; COUNT];
        let poison_bytes: Vec<u8> = poison.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let residual_seed: Vec<f32> = (0..COUNT).map(|i| RESIDUAL0 + i as f32).collect();
        let residual_seed_bytes: Vec<u8> =
            residual_seed.iter().flat_map(|v| v.to_ne_bytes()).collect();

        // Two full cycles: reduce → dest snap → root poison → residual-add
        // → route broadcast (same event pool) → barrier. Pool length stays fixed.
        for round in 0u32..2 {
            for rank in 0..N {
                let row = vec![PARTIALS[rank]; COUNT];
                let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_ne_bytes()).collect();
                gpus.devices[rank].bind_thread().expect("bind htod partial");
                gpus.devices[rank]
                    .hip
                    .memcpy_htod(&partial_bufs[rank], &bytes)
                    .expect("htod partial");
                gpus.devices[rank]
                    .hip
                    .memcpy_htod(&residual_bufs[rank], &residual_seed_bytes)
                    .expect("htod residual seed");
            }

            let events_before = gpus.rank_barrier_events.len();
            {
                let refs: Vec<&DeviceBuffer> = partial_bufs.iter().collect();
                gpus.all_reduce_sum_f32_peer_rooted(&refs, COUNT)
                    .unwrap_or_else(|e| panic!("rooted reduce round {round}: {e}"));
            }
            assert_eq!(
                gpus.rank_barrier_events.len(),
                events_before,
                "round {round}: rooted reduce must reuse process-lifetime events"
            );
            assert_eq!(gpus.rank_barrier_events.len(), pool_len);

            // Destination GPU-stream consume BEFORE host sync, still holding the
            // reduced rows. Then poison the root source on the root stream —
            // ordered after the helper's reverse source-reuse waits.
            for rank in 0..N {
                gpus.devices[rank].bind_thread().expect("bind snap");
                let stream = gpus.devices[rank]
                    .active_stream
                    .as_ref()
                    .expect("active stream");
                gpus.devices[rank]
                    .hip
                    .memcpy_dtod_async_at(
                        &snap_bufs[rank],
                        0,
                        &partial_bufs[rank],
                        0,
                        BYTES,
                        stream,
                    )
                    .expect("snap reduced row");
            }
            gpus.devices[0].bind_thread().expect("bind root poison");
            {
                let root = &gpus.devices[0];
                let stream = root.active_stream.as_ref().expect("root stream");
                root.hip
                    .memcpy_htod_async(&partial_bufs[0], &poison_bytes, stream)
                    .expect("poison root partial after reverse waits");
            }

            for rank in 0..N {
                gpus.devices[rank].bind_thread().expect("bind sync");
                gpus.devices[rank]
                    .hip
                    .device_synchronize()
                    .expect("sync after reduce snap");
            }

            for rank in 0..N {
                let mut got = vec![0u8; BYTES];
                gpus.devices[rank].bind_thread().expect("bind dtoh snap");
                gpus.devices[rank]
                    .hip
                    .memcpy_dtoh(&mut got, &snap_bufs[rank])
                    .expect("dtoh snap");
                let mut vals = [0.0f32; COUNT];
                for i in 0..COUNT {
                    vals[i] = f32::from_ne_bytes(got[i * 4..i * 4 + 4].try_into().unwrap());
                }
                for (i, v) in vals.iter().enumerate() {
                    assert_eq!(
                        *v, EXPECT_SUM,
                        "round {round} rank {rank} elem {i}: left-fold sum must be {EXPECT_SUM}, got {v}"
                    );
                }
            }

            // Residual-add path: root residual absorbs the completed sum, then
            // every rank observes residual0 + left-fold sum.
            for rank in 0..N {
                let row = vec![PARTIALS[rank]; COUNT];
                let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_ne_bytes()).collect();
                gpus.devices[rank]
                    .bind_thread()
                    .expect("bind htod residual cycle");
                gpus.devices[rank]
                    .hip
                    .memcpy_htod(&partial_bufs[rank], &bytes)
                    .expect("htod partial for residual-add");
                gpus.devices[rank]
                    .hip
                    .memcpy_htod(&residual_bufs[rank], &residual_seed_bytes)
                    .expect("htod residual for residual-add");
            }
            {
                let partial_refs: Vec<&DeviceBuffer> = partial_bufs.iter().collect();
                let residual_refs: Vec<&DeviceBuffer> = residual_bufs.iter().collect();
                gpus.all_reduce_sum_f32_peer_rooted_add(&partial_refs, &residual_refs, COUNT)
                    .unwrap_or_else(|e| panic!("rooted residual-add round {round}: {e}"));
            }
            assert_eq!(
                gpus.rank_barrier_events.len(),
                pool_len,
                "round {round}: residual-add must keep the same event pool"
            );

            for rank in 0..N {
                gpus.devices[rank]
                    .bind_thread()
                    .expect("bind residual snap");
                let stream = gpus.devices[rank]
                    .active_stream
                    .as_ref()
                    .expect("active stream");
                gpus.devices[rank]
                    .hip
                    .memcpy_dtod_async_at(
                        &snap_bufs[rank],
                        0,
                        &residual_bufs[rank],
                        0,
                        BYTES,
                        stream,
                    )
                    .expect("snap residual row");
            }
            for rank in 0..N {
                gpus.devices[rank]
                    .bind_thread()
                    .expect("bind sync residual");
                gpus.devices[rank]
                    .hip
                    .device_synchronize()
                    .expect("sync residual");
            }
            for rank in 0..N {
                let mut got = vec![0u8; BYTES];
                gpus.devices[rank]
                    .bind_thread()
                    .expect("bind dtoh residual");
                gpus.devices[rank]
                    .hip
                    .memcpy_dtoh(&mut got, &snap_bufs[rank])
                    .expect("dtoh residual snap");
                for i in 0..COUNT {
                    let v = f32::from_ne_bytes(got[i * 4..i * 4 + 4].try_into().unwrap());
                    let want = EXPECT_RESIDUAL + i as f32;
                    assert_eq!(
                        v, want,
                        "round {round} rank {rank} residual elem {i}: want {want}, got {v}"
                    );
                }
            }

            // Interleave EP route broadcast on the same event pool.
            let route_tag = (round + 1) * 17;
            let mut want_ids = vec![0u8; ROUTE_BYTES];
            let mut want_weights = vec![0u8; ROUTE_BYTES];
            for i in 0..ROUTE_K {
                let id = route_tag.wrapping_mul(1_000_003).wrapping_add(i as u32);
                let wt = route_tag.wrapping_mul(7).wrapping_add((i as u32) << 8);
                want_ids[i * 4..i * 4 + 4].copy_from_slice(&id.to_ne_bytes());
                want_weights[i * 4..i * 4 + 4].copy_from_slice(&wt.to_ne_bytes());
            }
            gpus.devices[0].bind_thread().expect("bind route htod");
            gpus.devices[0]
                .hip
                .memcpy_htod(&route_ids[0], &want_ids)
                .expect("htod route ids");
            gpus.devices[0]
                .hip
                .memcpy_htod(&route_weights[0], &want_weights)
                .expect("htod route weights");
            let sentinel = vec![0x3Cu8; ROUTE_BYTES];
            for rank in 1..N {
                gpus.devices[rank]
                    .bind_thread()
                    .expect("bind route sentinel");
                gpus.devices[rank]
                    .hip
                    .memcpy_htod(&route_ids[rank], &sentinel)
                    .expect("htod id sentinel");
                gpus.devices[rank]
                    .hip
                    .memcpy_htod(&route_weights[rank], &sentinel)
                    .expect("htod weight sentinel");
            }

            gpus.broadcast_ep_route(
                &route_ids[0],
                &route_weights[0],
                |r| (&route_ids[r], &route_weights[r]),
                ROUTE_K,
            )
            .unwrap_or_else(|e| panic!("broadcast_ep_route round {round}: {e}"));
            assert_eq!(
                gpus.rank_barrier_events.len(),
                pool_len,
                "round {round}: route broadcast must share the reduce event pool"
            );

            for rank in 1..N {
                let mut got_ids = vec![0u8; ROUTE_BYTES];
                let mut got_wts = vec![0u8; ROUTE_BYTES];
                gpus.devices[rank].bind_thread().expect("bind route dtoh");
                gpus.devices[rank]
                    .hip
                    .device_synchronize()
                    .expect("sync route dst");
                gpus.devices[rank]
                    .hip
                    .memcpy_dtoh(&mut got_ids, &route_ids[rank])
                    .expect("dtoh route ids");
                gpus.devices[rank]
                    .hip
                    .memcpy_dtoh(&mut got_wts, &route_weights[rank])
                    .expect("dtoh route weights");
                assert_eq!(got_ids, want_ids, "round {round} rank {rank} route ids");
                assert_eq!(
                    got_wts, want_weights,
                    "round {round} rank {rank} route weights"
                );
            }

            gpus.barrier_rank_streams_reuse()
                .expect("barrier between reuse cycles");
            assert_eq!(
                gpus.rank_barrier_events.len(),
                pool_len,
                "round {round}: barrier must keep the same process-lifetime event pool"
            );
        }

        for (rank, buf) in partial_bufs.into_iter().enumerate() {
            gpus.devices[rank].bind_thread().expect("free partial");
            let _ = gpus.devices[rank].hip.free(buf);
        }
        for (rank, buf) in residual_bufs.into_iter().enumerate() {
            gpus.devices[rank].bind_thread().expect("free residual");
            let _ = gpus.devices[rank].hip.free(buf);
        }
        for (rank, buf) in snap_bufs.into_iter().enumerate() {
            gpus.devices[rank].bind_thread().expect("free snap");
            let _ = gpus.devices[rank].hip.free(buf);
        }
        for (rank, buf) in route_ids.into_iter().enumerate() {
            gpus.devices[rank].bind_thread().expect("free route ids");
            let _ = gpus.devices[rank].hip.free(buf);
        }
        for (rank, buf) in route_weights.into_iter().enumerate() {
            gpus.devices[rank]
                .bind_thread()
                .expect("free route weights");
            let _ = gpus.devices[rank].hip.free(buf);
        }
        let _ = gpus.free_peer_reduce_scratch();
        for rank in 0..N {
            gpus.devices[rank]
                .bind_thread()
                .expect("bind stream destroy");
            if let Some(stream) = gpus.devices[rank].active_stream.take() {
                gpus.devices[rank]
                    .hip
                    .stream_destroy(stream)
                    .expect("stream_destroy");
            }
        }
    }

    #[test]
    fn bidirectional_peer_pairs_rejects_asymmetric_pairs_both_directions() {
        // 0 and 1 device degenerate cases.
        assert!(bidirectional_peer_pairs(&[], |_, _| Ok(true))
            .unwrap()
            .is_empty());
        assert!(bidirectional_peer_pairs(&[0], |_, _| Ok(true))
            .unwrap()
            .is_empty());

        // Emulated duplicate physical IDs must never be marked peer-capable.
        assert!(bidirectional_peer_pairs(&[0, 0], |_, _| Ok(true))
            .unwrap()
            .is_empty());

        // Forward asymmetric 2-GPU pair (0->1 true, 1->0 false).
        let asym_fwd = bidirectional_peer_pairs(&[0, 1], |i, j| Ok(i == 0 && j == 1)).unwrap();
        assert!(asym_fwd.is_empty());

        // Reverse asymmetric 2-GPU pair (1->0 true, 0->1 false).
        let asym_rev = bidirectional_peer_pairs(&[0, 1], |i, j| Ok(i == 1 && j == 0)).unwrap();
        assert!(asym_rev.is_empty());

        // Symmetric 2-GPU pair.
        let sym = bidirectional_peer_pairs(&[0, 1], |i, j| Ok(i != j)).unwrap();
        assert_eq!(sym, BTreeSet::from([(0, 1), (1, 0)]));

        // 3-GPU partial mesh covering both forward (0->2) and reverse (2->1) asymmetry:
        // only (0, 1) is bidirectional.
        let partial = bidirectional_peer_pairs(&[10, 20, 30], |i, j| {
            Ok(matches!((i, j), (0, 1) | (1, 0) | (0, 2) | (2, 1)))
        })
        .unwrap();
        assert_eq!(partial, BTreeSet::from([(10, 20), (20, 10)]));

        // Probe error propagates.
        let err = bidirectional_peer_pairs(&[0, 1], |_, _| Err(HipError::new(42, "probe failed")))
            .unwrap_err();
        assert_eq!(err.code, 42);
    }

    #[test]
    fn pair_and_all_peer_capable_helpers_survive_device_reorder() {
        // 3-GPU partial mesh probed in order [10, 20, 30] where only physical
        // pair (10, 20) is bidirectional.
        let pairs = BTreeSet::from([(10, 20), (20, 10)]);

        // Degenerate / single-device cases.
        assert!(all_pairs_peer_capable_for_ids(&[], &pairs));
        assert!(all_pairs_peer_capable_for_ids(&[10], &pairs));
        assert!(!pair_peer_capable_for_ids(&[10], &pairs, 0, 0));
        assert!(!pair_peer_capable_for_ids(&[10, 20], &pairs, 0, 2));
        assert!(!pair_peer_capable_for_ids(&[10, 20], &pairs, 2, 0));

        // Original order [10, 20, 30]: (0, 1) true, (0, 2) and (1, 2) false.
        let orig = [10, 20, 30];
        assert!(pair_peer_capable_for_ids(&orig, &pairs, 0, 1));
        assert!(pair_peer_capable_for_ids(&orig, &pairs, 1, 0));
        assert!(!pair_peer_capable_for_ids(&orig, &pairs, 0, 2));
        assert!(!pair_peer_capable_for_ids(&orig, &pairs, 1, 2));
        assert!(!all_pairs_peer_capable_for_ids(&orig, &pairs));

        // Reordered devices [30, 10, 20] (mirrors carriers.rs / raon reorder):
        // physical pair (10, 20) is now at indices (1, 2), while (0, 1) is (30, 10) -> false.
        let reordered = [30, 10, 20];
        assert!(!pair_peer_capable_for_ids(&reordered, &pairs, 0, 1));
        assert!(!pair_peer_capable_for_ids(&reordered, &pairs, 0, 2));
        assert!(pair_peer_capable_for_ids(&reordered, &pairs, 1, 2));
        assert!(pair_peer_capable_for_ids(&reordered, &pairs, 2, 1));
        assert!(!all_pairs_peer_capable_for_ids(&reordered, &pairs));

        // 2-GPU subset [20, 10] has all pairs peer-capable.
        assert!(all_pairs_peer_capable_for_ids(&[20, 10], &pairs));
        // Emulated duplicate physical IDs [10, 10] are never peer-capable.
        assert!(!pair_peer_capable_for_ids(&[10, 10], &pairs, 0, 1));
        assert!(!all_pairs_peer_capable_for_ids(&[10, 10], &pairs));
    }

    #[test]
    fn enable_peer_pairs_skips_asymmetric_and_handles_unsupported_codes() {
        // Single-device short-circuit.
        let (ok, pairs) =
            enable_peer_pairs_with(&[0], |_, _| Ok(false), |_, _| unreachable!()).unwrap();
        assert!(ok);
        assert!(pairs.is_empty());

        // Asymmetric 2-GPU in BOTH directions (0->1 only, and 1->0 only):
        // enable must never be called.
        for only_edge in [(0usize, 1usize), (1, 0)] {
            let mut enabled_calls = Vec::new();
            let (ok, pairs) = enable_peer_pairs_with(
                &[0, 1],
                |i, j| Ok((i, j) == only_edge),
                |a, b| {
                    enabled_calls.push((a, b));
                    Ok(())
                },
            )
            .unwrap();
            assert!(
                !ok,
                "asymmetric edge {only_edge:?} must return all_ok=false"
            );
            assert!(
                enabled_calls.is_empty(),
                "must not half-enable asymmetric pair for edge {only_edge:?}"
            );
            assert!(pairs.is_empty());
        }

        // Symmetric 2-GPU with 704 (ALREADY_ENABLED) succeeds.
        let mut calls = Vec::new();
        let (ok, pairs) = enable_peer_pairs_with(
            &[0, 1],
            |i, j| Ok(i != j),
            |a, b| {
                calls.push((a, b));
                if a == 1 {
                    Err(HipError::new(
                        HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED,
                        "already",
                    ))
                } else {
                    Ok(())
                }
            },
        )
        .unwrap();
        assert!(ok);
        assert_eq!(calls, vec![(0, 1), (1, 0)]);
        assert_eq!(pairs, BTreeSet::from([(0, 1), (1, 0)]));

        // Unsupported (217) or InvalidDevice (101) on first leg (a == 0) stops
        // before attempting the reverse leg, and on second leg (a == 1) clears the pair.
        for code in [HIP_ERROR_PEER_ACCESS_UNSUPPORTED, HIP_ERROR_INVALID_DEVICE] {
            let mut leg0_calls = Vec::new();
            let (ok, pairs) = enable_peer_pairs_with(
                &[0, 1],
                |i, j| Ok(i != j),
                |a, b| {
                    leg0_calls.push((a, b));
                    if a == 0 {
                        Err(HipError::new(code, "unsupported"))
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap();
            assert!(!ok, "first-leg code {code} must return all_ok=false");
            assert_eq!(
                leg0_calls,
                vec![(0, 1)],
                "must stop before reverse leg after first-leg code {code}"
            );
            assert!(pairs.is_empty());

            let (ok, pairs) = enable_peer_pairs_with(
                &[0, 1],
                |i, j| Ok(i != j),
                |a, _| {
                    if a == 1 {
                        Err(HipError::new(code, "unsupported"))
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap();
            assert!(!ok, "second-leg code {code} must return all_ok=false");
            assert!(pairs.is_empty());
        }

        // 3-GPU partial mesh with reverse asymmetry (2->0 only) and forward asymmetry (0->2 false):
        // (0,1) enabled, (0,2)/(1,2) skipped.
        let mut partial_calls = Vec::new();
        let (ok, pairs) = enable_peer_pairs_with(
            &[10, 20, 30],
            |i, j| Ok(matches!((i, j), (0, 1) | (1, 0) | (2, 0))),
            |a, b| {
                partial_calls.push((a, b));
                Ok(())
            },
        )
        .unwrap();
        assert!(!ok);
        assert_eq!(partial_calls, vec![(0, 1), (1, 0)]);
        assert_eq!(pairs, BTreeSet::from([(10, 20), (20, 10)]));

        // Unexpected HIP error propagates.
        let err = enable_peer_pairs_with(
            &[0, 1],
            |i, j| Ok(i != j),
            |_, _| Err(HipError::new(2, "oom")),
        )
        .unwrap_err();
        assert_eq!(err.code, 2);
    }

    /// 2-GPU `boundary_copy` bidirectional exactness across both null-stream
    /// and active-stream paths, both BEFORE and AFTER `enable_peer_all()`,
    /// including asymmetric / mixed-arch pairs
    /// (`HIPFIRE_ALLOW_MIXED_ARCH=1 HIPFIRE_UNIFORM_VRAM_TOLERANCE_GB=128`).
    #[test]
    #[ignore]
    fn boundary_copy_bidirectional_2gpu() {
        let mut gpus = Gpus::init_uniform(2, 2)
            .expect("init_uniform(2, 2) — set HIPFIRE_DEVICES=0,1 (and HIPFIRE_ALLOW_MIXED_ARCH=1 on mixed pairs)");

        // Verify the construction-time `from_parts` peer probe BEFORE calling
        // `enable_peer_all()` (qwen35 PP relies on this probe alone).
        let id0 = gpus.devices[0].device_id;
        let id1 = gpus.devices[1].device_id;
        gpus.devices[0].bind_thread().expect("bind probe 0");
        let c01 = gpus.devices[0]
            .hip
            .can_access_peer(id0, id1)
            .expect("can_access_peer 0->1");
        gpus.devices[1].bind_thread().expect("bind probe 1");
        let c10 = gpus.devices[1]
            .hip
            .can_access_peer(id1, id0)
            .expect("can_access_peer 1->0");
        let expected_bidir = id0 != id1 && c01 && c10;
        assert_eq!(
            gpus.pair_peer_capable(0, 1),
            expected_bidir,
            "from_parts probe mismatch on 0->1 before enable_peer_all"
        );
        assert_eq!(
            gpus.pair_peer_capable(1, 0),
            expected_bidir,
            "from_parts probe mismatch on 1->0 before enable_peer_all"
        );

        let sizes = [1 * 1024 * 4usize, 16 * 1024 * 4, 128 * 1024 * 4];
        let max_bytes = *sizes.iter().max().unwrap();

        gpus.devices[0].bind_thread().expect("bind dev0");
        let buf0 = gpus.devices[0].hip.malloc(max_bytes).expect("malloc dev0");
        gpus.devices[1].bind_thread().expect("bind dev1");
        let buf1 = gpus.devices[1].hip.malloc(max_bytes).expect("malloc dev1");

        // Exercise one bidirectional boundary_copy BEFORE enable_peer_all() so
        // the `from_parts` probe alone is verified on real hardware.
        for (src_dev, dst_dev, seed) in [(0usize, 1usize, 33u8), (1usize, 0usize, 77u8)] {
            let bytes = sizes[0];
            let pat: Vec<u8> = (0..bytes)
                .map(|i| ((i.wrapping_mul(131).wrapping_add(seed as usize)) & 0xff) as u8)
                .collect();
            let (src_buf, dst_buf) = if src_dev == 0 {
                (&buf0, &buf1)
            } else {
                (&buf1, &buf0)
            };
            gpus.devices[src_dev].bind_thread().expect("bind pre src");
            gpus.devices[src_dev]
                .hip
                .memcpy_htod(src_buf, &pat)
                .expect("htod pre src");
            gpus.devices[dst_dev].bind_thread().expect("bind pre dst");
            gpus.devices[dst_dev]
                .hip
                .memset(dst_buf, 0, bytes)
                .expect("memset pre dst");
            let ev = gpus
                .boundary_copy(src_dev, dst_dev, src_buf, dst_buf, bytes)
                .expect("pre-enable boundary_copy");
            gpus.wait_boundary(ev).expect("pre-enable wait_boundary");
            gpus.devices[dst_dev]
                .bind_thread()
                .expect("bind pre verify");
            gpus.devices[dst_dev]
                .hip
                .device_synchronize()
                .expect("sync pre dst");
            let mut got = vec![0u8; bytes];
            gpus.devices[dst_dev]
                .hip
                .memcpy_dtoh(&mut got, dst_buf)
                .expect("dtoh pre dst");
            assert_eq!(
                got, pat,
                "pre-enable boundary_copy {src_dev}->{dst_dev} bytes={bytes}"
            );
        }

        let _peer = gpus.enable_peer_all().expect("enable_peer_all");

        for with_streams in [false, true] {
            if with_streams {
                for rank in 0..2 {
                    gpus.devices[rank].bind_thread().expect("bind stream");
                    let s = gpus.devices[rank]
                        .hip
                        .stream_create()
                        .expect("stream_create");
                    gpus.devices[rank].active_stream = Some(s);
                }
            }
            for &bytes in &sizes {
                for (src_dev, dst_dev, seed) in [(0usize, 1usize, 17u8), (1usize, 0usize, 91u8)] {
                    let pat: Vec<u8> = (0..bytes)
                        .map(|i| ((i.wrapping_mul(131).wrapping_add(seed as usize)) & 0xff) as u8)
                        .collect();
                    let (src_buf, dst_buf) = if src_dev == 0 {
                        (&buf0, &buf1)
                    } else {
                        (&buf1, &buf0)
                    };
                    gpus.devices[src_dev].bind_thread().expect("bind src");
                    gpus.devices[src_dev]
                        .hip
                        .memcpy_htod(src_buf, &pat)
                        .expect("htod src");
                    gpus.devices[dst_dev].bind_thread().expect("bind dst");
                    gpus.devices[dst_dev]
                        .hip
                        .memset(dst_buf, 0, bytes)
                        .expect("memset dst");
                    let ev = gpus
                        .boundary_copy(src_dev, dst_dev, src_buf, dst_buf, bytes)
                        .expect("boundary_copy");
                    gpus.wait_boundary(ev).expect("wait_boundary");
                    gpus.devices[dst_dev].bind_thread().expect("bind verify");
                    gpus.devices[dst_dev]
                        .hip
                        .device_synchronize()
                        .expect("sync dst");
                    let mut got = vec![0u8; bytes];
                    gpus.devices[dst_dev]
                        .hip
                        .memcpy_dtoh(&mut got, dst_buf)
                        .expect("dtoh dst");
                    assert_eq!(
                        got, pat,
                        "boundary_copy {src_dev}->{dst_dev} with_streams={with_streams} bytes={bytes}"
                    );
                }
            }
            if with_streams {
                for rank in 0..2 {
                    gpus.devices[rank].bind_thread().expect("bind destroy");
                    if let Some(s) = gpus.devices[rank].active_stream.take() {
                        gpus.devices[rank]
                            .hip
                            .stream_destroy(s)
                            .expect("stream_destroy");
                    }
                }
            }
        }
        gpus.devices[0].bind_thread().expect("bind free 0");
        let _ = gpus.devices[0].hip.free(buf0);
        gpus.devices[1].bind_thread().expect("bind free 1");
        let _ = gpus.devices[1].hip.free(buf1);
    }

    /// 2-GPU regression for `all_reduce_sum_f32_peer_rooted` and
    /// `all_reduce_sum_f32_peer_rooted_add` with active streams on both ranks.
    /// Exercises the `all_pairs_peer_capable()` guard in
    /// `reduce_sum_f32_peer_rooted_impl` on asymmetric / mixed-arch pairs.
    #[test]
    #[ignore]
    fn all_reduce_sum_f32_peer_rooted_2gpu() {
        let mut gpus = Gpus::init_uniform(2, 2)
            .expect("init_uniform(2, 2) — set HIPFIRE_DEVICES=0,1 (and HIPFIRE_ALLOW_MIXED_ARCH=1 on mixed pairs)");
        let count = 4096usize;
        let bytes = count * std::mem::size_of::<f32>();

        let p0: Vec<f32> = (0..count).map(|i| (i as f32) * 0.25 - 10.0).collect();
        let p1: Vec<f32> = (0..count).map(|i| ((i % 97) as f32) * 0.5 + 1.5).collect();
        let r0: Vec<f32> = (0..count).map(|i| ((i % 31) as f32) - 4.0).collect();
        let r1: Vec<f32> = vec![-999.0f32; count];

        gpus.devices[0].bind_thread().expect("bind alloc 0");
        let partial0 = gpus.devices[0].hip.malloc(bytes).expect("malloc partial0");
        let resid0 = gpus.devices[0].hip.malloc(bytes).expect("malloc resid0");
        let s0 = gpus.devices[0].hip.stream_create().expect("stream 0");
        gpus.devices[0].active_stream = Some(s0);

        gpus.devices[1].bind_thread().expect("bind alloc 1");
        let partial1 = gpus.devices[1].hip.malloc(bytes).expect("malloc partial1");
        let resid1 = gpus.devices[1].hip.malloc(bytes).expect("malloc resid1");
        let s1 = gpus.devices[1].hip.stream_create().expect("stream 1");
        gpus.devices[1].active_stream = Some(s1);

        let _peer = gpus.enable_peer_all().expect("enable_peer_all");

        let f32_to_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let bytes_to_f32 = |raw: &[u8]| -> Vec<f32> {
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        // 1) Plain peer-rooted all-reduce: every rank receives p0 + p1.
        gpus.devices[0].bind_thread().expect("bind upload p0");
        gpus.devices[0]
            .hip
            .memcpy_htod(&partial0, &f32_to_bytes(&p0))
            .expect("htod p0");
        gpus.devices[1].bind_thread().expect("bind upload p1");
        gpus.devices[1]
            .hip
            .memcpy_htod(&partial1, &f32_to_bytes(&p1))
            .expect("htod p1");
        gpus.all_reduce_sum_f32_peer_rooted(&[&partial0, &partial1], count)
            .expect("all_reduce_sum_f32_peer_rooted");

        let expected_sum: Vec<f32> = p0.iter().zip(&p1).map(|(a, b)| a + b).collect();
        for (rank, buf) in [(0usize, &partial0), (1usize, &partial1)] {
            gpus.devices[rank].bind_thread().expect("bind check sum");
            gpus.devices[rank]
                .hip
                .device_synchronize()
                .expect("sync sum");
            let mut raw = vec![0u8; bytes];
            gpus.devices[rank]
                .hip
                .memcpy_dtoh(&mut raw, buf)
                .expect("dtoh sum");
            assert_eq!(
                bytes_to_f32(&raw),
                expected_sum,
                "peer_rooted rank {rank} mismatch"
            );
        }

        // 2) Residual-add variant: every rank receives (p0 + p1) + r0.
        gpus.devices[0].bind_thread().expect("bind upload r0");
        gpus.devices[0]
            .hip
            .memcpy_htod(&partial0, &f32_to_bytes(&p0))
            .expect("htod p0 (add)");
        gpus.devices[0]
            .hip
            .memcpy_htod(&resid0, &f32_to_bytes(&r0))
            .expect("htod r0");
        gpus.devices[1].bind_thread().expect("bind upload r1");
        gpus.devices[1]
            .hip
            .memcpy_htod(&partial1, &f32_to_bytes(&p1))
            .expect("htod p1 (add)");
        gpus.devices[1]
            .hip
            .memcpy_htod(&resid1, &f32_to_bytes(&r1))
            .expect("htod r1");
        gpus.all_reduce_sum_f32_peer_rooted_add(
            &[&partial0, &partial1],
            &[&resid0, &resid1],
            count,
        )
        .expect("all_reduce_sum_f32_peer_rooted_add");

        let expected_add: Vec<f32> = expected_sum.iter().zip(&r0).map(|(s, r)| s + r).collect();
        for (rank, buf) in [(0usize, &resid0), (1usize, &resid1)] {
            gpus.devices[rank].bind_thread().expect("bind check add");
            gpus.devices[rank]
                .hip
                .device_synchronize()
                .expect("sync add");
            let mut raw = vec![0u8; bytes];
            gpus.devices[rank]
                .hip
                .memcpy_dtoh(&mut raw, buf)
                .expect("dtoh add");
            assert_eq!(
                bytes_to_f32(&raw),
                expected_add,
                "peer_rooted_add rank {rank} mismatch"
            );
        }

        for rank in 0..2 {
            gpus.devices[rank].bind_thread().expect("bind cleanup");
            if let Some(s) = gpus.devices[rank].active_stream.take() {
                gpus.devices[rank]
                    .hip
                    .stream_destroy(s)
                    .expect("stream_destroy");
            }
        }
        gpus.devices[0].bind_thread().expect("bind free 0");
        let _ = gpus.devices[0].hip.free(partial0);
        let _ = gpus.devices[0].hip.free(resid0);
        gpus.devices[1].bind_thread().expect("bind free 1");
        let _ = gpus.devices[1].hip.free(partial1);
        let _ = gpus.devices[1].hip.free(resid1);
    }
}
