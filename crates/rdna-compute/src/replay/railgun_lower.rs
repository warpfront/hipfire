// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! railgun's gfx12 (and exact gfx1100) lowering transport, extracted from the M1/M2 shadow
//! (`railgun_shadow::lower`) so a *directly authored* program can use it
//! without any Redline recording (design A §1 "Its emission transport can be
//! reused; its recorder/planner must not be used for this feature", slice
//! A1).
//!
//! * [`emit_segment`] is the one Pm4Op→command emission loop. The legacy M1
//!   shadow (`railgun_shadow::lower`) now calls it with the closure that does
//!   what its inline loop did, so the legacy AR/M2 path emits the same
//!   dwords in the same order.
//! * [`lower_owned`] lowers a single-segment, all-PM4 [`rk::KernelProgram`]
//!   with railgun's own kernarg images and owns everything the queue reads:
//!   loaded kernels, kernarg buffers and the retained indirect buffer. It
//!   needs no `RecordedHipLaunch`, `ReplayBindings` or Redline kernarg
//!   buffer. [`OwnedWindowLowering`] is the GPU-facing half of
//!   `railgun::window::PreparedWindow`: the integration owner implements
//!   `railgun::window::WindowQueue` over it (write images, patch grids,
//!   publish, replay).

use std::collections::BTreeMap;

use railgun::kernel as rk;
use railgun::plan::{self as rp, Pm4Op, Rung};
use redline_dispatch::aql::{load_symbols, Executable, GpuSelector, PciBusId, Runtime};

use super::railgun_shadow::Transport;
use super::{
    gfx10_dispatch_initiator_policy, gfx1151_dispatch_interleave, gfx1151_entry_acquire_policy,
    gfx1151_resource_limits_policy, retained_kernarg_pool, Gfx10DispatchInitiatorPolicy,
    Gfx10Pm4CommandBuffer, Gfx11ComputeResourceLimitsPolicy, Gfx11EntryAcquirePolicy,
    Gfx12DispatchPacing, GpuDevice, KernargBuffer, KernargPool, Kernel, LaunchGeometry,
    LegacyDependencyMode, Pm4Architecture, Pm4Commands, Pm4RegisterPolicy, ReplayQuiescence,
    SingleQueuePm4Ib,
};
use crate::code_object::{CodeObjectId, RecordedArtifact};

/// A fresh command buffer from Redline's builder, paced per `lowering`.
pub(super) fn paced_commands(transport: &Transport<'_>, lowering: rp::ArchLowering) -> Pm4Commands {
    paced(transport.new_commands, lowering)
}

fn paced(new_commands: &dyn Fn() -> Pm4Commands, lowering: rp::ArchLowering) -> Pm4Commands {
    let mut commands = new_commands();
    if let Pm4Commands::Gfx12(gfx12) = &mut commands {
        gfx12.set_dispatch_pacing(match lowering.post_dispatch_nop {
            0 => Gfx12DispatchPacing::None,
            n => Gfx12DispatchPacing::PostDispatchNop(n),
        });
    }
    commands
}

/// Emit one segment's commands: entry acquire, the planned boundaries,
/// `dispatch` for every node, and the trailing release. `dispatch` emits the
/// node's dispatch packet (and owns its kernarg buffer).
pub(super) fn emit_segment(
    plan: &rp::Pm4Plan,
    segment: &rp::Segment,
    arch_lowering: rp::ArchLowering,
    transport: &Transport<'_>,
    dispatch: impl FnMut(&mut Pm4Commands, usize) -> Result<(), String>,
) -> Result<Pm4Commands, String> {
    emit_segment_with(
        plan,
        segment,
        arch_lowering,
        transport.new_commands,
        transport.entry_policy,
        dispatch,
    )
}

/// [`emit_segment`] over exactly the transport parameters it reads, so the
/// emission is exercised without a device. Every rung lowers through the
/// stream's own architecture ([`Pm4Commands::system_acquire`],
/// [`Pm4Commands::acquire_inter_node`]); a pacing request on a stream with no
/// pacing packet (anything but gfx12) is refused, never dropped.
fn emit_segment_with(
    plan: &rp::Pm4Plan,
    segment: &rp::Segment,
    arch_lowering: rp::ArchLowering,
    new_commands: &dyn Fn() -> Pm4Commands,
    entry_policy: Gfx11EntryAcquirePolicy,
    mut dispatch: impl FnMut(&mut Pm4Commands, usize) -> Result<(), String>,
) -> Result<Pm4Commands, String> {
    let mut commands = paced(new_commands, arch_lowering);
    if arch_lowering.post_dispatch_nop != 0 && commands.architecture() != Pm4Architecture::Gfx12 {
        return Err(format!(
            "post-dispatch NOP pacing ({} dwords) is a gfx12 packet; a {:?} stream has none",
            arch_lowering.post_dispatch_nop,
            commands.architecture()
        ));
    }
    for op in plan.segment_ops(segment) {
        match op {
            Pm4Op::Entry => {
                commands.emit_entry_sentinel_reset()?;
                commands.acquire_entry(entry_policy);
            }
            Pm4Op::Boundary(v) => {
                if v.wait_idle {
                    commands.wait_compute_idle()?;
                }
                match v.acquire {
                    Rung::None => {}
                    Rung::InterNode => commands.acquire_inter_node(false),
                    Rung::System => commands.system_acquire(),
                }
            }
            Pm4Op::Dispatch(i) => dispatch(&mut commands, i)?,
            Pm4Op::Exit => commands.trailing_release()?,
            // Recorded tapes, DFlash windows and owned windows author no
            // conditionals: gfx12 has no COND_EXEC receipt and gfx1100 has
            // none either (`rp::cp_skip_admitted`).
            Pm4Op::SkipBegin(_) | Pm4Op::SkipEnd => {
                return Err("railgun M1 lowers no CP-skip conditionals".into())
            }
        }
    }
    Ok(commands)
}

/// What [`check_gfx11_stream`] counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Gfx11StreamCensus {
    pub(crate) dispatches: usize,
    pub(crate) wait_idles: usize,
    /// Mid-segment `acquire_inter_node_same_agent` (GCR 0x380) packets.
    pub(crate) inter_node_acquires: usize,
    /// ROCr system `ACQUIRE_MEM` packets (entry, boundaries, exit).
    pub(crate) system_acquires: usize,
    pub(crate) register_runs: usize,
}

/// Gate on the lowered exact-gfx1100 command stream: it may hold only what
/// the gfx11 legacy builder emits for railgun's rungs and nothing from the
/// gfx12 or conditional vocabularies. Accepted: `SET_SH_REG` (never the
/// `COMPUTE_DISPATCH_INTERLEAVE` register: no interleave experiment is part
/// of the lowering), `DISPATCH_DIRECT`, `EVENT_WRITE CS_PARTIAL_FLUSH`, and
/// `ACQUIRE_MEM` that is byte-identical to the builder's own system acquire
/// or same-agent acquire (GCR 0x380). A `NOP` (gfx12 pacing), `COND_EXEC`,
/// `RELEASE_MEM`/`WAIT_REG_MEM` fences, any other opcode, or an `ACQUIRE_MEM`
/// with a gfx12 GCR value fails the lowering naming the dword.
pub(crate) fn check_gfx11_stream(dwords: &[u32]) -> Result<Gfx11StreamCensus, String> {
    const SET_SH_REG: u32 = 0x76;
    const DISPATCH_DIRECT: u32 = 0x15;
    const EVENT_WRITE: u32 = 0x46;
    const ACQUIRE_MEM: u32 = 0x58;
    const CS_PARTIAL_FLUSH: u32 = 0x407;
    const COMPUTE_DISPATCH_INTERLEAVE: u32 = 0x22f;
    let reference = |emit: fn(&mut Gfx10Pm4CommandBuffer)| {
        let mut commands = Gfx10Pm4CommandBuffer::new();
        emit(&mut commands);
        commands.dwords().to_vec()
    };
    let system = reference(|c| c.acquire_system());
    let same_agent = reference(|c| c.acquire_inter_node_same_agent());
    let mut census = Gfx11StreamCensus::default();
    let mut cursor = 0usize;
    while cursor < dwords.len() {
        let header = dwords[cursor];
        if header >> 30 != 3 {
            return Err(format!(
                "dword {cursor} {header:#010x} is not a type-3 packet"
            ));
        }
        let opcode = (header >> 8) & 0xff;
        let body_dwords = ((header >> 16) & 0x3fff) as usize + 1;
        let next = cursor + 1 + body_dwords;
        if next > dwords.len() {
            return Err(format!(
                "dword {cursor}: packet {opcode:#x} overruns the stream"
            ));
        }
        let body = &dwords[cursor + 1..next];
        match opcode {
            SET_SH_REG => {
                let first = body[0];
                let end = first + (body.len() as u32 - 1);
                if (first..end).contains(&COMPUTE_DISPATCH_INTERLEAVE) {
                    return Err(format!(
                        "dword {cursor}: SET_SH_REG writes COMPUTE_DISPATCH_INTERLEAVE"
                    ));
                }
                census.register_runs += 1;
            }
            DISPATCH_DIRECT => {
                if body_dwords != 4 {
                    return Err(format!(
                        "dword {cursor}: DISPATCH_DIRECT has {body_dwords} body dwords"
                    ));
                }
                census.dispatches += 1;
            }
            EVENT_WRITE => {
                if body != [CS_PARTIAL_FLUSH] {
                    return Err(format!(
                        "dword {cursor}: EVENT_WRITE {body:#x?} is not CS_PARTIAL_FLUSH"
                    ));
                }
                census.wait_idles += 1;
            }
            ACQUIRE_MEM => {
                let packet = &dwords[cursor..next];
                if packet == system.as_slice() {
                    census.system_acquires += 1;
                } else if packet == same_agent.as_slice() {
                    census.inter_node_acquires += 1;
                } else {
                    return Err(format!(
                        "dword {cursor}: ACQUIRE_MEM {packet:#x?} is neither the gfx11 system \
                         acquire nor the same-agent acquire (GCR 0x380)"
                    ));
                }
            }
            0x10 => {
                return Err(format!(
                    "dword {cursor}: NOP packet (gfx12 dispatch pacing) in a gfx11 stream"
                ))
            }
            0x22 => return Err(format!("dword {cursor}: COND_EXEC in a gfx11 owned stream")),
            other => {
                return Err(format!(
                    "dword {cursor}: PM4 opcode {other:#x} is not part of the gfx11 owned lowering"
                ))
            }
        }
        cursor = next;
    }
    Ok(census)
}

/// The exact-gfx1100 owned command stream of `plan` emitted on the host:
/// the owned lowering's own emission loop and builder policies, with each
/// dispatch a synthetic packet (fixed kernel image, the node's grid, its
/// index as the kernarg address). Two plans of one program therefore differ
/// in these dwords exactly where their boundaries do. Checked as an owned
/// gfx11 stream.
#[cfg(feature = "lab")]
pub(crate) fn host_gfx11_dwords(
    program: &rk::KernelProgram,
    plan: &rp::Pm4Plan,
) -> Result<Vec<u32>, String> {
    use redline_dispatch::aql::Gfx10KernelImage;
    if !plan.is_single_segment(program.nodes.len()) {
        return Err("host emission covers one segment".into());
    }
    let image = Gfx10KernelImage {
        code_entry: 0x1_0000_0000,
        compute_pgm_rsrc1: 0x60af_0000,
        compute_pgm_rsrc2: 0x0000_0084,
        compute_pgm_rsrc3: 0,
        group_segment_size: 0,
        private_segment_size: 0,
        dynamic_callstack: false,
        wave32: true,
        kernel_code_properties: 1 << 10,
    };
    let make = || {
        Pm4Commands::new_with_dependency(
            Pm4Architecture::Gfx11,
            Pm4RegisterPolicy::Static,
            Gfx10DispatchInitiatorPolicy::Legacy,
            None,
            Gfx11ComputeResourceLimitsPolicy::Legacy,
            LegacyDependencyMode::CsPartialFlush,
        )
    };
    let commands = emit_segment_with(
        plan,
        &plan.segments[0],
        rp::ArchLowering::for_arch(&program.arch),
        &make,
        Gfx11EntryAcquirePolicy::System,
        |commands, i| {
            let Pm4Commands::Legacy { commands, .. } = commands else {
                return Err("not a gfx11 stream".into());
            };
            let geometry = LaunchGeometry::from_hip_workgroups(program.nodes[i].grid, [64, 1, 1])
                .map_err(|e| e.to_string())?;
            commands
                .dispatch_image(&image, geometry, 0, &[0x1000 + i as u32, 0])
                .map_err(|e| e.to_string())
        },
    )?;
    let dwords = commands
        .gfx11_dwords()
        .ok_or("not a gfx11 stream")?
        .to_vec();
    check_gfx11_stream(&dwords)?;
    Ok(dwords)
}

/// A dispatch packet's native dimensions for a HIP grid of `grid` workgroups
/// of `block` threads: gfx12 `USE_THREAD_DIMENSIONS` counts work-items
/// (`Err(axis)` on `u32` overflow); the gfx10/gfx11 packet counts
/// workgroups, so the HIP grid is the packet value unscaled.
fn native_dimensions(
    architecture: Pm4Architecture,
    grid: [u32; 3],
    block: [u32; 3],
) -> Result<[u32; 3], usize> {
    if architecture != Pm4Architecture::Gfx12 {
        return Ok(grid);
    }
    let mut workitems = [0u32; 3];
    for axis in 0..3 {
        workitems[axis] = grid[axis].checked_mul(block[axis]).ok_or(axis)?;
    }
    Ok(workitems)
}

/// One kernarg buffer whose bytes differ from the bound image.
#[derive(Clone, Debug)]
pub(crate) struct KernargMismatch {
    pub(crate) node: usize,
    pub(crate) symbol: String,
    /// VA of the buffer, its length and the pool allocation extent it owns.
    pub(crate) address: u64,
    pub(crate) length: usize,
    pub(crate) allocation: usize,
    /// First differing byte and the dwords around it.
    pub(crate) offset: usize,
    pub(crate) expected: u32,
    pub(crate) actual: u32,
    pub(crate) differing_bytes: usize,
    pub(crate) expected_head: Vec<u8>,
    pub(crate) actual_head: Vec<u8>,
}

/// A failed pre-submit self-check of the lowered state.
#[derive(Clone, Debug)]
pub(crate) struct SelfCheckFailure {
    /// The one-line description of the first mismatch.
    pub(crate) first: String,
    /// Every kernarg buffer that differs from its bound image.
    pub(crate) kernarg: Vec<KernargMismatch>,
}

/// A failed replay and what is known of the queue afterwards.
#[derive(Clone, Debug)]
pub(crate) struct OwnedReplayFailure {
    pub error: String,
    pub quiescence: ReplayQuiescence,
}

/// Outcome of a bounded wait on an in-flight replay.
#[derive(Debug)]
pub(crate) enum OwnedBoundedWait {
    Complete,
    Pending,
    Failed(OwnedReplayFailure),
}

/// The plan guard of every owned lowering ([`LoweringContext::lower`]): the
/// plan must carry, at every boundary, at least the visibility of the
/// program arch's [`rp::CacheTable`] rows for the hazards the program's own
/// effects create ([`railgun::planguard::check_plan_floor`]). Pure host work;
/// a refusal precedes every load, allocation and submit. A stronger plan is
/// legal; receipted rows are the table's rows, so a planner-derived plan
/// (either policy) always passes.
///
/// The floor is the arch's product table, unchanged, except for a plan that
/// carries an authenticated G4 attach ([`railgun::g4::G4Admission`], minted
/// only by [`railgun::g4::plan_with_pinned_g4`]): its floor is that policy's
/// admission table (exact gfx1201: the writer-side row at `WaitIdle +
/// InterNode`), re-derived here by [`railgun::g4::admission_floor_table`]
/// from the compiled-in, re-authenticated policy and bound to this program
/// (never a caller-supplied table). A witness that does not authenticate for
/// this program refuses the plan.
pub(crate) fn guard_plan(
    program: &rk::KernelProgram,
    plan: &rp::Pm4Plan,
) -> Result<(), railgun::planguard::PlanGuardError> {
    let table = match railgun::g4::admission_floor_table(program, plan) {
        Ok(Some(admission)) => admission,
        Ok(None) => rp::CacheTable::for_arch(&program.arch).ok_or_else(|| {
            railgun::planguard::PlanGuardError::NoTable {
                arch: program.arch.clone(),
            }
        })?,
        Err(why) => return Err(railgun::planguard::PlanGuardError::G4Admission(why)),
    };
    railgun::planguard::check_plan_floor(program, plan, &table)
}

/// [`guard_plan`] against an explicit floor table (the lab Halo lowering,
/// whose gfx1151 variants carry their own table).
#[cfg(feature = "lab")]
pub(crate) fn guard_plan_with(
    program: &rk::KernelProgram,
    plan: &rp::Pm4Plan,
    table: &rp::CacheTable,
) -> Result<(), railgun::planguard::PlanGuardError> {
    railgun::planguard::check_plan_floor(program, plan, table)
}

/// railgun's lowering of a directly authored program, with every object the
/// queue reads owned. Field order is drop order: the indirect buffer first,
/// then the kernels it dispatches, then the kernarg buffers it points at
/// (the order `PreparedPm4Replay` uses).
pub(crate) struct OwnedWindowLowering {
    graph: SingleQueuePm4Ib,
    _kernels: Vec<Kernel>,
    kernargs: Vec<KernargBuffer>,
    blocks: Vec<[u32; 3]>,
    publish: Option<usize>,
    command_dwords: u32,
    /// The stream's PM4 architecture: decides the dispatch packet's native
    /// dimension unit (gfx12 work-items, gfx11 workgroups).
    architecture: Pm4Architecture,
    /// Lab: the gfx11 command dwords with every node's kernarg address
    /// replaced by its owner (`0xca00_0000 | node`, `0xca`), so two lowerings
    /// of one program compare by IB bytes.
    #[cfg(feature = "lab")]
    normalized: Vec<u32>,
    /// Cold evidence of a Halo lowering; its presence also fixes the images.
    #[cfg(feature = "lab")]
    halo: Option<halo_pm::HaloPmEvidence>,
    /// The fixed Halo images were published by the first submit.
    #[cfg(feature = "lab")]
    halo_published: bool,
}

/// Lower `program` (one segment spanning every node, every node PM4) through
/// railgun's own plan with railgun's kernarg images. `kernels[i]` is the
/// loaded object of node `i`. Kernarg buffers come from `transport.pool`
/// (Redline's retained pool); the indirect buffer and its host-read
/// completion surfaces come from `graph_pool` (Redline's host pool). Nothing
/// is submitted.
fn lower_owned(
    program: &rk::KernelProgram,
    plan: &rp::Pm4Plan,
    arch_lowering: rp::ArchLowering,
    architecture: Pm4Architecture,
    kernels: Vec<Kernel>,
    transport: &Transport<'_>,
    graph_pool: &KernargPool,
    device: &GpuDevice,
    wrap: IbWrap,
    mode: LowerMode,
) -> Result<OwnedWindowLowering, String> {
    let nodes = program.nodes.len();
    if !plan.is_single_segment(nodes) {
        return Err(format!(
            "an owned window lowers exactly one segment over {nodes} nodes ({} segments)",
            plan.segments.len()
        ));
    }
    if let Some((i, node)) = program.nodes.iter().enumerate().find(|(_, n)| {
        // `Lowering::LabPending` (differential-verified, certificate
        // pending) lowers only in a lab build; a product build refuses
        // it with the message below, exactly as before.
        #[cfg(feature = "lab")]
        let lowerable = n.lowering.is_pm4_lowerable();
        #[cfg(not(feature = "lab"))]
        let lowerable = n.lowering.is_pm4();
        !lowerable
    }) {
        return Err(format!(
            "node {i} {} is not PM4-lowered: {:?}",
            node.symbol, node.lowering
        ));
    }
    if kernels.len() != nodes {
        return Err(format!(
            "{} loaded kernels for {nodes} nodes",
            kernels.len()
        ));
    }
    #[cfg(feature = "lab")]
    if matches!(mode, LowerMode::Halo(_))
        && (architecture != Pm4Architecture::Gfx11 || wrap != IbWrap::Unmodified)
    {
        return Err("the Halo lowering is a gfx11 stream wrapped unmodified".to_owned());
    }
    let words = program.authored_words();
    let mut buffers: Vec<Option<KernargBuffer>> = (0..nodes).map(|_| None).collect();
    #[cfg(feature = "lab")]
    let mut halo_nodes: Vec<Option<halo_pm::HaloNodeExpect>> = (0..nodes).map(|_| None).collect();
    let commands = emit_segment(
        plan,
        &plan.segments[0],
        arch_lowering,
        transport,
        |commands, i| {
            let node = &program.nodes[i];
            let metadata = kernels[i].metadata();
            let image = program.kernarg_image(i, metadata.kernarg_segment_size as usize, &words)?;
            let mut buffer = transport
                .pool
                .allocate_for(metadata)
                .map_err(|e| format!("{}: kernarg: {e}", node.symbol))?;
            buffer
                .write_exact(&image)
                .map_err(|e| format!("{}: kernarg: {e}", node.symbol))?;
            let mut workgroup = [0u16; 3];
            for axis in 0..3 {
                workgroup[axis] = u16::try_from(node.block[axis])
                    .map_err(|_| format!("{}: block exceeds u16", node.symbol))?;
            }
            let geometry = LaunchGeometry::from_hip_workgroups(node.grid, workgroup)
                .map_err(|e| format!("{}: {e}", node.symbol))?;
            device
                .validate_geometry(geometry)
                .map_err(|e| format!("{}: {e}", node.symbol))?;
            #[cfg(feature = "lab")]
            if matches!(mode, LowerMode::Halo(_)) {
                halo_nodes[i] = Some(halo_pm::HaloNodeExpect::new(
                    node,
                    &kernels[i],
                    buffer.address() as usize as u64,
                )?);
            }
            commands
                .dispatch(&kernels[i], geometry, node.dynamic_lds, buffer.address())
                .map_err(|e| format!("{}: {e}", node.symbol))?;
            buffers[i] = Some(buffer);
            Ok(())
        },
    )?;
    // The stream must be the one the context's device architecture lowers:
    // gfx12 command dwords, or a gfx11 stream holding only the vocabulary
    // exact gfx1100 owns (no gfx12 packet, no pacing NOP, no COND_EXEC).
    if commands.architecture() != architecture {
        return Err(format!(
            "owned lowering built a {:?} stream for a {architecture:?} device",
            commands.architecture()
        ));
    }
    #[cfg(feature = "lab")]
    let mut halo_check: Option<(Vec<halo_pm::HaloNodeExpect>, halo_pm::HaloCensus)> = None;
    match architecture {
        Pm4Architecture::Gfx12 => {
            if commands.gfx12_dwords().is_none() {
                return Err("an owned window lowers gfx12 command buffers only".to_owned());
            }
        }
        Pm4Architecture::Gfx11 => {
            let dwords = commands
                .gfx11_dwords()
                .ok_or("an owned gfx11 window lowers gfx11 command buffers only")?;
            match mode {
                LowerMode::Existing => {
                    check_gfx11_stream(dwords).map_err(|reason| {
                        format!("owned gfx1100 command stream refused: {reason}")
                    })?;
                }
                #[cfg(feature = "lab")]
                LowerMode::Halo(variant) => {
                    let checked = halo_nodes
                        .iter()
                        .cloned()
                        .collect::<Option<Vec<_>>>()
                        .ok_or("a gfx1151 node was never dispatched")?;
                    let census = halo_pm::check_halo_stream(dwords, &checked, variant).map_err(
                        |reason| format!("owned gfx1151 command stream refused: {reason}"),
                    )?;
                    halo_check = Some((checked, census));
                }
            }
        }
        Pm4Architecture::Gfx10 => return Err("an owned window never lowers gfx10".to_owned()),
    }
    let kernargs: Vec<KernargBuffer> = buffers
        .into_iter()
        .enumerate()
        .map(|(i, b)| b.ok_or_else(|| format!("node {i} was never dispatched")))
        .collect::<Result<_, _>>()?;
    let command_dwords = commands.len_dwords();
    // The lowering's SET_SH_REG writes skip values the SH state already holds,
    // so a kernarg high dword is only emitted where it changes: two lowerings
    // of one trace into different kernarg addresses differ in packet shape,
    // not in meaning. Normalize to the effective state instead: every packet
    // but SET_SH_REG verbatim, each DISPATCH_DIRECT preceded by the full SH
    // state it executes under (register, value pairs in register order), with
    // each kernarg address pair in COMPUTE_USER_DATA replaced by its owner node.
    #[cfg(feature = "lab")]
    let normalized = {
        const SET_SH_REG: u32 = 0x76;
        const DISPATCH_DIRECT: u32 = 0x15;
        const COMPUTE_USER_DATA_0: u32 = 0x240;
        let owners: std::collections::HashMap<u64, u32> = kernargs
            .iter()
            .enumerate()
            .map(|(i, k)| (k.address() as u64, i as u32))
            .collect();
        // A gfx12 stream is kept as lowered (the parity census reads its boundary packets and dispatch
        // geometry, never a kernarg address).
        let dwords = match commands.gfx12_dwords() {
            Some(raw) => raw,
            None => commands.gfx11_dwords().unwrap_or_default(),
        };
        let gfx12 = commands.gfx12_dwords().is_some();
        let mut state = std::collections::BTreeMap::<u32, u32>::new();
        let mut d = Vec::with_capacity(dwords.len());
        let mut cursor = 0usize;
        if gfx12 {
            d.extend_from_slice(dwords);
            cursor = dwords.len();
        }
        while cursor < dwords.len() {
            let header = dwords[cursor];
            let opcode = (header >> 8) & 0xff;
            let next = (cursor + 2 + ((header >> 16) & 0x3fff) as usize).min(dwords.len());
            let body = &dwords[cursor + 1..next];
            if opcode == SET_SH_REG && !body.is_empty() {
                for (k, v) in body[1..].iter().enumerate() {
                    state.insert(body[0] + k as u32, *v);
                }
                cursor = next;
                continue;
            }
            if opcode == DISPATCH_DIRECT {
                let mut snapshot: Vec<(u32, u32)> = state.iter().map(|(r, v)| (*r, *v)).collect();
                let mut j = 0;
                while j + 1 < snapshot.len() {
                    let (r, lo) = snapshot[j];
                    let (r1, hi) = snapshot[j + 1];
                    let user = (COMPUTE_USER_DATA_0..COMPUTE_USER_DATA_0 + 16).contains(&r);
                    match owners.get(&(u64::from(hi) << 32 | u64::from(lo))) {
                        Some(owner) if user && r1 == r + 1 => {
                            snapshot[j].1 = 0xca00_0000 | owner;
                            snapshot[j + 1].1 = 0xca;
                            j += 2;
                        }
                        _ => j += 1,
                    }
                }
                d.extend(snapshot.into_iter().flat_map(|(r, v)| [r, v]));
            }
            d.extend_from_slice(&dwords[cursor..next]);
            cursor = next;
        }
        d
    };
    #[cfg_attr(not(feature = "lab"), allow(unused_mut))]
    let mut graph = wrap.create(&commands, device, graph_pool)?;
    #[cfg(feature = "lab")]
    let halo = match halo_check {
        Some((checked, census)) => {
            halo_pm::verify_retained_ib(&mut graph, &checked)?;
            let local: Vec<bool> = kernargs.iter().map(|k| k.is_device_local()).collect();
            let dwords = commands
                .gfx11_dwords()
                .ok_or("an owned gfx11 window lowers gfx11 command buffers only")?;
            let LowerMode::Halo(variant) = mode else {
                return Err("a Halo check outside the Halo mode".to_owned());
            };
            Some(halo_pm::evidence(
                dwords,
                census,
                &checked,
                &local,
                variant,
                &normalized,
            ))
        }
        None => None,
    };
    let publish = kernargs
        .iter()
        .rposition(|kernarg| kernarg.is_device_local() && !kernarg.is_empty());
    Ok(OwnedWindowLowering {
        graph,
        _kernels: kernels,
        kernargs,
        blocks: program.nodes.iter().map(|n| n.block).collect(),
        publish,
        command_dwords,
        architecture,
        #[cfg(feature = "lab")]
        normalized,
        #[cfg(feature = "lab")]
        halo,
        #[cfg(feature = "lab")]
        halo_published: false,
    })
}

/// Which owned-lowering stream gate and command-buffer encoding a context
/// uses. The Halo mode exists in lab builds only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LowerMode {
    Existing,
    #[cfg(feature = "lab")]
    Halo(HaloVariant),
}

/// Lab only: which Halo lowering. `Strict` is the product-candidate
/// `WaitIdle + System` boundary plan. `InterNodeKill` lowers every internal
/// boundary with the inter-node same-agent acquire: never admitted, never
/// reported as a result, kill-sizing only.
#[cfg(feature = "lab")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaloVariant {
    Strict,
    InterNodeKill,
}

/// How the checked command stream becomes the retained indirect buffer. A
/// pure function of the device selector ([`DeviceSelect::ib_wrap`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IbWrap {
    /// `Pm4Commands::create_graph(.., None, false)`, unchanged: gfx11 gets
    /// the GPU-timestamp-wrapped IB, gfx12 its profiled constructor.
    Existing,
    /// `SingleQueuePm4Ib::create_gfx11` on the checked bytes: the submitted IB
    /// is exactly the validated stream.
    #[cfg(feature = "lab")]
    Unmodified,
}

impl IbWrap {
    fn create(
        self,
        commands: &Pm4Commands,
        device: &GpuDevice,
        pool: &KernargPool,
    ) -> Result<SingleQueuePm4Ib, String> {
        match self {
            IbWrap::Existing => commands.create_graph(device, pool, None, false),
            #[cfg(feature = "lab")]
            IbWrap::Unmodified => match commands {
                Pm4Commands::Legacy {
                    architecture: Pm4Architecture::Gfx11,
                    commands,
                    ..
                } => SingleQueuePm4Ib::create_gfx11(device, pool, commands)
                    .map_err(|error| error.to_string()),
                _ => Err("an unmodified IB is a gfx11 legacy stream".to_owned()),
            },
        }
    }
}

/// How [`LoweringContext::new`] picks the ROCr device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeviceSelect {
    /// The HSA agent at this ordinal (gfx12 owners; HIP and ROCr ordinals
    /// agree on the gfx12 hosts it is certified on).
    Ordinal(usize),
    /// The one ROCr GPU agent at this PCI bus address (the HIP device's own
    /// BDF). Required for gfx1100: the 7900 XTX hosts are multi-GPU and
    /// ordinals are not a device identity.
    Pci(PciBusId),
    /// The one ROCr GPU agent named exactly `gfx1151` at this full normalized
    /// BDF (lab builds; produced only by [`LoweringContext::new_halo_pm`],
    /// never by the ordinal/PCI paths, never an ordinal fallback).
    #[cfg(feature = "lab")]
    HaloPm(PciBusId),
}

impl DeviceSelect {
    /// The IB wrap this selector lowers with.
    pub(crate) fn ib_wrap(self) -> IbWrap {
        match self {
            DeviceSelect::Ordinal(_) | DeviceSelect::Pci(_) => IbWrap::Existing,
            #[cfg(feature = "lab")]
            DeviceSelect::HaloPm(_) => IbWrap::Unmodified,
        }
    }
}

/// Everything an owned lowering needs that does not depend on one window,
/// built ONCE per owner (the window builder) and shared by every skeleton it
/// lowers: one HSA [`Runtime`] and [`GpuDevice`], the host pool (indirect
/// buffers, completion surfaces), the retained kernarg pool (Redline's, VRAM by
/// default) and every loaded code object. A skeleton's kernels, kernarg buffers
/// and indirect buffer each hold an `Arc` to what they use (kernarg buffer ->
/// pool -> runtime, kernel -> executable -> runtime), so they outlive this
/// context and are released only when the skeleton is dropped.
pub(crate) struct LoweringContext {
    // Field order is drop order: loaded objects before the pools before the
    // device and runtime they belong to.
    executables: BTreeMap<CodeObjectId, Executable>,
    resolved: BTreeMap<(CodeObjectId, String), Kernel>,
    kernarg_pool: KernargPool,
    host_pool: KernargPool,
    device: GpuDevice,
    select: DeviceSelect,
    architecture: Pm4Architecture,
    register_policy: Pm4RegisterPolicy,
    dispatch_initiator_policy: super::Gfx10DispatchInitiatorPolicy,
    dispatch_interleave: Option<super::Gfx11DispatchInterleave>,
    resource_limits_policy: super::Gfx11ComputeResourceLimitsPolicy,
    entry_policy: super::Gfx11EntryAcquirePolicy,
    _runtime: Runtime,
}

/// Why an owned lowering refuses the ROCr device named `name` on PM4
/// architecture `architecture` and selector `select`, or `None` when it is a
/// certified target: any gfx12 device by ordinal or PCI address, EXACT
/// `gfx1100` identified by PCI address, and (lab builds) EXACT `gfx1151`
/// through [`DeviceSelect::HaloPm`] only. Every other gfx11 part and gfx10
/// are refused.
fn device_refusal(
    architecture: Pm4Architecture,
    name: &str,
    select: DeviceSelect,
) -> Option<String> {
    #[cfg(feature = "lab")]
    if let DeviceSelect::HaloPm(_) = select {
        return if architecture == Pm4Architecture::Gfx11
            && crate::owned_subst::OwnedArch::from_name(name)
                == Some(crate::owned_subst::OwnedArch::Gfx1151)
        {
            None
        } else {
            Some(format!(
                "the owned gfx1151 Halo lowering needs a gfx11 device named exactly gfx1151; \
                 {architecture:?} device {name} is refused"
            ))
        };
    }
    match architecture {
        Pm4Architecture::Gfx12 => None,
        Pm4Architecture::Gfx11 if name == "gfx1100" => match select {
            DeviceSelect::Pci(_) => None,
            DeviceSelect::Ordinal(ordinal) => Some(format!(
                "an owned gfx1100 window needs the device's PCI identity; ordinal {ordinal} \
                 does not identify a card on a multi-GPU host"
            )),
            #[cfg(feature = "lab")]
            DeviceSelect::HaloPm(_) => unreachable!("handled above"),
        },
        Pm4Architecture::Gfx11 => Some(format!(
            "an owned window lowers gfx12 or exact gfx1100 command buffers; gfx11 device {name} \
             is refused (railgun has no cache table, probe receipt or lowering certification for it)"
        )),
        Pm4Architecture::Gfx10 => Some(format!(
            "an owned window lowers gfx12 or exact gfx1100 command buffers; device {name} is gfx10"
        )),
    }
}

/// The one ROCr GPU agent at `pci`.
fn unique_gpu_at(runtime: &Runtime, pci: PciBusId) -> Result<GpuDevice, String> {
    let mut matches = runtime
        .gpu_devices()
        .map_err(|error| error.to_string())?
        .into_iter()
        .filter(|device| device.pci_bus_id() == pci);
    let device = matches
        .next()
        .ok_or_else(|| format!("no ROCr GPU agent at PCI {pci}"))?;
    if matches.next().is_some() {
        return Err(format!("more than one ROCr GPU agent at PCI {pci}"));
    }
    Ok(device)
}

impl LoweringContext {
    /// The context of the device `select` picks with the transport parameters
    /// Redline's PM4 prepare uses (`ReplayController::prepare_pm4_prefix_inner`):
    /// the dispatch-initiator, interleave, resource-limits and entry-acquire
    /// policies, the retained kernarg pool and
    /// `LegacyDependencyMode::CsPartialFlush`.
    ///
    /// gfx12 is selected by the caller's ordinal or PCI address. Exact
    /// gfx1100 requires the PCI address (a single matching ROCr GPU agent
    /// named exactly `gfx1100`) and takes the legacy defaults of every gfx11
    /// policy WITHOUT reading the gfx1151 experiment knobs
    /// (`HIPFIRE_GFX1151_PM4_*`, `HIPFIRE_GFX1100_PM4_EXPERIMENTS`): the
    /// lowering railgun certifies on gfx1100 is the byte-for-byte legacy one.
    /// The Halo selector takes the same legacy defaults and additionally pins
    /// `Pm4RegisterPolicy::Legacy` without reading configuration.
    pub(crate) fn new(select: DeviceSelect) -> Result<Self, String> {
        let runtime = Runtime::initialize(load_symbols().map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
        let device = match select {
            DeviceSelect::Ordinal(ordinal) => runtime
                .select_gpu(GpuSelector::Ordinal(ordinal))
                .map_err(|error| error.to_string())?,
            DeviceSelect::Pci(pci) => unique_gpu_at(&runtime, pci)?,
            #[cfg(feature = "lab")]
            DeviceSelect::HaloPm(pci) => unique_gpu_at(&runtime, pci)?,
        };
        let architecture = Pm4Architecture::from_device(&device)?;
        if let Some(reason) = device_refusal(architecture, device.name(), select) {
            return Err(reason);
        }
        let (dispatch_initiator_policy, dispatch_interleave, resource_limits_policy, entry_policy) =
            if architecture == Pm4Architecture::Gfx11 {
                (
                    Gfx10DispatchInitiatorPolicy::Legacy,
                    None,
                    Gfx11ComputeResourceLimitsPolicy::Legacy,
                    Gfx11EntryAcquirePolicy::System,
                )
            } else {
                (
                    gfx10_dispatch_initiator_policy(architecture, device.name()),
                    gfx1151_dispatch_interleave(architecture, device.name()),
                    gfx1151_resource_limits_policy(architecture, device.name()),
                    gfx1151_entry_acquire_policy(architecture, device.name()),
                )
            };
        let register_policy = match select {
            #[cfg(feature = "lab")]
            DeviceSelect::HaloPm(_) => halo_pm::halo_register_policy()?,
            _ => Pm4RegisterPolicy::from_config(),
        };
        let host_pool = KernargPool::discover(&device).map_err(|error| error.to_string())?;
        let kernarg_pool = retained_kernarg_pool(&device, &host_pool, entry_policy);
        Ok(Self {
            executables: BTreeMap::new(),
            resolved: BTreeMap::new(),
            kernarg_pool,
            host_pool,
            device,
            select,
            architecture,
            register_policy,
            dispatch_initiator_policy,
            dispatch_interleave,
            resource_limits_policy,
            entry_policy,
            _runtime: runtime,
        })
    }

    /// The Halo context of the HIP device whose full normalized BDF is `pci`:
    /// the sole producer of [`DeviceSelect::HaloPm`].
    #[cfg(feature = "lab")]
    pub(crate) fn new_halo_pm(pci: PciBusId) -> Result<Self, String> {
        Self::new(DeviceSelect::HaloPm(pci))
    }

    /// Distinct code objects loaded so far (each is loaded once per context).
    pub(crate) fn loaded_objects(&self) -> usize {
        self.executables.len()
    }

    /// [`lower_owned`] over this context. `artifacts[i]` is the loaded code
    /// object that owns node `i`'s symbol; each distinct object is loaded once
    /// for the whole context and node `i` resolves `{symbol}.kd` in it.
    /// Nothing is submitted.
    pub(crate) fn lower(
        &mut self,
        program: &rk::KernelProgram,
        plan: &rp::Pm4Plan,
        arch_lowering: rp::ArchLowering,
        artifacts: &[RecordedArtifact],
    ) -> Result<(OwnedWindowLowering, LowerTiming), String> {
        self.lower_with(program, plan, arch_lowering, artifacts, LowerMode::Existing)
    }

    /// Lower a Halo PM-twin program on a [`DeviceSelect::HaloPm`] context:
    /// plans it itself (`plan_gfx1151_pm_twins`, no caller plan), emits through
    /// the shared loop, checks the dwords against an independent schedule and
    /// retains the UNMODIFIED checked IB. Returns the lowering with its cold
    /// evidence. Nothing is submitted.
    #[cfg(feature = "lab")]
    pub(crate) fn lower_halo_pm(
        &mut self,
        program: &rk::KernelProgram,
        artifacts: &[RecordedArtifact],
        variant: HaloVariant,
    ) -> Result<(OwnedWindowLowering, LowerTiming, halo_pm::HaloPmEvidence), String> {
        if !matches!(self.select, DeviceSelect::HaloPm(_)) {
            return Err("lower_halo_pm needs a DeviceSelect::HaloPm context".to_owned());
        }
        halo_pm::admit_program(program)?;
        let plan = match variant {
            HaloVariant::Strict => rp::plan_gfx1151_pm_twins(program)?,
            HaloVariant::InterNodeKill => rp::plan_gfx1151_kill_sizing(program)?,
        };
        halo_pm::admit_plan(&plan, program.nodes.len())?;
        let (lowering, timing) = self.lower_with(
            program,
            &plan,
            rp::ArchLowering {
                post_dispatch_nop: 0,
            },
            artifacts,
            LowerMode::Halo(variant),
        )?;
        let evidence = lowering
            .halo_evidence()
            .cloned()
            .ok_or("the gfx1151 lowering produced no evidence")?;
        Ok((lowering, timing, evidence))
    }

    fn lower_with(
        &mut self,
        program: &rk::KernelProgram,
        plan: &rp::Pm4Plan,
        arch_lowering: rp::ArchLowering,
        artifacts: &[RecordedArtifact],
        mode: LowerMode,
    ) -> Result<(OwnedWindowLowering, LowerTiming), String> {
        #[cfg(feature = "lab")]
        if matches!(self.select, DeviceSelect::HaloPm(_)) != matches!(mode, LowerMode::Halo(_)) {
            return Err(
                "a Halo context lowers only through lower_halo_pm, and only a Halo context may"
                    .to_owned(),
            );
        }
        let started = std::time::Instant::now();
        let loaded_before = self.executables.len();
        if artifacts.len() != program.nodes.len() {
            return Err(format!(
                "{} code objects for {} nodes",
                artifacts.len(),
                program.nodes.len()
            ));
        }
        // The caller's plan is not trusted: re-derive the least boundary set
        // the program's effects need and refuse a weaker plan before any
        // code object is loaded or kernarg buffer allocated.
        #[cfg(feature = "lab")]
        if let LowerMode::Halo(variant) = mode {
            guard_plan_with(program, plan, &halo_pm::floor_table(variant))
                .map_err(|error| error.to_string())?;
        } else {
            guard_plan(program, plan).map_err(|error| error.to_string())?;
        }
        #[cfg(not(feature = "lab"))]
        guard_plan(program, plan).map_err(|error| error.to_string())?;
        // Exact-device identity (gfx1100): the program must have been authored
        // for the very architecture of the device this context lowers for.
        if self.architecture == Pm4Architecture::Gfx11 && program.arch != self.device.name() {
            return Err(format!(
                "program arch {} is not the owned lowering device {}",
                program.arch,
                self.device.name()
            ));
        }
        let mut kernels = Vec::with_capacity(program.nodes.len());
        for (node, artifact) in program.nodes.iter().zip(artifacts) {
            let id = artifact.id();
            if !self.executables.contains_key(&id) {
                let executable = Executable::load(&self.device, artifact.image().clone())
                    .map_err(|error| format!("load {artifact}: {error}"))?;
                self.executables.insert(id, executable);
            }
            let key = (id, format!("{}.kd", node.symbol));
            if !self.resolved.contains_key(&key) {
                let kernel = self.executables[&id]
                    .kernel(&key.1)
                    .map_err(|error| format!("resolve {}: {error}", key.1))?;
                self.resolved.insert(key.clone(), kernel);
            }
            kernels.push(self.resolved[&key].clone());
        }
        let load_us = started.elapsed().as_micros() as u64;
        let new_objects = self.executables.len() - loaded_before;
        let (architecture, register_policy) = (self.architecture, self.register_policy);
        let (initiator, interleave, limits) = (
            self.dispatch_initiator_policy,
            self.dispatch_interleave,
            self.resource_limits_policy,
        );
        let new_commands = || {
            #[cfg(feature = "lab")]
            if matches!(mode, LowerMode::Halo(_)) {
                return halo_pm::halo_new_commands();
            }
            Pm4Commands::new_with_dependency(
                architecture,
                register_policy,
                initiator,
                interleave,
                limits,
                LegacyDependencyMode::CsPartialFlush,
            )
        };
        let transport = Transport {
            pool: &self.kernarg_pool,
            new_commands: &new_commands,
            entry_policy: self.entry_policy,
        };
        let emit_started = std::time::Instant::now();
        let lowering = lower_owned(
            program,
            plan,
            arch_lowering,
            architecture,
            kernels,
            &transport,
            &self.host_pool,
            &self.device,
            self.select.ib_wrap(),
            mode,
        )?;
        Ok((
            lowering,
            LowerTiming {
                load_us,
                new_objects,
                emit_us: emit_started.elapsed().as_micros() as u64,
            },
        ))
    }
}

/// Where one [`LoweringContext::lower`] spent its time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LowerTiming {
    /// Loading and resolving code objects (zero once they are all loaded).
    pub load_us: u64,
    /// Code objects loaded by this call (not already in the context).
    pub new_objects: usize,
    /// Kernarg allocation, IB emission and graph creation.
    pub emit_us: u64,
}

impl OwnedWindowLowering {
    /// Command dwords of the retained indirect buffer.
    pub(crate) fn command_dwords(&self) -> u32 {
        self.command_dwords
    }

    /// Lab: the command dwords with kernarg addresses replaced by owners.
    #[cfg(feature = "lab")]
    pub(crate) fn normalized_dwords(&self) -> &[u32] {
        &self.normalized
    }

    /// Replace node `node`'s whole kernarg segment (one
    /// `KernelProgram::encode_kernarg_into` image). Only valid while the
    /// queue is quiescent.
    pub(crate) fn write_kernarg(&mut self, node: usize, image: &[u8]) -> Result<(), String> {
        #[cfg(feature = "lab")]
        if self.halo.is_some() {
            return Err("a gfx1151 Halo lowering has fixed images; no kernarg write".to_owned());
        }
        self.kernargs
            .get_mut(node)
            .ok_or_else(|| format!("no node {node}"))?
            .write_exact(image)
            .map_err(|e| format!("node {node}: kernarg: {e}"))
    }

    /// Patch node `node`'s dispatch geometry in the indirect buffer to the
    /// HIP grid `grid` (workgroups). gfx12 dispatch packets count work-items,
    /// so the grid is scaled by the node's block, checked; the gfx11
    /// `DISPATCH_DIRECT` counts workgroups and takes the grid as is. Only
    /// valid while the queue is quiescent.
    pub(crate) fn patch_grid(&mut self, node: usize, grid: [u32; 3]) -> Result<(), String> {
        #[cfg(feature = "lab")]
        if self.halo.is_some() {
            return Err("a gfx1151 Halo lowering has fixed images; no grid patch".to_owned());
        }
        let block = *self
            .blocks
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let dimensions = native_dimensions(self.architecture, grid, block).map_err(|axis| {
            format!(
                "node {node}: grid overflow axis={axis} workgroups={} workgroup={}",
                grid[axis], block[axis]
            )
        })?;
        self.graph
            .patch_dispatch_dimensions(node, dimensions)
            .map_err(|e| e.to_string())
    }

    /// Read back the lowered state exactly as the command processor and the
    /// kernels will see it and compare it with what the window bound: every
    /// node's kernarg buffer (explicit and hidden bytes) against its bound
    /// image, and every `DISPATCH_DIRECT` in the retained indirect buffer
    /// against the bound grid (work-items) and the node's block. Quiescent
    /// use only. Every kernarg buffer is scanned (after a publish, so a
    /// posted-but-unlanded write cannot hide); the failure names the first
    /// mismatch and carries every mismatching buffer with its VA range.
    pub(crate) fn verify_state(
        &mut self,
        symbols: &[String],
        images: &[&[u8]],
        grids: &[[u32; 3]],
    ) -> Result<(), SelfCheckFailure> {
        let nodes = self.kernargs.len();
        let plain = |first: String| SelfCheckFailure {
            first,
            kernarg: Vec::new(),
        };
        if images.len() != nodes || grids.len() != nodes || symbols.len() != nodes {
            return Err(plain(format!(
                "{} images, {} grids, {} symbols for {nodes} lowered nodes",
                images.len(),
                grids.len(),
                symbols.len()
            )));
        }
        self.publish_host_writes();
        let mut bad: Vec<KernargMismatch> = Vec::new();
        let mut shape_error: Option<String> = None;
        for (node, (buffer, image)) in self.kernargs.iter_mut().zip(images).enumerate() {
            let address = buffer.address() as usize as u64;
            let allocation = buffer.allocation_size();
            let actual: &[u8] = buffer.as_mut_bytes();
            if actual.len() != image.len() {
                shape_error.get_or_insert_with(|| {
                    format!(
                        "node {node} {}: kernarg buffer is {} bytes, the bound image {}",
                        symbols[node],
                        actual.len(),
                        image.len()
                    )
                });
                continue;
            }
            let Some(at) = actual.iter().zip(*image).position(|(a, b)| a != b) else {
                continue;
            };
            let word = at & !3;
            let get = |bytes: &[u8]| {
                let mut w = [0u8; 4];
                let end = (word + 4).min(bytes.len());
                w[..end - word].copy_from_slice(&bytes[word..end]);
                u32::from_le_bytes(w)
            };
            let head = image.len().min(16);
            bad.push(KernargMismatch {
                node,
                symbol: symbols[node].clone(),
                address,
                length: actual.len(),
                allocation,
                offset: at,
                expected: get(image),
                actual: get(actual),
                differing_bytes: actual.iter().zip(*image).filter(|(a, b)| a != b).count(),
                expected_head: image[..head].to_vec(),
                actual_head: actual[..head].to_vec(),
            });
        }
        if let Some(first) = shape_error {
            return Err(SelfCheckFailure {
                first,
                kernarg: bad,
            });
        }
        if let Some(m) = bad.first() {
            return Err(SelfCheckFailure {
                first: format!(
                    "node {} {}: kernarg byte +{} (dword +{}) expected {:#010x} actual {:#010x} \
                     ({} of {} kernarg buffers differ)",
                    m.node,
                    m.symbol,
                    m.offset,
                    m.offset & !3,
                    m.expected,
                    m.actual,
                    bad.len(),
                    nodes
                ),
                kernarg: bad,
            });
        }
        let decoded = self
            .graph
            .decode_dispatches()
            .map_err(|e| plain(e.to_string()))?;
        if decoded.len() != nodes {
            return Err(plain(format!(
                "the retained IB holds {} dispatches for {nodes} lowered nodes",
                decoded.len()
            )));
        }
        for (node, d) in decoded.iter().enumerate() {
            let block = self.blocks[node];
            let want = native_dimensions(self.architecture, grids[node], block).map_err(|_| {
                plain(format!(
                    "node {node} {}: bound grid {:?} x block {block:?} overflows",
                    symbols[node], grids[node]
                ))
            })?;
            if d.dimensions != want {
                let unit = if self.architecture == Pm4Architecture::Gfx12 {
                    format!("grid {:?} x block {block:?}", grids[node])
                } else {
                    format!("workgroup counts {:?}", grids[node])
                };
                return Err(plain(format!(
                    "node {node} {}: IB dispatch dimensions expected {want:?} ({unit}) actual {:?}",
                    symbols[node], d.dimensions
                )));
            }
            if d.workgroup != Some(block) {
                return Err(plain(format!(
                    "node {node} {}: IB workgroup size expected {block:?} actual {:?}",
                    symbols[node], d.workgroup
                )));
            }
        }
        Ok(())
    }

    /// `(address, length, allocation size)` of every node's kernarg buffer.
    pub(crate) fn kernarg_ranges(&self) -> Vec<(u64, usize, usize)> {
        self.kernargs
            .iter()
            .map(|k| (k.address() as usize as u64, k.len(), k.allocation_size()))
            .collect()
    }

    /// Make every host kernarg write since the last call GPU-visible.
    pub(crate) fn publish_host_writes(&self) {
        if let Some(index) = self.publish {
            self.kernargs[index].publish_host_writes();
        }
    }

    /// Submit the retained indirect buffer once and wait for it.
    ///
    /// # Safety
    ///
    /// Every pointer in the written kernarg images must still refer to a live
    /// allocation of the owner (the window binding key proves it).
    pub(crate) unsafe fn replay_and_wait(&mut self) -> Result<(), OwnedReplayFailure> {
        // SAFETY: forwarded from this method's caller.
        unsafe { self.graph.replay_and_wait_checked() }.map_err(Self::replay_failure)
    }

    /// Publish the retained indirect buffer once and return without waiting.
    /// `Ok(())` means the replay is in flight: no kernarg or grid may be
    /// written and nothing may be submitted until [`Self::wait_replay`]
    /// returns (or this lowering is dropped, which inactivates the queue
    /// before the kernargs are freed).
    ///
    /// # Safety
    ///
    /// As [`Self::replay_and_wait`], for the whole time the replay is in
    /// flight (until `wait_replay` returns `Ok`, and after an error through
    /// this lowering's destruction).
    pub(crate) unsafe fn replay_submit(&mut self) -> Result<(), OwnedReplayFailure> {
        // SAFETY: forwarded from this method's caller.
        unsafe { self.graph.replay_submit_checked() }.map_err(Self::replay_failure)
    }

    /// Wait for the replay [`Self::replay_submit`] published (`Ok(())` at once
    /// when none is in flight), with `replay_and_wait`'s timeout, watchdog and
    /// quiescence semantics.
    pub(crate) fn wait_replay(&mut self) -> Result<(), OwnedReplayFailure> {
        self.graph
            .wait_replay_checked()
            .map_err(Self::replay_failure)
    }

    /// Like [`Self::wait_replay`] with a caller `timeout`; a plain timeout is
    /// `Pending` (nothing inactivated, replay still in flight).
    pub(crate) fn wait_replay_bounded(&mut self, timeout: std::time::Duration) -> OwnedBoundedWait {
        match self.graph.wait_replay_bounded_checked(timeout) {
            Ok(redline_dispatch::aql::ReplayWait::Complete) => OwnedBoundedWait::Complete,
            Ok(redline_dispatch::aql::ReplayWait::Pending) => OwnedBoundedWait::Pending,
            Err(e) => OwnedBoundedWait::Failed(Self::replay_failure(e)),
        }
    }

    /// Cancel the in-flight replay (queue inactivation) and observe up to
    /// `observe` for retirement evidence.
    pub(crate) fn cancel_replay(
        &mut self,
        observe: std::time::Duration,
    ) -> Result<redline_dispatch::aql::CancelEvidence, String> {
        self.graph
            .cancel_replay_observed(observe)
            .map_err(|e| e.to_string())
    }

    fn replay_failure(
        (error, quiescence): (
            redline_dispatch::aql::ReplayError,
            redline_dispatch::aql::Quiescence,
        ),
    ) -> OwnedReplayFailure {
        OwnedReplayFailure {
            error: error.to_string(),
            quiescence: match quiescence {
                redline_dispatch::aql::Quiescence::Proven => ReplayQuiescence::Proven,
                redline_dispatch::aql::Quiescence::Unknown => ReplayQuiescence::Unknown,
            },
        }
    }
}

#[cfg(feature = "lab")]
impl OwnedWindowLowering {
    /// Cold evidence of a Halo lowering (`None` for every other lowering).
    pub(crate) fn halo_evidence(&self) -> Option<&halo_pm::HaloPmEvidence> {
        self.halo.as_ref()
    }

    /// Halo's one submit: publish the fixed kernarg images on first use after
    /// the lowering, then submit the retained IB once and wait for the checked
    /// completion. The images are fixed (see `write_kernarg`/`patch_grid`).
    ///
    /// # Safety
    ///
    /// As [`Self::replay_and_wait`].
    pub(crate) unsafe fn halo_submit_and_wait(&mut self) -> Result<(), OwnedReplayFailure> {
        if self.halo.is_none() {
            return Err(OwnedReplayFailure {
                error: "not a gfx1151 Halo lowering".to_owned(),
                quiescence: ReplayQuiescence::Proven,
            });
        }
        if !self.halo_published {
            self.publish_host_writes();
            self.halo_published = true;
        }
        // SAFETY: forwarded from this method's caller.
        unsafe { self.replay_and_wait() }
    }
}

/// Exact-gfx1151 (Strix Halo) PeaceMaker-twin lowering (I2 ticket B). Lab
/// builds only: nothing here is reachable from a product build. The Halo
/// stream is checked dword by dword against a schedule computed here from the
/// nodes' effects, never against the plan the emitter followed.
#[cfg(feature = "lab")]
pub(super) mod halo_pm {
    use super::*;
    use crate::replay::gfx11_cwsr_priv;
    use railgun::kernel::RegionEffect;
    use redline_dispatch::aql::Gfx10KernelImage;
    use sha2::{Digest, Sha256};

    const SET_SH_REG: u32 = 0x76;
    const DISPATCH_DIRECT: u32 = 0x15;
    const EVENT_WRITE: u32 = 0x46;
    const CS_PARTIAL_FLUSH: u32 = 0x407;
    /// `GCR_CNTL` of ROCr's gfx10+ system acquire (the last packet dword).
    const SYSTEM_ACQUIRE_GCR: u32 = 0x1c3f1;
    /// `GCR_CNTL` of the same-agent inter-node acquire (the last packet dword).
    const INTER_NODE_ACQUIRE_GCR: u32 = 0x380;

    const COMPUTE_NUM_THREAD_X: u32 = 0x207;
    const COMPUTE_PGM_LO: u32 = 0x20c;
    const COMPUTE_PGM_RSRC1: u32 = 0x212;
    const COMPUTE_RESOURCE_LIMITS: u32 = 0x215;
    const COMPUTE_TMPRING_SIZE: u32 = 0x218;
    const COMPUTE_PGM_RSRC3: u32 = 0x228;
    const COMPUTE_USER_DATA_0: u32 = 0x240;

    const RSRC1_PRIV: u32 = 1 << 20;
    const RSRC2_SCRATCH_EN: u32 = 1;
    const RSRC2_USER_SGPR_SHIFT: u32 = 1;
    const RSRC2_USER_SGPR_MASK: u32 = 0x1f;
    const LDS_SIZE_MASK: u32 = 0x00ff_8000;
    const LDS_SIZE_SHIFT: u32 = 15;
    const LDS_GRANULE: u32 = 512;
    const PROP_PRIVATE_SEGMENT_BUFFER: u16 = 1 << 0;
    const PROP_KERNARG_SEGMENT_PTR: u16 = 1 << 3;
    const PROP_WAVEFRONT_SIZE32: u16 = 1 << 10;
    /// `COMPUTE_SHADER_EN | FORCE_START_AT_000 | ORDERED_APPEND_ENBL | CS_W32_EN`.
    const LEGACY_WAVE32_INITIATOR: u32 = 1 | (1 << 2) | (1 << 3) | (1 << 15);

    pub(super) fn packet_header(opcode: u32, body_dwords: u32, compute: bool) -> u32 {
        (3 << 30) | ((body_dwords - 1) << 16) | (opcode << 8) | if compute { 1 << 1 } else { 0 }
    }

    /// The register encoding of the Halo leg: full legacy register programming,
    /// pinned here and never read from configuration. Refuses when the CWSR
    /// `PRIV` bit would be cleared.
    pub(super) fn halo_register_policy_with(cwsr_priv: bool) -> Result<Pm4RegisterPolicy, String> {
        if !cwsr_priv {
            return Err(
                "an owned gfx1151 window needs COMPUTE_PGM_RSRC1.PRIV on every dispatch (gfx11 \
                 CWSR); the PRIV control is cleared"
                    .to_owned(),
            );
        }
        Ok(Pm4RegisterPolicy::Legacy)
    }

    pub(super) fn halo_register_policy() -> Result<Pm4RegisterPolicy, String> {
        halo_register_policy_with(gfx11_cwsr_priv(Pm4Architecture::Gfx11))
    }

    /// A fresh Halo command buffer: every policy pinned, no configuration read.
    pub(super) fn halo_new_commands() -> Pm4Commands {
        Pm4Commands::new_with_dependency(
            Pm4Architecture::Gfx11,
            Pm4RegisterPolicy::Legacy,
            Gfx10DispatchInitiatorPolicy::Legacy,
            None,
            Gfx11ComputeResourceLimitsPolicy::Legacy,
            LegacyDependencyMode::CsPartialFlush,
        )
    }

    /// What the whole program must be before any lowering work.
    pub(super) fn admit_program(program: &rk::KernelProgram) -> Result<(), String> {
        if crate::owned_subst::OwnedArch::from_name(&program.arch)
            != Some(crate::owned_subst::OwnedArch::Gfx1151)
        {
            return Err(format!("program arch {} is not gfx1151", program.arch));
        }
        if program.nodes.is_empty() {
            return Err("an owned gfx1151 window needs at least one node".to_owned());
        }
        if !program.conditionals.is_empty() || !program.groups.is_empty() {
            return Err("an owned gfx1151 window admits no conditionals or groups".to_owned());
        }
        if let Some((i, node)) = program
            .nodes
            .iter()
            .enumerate()
            .find(|(_, node)| !node.lowering.is_pm4())
        {
            return Err(format!(
                "node {i} {} is not certified PM4 (no lab-pending lowering on gfx1151): {:?}",
                node.symbol, node.lowering
            ));
        }
        Ok(())
    }

    pub(super) fn admit_plan(plan: &rp::Pm4Plan, nodes: usize) -> Result<(), String> {
        if !plan.skips.is_empty() || !plan.groups.is_empty() || !plan.pending.is_empty() {
            return Err("the gfx1151 plan holds skips, groups or pending admissions".to_owned());
        }
        if !plan.is_single_segment(nodes) {
            return Err(format!(
                "an owned gfx1151 window lowers exactly one segment over {nodes} nodes"
            ));
        }
        Ok(())
    }

    /// One node's frozen launch: the loaded descriptor, geometry, kernarg VA
    /// and effects.
    #[derive(Clone, Debug)]
    pub(super) struct HaloNodeExpect {
        pub(super) symbol: String,
        pub(super) image: Gfx10KernelImage,
        pub(super) grid: [u32; 3],
        pub(super) block: [u32; 3],
        pub(super) dynamic_lds: u32,
        pub(super) kernarg_address: u64,
        pub(super) effects: Vec<RegionEffect>,
    }

    /// The registers one dispatch must program, derived from the descriptor.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(super) struct HaloResolved {
        pub(super) rsrc1: u32,
        pub(super) rsrc2: u32,
        pub(super) user_sgprs: Vec<u32>,
    }

    impl HaloNodeExpect {
        pub(super) fn new(
            node: &rk::KernelNode,
            kernel: &Kernel,
            kernarg_address: u64,
        ) -> Result<Self, String> {
            let image = Gfx10KernelImage::from_hsa(kernel)
                .map_err(|e| format!("{}: kernel descriptor: {e:?}", node.symbol))?;
            let expect = Self {
                symbol: node.symbol.clone(),
                image,
                grid: node.grid,
                block: node.block,
                dynamic_lds: node.dynamic_lds,
                kernarg_address,
                effects: node.effects.clone(),
            };
            expect.resolve()?;
            Ok(expect)
        }

        /// The scratch / PRIV / block / SGPR / LDS gates. Any failure refuses
        /// the whole window before an IB exists.
        pub(super) fn resolve(&self) -> Result<HaloResolved, String> {
            let name = &self.symbol;
            let image = &self.image;
            if !image.wave32 || image.kernel_code_properties & PROP_WAVEFRONT_SIZE32 == 0 {
                return Err(format!("{name}: gfx1151 PM twins are wave32"));
            }
            if image.dynamic_callstack {
                return Err(format!("{name}: dynamic callstack (scratch) is refused"));
            }
            if image.private_segment_size != 0 {
                return Err(format!(
                    "{name}: private segment {} bytes (scratch) is refused",
                    image.private_segment_size
                ));
            }
            if image.compute_pgm_rsrc2 & RSRC2_SCRATCH_EN != 0 {
                return Err(format!(
                    "{name}: RSRC2.SCRATCH_EN is set (scratch) and refused"
                ));
            }
            let allowed =
                PROP_PRIVATE_SEGMENT_BUFFER | PROP_KERNARG_SEGMENT_PTR | PROP_WAVEFRONT_SIZE32;
            let unsupported = image.kernel_code_properties & !allowed;
            if unsupported != 0 {
                return Err(format!(
                    "{name}: kernel code properties {unsupported:#x} need user state the \
                     owned path cannot populate"
                ));
            }
            if image.kernel_code_properties & PROP_KERNARG_SEGMENT_PTR == 0 {
                return Err(format!("{name}: no kernarg segment pointer SGPR"));
            }
            if self.kernarg_address == 0 {
                return Err(format!("{name}: null kernarg address"));
            }
            if image.code_entry == 0 || image.code_entry & 0xff != 0 {
                return Err(format!(
                    "{name}: code entry {:#x} is not 256-byte aligned",
                    image.code_entry
                ));
            }
            let mut user_sgprs = Vec::with_capacity(6);
            if image.kernel_code_properties & PROP_PRIVATE_SEGMENT_BUFFER != 0 {
                user_sgprs.extend_from_slice(&[0; 4]);
            }
            user_sgprs.push(self.kernarg_address as u32);
            user_sgprs.push((self.kernarg_address >> 32) as u32);
            let declared =
                (image.compute_pgm_rsrc2 >> RSRC2_USER_SGPR_SHIFT) & RSRC2_USER_SGPR_MASK;
            if declared as usize != user_sgprs.len() {
                return Err(format!(
                    "{name}: RSRC2 declares {declared} user SGPRs, the descriptor's properties \
                     load {}",
                    user_sgprs.len()
                ));
            }
            let mut threads = 1u64;
            for axis in 0..3 {
                if self.block[axis] == 0 || self.block[axis] > u32::from(u16::MAX) {
                    return Err(format!(
                        "{name}: block {:?} axis {axis} out of range",
                        self.block
                    ));
                }
                if self.grid[axis] == 0 {
                    return Err(format!("{name}: grid {:?} axis {axis} is zero", self.grid));
                }
                threads *= u64::from(self.block[axis]);
            }
            if threads > 1024 {
                return Err(format!(
                    "{name}: block {:?} is {threads} threads (> 1024)",
                    self.block
                ));
            }
            let group = image
                .group_segment_size
                .checked_add(self.dynamic_lds)
                .ok_or_else(|| format!("{name}: LDS bytes overflow"))?;
            let blocks = group.div_ceil(LDS_GRANULE);
            if blocks > LDS_SIZE_MASK >> LDS_SIZE_SHIFT {
                return Err(format!(
                    "{name}: {group} LDS bytes exceed the legacy encoding"
                ));
            }
            Ok(HaloResolved {
                rsrc1: image.compute_pgm_rsrc1 | RSRC1_PRIV,
                rsrc2: (image.compute_pgm_rsrc2 & !LDS_SIZE_MASK) | (blocks << LDS_SIZE_SHIFT),
                user_sgprs,
            })
        }
    }

    fn conflicts(a: &[RegionEffect], b: &[RegionEffect]) -> bool {
        a.iter().any(|x| {
            b.iter()
                .any(|y| x.resource == y.resource && (x.writes() || y.writes()))
        })
    }

    /// `required[j]`: a boundary is needed before node `j` iff it shares a
    /// resource with any node since the last boundary (the entry before node
    /// 0 counts) and one of the two effects writes. `required[0]` is false.
    pub(super) fn boundary_schedule(effects: &[&[RegionEffect]]) -> Vec<bool> {
        let mut required = vec![false; effects.len()];
        let mut epoch = 0usize;
        for j in 1..effects.len() {
            if (epoch..j).any(|i| conflicts(effects[i], effects[j])) {
                required[j] = true;
                epoch = j;
            }
        }
        required
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct HaloCensus {
        pub(crate) dispatches: usize,
        pub(crate) partial_flushes: usize,
        pub(crate) system_acquires: usize,
        pub(crate) inter_node_acquires: usize,
        pub(crate) register_runs: usize,
    }

    struct Packet<'a> {
        at: usize,
        opcode: u32,
        dwords: &'a [u32],
    }

    fn decode(dwords: &[u32]) -> Result<Vec<Packet<'_>>, String> {
        let mut out = Vec::new();
        let mut at = 0usize;
        while at < dwords.len() {
            let header = dwords[at];
            if header >> 30 != 3 {
                return Err(format!("dword {at} {header:#010x} is not a type-3 packet"));
            }
            let next = at + 2 + ((header >> 16) & 0x3fff) as usize;
            if next > dwords.len() {
                return Err(format!("dword {at}: packet overruns the stream"));
            }
            out.push(Packet {
                at,
                opcode: (header >> 8) & 0xff,
                dwords: &dwords[at..next],
            });
            at = next;
        }
        Ok(out)
    }

    struct Walk<'a> {
        packets: Vec<Packet<'a>>,
        next: usize,
    }

    impl Walk<'_> {
        fn expect(&mut self, what: &str, want: &[u32]) -> Result<(), String> {
            let Some(packet) = self.packets.get(self.next) else {
                return Err(format!("stream ends before {what}"));
            };
            if packet.dwords == want {
                self.next += 1;
                return Ok(());
            }
            let kind = match packet.opcode {
                0x10 => " (NOP)",
                0x22 => " (COND_EXEC)",
                0x49 => " (RELEASE_MEM)",
                0x3c => " (WAIT_REG_MEM)",
                _ => "",
            };
            Err(format!(
                "dword {}: expected {what} {want:#x?}, found opcode {:#x}{kind} {:#x?}",
                packet.at, packet.opcode, packet.dwords
            ))
        }
    }

    fn system_acquire_dwords() -> Vec<u32> {
        let mut reference = Gfx10Pm4CommandBuffer::new();
        reference.acquire_system();
        reference.dwords().to_vec()
    }

    fn inter_node_acquire_dwords() -> Vec<u32> {
        let mut reference = Gfx10Pm4CommandBuffer::new();
        reference.acquire_inter_node_same_agent();
        reference.dwords().to_vec()
    }

    /// The plan-guard floor of a Halo variant: that variant's own table.
    pub(super) fn floor_table(variant: HaloVariant) -> rp::CacheTable {
        match variant {
            HaloVariant::Strict => rp::gfx1151_pm_twins_table(),
            HaloVariant::InterNodeKill => rp::gfx1151_pm_twins_kill_table(),
        }
    }

    /// The Halo semantic stream check: the actual dwords against the schedule
    /// computed here from `nodes`' effects and descriptors. Exact entry system
    /// acquire; before each required node boundary `CS_PARTIAL_FLUSH` then
    /// the full system acquire; per dispatch exactly the legacy register set
    /// (PRIV on, scratch off) and a `DISPATCH_DIRECT` in workgroup counts;
    /// exit partial flush + system acquire; nothing else.
    pub(super) fn check_halo_stream(
        dwords: &[u32],
        nodes: &[HaloNodeExpect],
        variant: HaloVariant,
    ) -> Result<HaloCensus, String> {
        if nodes.is_empty() {
            return Err("no nodes".to_owned());
        }
        let resolved = nodes
            .iter()
            .map(HaloNodeExpect::resolve)
            .collect::<Result<Vec<_>, _>>()?;
        let effects: Vec<&[RegionEffect]> = nodes.iter().map(|n| n.effects.as_slice()).collect();
        let required = boundary_schedule(&effects);
        let system = system_acquire_dwords();
        let inter_node = inter_node_acquire_dwords();
        if inter_node.last() != Some(&INTER_NODE_ACQUIRE_GCR) {
            return Err(format!(
                "the inter-node acquire GCR is {:#x}, not {INTER_NODE_ACQUIRE_GCR:#x}",
                inter_node.last().copied().unwrap_or(0)
            ));
        }
        let (internal, internal_what) = match variant {
            HaloVariant::Strict => (&system, "system"),
            HaloVariant::InterNodeKill => (&inter_node, "inter-node same-agent"),
        };
        if system.last() != Some(&SYSTEM_ACQUIRE_GCR) {
            return Err(format!(
                "the system acquire GCR is {:#x}, not {SYSTEM_ACQUIRE_GCR:#x}",
                system.last().copied().unwrap_or(0)
            ));
        }
        let flush = [packet_header(EVENT_WRITE, 1, false), CS_PARTIAL_FLUSH];
        let mut walk = Walk {
            packets: decode(dwords)?,
            next: 0,
        };
        let mut census = HaloCensus::default();
        walk.expect("entry ACQUIRE_MEM (system)", &system)?;
        census.system_acquires += 1;
        for (j, node) in nodes.iter().enumerate() {
            if required[j] {
                walk.expect(
                    &format!("node {j} boundary CS_PARTIAL_FLUSH (shared-resource write hazard)"),
                    &flush,
                )?;
                walk.expect(
                    &format!("node {j} boundary ACQUIRE_MEM ({internal_what})"),
                    internal,
                )?;
                census.partial_flushes += 1;
                match variant {
                    HaloVariant::Strict => census.system_acquires += 1,
                    HaloVariant::InterNodeKill => census.inter_node_acquires += 1,
                }
            }
            let want = &resolved[j];
            let runs: Vec<(u32, Vec<u32>)> = vec![
                (
                    COMPUTE_PGM_LO,
                    vec![
                        (node.image.code_entry >> 8) as u32,
                        (node.image.code_entry >> 40) as u32,
                    ],
                ),
                (COMPUTE_PGM_RSRC1, vec![want.rsrc1, want.rsrc2]),
                (COMPUTE_PGM_RSRC3, vec![node.image.compute_pgm_rsrc3]),
                (COMPUTE_TMPRING_SIZE, vec![0]),
                (COMPUTE_NUM_THREAD_X, node.block.to_vec()),
                (COMPUTE_RESOURCE_LIMITS, vec![0]),
                (COMPUTE_USER_DATA_0, want.user_sgprs.clone()),
            ];
            for (first, values) in runs {
                let mut packet = vec![
                    packet_header(SET_SH_REG, 1 + values.len() as u32, true),
                    first,
                ];
                packet.extend_from_slice(&values);
                walk.expect(&format!("node {j} SET_SH_REG {first:#x}"), &packet)?;
                census.register_runs += 1;
            }
            let dispatch = [
                packet_header(DISPATCH_DIRECT, 4, true),
                node.grid[0],
                node.grid[1],
                node.grid[2],
                LEGACY_WAVE32_INITIATOR,
            ];
            walk.expect(
                &format!("node {j} DISPATCH_DIRECT (workgroup counts)"),
                &dispatch,
            )?;
            census.dispatches += 1;
        }
        walk.expect("exit CS_PARTIAL_FLUSH", &flush)?;
        walk.expect("exit ACQUIRE_MEM (system)", &system)?;
        census.partial_flushes += 1;
        census.system_acquires += 1;
        if let Some(extra) = walk.packets.get(walk.next) {
            return Err(format!(
                "dword {}: trailing packet opcode {:#x} after the exit acquire",
                extra.at, extra.opcode
            ));
        }
        Ok(census)
    }

    /// Cold evidence of one Halo lowering: the identity of the bytes handed
    /// to the queue and what they were validated against.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct HaloPmEvidence {
        /// SHA-256 and length of the exact (unmodified) IB bytes submitted.
        pub(crate) ib_sha256: [u8; 32],
        pub(crate) ib_bytes: usize,
        pub(crate) census: HaloCensus,
        /// Independently computed boundary-before-node schedule.
        pub(crate) boundaries: Vec<bool>,
        /// SHA-256 of the normalized IB (little-endian dwords, kernarg
        /// addresses replaced by their owners): two lowerings of one program
        /// compare by IB shape.
        pub(crate) normalized_ib_sha256: [u8; 32],
        /// The full normalized IB dwords (for position-by-position diffs).
        pub(crate) normalized_ib: Vec<u32>,
        /// Per boundary class: rung name, the exact packet dwords, count.
        pub(crate) rung_dwords: Vec<(String, Vec<u32>, usize)>,
        /// Per node: geometry, kernarg VA and the pool that holds it.
        pub(crate) dispatches: Vec<HaloDispatchEvidence>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct HaloDispatchEvidence {
        pub(crate) symbol: String,
        pub(crate) grid: [u32; 3],
        pub(crate) block: [u32; 3],
        pub(crate) kernarg_address: u64,
        /// The kernarg buffer is in a GPU-local pool (else the CPU-agent host pool).
        pub(crate) kernarg_device_local: bool,
    }

    pub(super) fn evidence(
        dwords: &[u32],
        census: HaloCensus,
        nodes: &[HaloNodeExpect],
        kernarg_device_local: &[bool],
        variant: HaloVariant,
        normalized: &[u32],
    ) -> HaloPmEvidence {
        let bytes: Vec<u8> = dwords.iter().flat_map(|w| w.to_le_bytes()).collect();
        let normalized_bytes: Vec<u8> = normalized.iter().flat_map(|w| w.to_le_bytes()).collect();
        let effects: Vec<&[RegionEffect]> = nodes.iter().map(|n| n.effects.as_slice()).collect();
        let system = system_acquire_dwords();
        let (internal_name, internal_dwords, internal_count) = match variant {
            HaloVariant::Strict => (
                "internal_system",
                system.clone(),
                census.system_acquires.saturating_sub(2),
            ),
            HaloVariant::InterNodeKill => (
                "internal_inter_node",
                inter_node_acquire_dwords(),
                census.inter_node_acquires,
            ),
        };
        HaloPmEvidence {
            ib_sha256: Sha256::digest(&bytes).into(),
            ib_bytes: bytes.len(),
            normalized_ib_sha256: Sha256::digest(&normalized_bytes).into(),
            normalized_ib: normalized.to_vec(),
            census,
            boundaries: boundary_schedule(&effects),
            rung_dwords: vec![
                ("entry_system".to_owned(), system.clone(), 1),
                (internal_name.to_owned(), internal_dwords, internal_count),
                ("exit_system".to_owned(), system, 1),
            ],
            dispatches: nodes
                .iter()
                .zip(kernarg_device_local)
                .map(|(n, local)| HaloDispatchEvidence {
                    symbol: n.symbol.clone(),
                    grid: n.grid,
                    block: n.block,
                    kernarg_address: n.kernarg_address,
                    kernarg_device_local: *local,
                })
                .collect(),
        }
    }

    /// Read the retained IB back from the queue's own memory and check each
    /// dispatch's workgroup counts and block.
    pub(super) fn verify_retained_ib(
        graph: &mut SingleQueuePm4Ib,
        nodes: &[HaloNodeExpect],
    ) -> Result<(), String> {
        let decoded = graph.decode_dispatches().map_err(|e| e.to_string())?;
        if decoded.len() != nodes.len() {
            return Err(format!(
                "the retained IB holds {} dispatches for {} nodes",
                decoded.len(),
                nodes.len()
            ));
        }
        for (i, (d, n)) in decoded.iter().zip(nodes).enumerate() {
            if d.dimensions != n.grid || d.workgroup != Some(n.block) {
                return Err(format!(
                    "node {i} {}: retained IB dispatch {:?}/{:?} expected {:?}/{:?}",
                    n.symbol, d.dimensions, d.workgroup, n.grid, n.block
                ));
            }
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use railgun::plan::{Boundary, Segment, Visibility};
        use railgun::{kernel::MemClass, ResourceId};

        const ACQUIRE_MEM: u32 = 0x58;
        const RES_W: [u32; 4] = [1, 2, 3, 4];
        const RES_X: u32 = 5;
        const RES_T: u32 = 6;
        const RES_Y: u32 = 7;
        const RES_U: u32 = 8;
        const RES_V: u32 = 9;

        fn eff(resource: u32, class: MemClass) -> RegionEffect {
            RegionEffect {
                arg_offset: 0,
                resource: ResourceId(resource),
                classes: vec![class],
            }
        }

        fn read(resource: u32) -> RegionEffect {
            eff(resource, MemClass::VmemLoad)
        }

        fn write(resource: u32) -> RegionEffect {
            eff(resource, MemClass::VmemStore)
        }

        fn image() -> Gfx10KernelImage {
            Gfx10KernelImage {
                code_entry: 0x1_0000_0100,
                compute_pgm_rsrc1: 0x60af_0000,
                compute_pgm_rsrc2: 6 << 1,
                compute_pgm_rsrc3: 0,
                group_segment_size: 0,
                private_segment_size: 0,
                dynamic_callstack: false,
                wave32: true,
                kernel_code_properties: PROP_PRIVATE_SEGMENT_BUFFER
                    | PROP_KERNARG_SEGMENT_PTR
                    | PROP_WAVEFRONT_SIZE32,
            }
        }

        fn node(i: usize, grid: u32, effects: Vec<RegionEffect>) -> HaloNodeExpect {
            HaloNodeExpect {
                symbol: format!("gemv_{i}"),
                image: image(),
                grid: [grid, 1, 1],
                block: [32, 1, 1],
                dynamic_lds: 0,
                kernarg_address: 0x2000 + 0x100 * i as u64,
                effects,
            }
        }

        /// The I2 §4 fixture: RAW(T), WAR(T), WAW(T).
        fn fixture() -> Vec<HaloNodeExpect> {
            vec![
                node(0, 64, vec![read(RES_W[0]), read(RES_X), write(RES_T)]),
                node(1, 5, vec![read(RES_W[1]), read(RES_T), write(RES_Y)]),
                node(2, 64, vec![read(RES_W[2]), read(RES_U), write(RES_T)]),
                node(3, 64, vec![read(RES_W[3]), read(RES_V), write(RES_T)]),
            ]
        }

        fn plan_of(required: &[bool]) -> rp::Pm4Plan {
            plan_rung(required, Rung::System)
        }

        fn plan_rung(required: &[bool], rung: Rung) -> rp::Pm4Plan {
            let strict = Visibility {
                wait_idle: true,
                acquire: rung,
                pre_writer: false,
            };
            const NONE: Visibility = Visibility {
                wait_idle: false,
                acquire: Rung::None,
                pre_writer: false,
            };
            let boundaries = required
                .iter()
                .enumerate()
                .map(|(j, need)| Boundary {
                    visibility: if j == 0 {
                        rp::ENTRY
                    } else if *need {
                        strict
                    } else {
                        NONE
                    },
                    edges: Vec::new(),
                    split: false,
                })
                .collect();
            rp::Pm4Plan {
                policy: rp::RowPolicy::UnreceiptedSystem,
                segments: vec![Segment {
                    first: 0,
                    end: required.len(),
                }],
                boundaries,
                rows_used: BTreeMap::new(),
                skips: Vec::new(),
                groups: Vec::new(),
                pending: Vec::new(),
                g4_admission: None,
            }
        }

        /// The strict checker, for the strict-stream tests below.
        fn check_halo_stream(
            dwords: &[u32],
            nodes: &[HaloNodeExpect],
        ) -> Result<HaloCensus, String> {
            super::check_halo_stream(dwords, nodes, HaloVariant::Strict)
        }

        fn check_kill(dwords: &[u32], nodes: &[HaloNodeExpect]) -> Result<HaloCensus, String> {
            super::check_halo_stream(dwords, nodes, HaloVariant::InterNodeKill)
        }

        /// `n` nodes, each reading the previous node's output.
        fn chain(n: usize) -> Vec<HaloNodeExpect> {
            (0..n as u32)
                .map(|i| {
                    node(
                        i as usize,
                        8,
                        vec![read(100 + i), read(200 + i), write(201 + i)],
                    )
                })
                .collect()
        }

        fn emit_rung(nodes: &[HaloNodeExpect], rung: Rung) -> Vec<u32> {
            emit_with(
                &plan_rung(&schedule_of(nodes), rung),
                nodes,
                &halo_new_commands,
            )
        }

        #[test]
        fn halo_pm_kill_variant_counts_for_a_dependent_chain() {
            for n in [2usize, 3, 6] {
                let nodes = chain(n);
                let strict = check_halo_stream(&emit_rung(&nodes, Rung::System), &nodes).unwrap();
                assert_eq!(
                    strict,
                    HaloCensus {
                        dispatches: n,
                        partial_flushes: n,
                        system_acquires: n + 1,
                        inter_node_acquires: 0,
                        register_runs: 7 * n,
                    }
                );
                let kill = check_kill(&emit_rung(&nodes, Rung::InterNode), &nodes).unwrap();
                assert_eq!(
                    kill,
                    HaloCensus {
                        dispatches: n,
                        partial_flushes: n,
                        system_acquires: 2,
                        inter_node_acquires: n - 1,
                        register_runs: 7 * n,
                    }
                );
                // Each variant refuses the other's stream.
                assert!(check_kill(&emit_rung(&nodes, Rung::System), &nodes).is_err());
                assert!(check_halo_stream(&emit_rung(&nodes, Rung::InterNode), &nodes).is_err());
            }
        }

        #[test]
        fn halo_pm_kill_variant_mutations_are_refused() {
            let nodes = chain(4);
            let base = split(&emit_rung(&nodes, Rung::InterNode));
            let inter = inter_node_acquire_dwords();
            let system = system_acquire_dwords();
            let internal: Vec<usize> = base
                .iter()
                .enumerate()
                .filter(|(_, p)| **p == inter)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(internal.len(), 3);
            assert!(check_kill(&join(&base), &nodes).is_ok());
            for &at in &internal {
                // System acquire where inter-node is expected.
                let mut m = base.clone();
                m[at] = system.clone();
                assert!(check_kill(&join(&m), &nodes).is_err(), "system {at}");
                // Dropped boundary acquire.
                let mut m = base.clone();
                m.remove(at);
                assert!(check_kill(&join(&m), &nodes).is_err(), "drop {at}");
                // Wrong GCR.
                let mut m = base.clone();
                *m[at].last_mut().unwrap() = 0x381;
                assert!(check_kill(&join(&m), &nodes).is_err(), "gcr {at}");
            }
            // Inter-node at entry.
            let mut m = base.clone();
            m[0] = inter.clone();
            assert!(check_kill(&join(&m), &nodes).is_err(), "entry");
            // Inter-node at exit.
            let mut m = base.clone();
            *m.last_mut().unwrap() = inter;
            assert!(check_kill(&join(&m), &nodes).is_err(), "exit");
        }

        #[test]
        fn halo_pm_kill_variant_forged_plan_missing_edge_fails() {
            let nodes = fixture();
            let forged = emit_rung(&nodes, Rung::InterNode);
            assert!(check_kill(&forged, &nodes).is_ok());
            let none = emit_with(
                &plan_rung(&[false; 4], Rung::InterNode),
                &nodes,
                &halo_new_commands,
            );
            let err = check_kill(&none, &nodes).unwrap_err();
            assert!(err.contains("node 1 boundary CS_PARTIAL_FLUSH"), "{err}");
            let one = emit_with(
                &plan_rung(&[false, true, true, false], Rung::InterNode),
                &nodes,
                &halo_new_commands,
            );
            let err = check_kill(&one, &nodes).unwrap_err();
            assert!(err.contains("node 3 boundary"), "{err}");
        }

        #[test]
        fn halo_pm_floor_table_is_the_variants_own() {
            let strict = floor_table(HaloVariant::Strict);
            let kill = floor_table(HaloVariant::InterNodeKill);
            assert!(strict
                .rows
                .iter()
                .all(|r| r.visibility.acquire == Rung::System));
            assert!(kill
                .rows
                .iter()
                .all(|r| r.visibility.acquire == Rung::InterNode));
        }

        fn emit_with(
            plan: &rp::Pm4Plan,
            nodes: &[HaloNodeExpect],
            make: &dyn Fn() -> Pm4Commands,
        ) -> Vec<u32> {
            let commands = emit_segment_with(
                plan,
                &plan.segments[0],
                rp::ArchLowering {
                    post_dispatch_nop: 0,
                },
                make,
                Gfx11EntryAcquirePolicy::System,
                |commands, i| {
                    let Pm4Commands::Legacy { commands, .. } = commands else {
                        return Err("not a legacy stream".into());
                    };
                    let n = &nodes[i];
                    let geometry = LaunchGeometry::from_hip_workgroups(
                        n.grid,
                        [n.block[0] as u16, n.block[1] as u16, n.block[2] as u16],
                    )
                    .unwrap();
                    let user = n.resolve()?.user_sgprs;
                    commands
                        .dispatch_image(&n.image, geometry, n.dynamic_lds, &user)
                        .map_err(|e| e.to_string())
                },
            )
            .unwrap();
            commands.gfx11_dwords().unwrap().to_vec()
        }

        fn schedule_of(nodes: &[HaloNodeExpect]) -> Vec<bool> {
            let effects: Vec<&[RegionEffect]> =
                nodes.iter().map(|n| n.effects.as_slice()).collect();
            boundary_schedule(&effects)
        }

        fn good(nodes: &[HaloNodeExpect]) -> Vec<u32> {
            emit_with(&plan_of(&schedule_of(nodes)), nodes, &halo_new_commands)
        }

        fn split(dwords: &[u32]) -> Vec<Vec<u32>> {
            decode(dwords)
                .unwrap()
                .into_iter()
                .map(|p| p.dwords.to_vec())
                .collect()
        }

        fn join(packets: &[Vec<u32>]) -> Vec<u32> {
            packets.iter().flatten().copied().collect()
        }

        #[test]
        fn halo_pm_schedule_is_independent_of_the_plan() {
            let nodes = fixture();
            assert_eq!(schedule_of(&nodes), [false, true, true, true]);
            // Read-only sharing needs no boundary; a boundary covers the
            // epoch before it.
            let shared = [
                node(0, 1, vec![read(1), write(2)]),
                node(1, 1, vec![read(1), read(2)]),
                node(2, 1, vec![read(1), read(2)]),
                node(3, 1, vec![read(3), write(4)]),
            ];
            assert_eq!(schedule_of(&shared), [false, true, false, false]);
        }

        #[test]
        fn halo_pm_legacy_encoder_decodes_to_the_certified_census() {
            let nodes = fixture();
            let dwords = good(&nodes);
            let census = check_halo_stream(&dwords, &nodes).unwrap();
            assert_eq!(
                census,
                HaloCensus {
                    dispatches: 4,
                    partial_flushes: 4,
                    system_acquires: 5,
                    inter_node_acquires: 0,
                    register_runs: 28,
                }
            );
            let packets = decode(&dwords).unwrap();
            // Entry is the exact system acquire: GCR 0x1c3f1.
            assert_eq!(packets[0].opcode, ACQUIRE_MEM);
            assert_eq!(*packets[0].dwords.last().unwrap(), 0x1c3f1);
            let dispatches: Vec<[u32; 3]> = packets
                .iter()
                .filter(|p| p.opcode == DISPATCH_DIRECT)
                .map(|p| [p.dwords[1], p.dwords[2], p.dwords[3]])
                .collect();
            // Workgroup counts, never grid x block (5 groups, not 160).
            assert_eq!(dispatches, [[64, 1, 1], [5, 1, 1], [64, 1, 1], [64, 1, 1]]);
            for p in &packets {
                assert!(
                    matches!(
                        p.opcode,
                        SET_SH_REG | DISPATCH_DIRECT | EVENT_WRITE | ACQUIRE_MEM
                    ),
                    "opcode {:#x}",
                    p.opcode
                );
            }
            // No same-agent acquire (GCR 0x380); every mid/exit acquire
            // follows its partial flush.
            assert!(!dwords.contains(&0x380));
            let mut previous = None;
            for p in &packets {
                if p.opcode == ACQUIRE_MEM && p.at > 0 {
                    assert_eq!(previous, Some(EVENT_WRITE));
                }
                previous = Some(p.opcode);
            }
        }

        #[test]
        fn halo_pm_mutations_at_entry_mid_and_exit_are_refused() {
            let nodes = fixture();
            let base = split(&good(&nodes));
            let acquire_idx: Vec<usize> = base
                .iter()
                .enumerate()
                .filter(|(_, p)| (p[0] >> 8) & 0xff == ACQUIRE_MEM)
                .map(|(i, _)| i)
                .collect();
            let flush_idx: Vec<usize> = base
                .iter()
                .enumerate()
                .filter(|(_, p)| (p[0] >> 8) & 0xff == EVENT_WRITE)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(acquire_idx.len(), 5);
            assert_eq!(flush_idx.len(), 4);
            let mut weaker = Gfx10Pm4CommandBuffer::new();
            weaker.acquire_inter_node_same_agent();
            let weaker = weaker.dwords().to_vec();
            let mut vmem = Gfx10Pm4CommandBuffer::new();
            vmem.acquire_inter_node_vmem();
            let vmem = vmem.dwords().to_vec();
            let nop = vec![packet_header(0x10, 1, false), 0];
            let cond = vec![packet_header(0x22, 4, false), 0, 0, 0, 1];
            // Entry, mid and exit acquire positions.
            for at in [acquire_idx[0], acquire_idx[2], acquire_idx[4]] {
                let mut dropped = base.clone();
                dropped.remove(at);
                assert!(
                    check_halo_stream(&join(&dropped), &nodes).is_err(),
                    "dropped {at}"
                );
                for replacement in [&weaker, &vmem] {
                    let mut weak = base.clone();
                    weak[at] = replacement.clone();
                    assert!(
                        check_halo_stream(&join(&weak), &nodes).is_err(),
                        "weaker {at}"
                    );
                }
                for filler in [&nop, &cond] {
                    let mut before = base.clone();
                    before.insert(at, filler.clone());
                    assert!(
                        check_halo_stream(&join(&before), &nodes).is_err(),
                        "before {at}"
                    );
                    let mut after = base.clone();
                    after.insert(at + 1, filler.clone());
                    assert!(
                        check_halo_stream(&join(&after), &nodes).is_err(),
                        "after {at}"
                    );
                }
            }
            // Reordered (acquire before its flush) and dropped flushes, mid
            // and exit.
            for flush in [flush_idx[1], flush_idx[3]] {
                let mut swapped = base.clone();
                swapped.swap(flush, flush + 1);
                assert!(
                    check_halo_stream(&join(&swapped), &nodes).is_err(),
                    "swap {flush}"
                );
                let mut dropped = base.clone();
                dropped.remove(flush);
                assert!(
                    check_halo_stream(&join(&dropped), &nodes).is_err(),
                    "drop flush {flush}"
                );
            }
            // A surplus boundary and trailing packets.
            let mut surplus = base.clone();
            surplus.insert(acquire_idx[0] + 1, base[flush_idx[0]].clone());
            assert!(check_halo_stream(&join(&surplus), &nodes).is_err());
            let mut trailing = join(&base);
            trailing.extend_from_slice(&nop);
            assert!(check_halo_stream(&trailing, &nodes).is_err());
            // Named refusals.
            let mut named = base.clone();
            named.insert(0, cond.clone());
            assert!(check_halo_stream(&join(&named), &nodes)
                .unwrap_err()
                .contains("COND_EXEC"));
            let mut named = base.clone();
            named.insert(0, nop.clone());
            assert!(check_halo_stream(&join(&named), &nodes)
                .unwrap_err()
                .contains("NOP"));
        }

        #[test]
        fn halo_pm_forged_plan_missing_edge_fails() {
            let nodes = fixture();
            // A plan that claims no boundary anywhere, over nodes whose
            // effects require three. The stream follows the forged plan and
            // the independent schedule refuses it.
            let forged = emit_with(&plan_of(&[false; 4]), &nodes, &halo_new_commands);
            let err = check_halo_stream(&forged, &nodes).unwrap_err();
            assert!(err.contains("node 1 boundary CS_PARTIAL_FLUSH"), "{err}");
            // One missing edge (the WAW before node 3).
            let forged = emit_with(
                &plan_of(&[false, true, true, false]),
                &nodes,
                &halo_new_commands,
            );
            let err = check_halo_stream(&forged, &nodes).unwrap_err();
            assert!(err.contains("node 3 boundary"), "{err}");
            // A surplus boundary also refuses.
            let independent = [
                node(0, 1, vec![read(1), write(2)]),
                node(1, 1, vec![read(3), write(4)]),
            ];
            let surplus = emit_with(&plan_of(&[false, true]), &independent, &halo_new_commands);
            assert!(check_halo_stream(&surplus, &independent).is_err());
            assert!(check_halo_stream(&good(&independent), &independent).is_ok());
        }

        #[test]
        fn halo_pm_scratch_priv_block_sgpr_lds_gates() {
            let refuse = |mutate: &dyn Fn(&mut HaloNodeExpect), want: &str| {
                let mut n = fixture();
                mutate(&mut n[1]);
                let err = n[1].resolve().unwrap_err();
                assert!(err.contains(want), "{err}");
                // The stream check refuses the same node.
                let dwords = good(&fixture());
                assert!(check_halo_stream(&dwords, &n).is_err());
            };
            refuse(&|n| n.image.private_segment_size = 16, "private segment");
            refuse(
                &|n| n.image.compute_pgm_rsrc2 |= RSRC2_SCRATCH_EN,
                "SCRATCH_EN",
            );
            refuse(&|n| n.image.dynamic_callstack = true, "callstack");
            refuse(&|n| n.image.wave32 = false, "wave32");
            refuse(&|n| n.image.kernel_code_properties |= 1 << 5, "user state");
            refuse(&|n| n.image.kernel_code_properties |= 1 << 6, "user state");
            refuse(&|n| n.image.compute_pgm_rsrc2 = 4 << 1, "user SGPRs");
            refuse(&|n| n.block = [2048, 1, 1], "block");
            refuse(&|n| n.block = [64, 32, 1], "threads");
            refuse(&|n| n.block = [0, 1, 1], "block");
            refuse(&|n| n.block = [70_000, 1, 1], "block");
            refuse(&|n| n.grid = [0, 1, 1], "grid");
            refuse(&|n| n.dynamic_lds = u32::MAX, "LDS");
            refuse(&|n| n.dynamic_lds = 0x1ff * 512 + 1, "LDS");
            refuse(&|n| n.kernarg_address = 0, "kernarg");
            refuse(&|n| n.image.code_entry = 0x1_0000_0001, "aligned");
            // Nonzero in-range LDS is encoded into RSRC2, not refused.
            let mut lds = fixture();
            lds[0].dynamic_lds = 1025;
            let census = check_halo_stream(&good(&lds), &lds).unwrap();
            assert_eq!(census.dispatches, 4);
            assert_eq!(
                (lds[0].resolve().unwrap().rsrc2 >> LDS_SIZE_SHIFT) & 0x1ff,
                3
            );
            // PRIV missing on a dispatch (the encoder with the control
            // cleared) is refused; PRIV is on in the good stream.
            let nodes = fixture();
            let no_priv = || match halo_new_commands() {
                Pm4Commands::Legacy {
                    architecture,
                    commands,
                    dependency_mode,
                } => Pm4Commands::Legacy {
                    architecture,
                    commands: commands.with_gfx11_cwsr_priv(false),
                    dependency_mode,
                },
                other => other,
            };
            let stream = emit_with(&plan_of(&schedule_of(&nodes)), &nodes, &no_priv);
            let err = check_halo_stream(&stream, &nodes).unwrap_err();
            assert!(err.contains("SET_SH_REG 0x212"), "{err}");
            assert!(halo_register_policy_with(false).is_err());
            assert_eq!(
                halo_register_policy_with(true),
                Ok(Pm4RegisterPolicy::Legacy)
            );
            // Scratch registers cannot be smuggled into the stream.
            let base = split(&good(&nodes));
            let mut tmpring = base.clone();
            let at = tmpring
                .iter()
                .position(|p| p.len() == 3 && p[1] == COMPUTE_TMPRING_SIZE)
                .unwrap();
            tmpring[at][2] = 0x1000;
            assert!(check_halo_stream(&join(&tmpring), &nodes).is_err());
            let mut base_reg = base.clone();
            base_reg.insert(at, vec![packet_header(SET_SH_REG, 3, true), 0x210, 0, 0]);
            assert!(check_halo_stream(&join(&base_reg), &nodes).is_err());
            // The interleave register is unknown.
            let mut interleave = base;
            interleave.insert(at, vec![packet_header(SET_SH_REG, 2, true), 0x22f, 1]);
            assert!(check_halo_stream(&join(&interleave), &nodes).is_err());
        }

        #[test]
        fn halo_pm_env_cannot_change_halo_bytes() {
            let nodes = fixture();
            let before = good(&nodes);
            // The policy the env var selects elides repeated register values:
            // the Halo stream is not that stream.
            let stateful = Pm4RegisterPolicy::from_value("1").unwrap();
            assert_eq!(stateful, Pm4RegisterPolicy::Stateful);
            let make_stateful = move || {
                Pm4Commands::new_with_dependency(
                    Pm4Architecture::Gfx11,
                    stateful,
                    Gfx10DispatchInitiatorPolicy::Legacy,
                    None,
                    Gfx11ComputeResourceLimitsPolicy::Legacy,
                    LegacyDependencyMode::CsPartialFlush,
                )
            };
            let elided = emit_with(&plan_of(&schedule_of(&nodes)), &nodes, &make_stateful);
            assert_ne!(elided, before);
            assert!(check_halo_stream(&elided, &nodes).is_err());
            static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());
            let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
            let saved = std::env::var_os("HIPFIRE_REPLAY_PM4_STATEFUL");
            for value in ["1", "static", "0", "stateful"] {
                std::env::set_var("HIPFIRE_REPLAY_PM4_STATEFUL", value);
                assert_eq!(good(&nodes), before, "HIPFIRE_REPLAY_PM4_STATEFUL={value}");
                assert_eq!(
                    halo_register_policy_with(true),
                    Ok(Pm4RegisterPolicy::Legacy)
                );
            }
            match saved {
                Some(v) => std::env::set_var("HIPFIRE_REPLAY_PM4_STATEFUL", v),
                None => std::env::remove_var("HIPFIRE_REPLAY_PM4_STATEFUL"),
            }
        }

        #[test]
        fn halo_pm_ib_wrap_is_keyed_on_the_selector() {
            let pci: PciBusId = "0000:03:00.0".parse().unwrap();
            assert_eq!(DeviceSelect::Ordinal(0).ib_wrap(), IbWrap::Existing);
            assert_eq!(DeviceSelect::Pci(pci).ib_wrap(), IbWrap::Existing);
            assert_eq!(DeviceSelect::HaloPm(pci).ib_wrap(), IbWrap::Unmodified);
        }

        #[test]
        fn halo_pm_device_refusal_matrix() {
            let pci: PciBusId = "0000:03:00.0".parse().unwrap();
            let halo = DeviceSelect::HaloPm(pci);
            assert_eq!(
                device_refusal(Pm4Architecture::Gfx11, "gfx1151", halo),
                None
            );
            for (architecture, name) in [
                (Pm4Architecture::Gfx12, "gfx1201"),
                (Pm4Architecture::Gfx12, "gfx1200"),
                (Pm4Architecture::Gfx11, "gfx1100"),
                (Pm4Architecture::Gfx11, "gfx1150"),
                (Pm4Architecture::Gfx11, "gfx1152"),
                (Pm4Architecture::Gfx11, "GFX1151"),
                (Pm4Architecture::Gfx11, "gfx1151x"),
                (Pm4Architecture::Gfx10, "gfx1030"),
            ] {
                assert!(
                    device_refusal(architecture, name, halo).is_some(),
                    "{architecture:?} {name}"
                );
            }
            // Ordinal and PCI still refuse gfx1151.
            for select in [DeviceSelect::Ordinal(0), DeviceSelect::Pci(pci)] {
                let reason = device_refusal(Pm4Architecture::Gfx11, "gfx1151", select).unwrap();
                assert!(
                    reason.contains("gfx1151") && reason.contains("refused"),
                    "{reason}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use railgun::plan::{Boundary, Segment, Visibility, ENTRY};
    use redline_dispatch::aql::{Gfx10KernelImage, Gfx11DispatchInterleave, Gfx12Pm4CommandBuffer};

    const DEPENDENT: Visibility = Visibility {
        wait_idle: true,
        acquire: Rung::InterNode,
        pre_writer: false,
    };
    const STRICT: Visibility = Visibility {
        wait_idle: true,
        acquire: Rung::System,
        pre_writer: false,
    };

    fn new_commands(architecture: Pm4Architecture) -> Pm4Commands {
        Pm4Commands::new_with_dependency(
            architecture,
            Pm4RegisterPolicy::Static,
            Gfx10DispatchInitiatorPolicy::Legacy,
            None,
            Gfx11ComputeResourceLimitsPolicy::Legacy,
            LegacyDependencyMode::CsPartialFlush,
        )
    }

    /// A hand-built single-segment plan: `ENTRY`, then `boundaries`, one node
    /// per boundary (node 0's boundary is the entry).
    fn plan_of(boundaries: &[Visibility]) -> rp::Pm4Plan {
        let mut all = vec![ENTRY];
        all.extend_from_slice(boundaries);
        rp::Pm4Plan {
            policy: rp::RowPolicy::UnreceiptedSystem,
            segments: vec![Segment {
                first: 0,
                end: all.len(),
            }],
            boundaries: all
                .into_iter()
                .map(|visibility| Boundary {
                    visibility,
                    edges: Vec::new(),
                    split: false,
                })
                .collect(),
            rows_used: BTreeMap::new(),
            skips: Vec::new(),
            groups: Vec::new(),
            g4_admission: None,
            pending: Vec::new(),
        }
    }

    fn image() -> Gfx10KernelImage {
        Gfx10KernelImage {
            code_entry: 0x1_0000_0000,
            compute_pgm_rsrc1: 0x60af_0000,
            compute_pgm_rsrc2: 0x0000_0084,
            compute_pgm_rsrc3: 0,
            group_segment_size: 0,
            private_segment_size: 0,
            dynamic_callstack: false,
            wave32: true,
            kernel_code_properties: 1 << 10,
        }
    }

    const GRIDS: [[u32; 3]; 3] = [[5, 2, 1], [96, 1, 1], [7, 1, 1]];

    fn lower_gfx11(
        plan: &rp::Pm4Plan,
        arch_lowering: rp::ArchLowering,
    ) -> Result<Pm4Commands, String> {
        let make = || new_commands(Pm4Architecture::Gfx11);
        emit_segment_with(
            plan,
            &plan.segments[0],
            arch_lowering,
            &make,
            Gfx11EntryAcquirePolicy::System,
            |commands, i| {
                let Pm4Commands::Legacy { commands, .. } = commands else {
                    return Err("not a legacy stream".into());
                };
                let geometry = LaunchGeometry::from_hip_workgroups(GRIDS[i], [256, 1, 1]).unwrap();
                commands
                    .dispatch_image(&image(), geometry, 0, &[0x1000 + i as u32, 0])
                    .map_err(|e| e.to_string())
            },
        )
    }

    /// `(opcode, body)` of every packet.
    fn packets(dwords: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < dwords.len() {
            let header = dwords[at];
            assert_eq!(header >> 30, 3, "type-3 packet at dword {at}");
            let body = ((header >> 16) & 0x3fff) as usize + 1;
            out.push(((header >> 8) & 0xff, dwords[at + 1..at + 1 + body].to_vec()));
            at += 1 + body;
        }
        out
    }

    #[test]
    fn gfx1100_lowering_is_gfx11_legacy_pm4_only() {
        let plan = plan_of(&[DEPENDENT, STRICT]);
        let commands = lower_gfx11(&plan, rp::ArchLowering::for_arch("gfx1100")).unwrap();
        assert_eq!(commands.architecture(), Pm4Architecture::Gfx11);
        assert!(commands.gfx12_dwords().is_none());
        let dwords = commands.gfx11_dwords().unwrap();
        let census = check_gfx11_stream(dwords).unwrap();
        assert_eq!(
            census,
            Gfx11StreamCensus {
                dispatches: 3,
                // boundary 1, boundary 2 and the exit.
                wait_idles: 3,
                inter_node_acquires: 1,
                // entry, boundary 2 and the exit.
                system_acquires: 3,
                register_runs: census.register_runs,
            }
        );
        assert!(census.register_runs > 0);
        let packets = packets(dwords);
        // No NOP pacing, no COND_EXEC, no fence, nothing but the gfx11 set.
        for (opcode, _) in &packets {
            assert!(
                matches!(opcode, 0x76 | 0x15 | 0x46 | 0x58),
                "unexpected opcode {opcode:#x}"
            );
        }
        // Dispatch packets carry WORKGROUP counts: the HIP grid, unscaled.
        let dispatches: Vec<[u32; 3]> = packets
            .iter()
            .filter(|(opcode, _)| *opcode == 0x15)
            .map(|(_, body)| [body[0], body[1], body[2]])
            .collect();
        assert_eq!(dispatches, GRIDS);
        // The packet order is entry, d0, wait, same-agent, d1, wait, system, d2, exit.
        let shape: Vec<u32> = packets
            .iter()
            .map(|(opcode, _)| *opcode)
            .filter(|opcode| matches!(opcode, 0x15 | 0x46 | 0x58))
            .collect();
        assert_eq!(
            shape,
            [0x58, 0x15, 0x46, 0x58, 0x15, 0x46, 0x58, 0x15, 0x46, 0x58]
        );
        // GCR of every non-system ACQUIRE_MEM is 0x380, never a gfx12 value.
        let gcr: Vec<u32> = packets
            .iter()
            .filter(|(opcode, body)| *opcode == 0x58 && body[5] == 10)
            .map(|(_, body)| body[6])
            .collect();
        assert_eq!(gcr, [0x380]);
    }

    #[test]
    fn gfx1100_lowering_refuses_pacing_it_cannot_emit() {
        let plan = plan_of(&[DEPENDENT]);
        let err = lower_gfx11(
            &plan,
            rp::ArchLowering {
                post_dispatch_nop: 64,
            },
        )
        .err()
        .expect("pacing is a gfx12 packet");
        assert!(err.contains("gfx12 packet"), "{err}");
    }

    #[test]
    fn gfx1100_lowering_refuses_cp_skip() {
        let mut plan = plan_of(&[DEPENDENT]);
        plan.skips.push(railgun::kernel::Conditional {
            flag: railgun::ResourceId(0),
            body: 1..2,
            lowering: railgun::kernel::CondLowering::CpSkip,
        });
        let err = lower_gfx11(&plan, rp::ArchLowering::for_arch("gfx1100"))
            .err()
            .expect("no COND_EXEC");
        assert!(err.contains("CP-skip"), "{err}");
    }

    #[test]
    fn gfx12_emission_is_unchanged_by_the_arch_neutral_loop() {
        let plan = plan_of(&[DEPENDENT, STRICT]);
        let lowering = rp::ArchLowering::for_arch("gfx1201");
        let make = || new_commands(Pm4Architecture::Gfx12);
        let commands = emit_segment_with(
            &plan,
            &plan.segments[0],
            lowering,
            &make,
            Gfx11EntryAcquirePolicy::System,
            |_, _| Ok(()),
        )
        .unwrap();
        // The same sequence straight from the gfx12 builder (no dispatches).
        let mut expected = Gfx12Pm4CommandBuffer::new_static_stateful();
        expected.acquire_system_gfx12();
        expected.wait_compute_idle();
        expected.acquire_inter_node_gfx12();
        expected.wait_compute_idle();
        expected.acquire_system_gfx12();
        expected.wait_compute_idle();
        expected.acquire_system_gfx12();
        assert_eq!(commands.gfx12_dwords().unwrap(), expected.dwords());
        assert!(commands.gfx11_dwords().is_none());
    }

    #[test]
    fn gfx11_stream_gate_names_what_it_refuses() {
        let reject = |dwords: &[u32]| check_gfx11_stream(dwords).unwrap_err();
        // gfx12 system acquire (GCR 0xc3b1) and same-agent acquire (0x10180).
        let mut g12 = Gfx12Pm4CommandBuffer::new();
        g12.acquire_system_gfx12();
        assert!(reject(g12.dwords()).contains("ACQUIRE_MEM"));
        let mut g12 = Gfx12Pm4CommandBuffer::new();
        g12.acquire_inter_node_gfx12();
        assert!(reject(g12.dwords()).contains("ACQUIRE_MEM"));
        // The gfx11 VMEM-only rung (GCR 0x300) is opt-in and not lowered.
        let mut vmem = Gfx10Pm4CommandBuffer::new();
        vmem.acquire_inter_node_vmem();
        assert!(reject(vmem.dwords()).contains("ACQUIRE_MEM"));
        // A gfx12 pacing NOP.
        let nop = [(3u32 << 30) | (0x10 << 8), 0];
        assert!(reject(&nop).contains("NOP"));
        // COND_EXEC.
        let mut cond = Gfx10Pm4CommandBuffer::new_stateful();
        let region = cond.begin_cond_exec(0x1000);
        cond.end_cond_exec(region).unwrap();
        assert!(reject(cond.dwords()).contains("COND_EXEC"));
        // The interleave experiment register.
        let mut interleave = Gfx10Pm4CommandBuffer::new()
            .with_dispatch_interleave(Some(Gfx11DispatchInterleave::Threads64));
        interleave
            .dispatch_image(
                &image(),
                LaunchGeometry::from_hip_workgroups([1, 1, 1], [64, 1, 1]).unwrap(),
                0,
                &[0, 0],
            )
            .unwrap();
        assert!(reject(interleave.dwords()).contains("COMPUTE_DISPATCH_INTERLEAVE"));
        // Fences are not part of an owned stream.
        let mut fence = Gfx10Pm4CommandBuffer::new();
        fence.dependency_fence(0x2000, 1);
        assert!(reject(fence.dwords()).contains("opcode"));
        // A truncated packet and a non-type-3 header.
        assert!(reject(&[(3u32 << 30) | (0x15 << 8) | (3 << 16), 1]).contains("overruns"));
        assert!(reject(&[0x8000_0000]).contains("type-3"));
        // Empty is a (useless but well-formed) stream.
        assert_eq!(check_gfx11_stream(&[]), Ok(Gfx11StreamCensus::default()));
    }

    #[test]
    fn dispatch_dimensions_are_workgroups_on_gfx11_and_workitems_on_gfx12() {
        let (grid, block) = ([5, 2, 1], [256, 1, 1]);
        assert_eq!(
            native_dimensions(Pm4Architecture::Gfx11, grid, block),
            Ok([5, 2, 1])
        );
        assert_eq!(
            native_dimensions(Pm4Architecture::Gfx12, grid, block),
            Ok([1280, 2, 1])
        );
        // u32 overflow is a gfx12 (work-item) concern only.
        let (big, block) = ([1 << 24, 1, 1], [256, 1, 1]);
        assert_eq!(
            native_dimensions(Pm4Architecture::Gfx12, big, block),
            Err(0)
        );
        assert_eq!(
            native_dimensions(Pm4Architecture::Gfx11, big, block),
            Ok(big)
        );
    }

    #[test]
    fn only_exact_gfx1100_by_pci_and_gfx12_are_owned_lowering_targets() {
        let pci = DeviceSelect::Pci("0000:66:00.0".parse().unwrap());
        let ordinal = DeviceSelect::Ordinal(0);
        for select in [pci, ordinal] {
            assert_eq!(
                device_refusal(Pm4Architecture::Gfx12, "gfx1201", select),
                None
            );
            assert_eq!(
                device_refusal(Pm4Architecture::Gfx12, "gfx1200", select),
                None
            );
        }
        assert_eq!(device_refusal(Pm4Architecture::Gfx11, "gfx1100", pci), None);
        let by_ordinal = device_refusal(Pm4Architecture::Gfx11, "gfx1100", ordinal).unwrap();
        assert!(by_ordinal.contains("PCI identity"), "{by_ordinal}");
        for name in [
            "gfx1151", "gfx1101", "gfx1102", "gfx1150", "gfx1152", "GFX1100",
        ] {
            for select in [pci, ordinal] {
                let reason = device_refusal(Pm4Architecture::Gfx11, name, select).unwrap();
                assert!(
                    reason.contains(name) && reason.contains("refused"),
                    "{reason}"
                );
            }
        }
        assert!(device_refusal(Pm4Architecture::Gfx10, "gfx1030", pci)
            .unwrap()
            .contains("gfx10"));
    }

    #[test]
    fn gfx12_only_commands_refuse_on_a_gfx11_stream() {
        let mut commands = new_commands(Pm4Architecture::Gfx11);
        assert!(commands
            .gfx12_system_acquire()
            .unwrap_err()
            .contains("legacy PM4"));
        assert!(commands.gfx12_dwords().is_none());
        // The architecture-neutral system acquire is ROCr's gfx11 packet.
        commands.system_acquire();
        let mut reference = Gfx10Pm4CommandBuffer::new();
        reference.acquire_system();
        assert_eq!(commands.gfx11_dwords().unwrap(), reference.dwords());
    }

    // ---- plan guard + IB identity fixtures --------------------------------

    use railgun::kernel::{
        ArgFact, ArgRole, FactStatus, KernelFacts, KernelProgram, KernelRef, LaunchRecord,
        MemClass, NodeFacts, ReadCache,
    };
    use std::sync::Arc;

    const RES_A: u64 = 0x7000_0000;
    const RES_B: u64 = 0x7100_0000;
    const RES_C: u64 = 0x7200_0000;
    const RES_D: u64 = 0x7300_0000;

    fn ptr_arg(offset: u32, classes: &[MemClass]) -> ArgFact {
        ArgFact {
            offset,
            size: 8,
            role: ArgRole::Pointer {
                classes: classes.to_vec(),
                read_cache: ReadCache::VmemOnly,
                atomic_ops: Vec::new(),
            },
        }
    }

    fn launch_record(pointers: &[(u32, u64)], args: Vec<ArgFact>, grid: [u32; 3]) -> LaunchRecord {
        let explicit = 16u32;
        let mut kernarg = vec![0u8; explicit as usize];
        let mut allocations = Vec::new();
        for &(offset, value) in pointers {
            kernarg[offset as usize..offset as usize + 8].copy_from_slice(&value.to_le_bytes());
            allocations.push((
                offset,
                Ok(railgun::Binding {
                    base: value & !0xfff,
                    bytes: 0x10000,
                }),
            ));
        }
        LaunchRecord {
            symbol: "k".into(),
            grid,
            block: [64, 1, 1],
            dynamic_lds: 0,
            kernarg,
            declared: Vec::new(),
            facts: Ok(Arc::new(NodeFacts {
                kref: KernelRef {
                    module: "m".into(),
                    symbol: "k".into(),
                    artifact_sha256: "00".repeat(32),
                    kd_sha256: String::new(),
                    receipt_sha256: String::new(),
                    tier: "D".into(),
                    obligations: vec!["InBoundsNoAlias".into()],
                },
                facts: KernelFacts {
                    status: FactStatus::Proven,
                    explicit_bytes: args.last().map_or(0, |a| a.offset + a.size),
                    segment_bytes: explicit,
                    read_cache: ReadCache::VmemOnly,
                    args,
                    hidden: Vec::new(),
                    hidden_grid_live: Vec::new(),
                    differential: "pass".into(),
                    guard_flag: None,
                },
            })),
            allocations,
        }
    }

    fn ld_st() -> Vec<ArgFact> {
        vec![
            ptr_arg(0, &[MemClass::VmemLoad]),
            ptr_arg(8, &[MemClass::VmemStore]),
        ]
    }

    /// The hilo shape of e8d9508e60: `down` loads W stores Y, `blend` loads Y
    /// (RAW) stores OUT.
    fn down_blend(arch: &str) -> KernelProgram {
        railgun::kernel::author(
            arch,
            &[
                launch_record(&[(0, RES_A), (8, RES_B)], ld_st(), [4, 1, 3]),
                launch_record(&[(0, RES_B), (8, RES_C)], ld_st(), [144, 1, 3]),
            ],
        )
    }

    /// RAW (n1), writer-after-load + WAR (n2), an independent node (n3).
    fn chain4(arch: &str) -> KernelProgram {
        railgun::kernel::author(
            arch,
            &[
                launch_record(&[(0, RES_A), (8, RES_B)], ld_st(), [4, 1, 1]),
                launch_record(&[(0, RES_B), (8, RES_C)], ld_st(), [5, 1, 1]),
                launch_record(
                    &[(8, RES_A)],
                    vec![ptr_arg(8, &[MemClass::VmemStore])],
                    [6, 1, 1],
                ),
                launch_record(
                    &[(0, RES_D)],
                    vec![ptr_arg(0, &[MemClass::VmemLoad])],
                    [7, 1, 1],
                ),
            ],
        )
    }

    const FIXTURE_ARCHES: [&str; 2] = ["gfx1201", "gfx1100"];

    fn fixtures(arch: &str) -> [(&'static str, KernelProgram); 2] {
        [("down_blend", down_blend(arch)), ("chain4", chain4(arch))]
    }

    fn table_for(arch: &str) -> rp::CacheTable {
        rp::CacheTable::for_arch(arch).unwrap()
    }

    #[test]
    fn the_guard_refuses_a_dropped_down_to_blend_boundary_on_both_arches() {
        use railgun::planguard::PlanGuardError;
        for arch in FIXTURE_ARCHES {
            let program = down_blend(arch);
            assert!(program.nodes.iter().all(|n| n.lowering.is_pm4()), "{arch}");
            let mut plan = rp::plan(&program, &table_for(arch), rp::RowPolicy::UnreceiptedSystem);
            guard_plan(&program, &plan).unwrap_or_else(|e| panic!("{arch}: {e}"));
            // e8d9508e60 variant 2: the dependent boundary replaced by
            // {wait_idle:false, acquire:None} with no edges.
            plan.boundaries[1] = Boundary {
                visibility: Visibility::default(),
                edges: Vec::new(),
                split: false,
            };
            let error = guard_plan(&program, &plan).unwrap_err();
            assert!(
                matches!(error, PlanGuardError::Weaker { node: 1, .. }),
                "{arch}: {error:?}"
            );
            assert!(error.to_string().contains("weaker"), "{arch}: {error}");
        }
    }

    #[test]
    fn the_guard_refuses_weaker_rows_and_reordered_plans_and_admits_stronger_ones() {
        for arch in FIXTURE_ARCHES {
            let program = chain4(arch);
            let planned = rp::plan(&program, &table_for(arch), rp::RowPolicy::TierD);
            guard_plan(&program, &planned).unwrap();
            // A boundary below the table row (wait without the acquire).
            let mut weaker = planned.clone();
            weaker.boundaries[1].visibility = Visibility {
                wait_idle: true,
                acquire: Rung::None,
                pre_writer: false,
            };
            assert!(guard_plan(&program, &weaker).is_err(), "{arch} weaker row");
            // The same plan with boundaries 1 (the RAW wait) and 3 (empty: n3
            // is independent) swapped (reordered).
            let mut reordered = planned.clone();
            reordered.boundaries.swap(1, 3);
            assert!(
                guard_plan(&program, &reordered).is_err(),
                "{arch} reordered"
            );
            // A stronger plan is legal.
            let mut stronger = planned;
            for b in stronger.boundaries.iter_mut().skip(1) {
                b.visibility = STRICT;
            }
            guard_plan(&program, &stronger).unwrap();
        }
    }

    #[test]
    fn the_guard_has_no_floor_for_an_arch_without_a_table() {
        let program = down_blend("gfx1201");
        let plan = rp::plan(&program, &table_for("gfx1201"), rp::RowPolicy::TierD);
        let mut other = program;
        other.arch = "gfx1151".into();
        assert!(matches!(
            guard_plan(&other, &plan),
            Err(railgun::planguard::PlanGuardError::NoTable { .. })
        ));
    }

    #[test]
    fn planner_derived_plans_of_every_fixture_pass_the_guard() {
        for arch in FIXTURE_ARCHES {
            for (name, program) in fixtures(arch) {
                for policy in [rp::RowPolicy::TierD, rp::RowPolicy::UnreceiptedSystem] {
                    let plan = rp::plan(&program, &table_for(arch), policy);
                    guard_plan(&program, &plan)
                        .unwrap_or_else(|e| panic!("{arch} {name} {policy:?}: {e}"));
                }
            }
        }
    }

    /// n0 loads A stores B; n1 stores A (WAR + the writer-side pre-writer
    /// hazard: strict plans put a System acquire before it); n2 loads A (RAW).
    fn war_pre_writer(arch: &str, a: u64, b: u64) -> KernelProgram {
        railgun::kernel::author(
            arch,
            &[
                launch_record(&[(0, a), (8, b)], ld_st(), [4, 1, 1]),
                launch_record(
                    &[(8, a)],
                    vec![ptr_arg(8, &[MemClass::VmemStore])],
                    [5, 1, 1],
                ),
                launch_record(
                    &[(0, a)],
                    vec![ptr_arg(0, &[MemClass::VmemLoad])],
                    [6, 1, 1],
                ),
            ],
        )
    }

    /// RAW at every non-entry boundary: the gfx1100 attach trace.
    fn raw_chain(arch: &str) -> KernelProgram {
        railgun::kernel::author(
            arch,
            &[
                launch_record(&[(0, RES_A), (8, RES_B)], ld_st(), [4, 1, 1]),
                launch_record(&[(0, RES_B), (8, RES_C)], ld_st(), [5, 1, 1]),
                launch_record(&[(0, RES_C), (8, RES_D)], ld_st(), [6, 1, 1]),
            ],
        )
    }

    /// `program` planned with the pinned G4 receipts of its exact arch on the
    /// probe stack, every resource device-local `hipMalloc`.
    fn attached(program: &KernelProgram) -> rp::Pm4Plan {
        let host = match program.arch.as_str() {
            "gfx1201" => railgun::g4::pinned_gfx1201().unwrap().probed,
            "gfx1100" => railgun::g4::pinned_gfx1100().unwrap().probed,
            other => panic!("no pinned policy for {other}"),
        };
        let (planned, attach) =
            railgun::g4::plan_with_pinned_g4(program, &table_for(&program.arch), &host, &|_| {
                railgun::g4::G4Backing::HipMallocDeviceLocal
            });
        attach.unwrap_or_else(|e| panic!("{}: attach refused: {e}", program.arch));
        assert!(planned.g4_admission.is_some());
        planned
    }

    fn pre_writer_boundaries(plan: &rp::Pm4Plan) -> Vec<usize> {
        plan.boundaries
            .iter()
            .enumerate()
            .filter(|(_, b)| b.edges.iter().any(|e| e.hazard == rp::Hazard::WarPreWriter))
            .map(|(j, _)| j)
            .collect()
    }

    #[test]
    fn an_authenticated_gfx1201_attach_is_floored_at_the_admission_table() {
        let program = war_pre_writer("gfx1201", RES_A, RES_B);
        let strict = rp::plan(
            &program,
            &table_for("gfx1201"),
            rp::RowPolicy::UnreceiptedSystem,
        );
        let n_system = strict
            .boundaries
            .iter()
            .filter(|b| {
                b.visibility.acquire == Rung::System
                    && b.edges.iter().any(|e| e.hazard == rp::Hazard::WarPreWriter)
            })
            .count();
        assert!(n_system > 0);
        // The strict plan passes the product floor and carries no witness.
        assert!(strict.g4_admission.is_none());
        guard_plan(&program, &strict).unwrap();

        let planned = attached(&program);
        let pre_writer = pre_writer_boundaries(&planned);
        assert!(!pre_writer.is_empty());
        for &j in &pre_writer {
            assert_eq!(
                planned.boundaries[j].visibility.acquire,
                Rung::InterNode,
                "boundary {j}"
            );
        }
        // The attached plan is weaker than the product floor and passes only
        // through its witness.
        guard_plan(&program, &planned).unwrap();
        let table = table_for("gfx1201");
        assert!(railgun::planguard::check_plan_floor(&program, &planned, &table).is_err());

        // The re-derived floor is the admission table, with the writer-side
        // row relaxed to InterNode and every other row the product's.
        let floor = railgun::g4::admission_floor_table(&program, &planned)
            .unwrap()
            .unwrap();
        for row in &table.rows {
            let admitted = floor.row(row.hazard).visibility;
            if row.hazard == rp::Hazard::WarPreWriter {
                assert_eq!(admitted.acquire, Rung::InterNode);
                assert!(admitted.wait_idle);
            } else {
                assert_eq!(admitted, row.visibility, "{:?}", row.hazard);
            }
        }
    }

    #[test]
    fn the_same_gfx1201_plan_without_its_witness_is_refused() {
        use railgun::planguard::PlanGuardError;
        let program = war_pre_writer("gfx1201", RES_A, RES_B);
        let mut planned = attached(&program);
        guard_plan(&program, &planned).unwrap();
        planned.g4_admission = None;
        let pre_writer = pre_writer_boundaries(&planned);
        assert!(pre_writer
            .iter()
            .all(|&j| planned.boundaries[j].visibility.acquire == Rung::InterNode));
        match guard_plan(&program, &planned).unwrap_err() {
            PlanGuardError::Weaker { node, .. } => assert!(pre_writer.contains(&node)),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_witness_for_one_program_does_not_floor_another() {
        use railgun::planguard::PlanGuardError;
        let a = war_pre_writer("gfx1201", RES_A, RES_B);
        // Same nodes and effects, other allocations.
        let b = war_pre_writer("gfx1201", RES_C, RES_D);
        let plan_a = attached(&a);
        guard_plan(&a, &plan_a).unwrap();
        let plan_b = attached(&b);
        guard_plan(&b, &plan_b).unwrap();
        // A's witness on B's own (equally strong) plan, and A's whole plan
        // against B, both refuse.
        let mut swapped = plan_b.clone();
        swapped.g4_admission = plan_a.g4_admission.clone();
        assert_ne!(plan_a.g4_admission, plan_b.g4_admission);
        for (program, plan) in [(&b, &swapped), (&b, &plan_a), (&a, &plan_b)] {
            assert!(
                matches!(
                    guard_plan(program, plan),
                    Err(PlanGuardError::G4Admission(_))
                ),
                "{:?}",
                guard_plan(program, plan)
            );
        }
        // Another program with other effects (a dropped last node).
        let mut shorter = a.clone();
        shorter.nodes.pop();
        let mut truncated = plan_a.clone();
        truncated.boundaries.pop();
        truncated.segments[0].end -= 1;
        assert!(matches!(
            guard_plan(&shorter, &truncated),
            Err(PlanGuardError::G4Admission(_))
        ));
        // A witness never crosses arches.
        let mut other = a.clone();
        other.arch = "gfx1100".into();
        assert!(matches!(
            guard_plan(&other, &plan_a),
            Err(PlanGuardError::G4Admission(_))
        ));
        let mut unknown = a;
        unknown.arch = "gfx1151".into();
        assert!(matches!(
            guard_plan(&unknown, &plan_a),
            Err(PlanGuardError::G4Admission(_))
        ));
    }

    #[test]
    fn the_admission_floor_still_refuses_a_weaker_plan_and_strict_gfx1201_passes() {
        use railgun::planguard::PlanGuardError;
        let program = war_pre_writer("gfx1201", RES_A, RES_B);
        // The strict gfx1201 plan keeps its product floor and passes.
        let strict = rp::plan(
            &program,
            &table_for("gfx1201"),
            rp::RowPolicy::UnreceiptedSystem,
        );
        guard_plan(&program, &strict).unwrap();
        let planned = attached(&program);
        guard_plan(&program, &planned).unwrap();
        // A stronger attached plan is legal.
        let mut stronger = planned.clone();
        for b in stronger.boundaries.iter_mut().skip(1) {
            b.visibility = STRICT;
        }
        guard_plan(&program, &stronger).unwrap();
        // A dropped boundary, with the witness, is refused.
        let mut dropped = planned.clone();
        dropped.boundaries[1] = Boundary {
            visibility: Visibility::default(),
            edges: Vec::new(),
            split: false,
        };
        assert!(matches!(
            guard_plan(&program, &dropped),
            Err(PlanGuardError::Weaker { node: 1, .. })
        ));
        // The RAW row weakened below the admission table, with the witness.
        for weak in [
            Visibility {
                wait_idle: true,
                acquire: Rung::None,
                pre_writer: false,
            },
            Visibility {
                wait_idle: false,
                acquire: Rung::InterNode,
                pre_writer: false,
            },
        ] {
            let mut weaker = planned.clone();
            weaker.boundaries[2].visibility = weak;
            assert!(
                matches!(
                    guard_plan(&program, &weaker),
                    Err(PlanGuardError::Weaker { node: 2, .. })
                ),
                "{weak:?}"
            );
        }
        // The writer-side row below InterNode, with the witness.
        let mut no_acquire = planned;
        no_acquire.boundaries[1].visibility.acquire = Rung::None;
        assert!(matches!(
            guard_plan(&program, &no_acquire),
            Err(PlanGuardError::Weaker { node: 1, .. })
        ));
    }

    #[test]
    fn an_attached_gfx1100_plan_keeps_the_product_floor() {
        use railgun::planguard::PlanGuardError;
        let program = raw_chain("gfx1100");
        let planned = attached(&program);
        // The admission table of gfx1100 is the product table.
        let floor = railgun::g4::admission_floor_table(&program, &planned)
            .unwrap()
            .unwrap();
        let product = table_for("gfx1100");
        for row in &product.rows {
            assert_eq!(
                floor.row(row.hazard).visibility,
                row.visibility,
                "{:?}",
                row.hazard
            );
        }
        guard_plan(&program, &planned).unwrap();
        railgun::planguard::check_plan_floor(&program, &planned, &product).unwrap();
        // Weakening it is refused exactly as without the witness.
        let mut weaker = planned.clone();
        weaker.boundaries[1].visibility.acquire = Rung::None;
        assert!(matches!(
            guard_plan(&program, &weaker),
            Err(PlanGuardError::Weaker { node: 1, .. })
        ));
        let mut bare = planned;
        bare.g4_admission = None;
        guard_plan(&program, &bare).unwrap();
    }

    /// FNV-1a 64 over the stream's little-endian bytes.
    fn fnv64(dwords: &[u32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in dwords.iter().flat_map(|d| d.to_le_bytes()) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    /// The emitted dwords of `program` under `plan`: gfx11 with a synthetic
    /// per-node dispatch (the program's own grid and a fixed kernel image),
    /// gfx12 as the boundary stream (a gfx12 dispatch needs a loaded kernel).
    fn emitted_dwords(program: &KernelProgram, plan: &rp::Pm4Plan, arch: &str) -> Vec<u32> {
        let lowering = rp::ArchLowering::for_arch(arch);
        let architecture = if arch == "gfx1100" {
            Pm4Architecture::Gfx11
        } else {
            Pm4Architecture::Gfx12
        };
        let make = || new_commands(architecture);
        let commands = emit_segment_with(
            plan,
            &plan.segments[0],
            lowering,
            &make,
            Gfx11EntryAcquirePolicy::System,
            |commands, i| {
                let Pm4Commands::Legacy { commands, .. } = commands else {
                    return Ok(());
                };
                let node = &program.nodes[i];
                let geometry = LaunchGeometry::from_hip_workgroups(node.grid, [64, 1, 1]).unwrap();
                commands
                    .dispatch_image(&image(), geometry, 0, &[0x1000 + i as u32, 0])
                    .map_err(|e| e.to_string())
            },
        )
        .unwrap();
        match architecture {
            Pm4Architecture::Gfx11 => commands.gfx11_dwords().unwrap().to_vec(),
            _ => commands.gfx12_dwords().unwrap().to_vec(),
        }
    }

    /// `arch/fixture/policy dwords fnv64` of every planner-derived stream.
    /// Captured on `origin/beta-candidate 7dae3e3c5c` (before the guard) with
    /// this same test body; the guard takes the plan by reference and sits
    /// ahead of emission, so equality here is the byte-identity statement of
    /// the change (`receipts/planguard/IB-IDENTITY.md`).
    #[test]
    fn planner_derived_streams_are_byte_identical_to_the_pre_guard_capture() {
        let mut lines = Vec::new();
        for arch in FIXTURE_ARCHES {
            for (name, program) in fixtures(arch) {
                for policy in [rp::RowPolicy::TierD, rp::RowPolicy::UnreceiptedSystem] {
                    let plan = rp::plan(&program, &table_for(arch), policy);
                    let dwords = emitted_dwords(&program, &plan, arch);
                    // The plan-level input of emission: the op sequence.
                    let ops = format!("{:?}", plan.segment_ops(&plan.segments[0]));
                    let ops_hash = ops.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
                    });
                    lines.push(format!(
                        "{arch}/{name}/{policy:?} {} {:016x} ops {:016x}",
                        dwords.len(),
                        fnv64(&dwords),
                        ops_hash
                    ));
                }
            }
        }
        for line in &lines {
            eprintln!("IBDUMP {line}");
        }
        assert_eq!(lines, PRE_GUARD_STREAMS);
    }

    const PRE_GUARD_STREAMS: [&str; 8] = [
        "gfx1201/down_blend/TierD 28 15ca71204d289a42 ops f66e592224c3272b",
        "gfx1201/down_blend/UnreceiptedSystem 28 1c5a117d973a3270 ops b45e02fbdeb06df0",
        "gfx1201/chain4/TierD 38 1c74608b452a2c26 ops f4709ae2e445e477",
        "gfx1201/chain4/UnreceiptedSystem 28 1c5a117d973a3270 ops 3da13fc51c8ff035",
        "gfx1100/down_blend/TierD 67 244e8598de666d45 ops f66e592224c3272b",
        "gfx1100/down_blend/UnreceiptedSystem 67 6b1e90c838bd0025 ops b45e02fbdeb06df0",
        "gfx1100/chain4/TierD 85 4e5dee2ab03ce245 ops 6389441e1929e300",
        "gfx1100/chain4/UnreceiptedSystem 83 938e578dfec16998 ops 3da13fc51c8ff035",
    ];
}
