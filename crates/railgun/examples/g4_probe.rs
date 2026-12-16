// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! G4 silicon probe (railgun design §5 G4, §7 M2): per arch and per
//! cache-visibility row, adversarial producer→consumer kernel pairs inside
//! one retained PM4 IB, swept over the barrier rungs from none to a full
//! system acquire. A rung is disqualified by any stale observation; the
//! receipt names the weakest rung never observed stale and carries every
//! trial count.
//!
//! One pinned GPU, identity asserted in-process (name, PCI bus, KFD unique
//! id):
//!
//! ```sh
//! ROCR_VISIBLE_DEVICES=GPU-e475645fe0200397 \
//!   cargo run --release -p railgun --features g4-probe --example g4_probe -- \
//!   --arch gfx1201 --bus 0000:13:00.0 --uuid GPU-e475645fe0200397 --out DIR
//! ```
//!
//! Rows (the per-trial IB body; `sys` = wait + the arch's system acquire,
//! which isolates trials; `RUNG` = the rung under test):
//!
//! * `raw_vmem`  — sys, warm(VMEM read), wait, produce, RUNG, consume(VMEM)
//! * `raw_smem`  — sys, warm(SMEM read), wait, produce, RUNG, consume(SMEM):
//!   the `e67c9cad0` shape (GPU-written data read through the scalar cache)
//! * `war`       — sys, read(VMEM, checked, slowed), RUNG, produce
//! * `waw`       — sys, produce(first value, slowed), RUNG, produce, sys, check
//! * `war_pre_writer` — sys, read(VMEM, checked), RUNG, produce, RAW, consume:
//!   the gfx12 retained-vector-line shape (`replay.rs:5386-5419`); RAW is the
//!   arch's shipped dependent rung (gfx12 inter-node, gfx11 same-agent), so
//!   RUNG is the writer-side (pre-writer) acquire alone
//! * `pre_writer_after_barrier` — sys, read(VMEM), sys, indep, RUNG, produce,
//!   RAW, consume: the MQ4R `moe_router → fused_silu_mul_mq_rotate` boundary,
//!   where the writer's last reader lies behind a full barrier and the node
//!   before the writer is independent of it (railgun emits no boundary there,
//!   Redline a wait + system acquire)
//!
//! Every row runs the trial budget split evenly over footprint × layout
//! cells. Footprints: ≤L0, ≤L1, ≤L2, >L2 (bytes on the command line; the
//! defaults fit gfx1100/gfx1151/gfx1201). Layouts: `contig` (producer
//! partition rotated against the reader's by a per-trial offset, so the
//! producer and the stale-line holder vary over WGPs; placement recorded from
//! HW_ID1) and `il32` (partitions interleaved at 32 bytes, so every cache
//! line has several writers on different WGPs).
//!
//! gfx1201 requalification (owned-program reopen) additions:
//!
//! * `--data-class rocr_pool|hip_malloc`: where the data operand lives. `rocr_pool` is the
//!   historical probe (a ROCr device-pool allocation); `hip_malloc` allocates it as the Inkling
//!   HIP ledger does (`hipMalloc`, default flags: `GpuPool::alloc` for the decode-arena path,
//!   `hip.malloc(int8_mmq_x_needed(k, n))` for the A8 scratch path) and records the provenance
//!   (pointer attributes, address range, VRAM/GTT deltas). Transport buffers (kernargs, IB,
//!   result rows, placement keys, the independent node's `aux`) are always separate ROCr
//!   allocations, never the data. The class is a field of the receipt identity.
//! * The live stack is validated, not just recorded: a field that is blank, `absent`, or not
//!   the KFD value is an error, except a field this arch's driver does not expose (firmware
//!   `mec2` on gfx11/gfx12, amdgpu param `mes` on gfx11), which is recorded as absent after
//!   checking its sysfs file does not exist; a present value is validated as usual.
//! * `--plan 'row:rung,rung;row:rung'` runs per-row rung lists in one invocation.
//!   `--dry-plan` validates the stack, compiles the code object and prints the plan with no GPU
//!   or HIP initialisation.
//! * Row `pw_motif` (audit GFX12-WAR-AUDIT §4): chains of `MOTIF_REPS` motifs, no System between
//!   motifs, on the A8 sidecar store shape (136 B `block_i8_128`, b64 stores, adjacent tokens on
//!   different waves) with neighbour canaries sharing the first and last lines, rotated
//!   producer/reader placement and one result row per motif:
//!   canary; RAW; read(e-1, delayed, checked); X; produce(e); RAW; consume(e, checked).
//!   `X` is the rung under test (`none` is plant (i): FUTURE required).
//!   `pw_motif_plant_raw` keeps X but replaces the downstream RAW by a bare wait behind a warm
//!   read (plant ii: OLD required); `pw_motif_plant_epoch` and `raw_vmem_plant_epoch` write one
//!   wrong word with synchronization intact (plant iii: OTHER required, never a cache control).
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hip_bridge::{DeviceBuffer, HipRuntime};
use railgun::g4::G4HostIdentity;
use rdna_compute::pool::GpuPool;
use redline_rocr::packet::PacketImage;
use redline_rocr::{
    load_symbols, CompletionSignal, Executable, Gfx10Pm4CommandBuffer, Gfx12Pm4CommandBuffer,
    Gfx12RmwAcquirePolicy, GpuDevice, GpuSelector, KernargBuffer, KernargPool, Kernel,
    LaunchGeometry, QueueSet, Runtime,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type R<T> = Result<T, String>;

fn err<E: std::fmt::Display>(x: E) -> String {
    x.to_string()
}

const HIP_SOURCE: &str = include_str!("g4_probe.hip");
const WG: u32 = 256;
const SLOTS: usize = 16;
const KA_STRIDE: usize = 256;
const FIRST_WRITER: u32 = 1;
const RECORD_KEYS: u32 = 2;
const CLASSIFY_OLD: u32 = 4;
// Result slots (g4_probe.hip `Slot`).
const OLD: usize = 1;
const FUTURE: usize = 2;
const FIRSTV: usize = 3;
const OTHER: usize = 4;
const CHECKED: usize = 5;
const CANARY_BAD: usize = 8;
const CANARY_CHECKED: usize = 9;
// A8 motif geometry (g4_probe.hip `MCL`/`MCH`/`BLK`, `struct M`).
const MCL: u32 = 12;
const MCH: u32 = 32;
const BLK: u32 = 34;
const MOTIF_REPS: u32 = 8;
const MOTIF_DELAY: u32 = 4;
/// (tokens, 256-column groups). The real decode launch of `ffn_situ_grouped_rotate_i8_gfx1201`
/// is (8, 5): 80 blocks of 136 B = 10880 B (ledger kernarg: total_slots 8, phys_n 1280). The two
/// larger cells keep the store shape and add blocks.
const MOTIF_CELLS: [(u32, u32); 3] = [(8, 5), (64, 5), (512, 5)];
const M_CLASSIFY: u32 = 1;
const M_RECORD: u32 = 2;
const M_PLANT: u32 = 4;
/// Trials of a plant row (the plants must fail, so they need no 2^20 budget).
const PLANT_TRIALS: u64 = 16384;
/// The A8 scratch as `ScratchState::reserve_int8_mmq_down(k, n)` sizes it:
/// `ceil(k / 128) * n * 136` bytes (`scratch.rs int8_mmq_x_needed`). n is the smallest that holds
/// the largest motif cell (512 tokens, 5 groups) plus its canaries.
const A8_K: usize = 1280;
const A8_N: usize = 520;
const A8_BYTES: usize = A8_K.div_ceil(128) * A8_N * 136;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Gfx12,
    Gfx11,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Rung {
    None,
    Wait,
    WaitVmem,
    WaitInterNode,
    WaitL1,
    WaitGlobal,
    WaitSystem,
}

impl Rung {
    fn parse(s: &str) -> R<Self> {
        Ok(match s {
            "none" => Self::None,
            "wait" => Self::Wait,
            "wait_vmem" => Self::WaitVmem,
            "wait_inter_node" => Self::WaitInterNode,
            "wait_l1" => Self::WaitL1,
            "wait_global" => Self::WaitGlobal,
            "wait_system" => Self::WaitSystem,
            _ => return Err(format!("unknown rung {s}")),
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Wait => "wait",
            Self::WaitVmem => "wait_vmem",
            Self::WaitInterNode => "wait_inter_node",
            Self::WaitL1 => "wait_l1",
            Self::WaitGlobal => "wait_global",
            Self::WaitSystem => "wait_system",
        }
    }

    /// What the rung emits on `family`, as it appears in a Redline/railgun IB.
    fn describe(self, family: Family) -> String {
        let acquire = match (family, self) {
            (_, Self::None) => return "no packet".into(),
            (_, Self::Wait) => return "CS_PARTIAL_FLUSH".into(),
            (Family::Gfx12, Self::WaitVmem) => "GCR 0x300 (HipLlvmVmemL1: GLV|GL1)",
            (Family::Gfx12, Self::WaitInterNode) => {
                "GCR 0x10180 (acquire_inter_node_gfx12: GLK|GLV|SEQ)"
            }
            (Family::Gfx12, Self::WaitL1) => "GCR 0x380 (SameAgentParallelL1: GLK|GLV|GL1)",
            (Family::Gfx12, Self::WaitGlobal) => "GCR 0xc380 (RadvGlobal: +GL2 INV|WB)",
            (Family::Gfx12, Self::WaitSystem) => "GCR 0xc3b1 (acquire_system_gfx12)",
            (Family::Gfx11, Self::WaitVmem) => "GCR 0x300 (acquire_inter_node_vmem)",
            (Family::Gfx11, Self::WaitInterNode) => "GCR 0x380 (acquire_inter_node_same_agent)",
            (Family::Gfx11, Self::WaitL1) => "GCR 0x380 (acquire_inter_node_same_agent)",
            (Family::Gfx11, Self::WaitGlobal) => "GCR 0xc380 (dependency_rmw_global)",
            (Family::Gfx11, Self::WaitSystem) => "ROCr system ACQUIRE_MEM (acquire_system)",
        };
        format!("CS_PARTIAL_FLUSH + ACQUIRE_MEM {acquire}")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Row {
    RawVmem,
    RawSmem,
    War,
    Waw,
    WarPreWriter,
    PreWriterAfterBarrier,
    /// Audit §4 row falsifier on the A8 sidecar store shape, repeated motifs.
    PwMotif,
    /// `PwMotif`, downstream RAW reduced to a bare wait behind a warm read (plant ii).
    PwMotifPlantRaw,
    /// `PwMotif` with one wrong epoch word, synchronization intact (plant iii).
    PwMotifPlantEpoch,
    /// `RawVmem` with one wrong epoch word, synchronization intact (checker plant).
    RawVmemPlantEpoch,
}

impl Row {
    fn parse(s: &str) -> R<Self> {
        Ok(match s {
            "raw_vmem" => Self::RawVmem,
            "raw_smem" => Self::RawSmem,
            "war" => Self::War,
            "waw" => Self::Waw,
            "war_pre_writer" => Self::WarPreWriter,
            "pre_writer_after_barrier" => Self::PreWriterAfterBarrier,
            "pw_motif" => Self::PwMotif,
            "pw_motif_plant_raw" => Self::PwMotifPlantRaw,
            "pw_motif_plant_epoch" => Self::PwMotifPlantEpoch,
            "raw_vmem_plant_epoch" => Self::RawVmemPlantEpoch,
            _ => return Err(format!("unknown row {s}")),
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::RawVmem => "raw_vmem",
            Self::RawSmem => "raw_smem",
            Self::War => "war",
            Self::Waw => "waw",
            Self::WarPreWriter => "war_pre_writer",
            Self::PreWriterAfterBarrier => "pre_writer_after_barrier",
            Self::PwMotif => "pw_motif",
            Self::PwMotifPlantRaw => "pw_motif_plant_raw",
            Self::PwMotifPlantEpoch => "pw_motif_plant_epoch",
            Self::RawVmemPlantEpoch => "raw_vmem_plant_epoch",
        }
    }

    fn body(self) -> &'static str {
        match self {
            Self::RawVmem => "sys; read_v(warm); wait; produce; RUNG; consume_v",
            Self::RawSmem => "sys; read_s(warm); wait; produce; RUNG; consume_s",
            Self::War => "sys; read_v(checked, delay); RUNG; produce",
            Self::Waw => "sys; produce(first, delay); RUNG; produce; sys; consume_v",
            Self::WarPreWriter => "sys; read_v(checked); RUNG; produce; RAW; consume_v",
            Self::PreWriterAfterBarrier => {
                "sys; read_v(checked); sys; indep; RUNG; produce; RAW; consume_v"
            }
            Self::PwMotif => {
                "chain(sys; 8 x [wait; canary; RAW; read_a8(e-1, checked, delay); RUNG; produce_a8(e); RAW; consume_a8(e, checked)])"
            }
            Self::PwMotifPlantRaw => {
                "chain(sys; 8 x [wait; canary; RAW; read_a8(e-1, checked, delay); RUNG; read_a8(warm); wait; produce_a8(e); wait; consume_a8(e, checked)])"
            }
            Self::PwMotifPlantEpoch => {
                "chain(sys; 8 x [wait; canary; RAW; read_a8(e-1, checked, delay); RUNG; produce_a8(e, one wrong word); RAW; consume_a8(e, checked)])"
            }
            Self::RawVmemPlantEpoch => {
                "sys; read_v(warm); wait; produce(one wrong word); RUNG; consume_v"
            }
        }
    }

    /// Which counters make a trial stale for this row.
    fn stale_slots(self) -> &'static [usize] {
        match self {
            Self::RawVmem | Self::RawSmem | Self::RawVmemPlantEpoch => &[OLD, FIRSTV, OTHER],
            Self::War => &[FUTURE, OTHER],
            Self::Waw => &[FIRSTV, OLD, OTHER],
            Self::WarPreWriter | Self::PreWriterAfterBarrier => &[OLD, FUTURE, FIRSTV, OTHER],
            Self::PwMotif | Self::PwMotifPlantRaw | Self::PwMotifPlantEpoch => {
                &[OLD, FUTURE, FIRSTV, OTHER, CANARY_BAD]
            }
        }
    }

    fn is_motif(self) -> bool {
        matches!(
            self,
            Self::PwMotif | Self::PwMotifPlantRaw | Self::PwMotifPlantEpoch
        )
    }

    fn is_plant(self) -> bool {
        matches!(
            self,
            Self::PwMotifPlantRaw | Self::PwMotifPlantEpoch | Self::RawVmemPlantEpoch
        )
    }

    /// Dispatches per trial (per motif for the motif rows).
    fn dispatches_per_trial(self) -> u32 {
        match self {
            Self::War => 2,
            Self::RawVmem
            | Self::RawSmem
            | Self::Waw
            | Self::WarPreWriter
            | Self::RawVmemPlantEpoch => 3,
            Self::PreWriterAfterBarrier => 4,
            Self::PwMotif | Self::PwMotifPlantEpoch => 5,
            Self::PwMotifPlantRaw => 6,
        }
    }
}

struct Kernels {
    zero: Kernel,
    init: Kernel,
    produce: Kernel,
    read_v: Kernel,
    consume_v: Kernel,
    read_s: Kernel,
    consume_s: Kernel,
    indep: Kernel,
    produce_plant: Kernel,
    m_init: Kernel,
    m_canary: Kernel,
    m_read: Kernel,
    m_consume: Kernel,
    m_produce: Kernel,
}

impl Kernels {
    /// The eight single-hop kernels (the soak's set; the motif kernels take `M`, not `P`).
    fn all(&self) -> [(&'static str, &Kernel); 8] {
        [
            ("g4_zero", &self.zero),
            ("g4_init", &self.init),
            ("g4_produce", &self.produce),
            ("g4_read_v", &self.read_v),
            ("g4_consume_v", &self.consume_v),
            ("g4_read_s", &self.read_s),
            ("g4_consume_s", &self.consume_s),
            ("g4_indep", &self.indep),
        ]
    }
}

/// The by-value kernel argument (`P` in g4_probe.hip), 64 bytes.
#[derive(Clone, Copy, Default)]
struct Params {
    data: u64,
    result: u64,
    keys: u64,
    aux: u64,
    n: u32,
    cover: u32,
    epoch: u32,
    rot: u32,
    flags: u32,
    delay: u32,
    nwg: u32,
    layout: u32,
}

impl Params {
    fn bytes(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..8].copy_from_slice(&self.data.to_le_bytes());
        b[8..16].copy_from_slice(&self.result.to_le_bytes());
        b[16..24].copy_from_slice(&self.keys.to_le_bytes());
        b[24..32].copy_from_slice(&self.aux.to_le_bytes());
        for (k, v) in [
            self.n,
            self.cover,
            self.epoch,
            self.rot,
            self.flags,
            self.delay,
            self.nwg,
            self.layout,
        ]
        .into_iter()
        .enumerate()
        {
            b[32 + 4 * k..36 + 4 * k].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
}

/// The by-value kernel argument of the motif kernels (`M` in g4_probe.hip), 80 bytes.
#[derive(Clone, Copy, Default)]
struct MParams {
    data: u64,
    result: u64,
    keys: u64,
    nblk: u32,
    ntok: u32,
    groups: u32,
    epoch: u32,
    rot: u32,
    rrot: u32,
    flags: u32,
    delay: u32,
    nrd: u32,
    total: u32,
    cover: u32,
}

impl MParams {
    fn bytes(&self) -> [u8; 80] {
        let mut b = [0u8; 80];
        b[0..8].copy_from_slice(&self.data.to_le_bytes());
        b[8..16].copy_from_slice(&self.result.to_le_bytes());
        b[16..24].copy_from_slice(&self.keys.to_le_bytes());
        // [24..32] spare pointer and [76..80] pad stay zero.
        for (k, v) in [
            self.nblk,
            self.ntok,
            self.groups,
            self.epoch,
            self.rot,
            self.rrot,
            self.flags,
            self.delay,
            self.nrd,
            self.total,
            self.cover,
        ]
        .into_iter()
        .enumerate()
        {
            b[32 + 4 * k..36 + 4 * k].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
}

/// What a motif kernarg slot is patched with per batch.
#[derive(Clone, Copy)]
enum MRole {
    Fixed,
    Init,
    Motif(u32),
}

#[derive(Clone, Copy)]
enum MArg {
    P(Params),
    M(MParams),
}

/// One arch's command encoder.
enum Cmd {
    G12(Gfx12Pm4CommandBuffer),
    G11(Gfx10Pm4CommandBuffer),
}

impl Cmd {
    fn new(family: Family) -> Self {
        match family {
            Family::Gfx12 => Self::G12(Gfx12Pm4CommandBuffer::new()),
            Family::Gfx11 => Self::G11(Gfx10Pm4CommandBuffer::new()),
        }
    }

    fn wait(&mut self) {
        match self {
            Self::G12(c) => c.wait_compute_idle(),
            Self::G11(c) => c.wait_compute_idle(),
        }
    }

    fn rung(&mut self, rung: Rung) {
        if rung == Rung::None {
            return;
        }
        self.wait();
        match (self, rung) {
            (_, Rung::None | Rung::Wait) => {}
            (Self::G12(c), Rung::WaitVmem) => {
                c.acquire_rmw_gfx12(Gfx12RmwAcquirePolicy::HipLlvmVmemL1)
            }
            (Self::G12(c), Rung::WaitInterNode) => c.acquire_inter_node_gfx12(),
            (Self::G12(c), Rung::WaitL1) => {
                c.acquire_rmw_gfx12(Gfx12RmwAcquirePolicy::SameAgentParallelL1)
            }
            (Self::G12(c), Rung::WaitGlobal) => {
                c.acquire_rmw_gfx12(Gfx12RmwAcquirePolicy::RadvGlobal)
            }
            (Self::G12(c), Rung::WaitSystem) => c.acquire_system_gfx12(),
            (Self::G11(c), Rung::WaitVmem) => c.acquire_inter_node_vmem(),
            (Self::G11(c), Rung::WaitInterNode | Rung::WaitL1) => c.acquire_inter_node_same_agent(),
            // `dependency_rmw_global` carries its own wait; the extra
            // CS_PARTIAL_FLUSH is harmless.
            (Self::G11(c), Rung::WaitGlobal) => c.dependency_rmw_global(),
            (Self::G11(c), Rung::WaitSystem) => c.acquire_system(),
        }
    }

    /// The arch's shipped rung for a dependent (RAW) boundary.
    fn raw_default(&mut self, family: Family) {
        match family {
            Family::Gfx12 => self.rung(Rung::WaitInterNode),
            Family::Gfx11 => self.rung(Rung::WaitL1),
        }
    }

    fn dispatch(&mut self, kernel: &Kernel, workgroups: u32, kernarg: *mut c_void) -> R<()> {
        let geometry =
            LaunchGeometry::new([workgroups * WG, 1, 1], [WG as u16, 1, 1]).map_err(err)?;
        match self {
            Self::G12(c) => c.dispatch(kernel, geometry, 0, kernarg).map_err(err),
            Self::G11(c) => c.dispatch(kernel, geometry, 0, kernarg).map_err(err),
        }
    }

    /// `dispatch` with an explicit workgroup size (the A8 writer is one wave per group).
    fn dispatch_wg(
        &mut self,
        kernel: &Kernel,
        workgroups: u32,
        wg: u32,
        kernarg: *mut c_void,
    ) -> R<()> {
        let geometry =
            LaunchGeometry::new([workgroups * wg, 1, 1], [wg as u16, 1, 1]).map_err(err)?;
        match self {
            Self::G12(c) => c.dispatch(kernel, geometry, 0, kernarg).map_err(err),
            Self::G11(c) => c.dispatch(kernel, geometry, 0, kernarg).map_err(err),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        match self {
            Self::G12(c) => c.as_bytes(),
            Self::G11(c) => c.as_bytes(),
        }
    }

    fn len_dwords(&self) -> u32 {
        match self {
            Self::G12(c) => c.len_dwords(),
            Self::G11(c) => c.len_dwords(),
        }
    }
}

struct Args {
    out: PathBuf,
    arch: String,
    bus: String,
    uuid: Option<String>,
    rows: Vec<Row>,
    rungs: Vec<Rung>,
    trials: u64,
    per_ib: u32,
    soak_secs: u64,
    footprints: Vec<u64>,
    layouts: Vec<u32>,
    diag_trials: u64,
    nwg: u32,
    stop_on_stale: bool,
    plan: Vec<(Row, Vec<Rung>)>,
    data_class: DataClass,
    plant_trials: u64,
    dry_plan: bool,
    /// `--sentinel`: the short veto-only recipe (`railgun::g4_sentinel`) on the prebuilt object.
    sentinel: bool,
}

fn parse_args() -> R<Args> {
    let mut a = Args {
        out: PathBuf::new(),
        arch: String::new(),
        bus: String::new(),
        uuid: None,
        rows: vec![],
        rungs: vec![],
        trials: 1 << 20,
        per_ib: 64,
        soak_secs: 60,
        footprints: vec![16 << 10, 128 << 10, 1 << 20, 16 << 20],
        layouts: vec![0, 1],
        diag_trials: 16384,
        nwg: 128,
        stop_on_stale: true,
        plan: vec![],
        data_class: DataClass::RocrPool,
        plant_trials: PLANT_TRIALS,
        dry_plan: false,
        sentinel: false,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let list = |s: &str| s.split(',').map(str::to_owned).collect::<Vec<_>>();
    while i < argv.len() {
        let k = argv[i].as_str();
        let v = argv.get(i + 1).cloned().unwrap_or_default();
        match k {
            "--out" => a.out = PathBuf::from(v),
            "--arch" => a.arch = v,
            "--bus" => a.bus = v,
            "--uuid" => a.uuid = Some(v),
            "--rows" => a.rows = list(&v).iter().map(|s| Row::parse(s)).collect::<R<_>>()?,
            "--rungs" => a.rungs = list(&v).iter().map(|s| Rung::parse(s)).collect::<R<_>>()?,
            "--trials" => a.trials = v.parse().map_err(err)?,
            "--per-ib" => a.per_ib = v.parse().map_err(err)?,
            "--soak" => a.soak_secs = v.parse().map_err(err)?,
            "--footprints" => {
                a.footprints = list(&v)
                    .iter()
                    .map(|s| s.parse().map_err(err))
                    .collect::<R<_>>()?
            }
            "--layouts" => {
                a.layouts = list(&v)
                    .iter()
                    .map(|s| match s.as_str() {
                        "contig" => Ok(0),
                        "il32" => Ok(1),
                        _ => Err(format!("unknown layout {s}")),
                    })
                    .collect::<R<_>>()?
            }
            "--diag-trials" => a.diag_trials = v.parse().map_err(err)?,
            "--nwg" => a.nwg = v.parse().map_err(err)?,
            "--no-stop" => {
                a.stop_on_stale = false;
                i += 1;
                continue;
            }
            "--plan" => a.plan = parse_plan(&v)?,
            "--data-class" => a.data_class = DataClass::parse(&v)?,
            "--plant-trials" => a.plant_trials = v.parse().map_err(err)?,
            "--sentinel" => {
                a.sentinel = true;
                i += 1;
                continue;
            }
            "--dry-plan" => {
                a.dry_plan = true;
                i += 1;
                continue;
            }
            _ => return Err(format!("unknown argument {k}")),
        }
        i += 2;
    }
    if a.sentinel {
        if !a.plan.is_empty() || !a.rows.is_empty() || !a.rungs.is_empty() || a.dry_plan {
            return Err("--sentinel takes no --plan/--rows/--rungs/--dry-plan".into());
        }
        if a.out.as_os_str().is_empty() {
            a.out = hipfire_config::hipfire_home()
                .map_err(err)?
                .join("g4-sentinel");
        }
        return Ok(a);
    }
    if a.out.as_os_str().is_empty() || a.arch.is_empty() || a.bus.is_empty() {
        return Err("--out, --arch and --bus are required".into());
    }
    if a.plan.is_empty() {
        if a.rows.is_empty() || a.rungs.is_empty() {
            return Err("--plan, or --rows and --rungs, are required".into());
        }
        let plan = a.rows.iter().map(|&r| (r, a.rungs.clone())).collect();
        a.plan = plan;
    } else if !a.rows.is_empty() || !a.rungs.is_empty() {
        return Err("--plan excludes --rows/--rungs".into());
    }
    Ok(a)
}

/// KFD topology `unique_id` of the node at `bus`, as `GPU-%016x`.
fn kfd_uuid(bus: &str) -> R<Option<String>> {
    let (dom, rest) = bus.split_once(':').ok_or("bus")?;
    let parts: Vec<&str> = rest.split([':', '.']).collect();
    let domain = u32::from_str_radix(dom, 16).map_err(err)?;
    let b = u32::from_str_radix(parts[0], 16).map_err(err)?;
    let d = u32::from_str_radix(parts[1], 16).map_err(err)?;
    let f = u32::from_str_radix(parts[2], 16).map_err(err)?;
    let location = (b << 8) | (d << 3) | f;
    for entry in std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").map_err(err)? {
        let props = std::fs::read_to_string(entry.map_err(err)?.path().join("properties"))
            .unwrap_or_default();
        let field = |k: &str| {
            props
                .lines()
                .find_map(|l| l.strip_prefix(k).and_then(|v| v.trim().parse::<u64>().ok()))
        };
        if field("location_id ") == Some(location as u64) && field("domain ") == Some(domain as u64)
        {
            return Ok(field("unique_id ")
                .filter(|u| *u != 0)
                .map(|u| format!("GPU-{u:016x}")));
        }
    }
    Ok(None)
}

/// Where the data operand lives (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DataClass {
    RocrPool,
    HipMalloc,
}

impl DataClass {
    fn parse(s: &str) -> R<Self> {
        match s {
            "rocr_pool" => Ok(Self::RocrPool),
            "hip_malloc" => Ok(Self::HipMalloc),
            _ => Err(format!("unknown data class {s} (rocr_pool|hip_malloc)")),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::RocrPool => "rocr_pool",
            Self::HipMalloc => "hip_malloc",
        }
    }
}

/// `row:rung,rung;row:rung`
fn parse_plan(s: &str) -> R<Vec<(Row, Vec<Rung>)>> {
    let mut plan = Vec::new();
    for part in s.split(';').filter(|p| !p.trim().is_empty()) {
        let (row, rungs) = part
            .split_once(':')
            .ok_or_else(|| format!("plan entry {part}: expected row:rung[,rung]"))?;
        let row = Row::parse(row.trim())?;
        let rungs = rungs
            .split(',')
            .map(|r| Rung::parse(r.trim()))
            .collect::<R<Vec<_>>>()?;
        if plan.iter().any(|(r, _)| *r == row) {
            return Err(format!("plan names row {} twice", row.name()));
        }
        plan.push((row, rungs));
    }
    if plan.is_empty() {
        return Err("empty --plan".into());
    }
    Ok(plan)
}

fn sysfs(path: &str) -> R<String> {
    std::fs::read_to_string(path)
        .map(|s| s.trim().to_owned())
        .map_err(|e| format!("{path}: {e}"))
}

fn sysfs_u64(path: &str) -> R<u64> {
    sysfs(path)?.parse().map_err(|e| format!("{path}: {e}"))
}

/// Numeric KFD topology properties of the node at `bus`, plus its `gpu_id`.
fn kfd_node_props(bus: &str) -> R<BTreeMap<String, u64>> {
    let (dom, rest) = bus.split_once(':').ok_or("bus")?;
    let parts: Vec<&str> = rest.split([':', '.']).collect();
    let domain = u64::from_str_radix(dom, 16).map_err(err)?;
    let b = u64::from_str_radix(parts[0], 16).map_err(err)?;
    let d = u64::from_str_radix(parts[1], 16).map_err(err)?;
    let f = u64::from_str_radix(parts[2], 16).map_err(err)?;
    let location = (b << 8) | (d << 3) | f;
    for entry in std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").map_err(err)? {
        let node = entry.map_err(err)?.path();
        let props = std::fs::read_to_string(node.join("properties")).unwrap_or_default();
        let mut map: BTreeMap<String, u64> = props
            .lines()
            .filter_map(|l| {
                let (k, v) = l.split_once(' ')?;
                Some((k.to_owned(), v.trim().parse().ok()?))
            })
            .collect();
        if map.get("location_id") == Some(&location) && map.get("domain") == Some(&domain) {
            let gpu_id = sysfs(&node.join("gpu_id").display().to_string())?;
            map.insert("gpu_id".into(), gpu_id.parse().map_err(err)?);
            return Ok(map);
        }
    }
    Err(format!("no KFD node at {bus}"))
}

const FW_NAMES: [&str; 8] = ["me", "mec", "mec2", "pfp", "rlc", "mes", "mes_kiq", "imu"];
const PARAM_NAMES: [&str; 5] = [
    "mes",
    "sched_policy",
    "hws_max_conc_proc",
    "cwsr_enable",
    "mcbp",
];
const ENV_NAMES: [&str; 4] = [
    "GPU_MAX_HW_QUEUES",
    "HSA_ENABLE_SDMA",
    "HSA_CU_MASK",
    "HSA_ENABLE_INTERRUPT",
];
/// Stack fields an arch's driver does not expose: `(family, kind, name)`, `kind` is `fw` or
/// `param`. An `absent` value is only accepted when the sysfs file does not exist, and is
/// recorded as absent; the pinned gfx1100 and gfx1201 tables hold `absent` for these.
const ARCH_ABSENT: [(Family, &str, &str); 3] = [
    (Family::Gfx12, "fw", "mec2"),
    (Family::Gfx11, "fw", "mec2"),
    (Family::Gfx11, "param", "mes"),
];

fn arch_absent(family: Family, kind: &str, name: &str) -> bool {
    ARCH_ABSENT.contains(&(family, kind, name))
}

/// A missing stack field is an error, not a blank: every identity string is non-empty and not
/// `absent`, the PCI ids are hex, the KFD id equals the one read from the topology, all eight
/// firmware / five amdgpu parameters / four queue environment keys are present.
fn validate_stack(
    stack: &G4HostIdentity,
    arch: &str,
    family: Family,
    kfd: &Option<String>,
) -> R<Value> {
    validate_stack_in(stack, arch, family, kfd, Path::new("/sys"))
}

/// [`validate_stack`] against a sysfs root (tests pass a root that has no files).
fn validate_stack_in(
    stack: &G4HostIdentity,
    arch: &str,
    family: Family,
    kfd: &Option<String>,
    sysfs: &Path,
) -> R<Value> {
    let mut problems: Vec<String> = Vec::new();
    let mut inapplicable = Vec::new();
    for (k, v) in [
        ("arch", &stack.arch),
        ("kfd_unique_id", &stack.kfd_unique_id),
        ("bus", &stack.bus),
        ("pci_device", &stack.pci_device),
        ("pci_revision", &stack.pci_revision),
        ("pci_subsystem_device", &stack.pci_subsystem_device),
        ("kernel", &stack.kernel),
        ("amdgpu_module_version", &stack.amdgpu_module_version),
        ("rocm_version", &stack.rocm_version),
    ] {
        if v.is_empty() || v == "absent" {
            problems.push(format!("{k} is blank"));
        }
    }
    for (k, v) in [
        ("pci_device", &stack.pci_device),
        ("pci_revision", &stack.pci_revision),
        ("pci_subsystem_device", &stack.pci_subsystem_device),
    ] {
        if !v.starts_with("0x") {
            problems.push(format!("{k} {v} is not a hex id"));
        }
    }
    if stack.arch != arch {
        problems.push(format!("arch {} != {arch}", stack.arch));
    }
    if kfd.as_deref() != Some(stack.kfd_unique_id.as_str()) {
        problems.push(format!(
            "KFD unique id {kfd:?} != sysfs {}",
            stack.kfd_unique_id
        ));
    }
    if stack.firmware.len() != FW_NAMES.len() {
        problems.push(format!("{} firmware entries", stack.firmware.len()));
    }
    for n in FW_NAMES {
        match stack.firmware.get(n).map(String::as_str) {
            None => problems.push(format!("firmware {n} missing")),
            Some("absent") => {
                let file = sysfs.join(format!(
                    "bus/pci/devices/{}/fw_version/{n}_fw_version",
                    stack.bus
                ));
                if arch_absent(family, "fw", n) && !file.exists() {
                    inapplicable.push(format!(
                        "firmware.{n}: absent ({} does not exist on this arch's driver)",
                        file.display()
                    ));
                } else {
                    problems.push(format!("firmware {n} absent or unreadable"));
                }
            }
            Some(v) if !v.starts_with("0x") => problems.push(format!("firmware {n} = {v}")),
            Some(_) => {}
        }
    }
    if stack.amdgpu_params.len() != PARAM_NAMES.len() {
        problems.push(format!("{} amdgpu params", stack.amdgpu_params.len()));
    }
    for n in PARAM_NAMES {
        match stack.amdgpu_params.get(n).map(String::as_str) {
            None | Some("") => problems.push(format!("amdgpu param {n} missing")),
            Some("absent") => {
                let file = sysfs.join(format!("module/amdgpu/parameters/{n}"));
                if arch_absent(family, "param", n) && !file.exists() {
                    inapplicable.push(format!(
                        "amdgpu_params.{n}: absent ({} does not exist on this arch's driver)",
                        file.display()
                    ));
                } else {
                    problems.push(format!("amdgpu param {n} missing"));
                }
            }
            Some(_) => {}
        }
    }
    if stack.queue_env.len() != ENV_NAMES.len() {
        problems.push(format!("{} queue env entries", stack.queue_env.len()));
    }
    for n in ENV_NAMES {
        if !stack.queue_env.contains_key(n) {
            problems.push(format!("queue env {n} missing"));
        }
    }
    if problems.is_empty() {
        Ok(json!({"complete": true, "inapplicable": inapplicable}))
    } else {
        Err(format!("live stack incomplete: {}", problems.join("; ")))
    }
}

/// Identity beyond `G4HostIdentity`: PCI vendor/subsystem vendor, memory sizes, performance level,
/// PCIe link, KFD topology node. Any unreadable field is an error.
fn stack_extra(bus: &str) -> R<Value> {
    let d = format!("/sys/bus/pci/devices/{bus}");
    Ok(json!({
        "pci_vendor": sysfs(&format!("{d}/vendor"))?,
        "pci_subsystem_vendor": sysfs(&format!("{d}/subsystem_vendor"))?,
        "mem_info_vram_total": sysfs_u64(&format!("{d}/mem_info_vram_total"))?,
        "mem_info_vis_vram_total": sysfs_u64(&format!("{d}/mem_info_vis_vram_total"))?,
        "mem_info_gtt_total": sysfs_u64(&format!("{d}/mem_info_gtt_total"))?,
        "power_dpm_force_performance_level": sysfs(&format!("{d}/power_dpm_force_performance_level"))?,
        "link": {
            "current_width": sysfs(&format!("{d}/current_link_width"))?,
            "current_speed": sysfs(&format!("{d}/current_link_speed"))?,
            "max_width": sysfs(&format!("{d}/max_link_width"))?,
            "max_speed": sysfs(&format!("{d}/max_link_speed"))?,
        },
        "kfd_node": kfd_node_props(bus)?,
    }))
}

fn herr(e: hip_bridge::HipError) -> String {
    format!("{e:?}")
}

fn mem_used(bus: &str) -> R<(u64, u64)> {
    let d = format!("/sys/bus/pci/devices/{bus}");
    Ok((
        sysfs_u64(&format!("{d}/mem_info_vram_used"))?,
        sysfs_u64(&format!("{d}/mem_info_gtt_used"))?,
    ))
}

/// The `hip_malloc` data class: the HIP runtime, its two allocations (arena path and A8 scratch
/// path) and their provenance.
struct HipData {
    hip: HipRuntime,
    arena: DeviceBuffer,
    a8: DeviceBuffer,
    provenance: Value,
}

impl HipData {
    /// Allocate exactly as the Inkling HIP ledger does: the decode arena is one
    /// `Gpu::alloc_tensor` (`GpuPool::alloc` -> `HipRuntime::malloc`, `decode_step.rs`
    /// `DecodeArena::new`); the A8 scratch is `grow_scratch_buffer` -> `hip.malloc(needed)`
    /// (`scratch.rs`). Both are `hipMalloc` with default flags. Bound to the one visible device.
    fn allocate(bus: &str, arena_bytes: usize) -> R<Self> {
        let hip = HipRuntime::load().map_err(herr)?;
        let count = hip.device_count().map_err(herr)?;
        if count != 1 {
            return Err(format!("HIP sees {count} devices, expected exactly 1"));
        }
        hip.set_device(0).map_err(herr)?;
        let hip_bus = hip.device_pci_bus_id(0).map_err(herr)?;
        if !hip_bus.eq_ignore_ascii_case(bus) {
            return Err(format!("HIP device 0 is {hip_bus}, expected {bus}"));
        }
        let (vmaj, vmin) = hip.runtime_version().map_err(herr)?;
        let mut pool = GpuPool::new();
        let before = mem_used(bus)?;
        let arena = pool.alloc(&hip, arena_bytes).map_err(herr)?;
        let mid = mem_used(bus)?;
        let a8 = hip.malloc(A8_BYTES).map_err(herr)?;
        let after = mem_used(bus)?;
        let describe = |role: &str,
                        path: &str,
                        requested: usize,
                        buf: &DeviceBuffer,
                        from: (u64, u64),
                        to: (u64, u64)|
         -> R<Value> {
            let attr = hip.pointer_get_attributes(buf).map_err(herr)?;
            let (base, size) = hip.mem_get_address_range(buf.as_ptr()).map_err(herr)?;
            let addr = buf.as_ptr() as usize;
            let vram_delta = to.0 as i64 - from.0 as i64;
            let gtt_delta = to.1 as i64 - from.1 as i64;
            let mut bad = Vec::new();
            // What the kernels need is 16-byte alignment; the cache-line phase is whatever the
            // allocator returned, which is recorded below, not normalised.
            if addr % 16 != 0 {
                bad.push(format!("base {addr:#x} not 16-byte aligned"));
            }
            if base != buf.as_ptr() || size < requested {
                bad.push(format!(
                    "address range {:#x}+{size} does not start at the allocation / hold {requested}",
                    base as usize
                ));
            }
            if attr.is_managed != 0 {
                bad.push("pointer is managed memory".into());
            }
            if !attr.host_pointer.is_null() {
                bad.push("pointer has a host mapping".into());
            }
            if attr.device != 0 {
                bad.push(format!("pointer device {}", attr.device));
            }
            // Device-local evidence: the GTT must not grow by the allocation, and VRAM must grow by
            // it. ROCr serves requests under 2 MiB from 2 MiB buffers it may already hold, so a
            // small allocation may grow VRAM by less (never negative, never into GTT).
            let small = requested < (2 << 20);
            let vram_ok = vram_delta >= requested as i64 || (small && vram_delta >= 0);
            if !vram_ok || gtt_delta >= requested as i64 {
                bad.push(format!(
                    "not device-local: VRAM used +{vram_delta}, GTT used +{gtt_delta}, requested {requested}"
                ));
            }
            if !bad.is_empty() {
                return Err(format!("{role}: {}", bad.join("; ")));
            }
            let mem_type = match attr.mem_type {
                0 => "unregistered",
                1 => "host",
                2 => "device",
                3 => "managed",
                10 => "array",
                11 => "unified",
                _ => "unknown",
            };
            Ok(json!({
                "role": role, "allocator_path": path, "requested_bytes": requested,
                "base": format!("{addr:#x}"), "align_mod_4096": addr % 4096, "align_mod_128": addr % 128,
                "suballocated_in_existing_bo": vram_delta < requested as i64,
                "address_range": {"base": format!("{:#x}", base as usize), "bytes": size},
                "pointer_attributes": {
                    "mem_type": attr.mem_type, "mem_type_name": mem_type, "device": attr.device,
                    "is_managed": attr.is_managed, "allocation_flags": attr.allocation_flags,
                    "host_pointer_null": attr.host_pointer.is_null(),
                },
                "sysfs_delta_bytes": {"vram_used": vram_delta, "gtt_used": gtt_delta},
            }))
        };
        let allocations = vec![
            describe(
                "arena_equivalent",
                "rdna_compute::pool::GpuPool::alloc -> HipRuntime::malloc (hipMalloc, default flags); the Gpu::alloc_tensor path of DecodeArena::new",
                arena_bytes,
                &arena,
                before,
                mid,
            )?,
            describe(
                "a8_scratch_equivalent",
                "HipRuntime::malloc(ceil(k/128) * n * 136) (hipMalloc, default flags); the ScratchState::reserve_int8_mmq_down -> grow_scratch_buffer path",
                A8_BYTES,
                &a8,
                mid,
                after,
            )?,
        ];
        let provenance = json!({
            "class": "hip_malloc",
            "api": "hipMalloc, default flags, device-local VRAM on the one visible device",
            "hip_runtime": {"major": vmaj, "minor": vmin, "device_pci_bus_id": hip_bus},
            "a8_scratch": {"k": A8_K, "n": A8_N, "bytes": A8_BYTES},
            "allocations": allocations,
            "sources": [
                "crates/hipfire-arch-inkling2/src/decode_step.rs DecodeArena::new (alloc_tensor)",
                "crates/rdna-compute/src/pool.rs GpuPool::alloc",
                "crates/rdna-compute/src/scratch.rs grow_scratch_buffer, int8_mmq_x_needed",
                "crates/hip-bridge/src/ffi.rs HipRuntime::malloc",
            ],
        });
        Ok(Self {
            hip,
            arena,
            a8,
            provenance,
        })
    }

    fn release(self) -> R<()> {
        self.hip.free(self.arena).map_err(herr)?;
        self.hip.free(self.a8).map_err(herr)
    }
}

/// One measured cell of a row.
#[derive(Clone, Copy)]
enum CellSpec {
    Base { footprint: u64, layout: u32 },
    Motif { ntok: u32, groups: u32 },
}

/// The data footprints `row` runs: the probe's `--footprints`, except that the sentinel pins
/// `raw_smem` to 16 KiB (`railgun::g4_sentinel::row_footprints`; its control goes stale only
/// at small footprints).
fn row_footprints(args: &Args, row: Row) -> Vec<u64> {
    if args.sentinel {
        if let Some(f) = railgun::g4_sentinel::row_footprints(row.name()) {
            return f.to_vec();
        }
    }
    args.footprints.clone()
}

fn row_cells(args: &Args, row: Row) -> Vec<CellSpec> {
    if row.is_motif() {
        return MOTIF_CELLS
            .iter()
            .map(|&(ntok, groups)| CellSpec::Motif { ntok, groups })
            .collect();
    }
    let mut cells = Vec::new();
    for footprint in row_footprints(args, row) {
        for &layout in &args.layouts {
            cells.push(CellSpec::Base { footprint, layout });
        }
    }
    cells
}

fn row_trials(args: &Args, row: Row) -> u64 {
    if row.is_plant() {
        args.plant_trials
    } else {
        args.trials
    }
}

fn per_cell_quota(args: &Args, row: Row, cells: usize) -> u64 {
    row_trials(args, row)
        .div_ceil(cells as u64)
        .div_ceil(args.per_ib as u64)
        * args.per_ib as u64
}

/// The rung's normalized packet dwords (no addresses).
fn rung_dwords(family: Family, rung: Rung) -> Vec<u32> {
    let mut c = Cmd::new(family);
    c.rung(rung);
    c.bytes()
        .chunks_exact(4)
        .map(|d| u32::from_le_bytes(d.try_into().unwrap()))
        .collect()
}

fn hex_dwords(d: &[u32]) -> Vec<String> {
    d.iter().map(|x| format!("{x:08x}")).collect()
}

/// The X pair of the motif row: wait + InterNode vs wait + System must differ only in the last
/// GCR dword (the audit's "change only the last GCR dword").
fn x_pair_check(family: Family) -> Value {
    let a = rung_dwords(family, Rung::WaitInterNode);
    let b = rung_dwords(family, Rung::WaitSystem);
    let differing: Vec<usize> = (0..a.len().min(b.len()))
        .filter(|&i| a[i] != b[i])
        .collect();
    let only_last = a.len() == b.len() && differing == [a.len() - 1];
    json!({
        "wait_inter_node": hex_dwords(&a), "wait_system": hex_dwords(&b),
        "differing_dword_indices": differing, "only_last_dword_differs": only_last,
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn compile(out: &Path, arch: &str) -> R<(Vec<u8>, Value)> {
    let hipcc = std::env::var("HIPCC").unwrap_or_else(|_| "/opt/rocm/bin/hipcc".into());
    let dir = out.join("obj");
    std::fs::create_dir_all(&dir).map_err(err)?;
    let src = dir.join("g4_probe.hip");
    std::fs::write(&src, HIP_SOURCE).map_err(err)?;
    let co = dir.join(format!("g4_probe.{arch}.co"));
    let argv = ["--genco", &format!("--offload-arch={arch}"), "-O3", "-o"];
    let status = Command::new(&hipcc)
        .args(argv)
        .arg(&co)
        .arg(&src)
        .status()
        .map_err(|e| format!("{hipcc}: {e}"))?;
    if !status.success() {
        return Err(format!("hipcc failed: {status}"));
    }
    let bytes = std::fs::read(&co).map_err(err)?;
    let version = Command::new(&hipcc)
        .arg("--version")
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .take(3)
                .collect::<Vec<_>>()
                .join(" | ")
        })
        .unwrap_or_default();
    Ok((
        bytes.clone(),
        json!({
            "hipcc": hipcc, "hipcc_version": version, "argv": argv, "source_sha256": sha256_hex(HIP_SOURCE.as_bytes()),
            "code_object": co.display().to_string(), "code_object_sha256": sha256_hex(&bytes),
        }),
    ))
}

struct Gpu {
    family: Family,
    queues: QueueSet,
    completion: CompletionSignal,
    host_pool: KernargPool,
    kernels: Kernels,
    data_addr: u64,
    motif_addr: u64,
    _data_owner: Option<KernargBuffer>,
    _hip: Option<HipData>,
    aux: KernargBuffer,
    result: KernargBuffer,
    keys: KernargBuffer,
    nwg: u32,
    per_ib: u32,
    epoch: u32,
}

/// Counts accumulated for one (row, rung, footprint, layout) cell.
#[derive(Default, Clone)]
struct Cell {
    trials: u64,
    stale_trials: u64,
    words: [u64; SLOTS],
    first_stale_trial: Option<u64>,
    ibs: u64,
    seconds: f64,
    placement: BTreeMap<String, u64>,
}

impl Gpu {
    fn submit(&mut self, ib: &KernargBuffer, dwords: u32) -> R<()> {
        self.completion.reset();
        let packet = PacketImage::pm4_indirect_buffer(ib.address(), dwords, self.completion.raw())
            .map_err(err)?;
        self.queues.prepare_batches(&[vec![packet]]).map_err(err)?;
        self.queues.ring_prepared().map_err(err)?;
        self.queues
            .wait_signal(&self.completion, Duration::from_secs(30))
            .map_err(err)
    }

    fn upload_ib(&self, cmd: &Cmd) -> R<KernargBuffer> {
        let bytes = cmd.bytes();
        let mut ib = self
            .host_pool
            .allocate_executable_bytes(bytes.len())
            .map_err(err)?;
        ib.as_mut_bytes().copy_from_slice(&bytes);
        Ok(ib)
    }

    fn base(&self, n: u32, cover: u32, layout: u32) -> Params {
        Params {
            data: self.data_addr,
            result: self.result.address() as u64,
            keys: 0,
            aux: self.aux.address() as u64,
            n,
            cover,
            epoch: 0,
            rot: 0,
            flags: 0,
            delay: 0,
            nwg: self.nwg,
            layout,
        }
    }

    /// Build the IB of one batch: zero counters, re-init the footprint to
    /// `epoch0 - 1`, then `per_ib` trials of `row` with `rung`. Returns the
    /// IB and the kernarg slots with their per-trial role, so later batches
    /// only rewrite epochs/rotations.
    fn build(
        &self,
        row: Row,
        rung: Rung,
        n: u32,
        cover: u32,
        layout: u32,
        kernargs: &mut KernargBuffer,
    ) -> R<(Cmd, Vec<(usize, Option<u32>, Params)>)> {
        let family = self.family;
        let mut cmd = Cmd::new(family);
        let k = &self.kernels;
        let base = kernargs.address() as usize;
        let mut slots: Vec<(usize, Option<u32>, Params)> = Vec::new();
        let mut push =
            |cmd: &mut Cmd, kernel: &Kernel, wgs: u32, trial: Option<u32>, p: Params| -> R<()> {
                let offset = slots.len() * KA_STRIDE;
                slots.push((offset, trial, p));
                cmd.dispatch(kernel, wgs, (base + offset) as *mut c_void)
            };
        let sys = |cmd: &mut Cmd| cmd.rung(Rung::WaitSystem);
        cmd.rung(Rung::WaitSystem);
        let mut zero = self.base(self.per_ib * SLOTS as u32, 0, layout);
        zero.data = 0;
        push(&mut cmd, &k.zero, self.nwg, None, zero)?;
        let init = self.base(n, cover, layout);
        push(&mut cmd, &k.init, self.nwg, Some(u32::MAX), init)?; // epoch0 - 1
        for t in 0..self.per_ib {
            let mut p = self.base(n, cover, layout);
            p.result = self.result.address() as u64 + (t as u64) * (SLOTS as u64) * 4;
            if t == 0 && layout == 0 {
                p.keys = self.keys.address() as u64;
                p.flags |= RECORD_KEYS;
            }
            let tr = Some(t);
            sys(&mut cmd);
            match row {
                Row::RawVmem | Row::RawSmem | Row::RawVmemPlantEpoch => {
                    let (warm, consume) = if row == Row::RawSmem {
                        (&k.read_s, &k.consume_s)
                    } else {
                        (&k.read_v, &k.consume_v)
                    };
                    let produce = if row == Row::RawVmemPlantEpoch {
                        &k.produce_plant
                    } else {
                        &k.produce
                    };
                    push(&mut cmd, warm, self.nwg, tr, p)?;
                    cmd.wait();
                    push(&mut cmd, produce, self.nwg, tr, p)?;
                    cmd.rung(rung);
                    push(&mut cmd, consume, self.nwg, tr, p)?;
                }
                Row::War => {
                    push(
                        &mut cmd,
                        &k.read_v,
                        self.nwg,
                        tr,
                        Params {
                            flags: p.flags | CLASSIFY_OLD,
                            delay: 4,
                            ..p
                        },
                    )?;
                    cmd.rung(rung);
                    push(&mut cmd, &k.produce, self.nwg, tr, p)?;
                }
                Row::Waw => {
                    push(
                        &mut cmd,
                        &k.produce,
                        self.nwg,
                        tr,
                        Params {
                            flags: p.flags | FIRST_WRITER,
                            delay: 4,
                            ..p
                        },
                    )?;
                    cmd.rung(rung);
                    push(&mut cmd, &k.produce, self.nwg, tr, p)?;
                    sys(&mut cmd);
                    push(&mut cmd, &k.consume_v, self.nwg, tr, p)?;
                }
                Row::WarPreWriter => {
                    push(
                        &mut cmd,
                        &k.read_v,
                        self.nwg,
                        tr,
                        Params {
                            flags: p.flags | CLASSIFY_OLD,
                            ..p
                        },
                    )?;
                    cmd.rung(rung);
                    push(&mut cmd, &k.produce, self.nwg, tr, p)?;
                    cmd.raw_default(family);
                    push(&mut cmd, &k.consume_v, self.nwg, tr, p)?;
                }
                Row::PreWriterAfterBarrier => {
                    push(
                        &mut cmd,
                        &k.read_v,
                        self.nwg,
                        tr,
                        Params {
                            flags: p.flags | CLASSIFY_OLD,
                            ..p
                        },
                    )?;
                    sys(&mut cmd);
                    push(&mut cmd, &k.indep, 16, tr, p)?;
                    cmd.rung(rung);
                    push(&mut cmd, &k.produce, self.nwg, tr, p)?;
                    cmd.raw_default(family);
                    push(&mut cmd, &k.consume_v, self.nwg, tr, p)?;
                }
                Row::PwMotif | Row::PwMotifPlantRaw | Row::PwMotifPlantEpoch => {
                    return Err(format!("{} is built by build_motif", row.name()));
                }
            }
        }
        cmd.wait();
        if slots.len() * KA_STRIDE > kernargs.len() {
            return Err("kernarg slots overflow".into());
        }
        Ok((cmd, slots))
    }

    fn write_kernargs(
        &mut self,
        kernargs: &mut KernargBuffer,
        slots: &[(usize, Option<u32>, Params)],
        rots: &[u32],
    ) {
        let epoch0 = self.epoch;
        let bytes = kernargs.as_mut_bytes();
        for (offset, trial, p) in slots {
            let mut p = *p;
            match trial {
                None => {}
                Some(u32::MAX) => p.epoch = epoch0.wrapping_sub(1),
                Some(t) => {
                    p.epoch = epoch0.wrapping_add(*t);
                    p.rot = rots[*t as usize];
                }
            }
            bytes[*offset..*offset + 64].copy_from_slice(&p.bytes());
        }
        self.epoch = epoch0.wrapping_add(self.per_ib).wrapping_add(1);
    }

    fn read_u32(buf: &mut KernargBuffer, count: usize) -> Vec<u32> {
        let bytes = buf.as_mut_bytes();
        // Device-local (BAR-mapped) memory: volatile word reads.
        (0..count)
            .map(|i| unsafe { std::ptr::read_volatile(bytes.as_ptr().add(4 * i).cast::<u32>()) })
            .collect()
    }

    fn mbase(&self, ntok: u32, groups: u32) -> MParams {
        let nblk = 2 * groups * ntok;
        let total = MCL + BLK * nblk + MCH;
        // ≤L1-sized regions: every reader workgroup reads the whole region (every WGP holds every
        // stale line); larger: one slice per workgroup.
        let cover = if (total as u64) * 4 <= (128 << 10) {
            total
        } else {
            total.div_ceil(4).div_ceil(self.nwg) * 4
        };
        MParams {
            data: self.motif_addr,
            result: self.result.address() as u64,
            keys: 0,
            nblk,
            ntok,
            groups,
            epoch: 0,
            rot: 0,
            rrot: 0,
            flags: 0,
            delay: 0,
            nrd: self.nwg,
            total,
            cover,
        }
    }

    /// The IB of one motif batch: zero the counter rows and the placement keys, re-init the hot
    /// region to `epoch0 - 1`, then `per_ib / MOTIF_REPS` chains (one System each) of
    /// `MOTIF_REPS` motifs of `row` with `x` as the disputed boundary.
    fn build_motif(
        &self,
        row: Row,
        x: Rung,
        ntok: u32,
        groups: u32,
        kernargs: &mut KernargBuffer,
    ) -> R<(Cmd, Vec<(usize, MRole, MArg)>)> {
        if self.per_ib % MOTIF_REPS != 0 {
            return Err(format!("--per-ib must be a multiple of {MOTIF_REPS}"));
        }
        let family = self.family;
        let mut cmd = Cmd::new(family);
        let k = &self.kernels;
        let base = kernargs.address() as usize;
        let mut slots: Vec<(usize, MRole, MArg)> = Vec::new();
        let mut push =
            |cmd: &mut Cmd, kernel: &Kernel, wgs: u32, wg: u32, role: MRole, a: MArg| -> R<()> {
                let offset = slots.len() * KA_STRIDE;
                slots.push((offset, role, a));
                cmd.dispatch_wg(kernel, wgs, wg, (base + offset) as *mut c_void)
            };
        let nrd = self.nwg;
        let nw = ntok * groups;
        cmd.rung(Rung::WaitSystem);
        let mut zero = self.base(self.per_ib * SLOTS as u32, 0, 0);
        zero.data = 0;
        push(&mut cmd, &k.zero, nrd, WG, MRole::Fixed, MArg::P(zero))?;
        let mut zero_keys = self.base(3 * nrd, 0, 0);
        zero_keys.data = 0;
        zero_keys.result = self.keys.address() as u64;
        push(&mut cmd, &k.zero, nrd, WG, MRole::Fixed, MArg::P(zero_keys))?;
        push(
            &mut cmd,
            &k.m_init,
            nrd,
            WG,
            MRole::Init,
            MArg::M(self.mbase(ntok, groups)),
        )?; // epoch0 - 1
        for chain in 0..self.per_ib / MOTIF_REPS {
            cmd.rung(Rung::WaitSystem);
            for r in 0..MOTIF_REPS {
                let t = chain * MOTIF_REPS + r;
                let mut p = self.mbase(ntok, groups);
                p.result = self.result.address() as u64 + (t as u64) * (SLOTS as u64) * 4;
                if t == 0 {
                    p.keys = self.keys.address() as u64;
                    p.flags |= M_RECORD;
                }
                let role = MRole::Motif(t);
                if r > 0 {
                    // The previous consumer read the canary words the next motif rewrites.
                    cmd.wait();
                }
                push(&mut cmd, &k.m_canary, nrd, WG, role, MArg::M(p))?;
                cmd.raw_default(family);
                let checked = MParams {
                    flags: p.flags | M_CLASSIFY,
                    delay: MOTIF_DELAY,
                    ..p
                };
                push(&mut cmd, &k.m_read, nrd, WG, role, MArg::M(checked))?;
                cmd.rung(x);
                if row == Row::PwMotifPlantRaw {
                    // Warm the lines the consumer will read, then remove the invalidate behind
                    // the downstream RAW but keep its wait.
                    push(&mut cmd, &k.m_read, nrd, WG, role, MArg::M(p))?;
                    cmd.wait();
                }
                let produce = MParams {
                    flags: if row == Row::PwMotifPlantEpoch {
                        p.flags | M_PLANT
                    } else {
                        p.flags
                    },
                    ..p
                };
                push(&mut cmd, &k.m_produce, nw, 32, role, MArg::M(produce))?;
                if row == Row::PwMotifPlantRaw {
                    cmd.rung(Rung::Wait);
                } else {
                    cmd.raw_default(family);
                }
                let consume = MParams {
                    flags: p.flags | M_CLASSIFY,
                    ..p
                };
                push(&mut cmd, &k.m_consume, nrd, WG, role, MArg::M(consume))?;
            }
        }
        cmd.wait();
        if slots.len() * KA_STRIDE > kernargs.len() {
            return Err("kernarg slots overflow".into());
        }
        Ok((cmd, slots))
    }

    fn write_kernargs_motif(
        &mut self,
        kernargs: &mut KernargBuffer,
        slots: &[(usize, MRole, MArg)],
        rots: &[u32],
        rrots: &[u32],
    ) {
        let epoch0 = self.epoch;
        let bytes = kernargs.as_mut_bytes();
        for (offset, role, arg) in slots {
            let raw: Vec<u8> = match *arg {
                MArg::P(p) => p.bytes().to_vec(),
                MArg::M(mut m) => {
                    match role {
                        MRole::Fixed => {}
                        MRole::Init => m.epoch = epoch0.wrapping_sub(1),
                        MRole::Motif(t) => {
                            m.epoch = epoch0.wrapping_add(*t);
                            m.rot = rots[*t as usize];
                            m.rrot = rrots[*t as usize];
                        }
                    }
                    m.bytes().to_vec()
                }
            };
            bytes[*offset..*offset + raw.len()].copy_from_slice(&raw);
        }
        self.epoch = epoch0.wrapping_add(self.per_ib).wrapping_add(1);
    }
}

fn run_cell(
    gpu: &mut Gpu,
    row: Row,
    rung: Rung,
    footprint: u64,
    layout: u32,
    trials: u64,
    rng: &mut u64,
) -> R<Cell> {
    let n = (footprint / 4) as u32;
    if n % (gpu.nwg * 8) != 0 {
        return Err(format!(
            "footprint {footprint} not a multiple of nwg*32 bytes"
        ));
    }
    // ≤L0/≤L1 footprints: every reader workgroup reads the whole buffer, so
    // every WGP holds every (stale) line; larger ones: one slice per group.
    let cover = if footprint <= (128 << 10) {
        n
    } else {
        n / gpu.nwg
    };
    let mut kernargs = gpu
        .host_pool
        .allocate_fine_grained_bytes((gpu.per_ib as usize * 8 + 4) * KA_STRIDE, 256)
        .map_err(err)?;
    let (cmd, slots) = gpu.build(row, rung, n, cover, layout, &mut kernargs)?;
    let ib = gpu.upload_ib(&cmd)?;
    let dwords = cmd.len_dwords();
    let mut cell = Cell::default();
    let started = Instant::now();
    while cell.trials < trials {
        let rots: Vec<u32> = (0..gpu.per_ib)
            .map(|_| {
                *rng ^= *rng << 13;
                *rng ^= *rng >> 7;
                *rng ^= *rng << 17;
                (*rng % gpu.nwg as u64) as u32
            })
            .collect();
        gpu.write_kernargs(&mut kernargs, &slots, &rots);
        gpu.submit(&ib, dwords)?;
        let counts = Gpu::read_u32(&mut gpu.result, gpu.per_ib as usize * SLOTS);
        for t in 0..gpu.per_ib as usize {
            let c = &counts[t * SLOTS..(t + 1) * SLOTS];
            for s in 0..SLOTS {
                cell.words[s] += c[s] as u64;
            }
            if c[CHECKED] == 0 {
                return Err(format!(
                    "{} {} trial {t}: nothing checked",
                    row.name(),
                    rung.name()
                ));
            }
            if row.stale_slots().iter().any(|&s| c[s] != 0) {
                cell.stale_trials += 1;
                cell.first_stale_trial.get_or_insert(cell.trials + t as u64);
            }
        }
        if layout == 0 {
            // Roles recorded on trial 0: reader (0, by group), producer (1, by
            // partition), consumer (2, by group). With a sliced cover, reader
            // and consumer group w touch exactly partition w; with the whole
            // buffer per group (≤L1 footprints) every group touches every
            // partition, so only the WGP spread is meaningful.
            let keys = Gpu::read_u32(&mut gpu.keys, 3 * gpu.nwg as usize);
            let g = gpu.nwg as usize;
            let role = |r: usize| &keys[r * g..(r + 1) * g];
            let (has_reader, has_consumer) = match row {
                Row::War => (true, false),
                Row::Waw => (false, true),
                _ => (true, true),
            };
            let mut pairs: Vec<(&'static str, usize, usize)> = Vec::new();
            if has_reader {
                pairs.push(("reader_producer", 0, 1));
            }
            if has_consumer {
                pairs.push(("producer_consumer", 1, 2));
            }
            if has_reader && has_consumer {
                pairs.push(("reader_consumer", 0, 2));
            }
            for (label, x, y) in pairs {
                if cover != n {
                    let same = (0..g).filter(|&w| role(x)[w] == role(y)[w]).count() as u64;
                    *cell
                        .placement
                        .entry(format!("{label}_same_wgp"))
                        .or_default() += same;
                    *cell
                        .placement
                        .entry(format!("{label}_cross_wgp"))
                        .or_default() += g as u64 - same;
                }
            }
            for (label, r, present) in [
                ("reader", 0, has_reader),
                ("producer", 1, true),
                ("consumer", 2, has_consumer),
            ] {
                if present {
                    let distinct: std::collections::BTreeSet<u32> =
                        role(r).iter().copied().collect();
                    let e = cell
                        .placement
                        .entry(format!("{label}_distinct_wgps_max"))
                        .or_default();
                    *e = (*e).max(distinct.len() as u64);
                }
            }
        }
        cell.trials += gpu.per_ib as u64;
        cell.ibs += 1;
    }
    cell.seconds = started.elapsed().as_secs_f64();
    Ok(cell)
}

/// One cell of a motif row: `trials` motifs, `per_ib` per IB.
fn run_motif_cell(
    gpu: &mut Gpu,
    row: Row,
    x: Rung,
    ntok: u32,
    groups: u32,
    trials: u64,
    rng: &mut u64,
) -> R<Cell> {
    let nrd = gpu.nwg as usize;
    let mut kernargs = gpu
        .host_pool
        .allocate_fine_grained_bytes((gpu.per_ib as usize * 8 + 4) * KA_STRIDE, 256)
        .map_err(err)?;
    let (cmd, slots) = gpu.build_motif(row, x, ntok, groups, &mut kernargs)?;
    let ib = gpu.upload_ib(&cmd)?;
    let dwords = cmd.len_dwords();
    let mut cell = Cell::default();
    let started = Instant::now();
    let mut next = || {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        *rng
    };
    while cell.trials < trials {
        let rots: Vec<u32> = (0..gpu.per_ib).map(|_| (next() >> 11) as u32).collect();
        let rrots: Vec<u32> = (0..gpu.per_ib)
            .map(|_| (next() % gpu.nwg as u64) as u32)
            .collect();
        gpu.write_kernargs_motif(&mut kernargs, &slots, &rots, &rrots);
        gpu.submit(&ib, dwords)?;
        let counts = Gpu::read_u32(&mut gpu.result, gpu.per_ib as usize * SLOTS);
        for t in 0..gpu.per_ib as usize {
            let c = &counts[t * SLOTS..(t + 1) * SLOTS];
            for s in 0..SLOTS {
                cell.words[s] += c[s] as u64;
            }
            if c[CHECKED] == 0 {
                return Err(format!(
                    "{} {} motif {t}: nothing checked",
                    row.name(),
                    x.name()
                ));
            }
            if c[CANARY_CHECKED] == 0 {
                return Err(format!(
                    "{} {} motif {t}: no canary coverage",
                    row.name(),
                    x.name()
                ));
            }
            if row.stale_slots().iter().any(|&s| c[s] != 0) {
                cell.stale_trials += 1;
                cell.first_stale_trial.get_or_insert(cell.trials + t as u64);
            }
        }
        // Placement recorded on motif 0 of the IB: 0 = no wave wrote the entry.
        let keys = Gpu::read_u32(&mut gpu.keys, 3 * nrd);
        let roles: Vec<std::collections::BTreeSet<u32>> = (0..3)
            .map(|r| {
                keys[r * nrd..(r + 1) * nrd]
                    .iter()
                    .copied()
                    .filter(|&k| k != 0)
                    .collect()
            })
            .collect();
        let mut bump = |key: String, v: u64| {
            let e = cell.placement.entry(key).or_default();
            *e = (*e).max(v);
        };
        for (r, label) in ["reader", "producer", "consumer"].iter().enumerate() {
            bump(format!("{label}_distinct_wgps_max"), roles[r].len() as u64);
        }
        for (a, b, label) in [
            (0, 1, "reader_producer"),
            (1, 2, "producer_consumer"),
            (0, 2, "reader_consumer"),
        ] {
            bump(
                format!("{label}_shared_wgps_max"),
                roles[a].intersection(&roles[b]).count() as u64,
            );
        }
        cell.trials += gpu.per_ib as u64;
        cell.ibs += 1;
    }
    cell.seconds = started.elapsed().as_secs_f64();
    Ok(cell)
}

fn soak(gpu: &mut Gpu, secs: u64) -> R<Value> {
    let mut report = serde_json::Map::new();
    let n = (1u32 << 20) / 4;
    let kernels: Vec<(&'static str, Kernel)> = gpu
        .kernels
        .all()
        .iter()
        .map(|(s, k)| (*s, (*k).clone()))
        .collect();
    for (name, kernel) in kernels {
        let mut kernargs = gpu
            .host_pool
            .allocate_fine_grained_bytes(64 * KA_STRIDE, 256)
            .map_err(err)?;
        let mut cmd = Cmd::new(gpu.family);
        cmd.rung(Rung::WaitSystem);
        let mut p = gpu.base(n, n / gpu.nwg, 0);
        if name == "g4_zero" {
            p.n = gpu.per_ib * SLOTS as u32;
        }
        let bytes = kernargs.as_mut_bytes();
        for i in 0..64 {
            let mut q = p;
            q.epoch = i as u32;
            bytes[i * KA_STRIDE..i * KA_STRIDE + 64].copy_from_slice(&q.bytes());
        }
        let base = kernargs.address() as usize;
        for i in 0..64 {
            cmd.dispatch(&kernel, gpu.nwg, (base + i * KA_STRIDE) as *mut c_void)?;
            cmd.rung(Rung::WaitInterNode);
        }
        let ib = gpu.upload_ib(&cmd)?;
        let started = Instant::now();
        let mut ibs = 0u64;
        while started.elapsed().as_secs() < secs {
            gpu.submit(&ib, cmd.len_dwords())?;
            ibs += 1;
        }
        eprintln!(
            "[g4] soak {name}: {ibs} IBs x 64 dispatches in {:.1}s",
            started.elapsed().as_secs_f64()
        );
        report.insert(
            name.into(),
            json!({"ibs": ibs, "dispatches": ibs * 64, "seconds": started.elapsed().as_secs_f64()}),
        );
    }
    Ok(Value::Object(report))
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("[g4] error: {e}");
            std::process::exit(2);
        }
    }
}

/// Sorted, de-duplicated rungs of a plan (the table's ladder).
fn plan_ladder(plan: &[(Row, Vec<Rung>)]) -> Vec<Rung> {
    let mut ladder: Vec<Rung> = plan.iter().flat_map(|(_, r)| r.iter().copied()).collect();
    ladder.sort();
    ladder.dedup();
    ladder
}

fn words_json(w: &[u64; SLOTS]) -> Value {
    json!({"old": w[OLD], "future": w[FUTURE], "first_writer": w[FIRSTV], "other": w[OTHER],
           "checked": w[CHECKED], "canary_bad": w[CANARY_BAD], "canary_checked": w[CANARY_CHECKED]})
}

fn motif_total_dwords(ntok: u32, groups: u32) -> u32 {
    MCL + BLK * 2 * groups * ntok + MCH
}

fn arch_family(arch: &str) -> R<Family> {
    match arch {
        "gfx1200" | "gfx1201" => Ok(Family::Gfx12),
        "gfx1100" | "gfx1101" | "gfx1102" | "gfx1150" | "gfx1151" => Ok(Family::Gfx11),
        other => Err(format!("unsupported arch {other}")),
    }
}

/// Checks shared by the dry plan and the real run: motif rows need gfx12 and the X pair that
/// differs only in the last GCR dword; every non-`none` rung emits packet dwords.
fn check_plan(args: &Args, family: Family) -> R<Value> {
    let x_pair = x_pair_check(family);
    if args.plan.iter().any(|(r, _)| r.is_motif()) {
        if family != Family::Gfx12 {
            return Err("the motif rows are gfx12 only".into());
        }
        if x_pair["only_last_dword_differs"] != json!(true) {
            return Err(format!(
                "wait_inter_node and wait_system differ in more than the last dword: {x_pair}"
            ));
        }
    }
    for (row, rungs) in &args.plan {
        for &rung in rungs {
            if rung != Rung::None && rung_dwords(family, rung).is_empty() {
                return Err(format!(
                    "{} {}: the rung emits no packet dwords",
                    row.name(),
                    rung.name()
                ));
            }
        }
        if row.is_motif() && args.per_ib % MOTIF_REPS != 0 {
            return Err(format!("--per-ib must be a multiple of {MOTIF_REPS}"));
        }
    }
    Ok(x_pair)
}

/// `--dry-plan`: validate the live stack, compile the code object and print the plan. No ROCr,
/// HIP or GPU initialisation.
fn dry_plan(args: &Args) -> R<()> {
    let family = arch_family(&args.arch)?;
    let kfd = kfd_uuid(&args.bus)?;
    if let Some(want) = &args.uuid {
        if kfd.as_deref() != Some(want.as_str()) {
            return Err(format!("uuid mismatch: KFD {kfd:?} expected {want}"));
        }
    }
    let stack = G4HostIdentity::read_live(&args.arch, &args.bus)?;
    let stack_checks = validate_stack(&stack, &args.arch, family, &kfd)?;
    let extra = stack_extra(&args.bus)?;
    let x_pair = check_plan(args, family)?;
    let (co, compile_info) = compile(&args.out, &args.arch)?;
    let mut rows = Vec::new();
    let mut dispatches = 0u64;
    for (row, rungs) in &args.plan {
        let cells = row_cells(args, *row);
        let quota = per_cell_quota(args, *row, cells.len());
        let fixed = if row.is_motif() { 3 } else { 2 };
        let per_ib = args.per_ib as u64 * row.dispatches_per_trial() as u64 + fixed;
        for &rung in rungs {
            let dw = rung_dwords(family, rung);
            let ibs = quota / args.per_ib as u64 * cells.len() as u64;
            dispatches += ibs * per_ib;
            rows.push(json!({
                "row": row.name(), "rung": rung.name(), "body": row.body(),
                "emits": rung.describe(family), "emits_dwords": hex_dwords(&dw), "dword_count": dw.len(),
                "trials_target": row_trials(args, *row), "cells": cells.len(),
                "trials_per_cell": quota, "ibs_at_full_budget": ibs, "dispatches_per_ib": per_ib,
                "stale_means": if row.is_plant() { "plant: stale is the required outcome" } else { "stale disqualifies the rung" },
            }));
        }
    }
    let doc = json!({
        "dry_plan": true, "arch": args.arch, "bus": args.bus, "kfd_unique_id": kfd,
        "data_class": args.data_class.name(), "per_ib": args.per_ib, "workgroups": args.nwg,
        "footprints_bytes": args.footprints, "motif_cells": MOTIF_CELLS.iter().map(|&(t, g)| json!({
            "tokens": t, "groups": g, "blocks": 2 * g * t, "hot_bytes": 136 * 2 * g * t,
            "total_bytes": 4 * motif_total_dwords(t, g)})).collect::<Vec<_>>(),
        "a8_scratch_bytes": A8_BYTES, "stack": stack, "stack_checks": stack_checks, "stack_extra": extra,
        "x_pair": x_pair, "compile": compile_info, "code_object_bytes": co.len(),
        "rows": rows, "dispatches_at_full_budget": dispatches,
    });
    let text = serde_json::to_vec_pretty(&doc).map_err(err)?;
    std::fs::write(args.out.join("dry-plan.json"), &text).map_err(err)?;
    println!("{}", String::from_utf8_lossy(&text));
    Ok(())
}

fn run() -> R<i32> {
    let mut args = parse_args()?;
    std::fs::create_dir_all(&args.out).map_err(err)?;
    if args.dry_plan {
        return dry_plan(&args).map(|()| 0);
    }
    let runtime = Runtime::initialize(load_symbols().map_err(err)?).map_err(err)?;
    let devices = runtime.gpu_devices().map_err(err)?;
    if devices.len() != 1 {
        return Err(format!(
            "expected exactly one visible GPU, found {}",
            devices.len()
        ));
    }
    let device: GpuDevice = runtime.select_gpu(GpuSelector::Ordinal(0)).map_err(err)?;
    let name = device.name().to_owned();
    let bus = device.pci_bus_id().to_string();
    let kfd = kfd_uuid(&bus)?;
    if args.sentinel {
        // The sentinel names its own device and rows: the recipe for the arch this process
        // sees, 2^14 trials, no soak, the product `hipMalloc` data class.
        if args.arch.is_empty() {
            args.arch = name.clone();
        }
        if args.bus.is_empty() {
            args.bus = bus.clone();
        }
        let items = railgun::g4_sentinel::recipe(&name)
            .ok_or_else(|| format!("no sentinel recipe for {name}"))?;
        args.plan = parse_plan(&railgun::g4_sentinel::plan_arg(items))?;
        args.trials = railgun::g4_sentinel::SENTINEL_TRIALS;
        args.plant_trials = railgun::g4_sentinel::SENTINEL_TRIALS;
        args.soak_secs = 0;
        args.data_class = DataClass::HipMalloc;
    }
    if name != args.arch || bus != args.bus {
        return Err(format!(
            "identity mismatch: device {name} {bus}, expected {} {}",
            args.arch, args.bus
        ));
    }
    if let Some(want) = &args.uuid {
        if kfd.as_deref() != Some(want.as_str()) {
            return Err(format!("uuid mismatch: KFD {kfd:?} expected {want}"));
        }
    }
    let cus = device.compute_unit_count().map_err(err)?;
    eprintln!(
        "[g4] asserted {name} {bus} {} cus={cus}",
        kfd.as_deref().unwrap_or("-")
    );
    let family = arch_family(&name)?;
    let stack = G4HostIdentity::read_live(&name, &bus)?;
    let stack_checks = validate_stack(&stack, &name, family, &kfd)?;
    let extra = stack_extra(&bus)?;
    let x_pair = check_plan(&args, family)?;
    let (co, compile_info) = if args.sentinel {
        prebuilt(&name)?
    } else {
        compile(&args.out, &name)?
    };
    let exe = Executable::load(&device, Arc::from(co.into_boxed_slice())).map_err(err)?;
    let kernel = |s: &str| exe.kernel(&format!("{s}.kd")).map_err(err);
    let kernels = Kernels {
        zero: kernel("g4_zero")?,
        init: kernel("g4_init")?,
        produce: kernel("g4_produce")?,
        read_v: kernel("g4_read_v")?,
        consume_v: kernel("g4_consume_v")?,
        read_s: kernel("g4_read_s")?,
        consume_s: kernel("g4_consume_s")?,
        indep: kernel("g4_indep")?,
        produce_plant: kernel("g4_produce_plant")?,
        m_init: kernel("g4_m_init")?,
        m_canary: kernel("g4_m_canary")?,
        m_read: kernel("g4_m_read")?,
        m_consume: kernel("g4_m_consume")?,
        m_produce: kernel("g4_m_produce")?,
    };
    let host_pool = KernargPool::discover(&device).map_err(err)?;
    let dev_pool = KernargPool::discover_device_local(&device).map_err(err)?;
    let max_fp = *args.footprints.iter().max().ok_or("no footprints")?;
    let motif_need = MOTIF_CELLS
        .iter()
        .map(|&(t, g)| motif_total_dwords(t, g) as u64 * 4)
        .max()
        .unwrap_or(0);
    if args.plan.iter().any(|(r, _)| r.is_motif()) && motif_need > max_fp {
        return Err(format!(
            "the data region ({max_fp} B) is smaller than the largest motif cell ({motif_need} B)"
        ));
    }
    // Transport buffers: always ROCr device-pool allocations, never the data.
    let aux = dev_pool
        .allocate_fine_grained_bytes(1 << 16, 4096)
        .map_err(err)?;
    let result = dev_pool
        .allocate_fine_grained_bytes(args.per_ib as usize * SLOTS * 4, 4096)
        .map_err(err)?;
    let keys = dev_pool
        .allocate_fine_grained_bytes(3 * args.nwg as usize * 4, 4096)
        .map_err(err)?;
    // The data operand, per class.
    let (data_addr, motif_addr, data_owner, hip_data, data_ranges, data_provenance) = match args
        .data_class
    {
        DataClass::RocrPool => {
            let data = dev_pool
                .allocate_fine_grained_bytes(max_fp as usize, 1 << 16)
                .map_err(err)?;
            let addr = data.address() as u64;
            let provenance = json!({
                "class": "rocr_pool",
                "api": "redline_rocr KernargPool::discover_device_local + allocate_fine_grained_bytes (HSA standard-flag allocation in the discovered GPU-agent pool, 64 KiB aligned)",
                "bytes": max_fp, "base": format!("{addr:#x}"),
                "note": "the historical probe's data class; not the HIP operand domain",
            });
            let ranges = vec![("data", addr, max_fp)];
            (addr, addr, Some(data), None, ranges, provenance)
        }
        DataClass::HipMalloc => {
            let h = HipData::allocate(&bus, max_fp as usize)?;
            let arena = h.arena.as_ptr() as u64;
            let a8 = h.a8.as_ptr() as u64;
            if args.plan.iter().any(|(r, _)| r.is_motif()) && motif_need > A8_BYTES as u64 {
                return Err(format!(
                        "A8 scratch ({A8_BYTES} B) is smaller than the largest motif cell ({motif_need} B)"
                    ));
            }
            let prov = h.provenance.clone();
            let ranges = vec![
                ("arena", arena, max_fp),
                ("a8_scratch", a8, A8_BYTES as u64),
            ];
            (arena, a8, None, Some(h), ranges, prov)
        }
    };
    let transport = [
        ("aux", aux.address() as u64, 1u64 << 16),
        (
            "result",
            result.address() as u64,
            (args.per_ib as usize * SLOTS * 4) as u64,
        ),
        (
            "keys",
            keys.address() as u64,
            (3 * args.nwg as usize * 4) as u64,
        ),
    ];
    for (dn, da, dl) in &data_ranges {
        for (tn, ta, tl) in &transport {
            if *da < ta + tl && *ta < da + dl {
                return Err(format!("data buffer {dn} overlaps transport buffer {tn}"));
            }
        }
    }
    let transport_json = json!({
        "kernargs_and_ib": "redline_rocr KernargPool::discover (host pool; kernargs fine-grained, IB executable)",
        "aux_result_keys": "redline_rocr KernargPool::discover_device_local, three separate allocations",
        "disjoint_from_data": true,
        "buffers": transport.iter().map(|(n, a, l)| json!({"name": n, "base": format!("{a:#x}"), "bytes": l})).collect::<Vec<_>>(),
    });
    let completion = CompletionSignal::new(&device).map_err(err)?;
    let queue_size = *device.queue_size_range().start();
    let queues = QueueSet::create(&device, 1, queue_size).map_err(err)?;
    let mut gpu = Gpu {
        family,
        queues,
        completion,
        host_pool,
        kernels,
        data_addr,
        motif_addr,
        _data_owner: data_owner,
        _hip: hip_data,
        aux,
        result,
        keys,
        nwg: args.nwg,
        per_ib: args.per_ib,
        epoch: 0x1000,
    };
    let soak_report = if args.soak_secs > 0 {
        soak(&mut gpu, args.soak_secs)?
    } else {
        Value::Null
    };
    // `/sys/module/amdgpu/version` is absent on in-tree kernels (then the module's
    // srcversion hash identifies the driver build); ROCm 7.x relocated `.info`
    // under `core/`.
    let first_file = |paths: &[&str], prefix: &str| {
        paths
            .iter()
            .find_map(|p| std::fs::read_to_string(p).ok())
            .map(|s| format!("{prefix}{}", s.trim()))
            .unwrap_or_default()
    };
    let driver = first_file(&["/sys/module/amdgpu/version"], "");
    let driver = if driver.is_empty() {
        first_file(&["/sys/module/amdgpu/srcversion"], "srcversion:")
    } else {
        driver
    };
    let rocm = first_file(
        &["/opt/rocm/.info/version", "/opt/rocm/core/.info/version"],
        "",
    );
    let kernel_release = std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .unwrap_or_default()
        .trim()
        .to_owned();
    let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .unwrap_or_default()
        .trim()
        .to_owned();
    let started_at = Command::new("date")
        .arg("-u")
        .arg("+%Y-%m-%dT%H:%M:%SZ")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_default();
    let identity = json!({
        "arch": name, "bus": bus, "kfd_unique_id": kfd, "compute_units": cus, "host": hostname,
        "amdgpu_module_version": driver, "rocm_version": rocm, "kernel": kernel_release,
        "rocr_visible_devices": std::env::var("ROCR_VISIBLE_DEVICES").ok(),
        "git_commit": std::env::var("G4_GIT_COMMIT").ok(), "started_at": started_at,
        // The live stack the attach compares (`railgun::g4::G4HostIdentity`):
        // loaded CP/MEC/MES/RLC firmware, PCI ids, queue-mode settings. Validated complete.
        "stack": stack, "stack_checks": stack_checks, "stack_extra": extra,
        "data_class": args.data_class.name(), "data_provenance": data_provenance,
        "transport": transport_json, "x_pair": x_pair,
        "plan": args.plan.iter().map(|(r, g)| json!({"row": r.name(), "rungs": g.iter().map(|x| x.name()).collect::<Vec<_>>()})).collect::<Vec<_>>(),
    });
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut rows_out = Vec::new();
    for (row, rungs) in &args.plan {
        let row = *row;
        let cell_specs = row_cells(&args, row);
        let per_cell = per_cell_quota(&args, row, cell_specs.len());
        let mut rungs_out = Vec::new();
        for &rung in rungs {
            let mut disqualified = false;
            let mut cells = Vec::new();
            let mut totals = Cell::default();
            for spec in &cell_specs {
                let quota = if disqualified && args.stop_on_stale {
                    args.diag_trials.min(per_cell)
                } else {
                    per_cell
                };
                let (cell, mut head) = match *spec {
                    CellSpec::Base { footprint, layout } => (
                        run_cell(&mut gpu, row, rung, footprint, layout, quota, &mut rng)?,
                        json!({
                            "footprint_bytes": footprint, "layout": if layout == 0 { "contig" } else { "il32" },
                            "reader_cover_dwords": if footprint <= (128 << 10) { footprint / 4 } else { footprint / 4 / args.nwg as u64 },
                        }),
                    ),
                    CellSpec::Motif { ntok, groups } => {
                        let total = motif_total_dwords(ntok, groups);
                        let whole = (total as u64) * 4 <= (128 << 10);
                        (
                            run_motif_cell(&mut gpu, row, rung, ntok, groups, quota, &mut rng)?,
                            json!({
                                "footprint_bytes": total as u64 * 4, "layout": "a8",
                                "reader_cover_dwords": if whole { total } else { total.div_ceil(4).div_ceil(args.nwg) * 4 },
                                "motif": {"tokens": ntok, "groups": groups, "blocks": 2 * groups * ntok,
                                          "hot_bytes": 136 * 2 * groups * ntok, "canary_lo_bytes": MCL * 4,
                                          "canary_hi_bytes": MCH * 4, "reps_per_chain": MOTIF_REPS,
                                          "reader_delay": MOTIF_DELAY},
                            }),
                        )
                    }
                };
                eprintln!(
                    "[g4] {} {} {} trials={} stale_trials={} old={} future={} first={} other={} checked={} canary_bad={} canary_checked={} {:.1}s",
                    row.name(), rung.name(), head["footprint_bytes"], cell.trials, cell.stale_trials, cell.words[OLD],
                    cell.words[FUTURE], cell.words[FIRSTV], cell.words[OTHER], cell.words[CHECKED],
                    cell.words[CANARY_BAD], cell.words[CANARY_CHECKED], cell.seconds
                );
                disqualified |= cell.stale_trials > 0;
                totals.trials += cell.trials;
                totals.stale_trials += cell.stale_trials;
                for s in 0..SLOTS {
                    totals.words[s] += cell.words[s];
                }
                totals.seconds += cell.seconds;
                let map = head.as_object_mut().expect("cell head is an object");
                map.insert("trials".into(), json!(cell.trials));
                map.insert("stale_trials".into(), json!(cell.stale_trials));
                map.insert("first_stale_trial".into(), json!(cell.first_stale_trial));
                map.insert("words".into(), words_json(&cell.words));
                map.insert("ibs".into(), json!(cell.ibs));
                map.insert("seconds".into(), json!(cell.seconds));
                map.insert("placement".into(), json!(cell.placement));
                cells.push(head);
            }
            // The exact packet dwords of the rung under test (normalized rung
            // bytes: no addresses), compared by the owned-lowering attach.
            let dwords = rung_dwords(family, rung);
            rungs_out.push(json!({
                "rung": rung.name(), "emits": rung.describe(family), "emits_dwords": hex_dwords(&dwords),
                "dword_count": dwords.len(),
                "trials": totals.trials,
                "stale_trials": totals.stale_trials, "stale": totals.stale_trials > 0,
                "words": words_json(&totals.words),
                "seconds": totals.seconds, "cells": cells,
            }));
            let snapshot =
                json!({"identity": identity, "partial_row": row.name(), "rungs": rungs_out});
            std::fs::write(
                args.out.join(format!("partial.{}.json", row.name())),
                serde_json::to_vec_pretty(&snapshot).map_err(err)?,
            )
            .map_err(err)?;
        }
        // Weakest safe rung: the first rung in ladder order that is clean and
        // every rung after it that was run is clean too.
        let clean: Vec<bool> = rungs_out
            .iter()
            .map(|r| !r["stale"].as_bool().unwrap_or(true))
            .collect();
        let weakest = (0..clean.len())
            .find(|&i| clean[i..].iter().all(|c| *c))
            .map(|i| rungs_out[i]["rung"].clone());
        let next_weaker_stale = weakest
            .as_ref()
            .and_then(|w| rungs_out.iter().position(|r| &r["rung"] == w))
            .map(|i| i > 0 && !clean[i - 1]);
        rows_out.push(json!({
            "row": row.name(), "body": row.body(), "weakest_safe_rung": weakest,
            "next_weaker_rung_shown_stale": next_weaker_stale, "rungs": rungs_out,
        }));
        let receipt = json!({
            "schema": "railgun.g4.receipt.v1", "identity": identity, "compile": compile_info,
            "trials_per_rung_target": row_trials(&args, row), "plant": row.is_plant(),
            "per_ib": args.per_ib, "workgroups": args.nwg,
            "footprints_bytes": if row.is_motif() {
                MOTIF_CELLS.iter().map(|&(t, g)| motif_total_dwords(t, g) as u64 * 4).collect::<Vec<_>>()
            } else {
                row_footprints(&args, row)
            },
            "row": rows_out.last().unwrap(),
        });
        let path = args
            .out
            .join(format!("receipt.{}.{}.json", name, row.name()));
        std::fs::write(&path, serde_json::to_vec_pretty(&receipt).map_err(err)?).map_err(err)?;
        eprintln!("[g4] wrote {}", path.display());
    }
    let table = json!({
        "schema": "railgun.g4.cache_table.v1", "identity": identity, "compile": compile_info, "soak": soak_report,
        "ladder": plan_ladder(&args.plan).iter().map(|r| json!({"rung": r.name(), "emits": r.describe(family)})).collect::<Vec<_>>(),
        "rows": rows_out.iter().map(|r| json!({"row": r["row"], "weakest_safe_rung": r["weakest_safe_rung"],
            "next_weaker_rung_shown_stale": r["next_weaker_rung_shown_stale"],
            "trials": r["rungs"].as_array().map(|a| a.iter().map(|x| json!({"rung": x["rung"], "trials": x["trials"], "stale_trials": x["stale_trials"]})).collect::<Vec<_>>())})).collect::<Vec<_>>(),
    });
    let mut f =
        std::fs::File::create(args.out.join(format!("cache-table.{name}.json"))).map_err(err)?;
    f.write_all(&serde_json::to_vec_pretty(&table).map_err(err)?)
        .map_err(err)?;
    if let Some(h) = gpu._hip.take() {
        h.release()?;
    }
    if args.sentinel {
        return finish_sentinel(&args, &name, &stack, &rows_out);
    }
    Ok(0)
}

/// The prebuilt code object for `arch` (no compiler at run time). It must be built from the
/// `g4_probe.hip` this binary embeds: the source digest is checked, so a stale object refuses.
fn prebuilt(arch: &str) -> R<(Vec<u8>, Value)> {
    let bytes: &[u8] = match arch {
        "gfx1100" => include_bytes!("g4_probe.gfx1100.co"),
        "gfx1201" => include_bytes!("g4_probe.gfx1201.co"),
        other => return Err(format!("no prebuilt probe object for {other}")),
    };
    let manifest: Value =
        serde_json::from_str(include_str!("g4_probe.prebuilt.json")).map_err(err)?;
    let src = sha256_hex(HIP_SOURCE.as_bytes());
    if manifest["source_sha256"].as_str() != Some(src.as_str()) {
        return Err("the prebuilt probe objects are older than g4_probe.hip".into());
    }
    let sha = sha256_hex(bytes);
    if manifest["objects"][arch]["sha256"].as_str() != Some(sha.as_str()) {
        return Err(format!(
            "prebuilt {arch} object does not match its manifest"
        ));
    }
    Ok((
        bytes.to_vec(),
        json!({"prebuilt": true, "source_sha256": src, "code_object_sha256": sha,
               "compiler": manifest["compiler"]}),
    ))
}

/// Judge the sentinel rows, write `sentinel.<arch>.json` and the veto memo, and return the
/// process exit code: 0 clean, 3 veto, 4 incomplete.
fn finish_sentinel(args: &Args, arch: &str, stack: &G4HostIdentity, rows_out: &[Value]) -> R<i32> {
    use railgun::g4_sentinel::{judge, observations, recipe, Outcome};
    use railgun::g4_veto::{self, Verdict, VetoMemo, VetoSource};
    let items = recipe(arch).ok_or_else(|| format!("no sentinel recipe for {arch}"))?;
    let mut observed = Vec::new();
    for r in rows_out {
        observed.extend(observations(&json!({ "row": r }))?);
    }
    let outcome = judge(items, &observed);
    let (label, reasons, verdict) = match &outcome {
        Outcome::Veto(w) => ("veto", w.clone(), Some(Verdict::Veto)),
        Outcome::Clean => ("clean", vec![], Some(Verdict::Clean)),
        Outcome::Incomplete(w) => ("incomplete", w.clone(), None),
    };
    let hash = g4_veto::stack_hash(stack);
    let mut memo_path = None;
    if let Some(verdict) = verdict {
        let home = hipfire_config::hipfire_home().map_err(err)?;
        let detail = match verdict {
            Verdict::Veto => format!("sentinel: {}", reasons[0]),
            Verdict::Clean => "sentinel: every row behaved".to_owned(),
        };
        let memo = VetoMemo::new(
            &stack.kfd_unique_id,
            &hash,
            g4_veto::ANY_PROGRAM,
            verdict,
            VetoSource::Sentinel,
            &detail,
        );
        memo_path = Some(g4_veto::record(&home, &memo)?.display().to_string());
    }
    let summary = json!({
        "schema": "railgun.g4.sentinel.v1", "arch": arch, "device_uid": stack.kfd_unique_id,
        "stack_hash": hash, "outcome": label, "reasons": reasons, "memo": memo_path,
        "trials": railgun::g4_sentinel::SENTINEL_TRIALS,
        "observed": observed.iter().map(|o| json!({"row": o.row, "rung": o.rung, "trials": o.trials, "stale_trials": o.stale_trials})).collect::<Vec<_>>(),
    });
    std::fs::write(
        args.out.join(format!("sentinel.{arch}.json")),
        serde_json::to_vec_pretty(&summary).map_err(err)?,
    )
    .map_err(err)?;
    eprintln!("[g4] sentinel {label}: {}", reasons.join("; "));
    Ok(match outcome {
        Outcome::Clean => 0,
        Outcome::Veto(_) => 3,
        Outcome::Incomplete(_) => 4,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_parses_rows_and_rungs_and_rejects_duplicates() {
        let p = parse_plan("raw_vmem:wait,wait_inter_node; pw_motif:none").unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].0, Row::RawVmem);
        assert_eq!(p[0].1, vec![Rung::Wait, Rung::WaitInterNode]);
        assert!(parse_plan("war:none;war:wait").is_err());
        assert!(parse_plan("war").is_err());
        assert!(parse_plan("nope:none").is_err());
        assert!(parse_plan("war:nope").is_err());
        assert!(parse_plan("").is_err());
    }

    #[test]
    fn motif_kernarg_layout_matches_the_hip_struct() {
        let m = MParams {
            data: 0x1111,
            result: 0x2222,
            keys: 0x3333,
            nblk: 1,
            ntok: 2,
            groups: 3,
            epoch: 4,
            rot: 5,
            rrot: 6,
            flags: 7,
            delay: 8,
            nrd: 9,
            total: 10,
            cover: 11,
        };
        let b = m.bytes();
        let dw = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        // g4_probe.hip `struct M`: 4 pointers (the 4th spare), then 12 u32.
        assert_eq!(b.len(), 80);
        assert_eq!(dw(24), 0);
        for (k, want) in (1..=11u32).enumerate() {
            assert_eq!(dw(32 + 4 * k), want, "u32 field {k}");
        }
        assert_eq!(dw(76), 0);
    }

    #[test]
    fn real_decode_a8_launch_is_the_first_motif_cell() {
        // ledger kernarg of ffn_situ_grouped_rotate_i8_gfx1201: total_slots 8, phys_n 1280.
        let (ntok, groups) = MOTIF_CELLS[0];
        assert_eq!((ntok, groups), (8, 1280 / 256));
        assert_eq!(2 * groups * ntok, 80);
        assert_eq!(136 * 2 * groups * ntok, 10880);
        assert_eq!(BLK, 34);
        // The A8 scratch holds the largest cell with its canaries and is sized as
        // `ScratchState::reserve_int8_mmq_down` sizes it.
        let need = MOTIF_CELLS
            .iter()
            .map(|&(t, g)| motif_total_dwords(t, g) as usize * 4)
            .max()
            .unwrap();
        assert!(A8_BYTES >= need && A8_BYTES == 10 * A8_N * 136);
        assert_eq!(motif_total_dwords(8, 5) % 4, 0);
        assert!(MOTIF_CELLS
            .iter()
            .all(|&(t, g)| motif_total_dwords(t, g) % 4 == 0));
    }

    #[test]
    fn gfx12_x_pair_differs_only_in_the_last_gcr_dword() {
        let x = x_pair_check(Family::Gfx12);
        assert_eq!(x["only_last_dword_differs"], json!(true), "{x}");
        let inter = rung_dwords(Family::Gfx12, Rung::WaitInterNode);
        let sys = rung_dwords(Family::Gfx12, Rung::WaitSystem);
        assert_eq!(inter.last(), Some(&0x10180));
        assert_eq!(sys.last(), Some(&0xc3b1));
        assert!(rung_dwords(Family::Gfx12, Rung::None).is_empty());
    }

    #[test]
    fn plant_rows_use_the_plant_budget_and_motif_rows_their_own_cells() {
        let mut a = Args {
            out: PathBuf::new(),
            arch: "gfx1201".into(),
            bus: String::new(),
            uuid: None,
            rows: vec![],
            rungs: vec![],
            trials: 1 << 20,
            per_ib: 64,
            soak_secs: 0,
            footprints: vec![16 << 10, 128 << 10, 1 << 20, 16 << 20],
            layouts: vec![0, 1],
            diag_trials: 16384,
            nwg: 128,
            stop_on_stale: true,
            plan: vec![],
            data_class: DataClass::HipMalloc,
            plant_trials: PLANT_TRIALS,
            dry_plan: false,
            sentinel: false,
        };
        assert_eq!(row_trials(&a, Row::RawVmem), 1 << 20);
        assert_eq!(row_trials(&a, Row::RawVmemPlantEpoch), PLANT_TRIALS);
        assert_eq!(row_cells(&a, Row::RawVmem).len(), 8);
        assert_eq!(row_cells(&a, Row::PwMotif).len(), MOTIF_CELLS.len());
        assert_eq!(per_cell_quota(&a, Row::RawVmem, 8), 131072);
        a.plant_trials = 100;
        assert_eq!(per_cell_quota(&a, Row::PwMotifPlantEpoch, 3), 64);

        // The sentinel pins raw_smem to the 16 KiB footprint (both layouts); other rows keep
        // the probe's footprints.
        a.sentinel = true;
        a.trials = railgun::g4_sentinel::SENTINEL_TRIALS;
        let smem = row_cells(&a, Row::RawSmem);
        assert_eq!(smem.len(), 2);
        assert!(smem
            .iter()
            .all(|c| matches!(c, CellSpec::Base { footprint, .. } if *footprint == 16 << 10)));
        assert_eq!(row_cells(&a, Row::RawVmem).len(), 8);
        assert_eq!(per_cell_quota(&a, Row::RawSmem, smem.len()), 8192);
        a.sentinel = false;
        assert_eq!(row_cells(&a, Row::RawSmem).len(), 8);
    }

    #[test]
    fn stack_validation_refuses_blank_and_absent_fields() {
        let mut s = G4HostIdentity {
            arch: "gfx1201".into(),
            kfd_unique_id: "GPU-1".into(),
            bus: "0000:03:00.0".into(),
            pci_device: "0x7551".into(),
            pci_revision: "0xc0".into(),
            pci_subsystem_device: "0x5413".into(),
            kernel: "7.0.0".into(),
            amdgpu_module_version: "srcversion:AB".into(),
            rocm_version: "10.1.0".into(),
            ..Default::default()
        };
        for n in FW_NAMES {
            s.firmware.insert(n.into(), "0x1".into());
        }
        for n in PARAM_NAMES {
            s.amdgpu_params.insert(n.into(), "0".into());
        }
        for n in ENV_NAMES {
            s.queue_env.insert(n.into(), "unset".into());
        }
        let kfd = Some("GPU-1".to_owned());
        assert!(validate_stack(&s, "gfx1201", Family::Gfx12, &kfd).is_ok());
        let mut t = s.clone();
        t.rocm_version.clear();
        assert!(validate_stack(&t, "gfx1201", Family::Gfx12, &kfd).is_err());
        let mut t = s.clone();
        t.firmware.insert("pfp".into(), "absent".into());
        assert!(validate_stack(&t, "gfx1201", Family::Gfx12, &kfd).is_err());
        let mut t = s.clone();
        t.amdgpu_params.insert("mes".into(), "absent".into());
        assert!(validate_stack(&t, "gfx1201", Family::Gfx12, &kfd).is_err());
        let mut t = s.clone();
        t.queue_env.remove("HSA_CU_MASK");
        assert!(validate_stack(&t, "gfx1201", Family::Gfx12, &kfd).is_err());
        assert!(validate_stack(&s, "gfx1201", Family::Gfx12, &Some("GPU-2".into())).is_err());
        assert!(validate_stack(&s, "gfx1201", Family::Gfx12, &None).is_err());
        // A field absent on this arch's driver is recorded as absent only when its sysfs file
        // does not exist; `none` has no files.
        let none = Path::new("/nonexistent-sysfs-root");
        let mut t = s.clone();
        t.firmware.insert("mec2".into(), "absent".into());
        let ok = validate_stack_in(&t, "gfx1201", Family::Gfx12, &kfd, none).unwrap();
        assert_eq!(ok["inapplicable"].as_array().unwrap().len(), 1);
        // gfx1100: mec2 firmware and the `mes` param absent are both recorded as absent.
        let mut x = t.clone();
        x.arch = "gfx1100".into();
        let ok = validate_stack_in(&x, "gfx1100", Family::Gfx11, &kfd, none).unwrap();
        assert_eq!(ok["inapplicable"].as_array().unwrap().len(), 1);
        x.amdgpu_params.insert("mes".into(), "absent".into());
        let ok = validate_stack_in(&x, "gfx1100", Family::Gfx11, &kfd, none).unwrap();
        assert_eq!(ok["inapplicable"].as_array().unwrap().len(), 2);
        // Not a wildcard: other absent fields still refuse on gfx1100, and `mes` stays required
        // on gfx1201.
        let mut y = x.clone();
        y.firmware.insert("mec".into(), "absent".into());
        assert!(validate_stack_in(&y, "gfx1100", Family::Gfx11, &kfd, none).is_err());
        let mut y = x.clone();
        y.amdgpu_params
            .insert("sched_policy".into(), "absent".into());
        assert!(validate_stack_in(&y, "gfx1100", Family::Gfx11, &kfd, none).is_err());
        let mut y = t.clone();
        y.amdgpu_params.insert("mes".into(), "absent".into());
        assert!(validate_stack_in(&y, "gfx1201", Family::Gfx12, &kfd, none).is_err());
        // A present-but-garbled mec2 is validated, not exempted.
        let mut y = x.clone();
        y.firmware.insert("mec2".into(), "garbage".into());
        assert!(validate_stack_in(&y, "gfx1100", Family::Gfx11, &kfd, none).is_err());
    }
}
