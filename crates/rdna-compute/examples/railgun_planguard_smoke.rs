// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// One-card hardware check of the owned-lowering plan guard (lab only; run
// through the fabric on ONE gfx1201 or exact gfx1100 card):
//
//   cargo run --release --features lab -p rdna-compute \
//     --example railgun_planguard_smoke -- OUT.json
//
// One PeaceMaker-emitted kernel per arch (`out[lane] = in[lane] + 1`, one
// wave32 workgroup, certified by `railgun-cert`, registered through
// `Gpu::railgun_register_pinned_object`) is authored into a chain
// `X -> Y -> Z -> OUT` (two RAW boundaries; `OUT == X + 3` only when both
// boundaries hold) and into a `X -> Y; Y -> Z; U -> V` program (a RAW
// boundary before node 1, none before the independent node 2).
//
// Positive: the planner-derived plan (both row policies) lowers and its
// blocking owned submit is bitwise equal to the eager launches of the same
// registered object and to the host value.
// Negative, each refused by `Gpu::lower_railgun_window` BEFORE any queue
// exists (so nothing can be submitted) with the plan guard's message:
//   * the down->blend shape of `e8d9508e60`: the dependent boundary replaced
//     by `{wait_idle: false, acquire: None}` with no edges;
//   * a boundary below the arch table row (`wait_idle` without the acquire);
//   * the boundaries of the independent-node program in swapped order.
// Control: a STRONGER plan (every boundary WaitIdle + System) lowers and
// runs equal.
//
// Exit 0 only when every assertion held.

use std::sync::Arc;

use peacemaker_isa::insn::{Instruction, MemoryClass};
use peacemaker_isa::reg::{Kind, Live, RegRef};
use peacemaker_isa::{native, Arch, Builder, Emitted, KernargLayout, KernelSpec, RegPlan};
use railgun::kernel::{author, KernelProgram, LaunchRecord, NodeFacts};
use railgun::plan::{plan, Boundary, CacheTable, Pm4Plan, RowPolicy, Rung, Visibility};
use railgun::window::{submit_queue_nowait, NodeImage};
use railgun::Binding;
use serde_json::{json, Value};

const SYMBOL: &str = "planguard_inc";
const KERNARG_BYTES: u32 = 16;
const LANES: usize = 32;
const WORDS_BYTES: usize = LANES * 4;
const POISON: u32 = 0xA5A5_A5A5;

fn s(n: u8) -> RegRef {
    RegRef {
        kind: Kind::S,
        base: n,
        len: 1,
    }
}
fn v(n: u8) -> RegRef {
    RegRef {
        kind: Kind::V,
        base: n,
        len: 1,
    }
}
fn sp(n: u8) -> RegRef {
    RegRef {
        kind: Kind::S,
        base: n,
        len: 2,
    }
}

fn spec(arch: Arch) -> KernelSpec {
    KernelSpec {
        kernel_id: "railgun_planguard".into(),
        variant: "inc".into(),
        arch,
        symbol: SYMBOL.into(),
        kernargs: KernargLayout::new(KERNARG_BYTES)
            .pointer_access("input", 0, peacemaker_isa::plan::Access::ReadOnly)
            .pointer_access("output", 8, peacemaker_isa::plan::Access::WriteOnly),
        user_sgpr_count: 2,
        system_sgpr_workgroup_id_y: false,
        workgroup_size: 32,
        group_segment_fixed_size: 0,
        wave32: true,
        cu_mode: false,
    }
}

/// `output[lane] = input[lane] + 1`; kernarg: `input` at 0, `output` at 8.
fn emit(arch: Arch) -> Result<Emitted, String> {
    let mut regs = RegPlan::new(64, 48)?;
    for (name, base, len) in [("kernarg", 0u8, 2u8), ("input", 4, 2), ("output", 6, 2)] {
        regs.add_range(name, Kind::S, base, len, Live::Whole)?;
    }
    for (name, base) in [("lane", 0u8), ("addr", 1), ("value", 2)] {
        regs.add_range(name, Kind::V, base, 1, Live::Whole)?;
    }
    let mut b = Builder::new(spec(arch), regs);
    b.push(
        Instruction::new(
            "s_load_b128 s[4:7], s[0:1], 0x0",
            vec![sp(4), sp(6)],
            vec![sp(0)],
        )
        .memory(MemoryClass::SmemLoad),
    )?;
    b.push(Instruction::new(
        "v_lshlrev_b32_e32 v1, 2, v0",
        vec![v(1)],
        vec![v(0)],
    ))?;
    b.wait_all()?;
    b.push(
        Instruction::new(
            "global_load_b32 v2, v1, s[4:5]",
            vec![v(2)],
            vec![v(1), sp(4)],
        )
        .memory(MemoryClass::VmemLoad),
    )?;
    b.wait_all()?;
    b.push(Instruction::new(
        "v_add_nc_u32_e32 v2, 1, v2",
        vec![v(2)],
        vec![v(2)],
    ))?;
    b.push(
        Instruction::new(
            "global_store_b32 v1, v2, s[6:7]",
            vec![],
            vec![v(1), v(2), sp(6)],
        )
        .memory(MemoryClass::VmemStore),
    )?;
    b.wait_all()?;
    b.control(Instruction::new("s_endpgm", vec![], vec![]))?;
    b.finish()
}

struct Built {
    elf: Vec<u8>,
    sha: String,
    receipt_json: Vec<u8>,
}

fn build_object(arch: Arch) -> Result<Built, String> {
    let emitted = emit(arch).map_err(|e| format!("emit: {e}"))?;
    let elf = native::assemble(&emitted.s_text, arch).map_err(|e| format!("assemble: {e}"))?;
    let sha = railgun_corpus::sha256_hex(&elf);
    let receipt = railgun_cert::certify(&elf, None).map_err(|e| format!("certify: {e}"))?;
    let receipt_json = serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?;
    Ok(Built {
        elf,
        sha,
        receipt_json,
    })
}

fn module_name(arch: Arch) -> Result<&'static str, String> {
    match arch {
        Arch::Gfx1201 => Ok("railgun_planguard_gfx1201"),
        Arch::Gfx1100 => Ok("railgun_planguard_gfx1100"),
        other => Err(format!("unsupported arch {}", other.name())),
    }
}

fn kernarg(input: u64, output: u64) -> Vec<u8> {
    let mut ka = vec![0u8; KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&input.to_le_bytes());
    ka[8..16].copy_from_slice(&output.to_le_bytes());
    ka
}

struct Bufs {
    /// X, Y, Z, OUT, U, V.
    d: Vec<hip_bridge::DeviceBuffer>,
}

const X: usize = 0;
const Y: usize = 1;
const Z: usize = 2;
const OUT: usize = 3;
const U: usize = 4;
const V: usize = 5;

fn ptr(b: &Bufs, i: usize) -> u64 {
    b.d[i].as_ptr() as u64
}

fn record(gpu: &rdna_compute::Gpu, facts: &Arc<NodeFacts>, ka: Vec<u8>) -> LaunchRecord {
    let mut allocations = Vec::new();
    for off in facts.facts.pointer_offsets() {
        let at = off as usize;
        let addr = u64::from_le_bytes(ka[at..at + 8].try_into().unwrap());
        let binding: Result<Binding, String> = gpu.railgun_probe_allocation(addr);
        allocations.push((off, binding));
    }
    LaunchRecord {
        symbol: SYMBOL.to_owned(),
        grid: [1, 1, 1],
        block: [32, 1, 1],
        dynamic_lds: 0,
        kernarg: ka,
        declared: Vec::new(),
        facts: Ok(Arc::clone(facts)),
        allocations,
    }
}

/// `(input, output)` buffer indices of each node, in program order.
type Edges = Vec<(usize, usize)>;

fn author_program(
    gpu: &rdna_compute::Gpu,
    facts: &Arc<NodeFacts>,
    b: &Bufs,
    edges: &Edges,
) -> KernelProgram {
    let records: Vec<LaunchRecord> = edges
        .iter()
        .map(|&(i, o)| record(gpu, facts, kernarg(ptr(b, i), ptr(b, o))))
        .collect();
    author(&gpu.arch, &records)
}

fn images(program: &KernelProgram) -> Result<(Vec<Vec<u8>>, Vec<[u32; 3]>), String> {
    let words = program.authored_words();
    let mut images = Vec::new();
    let mut grids = Vec::new();
    for (i, n) in program.nodes.iter().enumerate() {
        if !n.lowering.is_pm4() {
            return Err(format!("node {i} is not PM4: {:?}", n.lowering));
        }
        let seg = n.segment_bytes.ok_or("no certified kernarg segment")? as usize;
        images.push(program.kernarg_image(i, seg, &words)?);
        grids.push(n.grid);
    }
    Ok((images, grids))
}

fn htod_words(
    gpu: &rdna_compute::Gpu,
    d: &hip_bridge::DeviceBuffer,
    w: &[u32],
) -> Result<(), String> {
    let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    gpu.hip.memcpy_htod(d, &bytes).map_err(|e| e.to_string())
}

fn dtoh_words(gpu: &rdna_compute::Gpu, d: &hip_bridge::DeviceBuffer) -> Result<Vec<u32>, String> {
    let mut bytes = vec![0u8; WORDS_BYTES];
    gpu.hip
        .memcpy_dtoh(&mut bytes, d)
        .map_err(|e| e.to_string())?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn reset(gpu: &rdna_compute::Gpu, b: &Bufs, input: &[u32]) -> Result<(), String> {
    for i in [Y, Z, OUT, U, V] {
        htod_words(gpu, &b.d[i], &[POISON; LANES])?;
    }
    htod_words(gpu, &b.d[X], input)?;
    // U is the independent node's input: give it its own values.
    let u: Vec<u32> = (0..LANES as u32).map(|i| 0x1000 + i).collect();
    htod_words(gpu, &b.d[U], &u)?;
    gpu.hip.device_synchronize().map_err(|e| e.to_string())
}

fn eager(
    gpu: &rdna_compute::Gpu,
    b: &Bufs,
    edges: &Edges,
    input: &[u32],
) -> Result<Vec<Vec<u32>>, String> {
    reset(gpu, b, input)?;
    for &(i, o) in edges {
        let mut ka = kernarg(ptr(b, i), ptr(b, o));
        gpu.launch_kernel_blob(SYMBOL, [1, 1, 1], [32, 1, 1], 0, &mut ka)
            .map_err(|e| format!("eager launch: {e}"))?;
        gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    }
    (0..b.d.len()).map(|i| dtoh_words(gpu, &b.d[i])).collect()
}

fn owned(
    gpu: &rdna_compute::Gpu,
    ctx: &mut rdna_compute::railgun_window::RailgunLoweringContext,
    b: &Bufs,
    program: &KernelProgram,
    pm4: &Pm4Plan,
    input: &[u32],
) -> Result<Vec<Vec<u32>>, String> {
    let (images, grids) = images(program)?;
    let mut queue = gpu.lower_railgun_window(ctx, program, pm4)?;
    reset(gpu, b, input)?;
    let nodes: Vec<NodeImage<'_>> = images
        .iter()
        .zip(&grids)
        .map(|(k, g)| NodeImage {
            kernarg: k,
            grid: *g,
        })
        .collect();
    let completion = submit_queue_nowait(&mut queue, &nodes, &[])
        .map_err(|f| format!("submit: {} ({:?})", f.message, f.quiescence))?;
    completion
        .wait()
        .map_err(|f| format!("completion: {} ({:?})", f.message, f.quiescence))?;
    (0..b.d.len()).map(|i| dtoh_words(gpu, &b.d[i])).collect()
}

fn drop_boundary(p: &mut Pm4Plan) {
    p.boundaries[1] = Boundary {
        visibility: Visibility {
            wait_idle: false,
            acquire: Rung::None,
            pre_writer: false,
        },
        edges: Vec::new(),
        split: false,
    };
}

fn weaker_row(p: &mut Pm4Plan) {
    p.boundaries[1].visibility = Visibility {
        wait_idle: true,
        acquire: Rung::None,
        pre_writer: false,
    };
}

fn stronger(p: &mut Pm4Plan) {
    for b in p.boundaries.iter_mut().skip(1) {
        b.visibility = Visibility {
            wait_idle: true,
            acquire: Rung::System,
            pre_writer: false,
        };
    }
}

/// A plan that must be refused: `Ok(message)` with the guard's refusal, or
/// `Err` when the lowering accepted it.
fn refused(
    gpu: &rdna_compute::Gpu,
    ctx: &mut rdna_compute::railgun_window::RailgunLoweringContext,
    program: &KernelProgram,
    pm4: &Pm4Plan,
) -> Result<String, String> {
    match gpu.lower_railgun_window(ctx, program, pm4) {
        Ok(_) => Err("the weakened plan LOWERED (no queue should exist)".into()),
        Err(message) if message.contains("plan guard") => Ok(message),
        Err(message) => Err(format!("refused, but not by the plan guard: {message}")),
    }
}

fn run(out: &str) -> Result<bool, String> {
    let mut gpu = rdna_compute::Gpu::init().map_err(|e| format!("gpu init: {e}"))?;
    let arch = match gpu.arch.as_str() {
        "gfx1201" => Arch::Gfx1201,
        "gfx1100" => Arch::Gfx1100,
        other => {
            return Err(format!(
                "device is {other}; this check runs on gfx1201/gfx1100"
            ))
        }
    };
    let built = build_object(arch)?;
    let facts = gpu
        .railgun_register_pinned_object(
            module_name(arch)?,
            Arc::from(built.elf.as_slice()),
            &built.sha,
            &built.receipt_json,
            &[SYMBOL],
        )?
        .remove(0);
    let table = CacheTable::for_arch(&gpu.arch).ok_or("no cache table")?;
    let mut ctx = gpu.railgun_lowering_context()?;
    let bufs = Bufs {
        d: (0..6)
            .map(|_| gpu.hip.malloc(WORDS_BYTES).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?,
    };
    let input: Vec<u32> = (0..LANES as u32)
        .map(|i| 0x00C0_FFEE ^ (i * 0x9E37))
        .collect();
    let mut checks = Vec::new();
    let mut ok = true;
    let mut note = |name: &str, pass: bool, detail: Value| {
        ok &= pass;
        println!("{} {name}", if pass { "PASS" } else { "FAIL" });
        checks.push(json!({"check": name, "pass": pass, "detail": detail}));
    };

    // Programs.
    let chain: Edges = vec![(X, Y), (Y, Z), (Z, OUT)];
    let spread: Edges = vec![(X, Y), (Y, Z), (U, V)];
    let chain_program = author_program(&gpu, &facts, &bufs, &chain);
    let spread_program = author_program(&gpu, &facts, &bufs, &spread);

    // Positive: planner-derived plans, both policies, bitwise equal to eager.
    let eager_chain = eager(&gpu, &bufs, &chain, &input)?;
    let host_out: Vec<u32> = input.iter().map(|x| x + 3).collect();
    note(
        "eager chain equals the host value (X + 3)",
        eager_chain[OUT] == host_out,
        json!({"out_head": &eager_chain[OUT][..4], "want_head": &host_out[..4]}),
    );
    for policy in [RowPolicy::TierD, RowPolicy::UnreceiptedSystem] {
        let pm4 = plan(&chain_program, &table, policy);
        let got = owned(&gpu, &mut ctx, &bufs, &chain_program, &pm4, &input);
        note(
            &format!("planner-derived chain plan {policy:?} lowers and equals eager bitwise"),
            matches!(&got, Ok(g) if *g == eager_chain),
            json!({"error": got.err()}),
        );
    }
    let eager_spread = eager(&gpu, &bufs, &spread, &input)?;
    {
        let pm4 = plan(&spread_program, &table, RowPolicy::UnreceiptedSystem);
        let got = owned(&gpu, &mut ctx, &bufs, &spread_program, &pm4, &input);
        note(
            "planner-derived independent-node plan equals eager bitwise",
            matches!(&got, Ok(g) if *g == eager_spread),
            json!({"error": got.err()}),
        );
    }

    // Stronger plan: legal and equal.
    {
        let mut pm4 = plan(&chain_program, &table, RowPolicy::TierD);
        stronger(&mut pm4);
        let got = owned(&gpu, &mut ctx, &bufs, &chain_program, &pm4, &input);
        note(
            "a stronger plan (every boundary WaitIdle + System) lowers and equals eager",
            matches!(&got, Ok(g) if *g == eager_chain),
            json!({"error": got.err()}),
        );
    }

    // Negatives: refused by the guard, before any queue exists.
    let negatives: [(&str, &KernelProgram, fn(&mut Pm4Plan)); 2] = [
        (
            "dropped dependent boundary (e8d9508e60 variant 2)",
            &chain_program,
            drop_boundary,
        ),
        ("boundary below the table row", &chain_program, weaker_row),
    ];
    for (name, program, edit) in negatives {
        let mut pm4 = plan(program, &table, RowPolicy::UnreceiptedSystem);
        edit(&mut pm4);
        let r = refused(&gpu, &mut ctx, program, &pm4);
        note(
            &format!("refused before submit: {name}"),
            r.is_ok(),
            json!({"message": r.as_ref().ok(), "error": r.as_ref().err()}),
        );
    }
    {
        let mut pm4 = plan(&spread_program, &table, RowPolicy::UnreceiptedSystem);
        pm4.boundaries.swap(1, 2);
        let r = refused(&gpu, &mut ctx, &spread_program, &pm4);
        note(
            "refused before submit: boundaries in swapped order",
            r.is_ok(),
            json!({"message": r.as_ref().ok(), "error": r.as_ref().err()}),
        );
    }
    // The device is untouched by the refusals: a planner-derived plan still runs.
    {
        let pm4 = plan(&chain_program, &table, RowPolicy::UnreceiptedSystem);
        let got = owned(&gpu, &mut ctx, &bufs, &chain_program, &pm4, &input);
        note(
            "after the refusals a planner-derived plan still equals eager",
            matches!(&got, Ok(g) if *g == eager_chain),
            json!({"error": got.err()}),
        );
    }

    let report = json!({
        "arch": gpu.arch,
        "object_sha256": built.sha,
        "all_passed": ok,
        "checks": checks,
    });
    std::fs::write(
        out,
        serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{out}: {e}"))?;
    Ok(ok)
}

fn main() -> std::process::ExitCode {
    let Some(out) = std::env::args().nth(1) else {
        eprintln!("usage: railgun_planguard_smoke OUT.json");
        return std::process::ExitCode::from(2);
    };
    match run(&out) {
        Ok(true) => std::process::ExitCode::SUCCESS,
        Ok(false) => std::process::ExitCode::FAILURE,
        Err(e) => {
            eprintln!("railgun_planguard_smoke: {e}");
            std::process::ExitCode::from(3)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_emits_assembles_certifies_and_authors_pm4_on_both_arches() {
        for (arch, name) in [(Arch::Gfx1201, "gfx1201"), (Arch::Gfx1100, "gfx1100")] {
            let built = build_object(arch).unwrap_or_else(|e| panic!("{name}: {e}"));
            let pinned = railgun_corpus::PinnedReceipt::admit(
                module_name(arch).unwrap(),
                name,
                &built.elf,
                &built.sha,
                &built.receipt_json,
            )
            .unwrap_or_else(|e| panic!("{name}: admit: {e}"));
            let facts = Arc::new(
                NodeFacts::from_pinned(&pinned, SYMBOL)
                    .unwrap_or_else(|e| panic!("{name}: facts: {e}")),
            );
            let allocations = facts
                .facts
                .pointer_offsets()
                .into_iter()
                .map(|off| {
                    (
                        off,
                        Ok(Binding {
                            base: 0x7000_0000 + u64::from(off) * 0x10000,
                            bytes: 0x1000,
                        }),
                    )
                })
                .collect();
            let ka = kernarg(0x7000_0000, 0x7000_0000 + 8 * 0x10000);
            let program = author(
                name,
                &[LaunchRecord {
                    symbol: SYMBOL.to_owned(),
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    dynamic_lds: 0,
                    kernarg: ka,
                    declared: Vec::new(),
                    facts: Ok(facts),
                    allocations,
                }],
            );
            assert!(
                program.nodes[0].lowering.is_pm4(),
                "{name}: {:?}",
                program.nodes[0].lowering
            );
        }
    }
}
