// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! qwen4_kld — KLD reference builder and candidate scorer for Qwen4
//! (Qwen3.8 Flash-Next), on the saddle-quant HFKLDR v3 / HFKSEQ v2 formats.
//!
//! `ref` and `eval` run the production `Qwen4Bundle::forward_chunk` (all-row
//! logits, per-chunk `reset`) so an engine teacher and the candidate share one
//! route and differ only in weights.
//!
//! Engine references measure only differences between the supplied artifacts;
//! use the external source teacher to measure shared expert quantization error.
//! The source-precision teacher is the BF16 checkpoint itself, run by
//! `reference_oracle/kld_teacher.py` over a template reference's tokens;
//! `import` turns its logits into a reference with the same top-k, NLL and
//! plausibility gate as `ref`.
//!
//! Usage:
//!   qwen4_kld ref    --model TEACHER.hfq --slice TEXT --output REF.kldref \
//!                    [--n-ctx 512] [--top-k 256] [--max-chunks N]
//!   qwen4_kld import --logits TEACHER.logits --ref TEMPLATE.kldref \
//!                    --teacher ID_FILE --output REF.kldref [--top-k 256]
//!   qwen4_kld eval   --model CANDIDATE.hfq --ref REF.kldref --output OUT.kldseq \
//!                    [--max-chunks N] [--decode | --append-rows R[,R...] | --tail-split K]
//!                    [--score-tail K] [--ple-hot BYTES]
//!   qwen4_kld s11ref --model CANDIDATE.hfq --ref REF.s11ref \
//!                    --corpus CORPUS.json --output OUT.npy [--decode] [--ple-hot BYTES] \
//!                    [--sequence-range START:END]
//!   qwen4_kld speed --model MODEL.hfq --prompt-file PROMPT.txt --output OUT.json \
//!                    [--product-prompt] [--decode-tokens 128] [--speed-warmup 8] [--reps 2]
//!   qwen4_kld chunklogits --model MODEL.hfq --prompts A.txt,B.txt[,..] --max-prompt N \
//!                    --schedules single,c512,h25,t25,.. --output DIR   (G3 chunk invariance)
//!   qwen4_kld g2 --model MODEL.hfq --prompts A.txt,.. --max-prompt N \
//!                    --schedules 25,63,65,513,521 --output DIR   (G2 snapshot/session roundtrip at
//!                    an Open GDN stream: restore and continue byte-exact vs uninterrupted)
//!   qwen4_kld pair --base BASE.npy --cand CAND.npy --corpus CORPUS.json --output OUT.json
//!   qwen4_kld restore --model MODEL.hfq --prompt-file REQUEST.json --output OUT.json
//!                    (I2 sampled restore twin: cold vs live-restored turn-2 logits and RNG draws)
//!   qwen4_kld hessian --model MODEL.hfq (--tokens IDS.u32 | --slice TEXT) --output DIR \
//!                    --layers 4,24,40-44 [--n-ctx 512] [--max-chunks N] \
//!                    [--hess-weights p2|unit|both|acts] [--hess-split all|even|odd] \
//!                    [--layers-per-pass N]
//!                    (routed-expert Hessian capture for GPTQ3 requantization, on the GPU inside
//!                    the production chunk forward; format and memory in
//!                    `hipfire_arch_qwen4::hessian_capture`; `--tokens` is a little-endian u32 id
//!                    file, windows are consecutive `--n-ctx` slices)
//! `pair` (S1 slow-link gate, CPU-only) reads two full-gate `s11ref --decode`
//! outputs (each with its OUT.npy.json receipt) over the same reference and
//! corpus: per-corpus-sequence mean KL first, then the paired
//! candidate-minus-base 95% t interval; pass when `lo <= 0`, else
//! `hi <= +0.010`. Every row and sequence is required; a partition, a partial
//! corpus or a different reference/corpus/config is refused, and OUT.json is
//! written either way. The decode `s11ref` receipt also records
//! `slowlink_prefix_routes`: the S1 route receipt of every unscored prefix
//! (`forward_chunk_final`), so a run states which prefixes took layer-major.
//! The cold-prefill route scores all-row logits (N x vocab) and never
//! exercises S1.
//! `--product-prompt` uses the product's cold, single-user answer-mode prompt
//! renderer (no system, tools or history). Speed receipts retain prompt ids,
//! full generated ids (including warmup), and the product's terminator ids.
//! `s11ref` writes F64 KL(ref || candidate), in the reference score-index order,
//! and OUT.npy.json with model/ref/corpus/binary SHA256. S11 refs contain no
//! prefix tokens: --corpus must be the exact corpus bound by the header SHA.
//! Every corpus sequence is one cold window, including unequal assistant
//! sequences; score_positions selects role-masked next-token rows. The estimator
//! is the same top-k plus exact F64 reference residual as fp8_refs.score_rows.
//! `--sequence-range START:END` (s11ref only; excludes `--smoke-seqs`) scores corpus
//! sequences START..END (zero-based, END exclusive) in one process and writes only
//! their canonical rows to OUT.npy, with an OUT.npy.json of schema
//! `hipfire.qwen4.s11ref_klrows.partition.v1` (full sha fields plus sequence_start/end,
//! total_sequences, full_rows, row_start/end, rows, route). A partition is never a
//! full-gate PASS; the caller must tile every sequence and aggregate the rows.
//! `--decode` scores the autoregressive route instead: each chunk prefills the
//! unscored prefix, then runs one `forward_token` per scored position.
//! `--append-rows R[,R...]` scores the agent-turn append route instead: each
//! chunk runs from a fresh state as consecutive all-row forwards of at most R
//! rows on the resident state (the last one shorter), so every scored row comes
//! from an append of at most R rows. One model load scores every R listed;
//! each R writes `OUT` with `.a<R>` before its extension.
//! `--tail-split K` prefills each chunk as exactly two forwards on a fresh
//! state, rows [0, W-K) then [W-K, W) for window length W (it excludes
//! `--decode` and `--append-rows`) and implies `--score-tail K`.
//! `--score-tail K` also reports mean KLD, top-1 and row count over only the
//! scored rows inside the last K rows of each window, as a printed `tail` line
//! and in `OUT.json`. The last window row has no target, so a window scored to
//! its end yields K-1 tail rows per chunk. Scored output is otherwise unchanged.
//! `--ple-hot BYTES` attaches the PLE hot-row store (`<model>.plehot` sidecar
//! and `<model>.plehotrows` pack), verified and with BYTES of the pack
//! prewarmed, before scoring, so the identity gate covers rows read from the
//! pack.
//! Model-running commands also accept `--hot-budget-mib N [--hotset SIDECAR]`
//! to freeze the same bound expert partition as `qwen4_wide_verify`. CPU mode
//! requires an armed D2 split; PCIe mode requires it unarmed. Passback, UMA,
//! disabled CPU experts and conflicting expert VRAM-layer pins fail closed.
//! Without these flags the existing loader is unchanged. `--decode` keeps the
//! production AR n=1 route, including D2 host slots, for every scored row.
//! `--untiered d2|pcie` is the shipped un-tiered pair instead (eval/s11ref with `--decode`,
//! or speed; no `--hot-budget-mib`/`--hotset`): no hot set and no tier lease, the loader's
//! placement unchanged (`HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS` unset or `auto` resolves the
//! product's automatic placement through `expert_residency::incumbent_auto_resident_layers`,
//! which also leaves this tool's own logits buffer free (`logit_rows` x vocab F32: ~1.9 GiB for a
//! 2048-row all-row eval chunk, which the product never holds); a fixed count is an optional
//! diagnostic override, set the same in both arms). The resolved placement is read back from the placed
//! weights and recorded as `host_placed_trunk_layers` + `placement_digest`; a pair is only
//! comparable when both digests are equal. The same code24 decode n10 route runs in both
//! arms, so the pair differs only in who multiplies the host-mapped experts. `d2` needs
//! `HIPFIRE_QWEN4_D2_DEFAULT=1` with `HIPFIRE_OFFLOAD_EXEC` UNSET (an
//! explicit `memory.offload_exec` always beats the force) and must arm every host-placed
//! trunk layer as an un-tiered owner: a whole-layer host aggregate, identity
//! `cpu-whole-split-v1/<bitmap>`, or a host-mapped expert-slab arena, identity
//! `cpu-slab-split-v1/<bitmap>` (both parts joined by `+` when a model has both). `pcie` needs
//! `HIPFIRE_OFFLOAD_EXEC=pcie` (explicit pcie forces the baseline) with the force unset and
//! must arm nothing. Each run writes `OUTPUT.d2.json` recording the force, the explicit
//! exec, the placement and the armed identity; a measurement without that receipt is not
//! part of the pair.
//! Reduce with `saddle-quant reduce DIR`.

use hipfire_arch_qwen4::admit_hfqm_artifact;
use hipfire_arch_qwen4::bundle::{ple_hot_plan, PleHotPlan, PleHotWorker, Qwen4Bundle};
use hipfire_arch_qwen4::expert_residency::{host_placed_trunk_layers, placement_digest};
use hipfire_arch_qwen4::hessian_capture::{HessianWeights, WindowSplit};
use hipfire_config::memory::OffloadExec;
use hipfire_runtime::device_mesh::DeviceMesh;
use hipfire_runtime::hfq::{HfqFile, HfqModelSource};
use hipfire_runtime::model_source::{ModelSource, SourcePayload};
use hipfire_runtime::ple_hot_store::{HotRowStore, PleHotRank};
use hipfire_runtime::ple_sidecar::{resolve_and_attach_ple_rows, PleRowsOrigin, ResolvePolicy};
use hipfire_runtime::tokenizer::Tokenizer;
use hipfire_runtime::weight_store::{fulfill_manifest_from_payloads, WeightOrigin};
use rdna_compute::{DType, Gpu, GpuTensor};
use saddle_quant::eval::estimator::{kld_from_block, nll_of, topk_block, TopKBlock};
use saddle_quant::eval::teacher::{evaluate, TeacherGate};
use saddle_quant::format::kldref::{KldRef, RefHeader, RefWriter};
use saddle_quant::format::kldseq::{self, ChunkScore};
use saddle_quant::{ArtifactId, Estimator, OracleStats, TeacherVerdict, WindowSpec};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

// Shared S1 receipt/KLD validation (GPU-free): the paired verdict below.
#[path = "../tests/common/slowlink_receipt.rs"]
mod slowlink_receipt;

/// Open the PLE hot-row store from `<model>.plehot` and the
/// `<rows source>.plehotrows` pack (`plan.source_path` is the model file or
/// its PLE sidecar), wait until its worker verified the pack, prewarm
/// `prewarm` bytes of it, and return it ready to attach.
#[cfg(not(unix))]
fn verified_hot_store(
    _model: &Path,
    _plan: PleHotPlan,
    _prewarm: u64,
) -> Result<PleHotWorker, String> {
    Err("--ple-hot: PLE hot-row verification and prewarm are unsupported on Windows; run this diagnostic on a Unix host".into())
}

#[cfg(unix)]
fn verified_hot_store(
    model: &Path,
    plan: PleHotPlan,
    prewarm: u64,
) -> Result<PleHotWorker, String> {
    let sidecar = PathBuf::from(format!("{}.plehot", model.display()));
    let pack = PathBuf::from(format!("{}.plehotrows", plan.source_path.display()));
    let rank = PleHotRank::open(&sidecar, plan.padded_rows, &plan.fingerprint_hex)
        .map_err(|e| format!("--ple-hot: sidecar {}: {e}", sidecar.display()))?;
    let store = HotRowStore::open(
        rank,
        &pack,
        plan.rows_per_shard,
        plan.row_encoding,
        plan.encoded_row_bytes,
        &plan.shard_offsets,
        plan.source_file_bytes,
    )?;
    let started = Instant::now();
    let handle = store.spawn_worker(&plan.source_path, plan.shard_offsets);
    let hot = PleHotWorker::new(store.clone(), handle);
    store.set_prewarm_budget(prewarm);
    loop {
        match store.verified() {
            Some(true) if store.prewarm_complete() => break,
            Some(false) => return Err("--ple-hot: the pack failed verification".into()),
            _ if started.elapsed().as_secs() > 900 => {
                return Err("--ple-hot: verification and prewarm did not finish in 900 s".into())
            }
            _ => std::thread::sleep(std::time::Duration::from_millis(100)),
        }
    }
    eprintln!(
        "qwen4_kld: ple hot store verified, {:.2} of {:.2} GiB of the pack prewarmed, {:.1} s",
        store.prewarmed_bytes() as f64 / (1u64 << 30) as f64,
        store.data_bytes() as f64 / (1u64 << 30) as f64,
        started.elapsed().as_secs_f64()
    );
    Ok(hot)
}

const USAGE: &str = "usage:\n  qwen4_kld ref    --model TEACHER.hfq --slice TEXT --output REF.kldref [--n-ctx 512] [--top-k 256] [--max-chunks N]\n  qwen4_kld import --logits TEACHER.logits --ref TEMPLATE.kldref --teacher ID_FILE --output REF.kldref [--top-k 256]\n  qwen4_kld eval   --model CANDIDATE.hfq --ref REF.kldref --output OUT.kldseq [--max-chunks N] [--decode | --append-rows R[,R...] | --tail-split K] [--score-tail K] [--ple-hot BYTES]\n  qwen4_kld s11ref --model CANDIDATE.hfq --ref REF.s11ref --corpus CORPUS.json --output OUT.npy [--decode] [--ple-hot BYTES] [--sequence-range START:END]\n  qwen4_kld speed --model MODEL.hfq --prompt-file PROMPT.txt --output OUT.json [--product-prompt] [--decode-tokens 128] [--speed-warmup 8] [--reps 2] [--max-prompt N]\n  qwen4_kld hessian --model MODEL.hfq (--tokens IDS.u32 | --slice TEXT) --output DIR --layers 4,24,40-44 [--n-ctx 512] [--max-chunks N] [--hess-weights p2|unit|both|acts] [--hess-split all|even|odd] [--layers-per-pass N]\n  ref/eval/s11ref/speed: [--hot-budget-mib N] [--hotset SIDECAR] (hotset requires a nonzero budget; fixed CPU/PCIe partition)\n  eval --decode/s11ref --decode/speed: [--untiered d2|pcie] (no hot set; same placement env in both arms, resolved placement recorded in OUTPUT.d2.json; d2: HIPFIRE_QWEN4_D2_DEFAULT=1 with HIPFIRE_OFFLOAD_EXEC unset; pcie: HIPFIRE_OFFLOAD_EXEC=pcie)";

/// How a chunk is prefilled from a fresh state.
#[derive(Clone, Copy)]
enum Prefill {
    /// One all-row forward.
    Whole,
    /// Consecutive all-row forwards of at most this many rows.
    Append(usize),
    /// Exactly two forwards: `[0, W-K)` then `[W-K, W)`.
    TailSplit(usize),
}

/// Reuse the backing allocation, but expose exactly this cold window's rows.
fn all_logits_view(backing: &GpuTensor, tokens: usize, vocab: usize) -> GpuTensor {
    backing.sub_offset(0, tokens * vocab)
}

#[derive(Default)]
struct HotsetPin {
    budget_mib: Option<u64>,
    sidecar: Option<PathBuf>,
    untiered: Option<UntieredArm>,
}

impl HotsetPin {
    fn parse_budget(text: &str) -> Result<u64, String> {
        let mib: u64 = text
            .parse()
            .map_err(|_| format!("bad --hot-budget-mib '{text}'"))?;
        if mib == 0 || mib.checked_mul(1 << 20).is_none() {
            return Err("--hot-budget-mib must be nonzero and fit in bytes".into());
        }
        Ok(mib)
    }

    fn validate(&self, mode: &str) -> Result<(), String> {
        if self.sidecar.is_some() && self.budget_mib.is_none() {
            return Err("--hotset requires a nonzero --hot-budget-mib".into());
        }
        if self.budget_mib.is_some()
            && !matches!(
                mode,
                "ref" | "eval" | "s11ref" | "speed" | "chunklogits" | "g2"
            )
        {
            return Err("--hot-budget-mib and --hotset require ref, eval, s11ref or speed".into());
        }
        if self.untiered.is_some() {
            if self.budget_mib.is_some() || self.sidecar.is_some() {
                return Err(
                    "--untiered is the no-hot-set pair: drop --hot-budget-mib/--hotset".into(),
                );
            }
            if !matches!(mode, "eval" | "s11ref" | "speed") {
                return Err("--untiered requires eval, s11ref or speed".into());
            }
        }
        Ok(())
    }
}

// Keep the pinned controls identical to wide_verify, independently testable
// without initializing HIP or touching the model.
fn admit_pinned_control(
    exec: OffloadExec,
    uma: bool,
    cpu_experts_enabled: bool,
    explicit_vram_layers: bool,
) -> Result<(), String> {
    if uma {
        return Err("fixed hotset requires a discrete GPU".into());
    }
    if explicit_vram_layers {
        return Err("fixed hotset conflicts with HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS".into());
    }
    match exec {
        OffloadExec::Pcie => Ok(()),
        OffloadExec::Cpu if cpu_experts_enabled => Ok(()),
        OffloadExec::Cpu => Err("fixed CPU hotset requires CPU experts enabled".into()),
        OffloadExec::Passback => {
            Err("fixed hotset requires HIPFIRE_OFFLOAD_EXEC=cpu or pcie (not passback)".into())
        }
    }
}

fn admit_pinned_split(
    exec: OffloadExec,
    has_split_layers: bool,
    has_split_digest: bool,
) -> Result<(), String> {
    match exec {
        OffloadExec::Cpu if has_split_layers && has_split_digest => Ok(()),
        OffloadExec::Cpu => Err("requested D2 hotset split did not arm".into()),
        OffloadExec::Pcie if !has_split_layers && !has_split_digest => Ok(()),
        OffloadExec::Pcie => Err("pinned PCIe control unexpectedly armed a D2 split".into()),
        OffloadExec::Passback => Err("passback is not a pinned control".into()),
    }
}

/// One arm of the un-tiered pair (no hot set, no tier lease).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum UntieredArm {
    /// Whole-layer D2: `HIPFIRE_QWEN4_D2_DEFAULT=1`, `memory.offload_exec` unset.
    D2,
    /// The PCIe baseline: explicit `memory.offload_exec=pcie`, no force.
    Pcie,
}

impl UntieredArm {
    fn parse(text: &str) -> Result<Self, String> {
        match text {
            "d2" => Ok(Self::D2),
            "pcie" => Ok(Self::Pcie),
            other => Err(format!("--untiered takes d2 or pcie, got '{other}'")),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::D2 => "d2",
            Self::Pcie => "pcie",
        }
    }
}

/// Admit one un-tiered arm before any model memory is touched. Placement is NOT an input:
/// it is whatever the loader resolves (the product's automatic placement when
/// `HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS` is unset or `auto`, or a fixed count as an optional
/// diagnostic override), read back from the actual weights after placement and recorded in
/// the receipt, so a pair is comparable by its resolved placement digest rather than by a
/// pinned N.
fn admit_untiered_arm(
    arm: UntieredArm,
    explicit: Option<OffloadExec>,
    force: Option<bool>,
    uma: bool,
) -> Result<(), String> {
    if uma {
        return Err("--untiered requires a discrete GPU".into());
    }
    match arm {
        UntieredArm::D2 => {
            if let Some(mode) = explicit {
                return Err(format!(
                    "--untiered d2 needs memory.offload_exec UNSET: '{mode}' is explicit and wins over the D2 force"
                ));
            }
            if force != Some(true) {
                return Err(format!(
                    "--untiered d2 needs HIPFIRE_QWEN4_D2_DEFAULT=1 (developer.qwen4_d2_default is {force:?})"
                ));
            }
        }
        UntieredArm::Pcie => {
            if explicit != Some(OffloadExec::Pcie) {
                return Err(format!(
                    "--untiered pcie needs an explicit HIPFIRE_OFFLOAD_EXEC=pcie (got {explicit:?})"
                ));
            }
            if force.is_some() {
                return Err(format!(
                    "--untiered pcie needs HIPFIRE_QWEN4_D2_DEFAULT unset (got {force:?}): the pair differs only in the exec selection"
                ));
            }
        }
    }
    Ok(())
}

/// Hex of a layer bitmap as the core identity renders it: bit `i` is layer `i`, one big
/// number, most significant byte first, `"0"` when empty.
fn layer_bitmap_hex(labels: &[usize]) -> String {
    let Some(&max) = labels.iter().max() else {
        return "0".to_string();
    };
    let mut bytes = vec![0u8; max / 8 + 1];
    for &label in labels {
        bytes[label / 8] |= 1 << (label % 8);
    }
    bytes.iter().rev().map(|b| format!("{b:02x}")).collect()
}

/// The un-tiered D2 owner kinds (`split_owner_kinds` labels) and their host-exec identity
/// prefixes, in the order the core joins them.
const UNTIERED_OWNERS: [(&str, &str); 2] = [
    ("whole-layer", "cpu-whole-split-v1"),
    ("slab", "cpu-slab-split-v1"),
];

/// The host-exec identity the core renders for these un-tiered owners: one
/// `<prefix>/<bitmap>` part per kind that armed any layer, joined by `+`.
fn untiered_identity(owner_kinds: &[(usize, &str)]) -> String {
    UNTIERED_OWNERS
        .iter()
        .filter_map(|(kind, prefix)| {
            let layers: Vec<usize> = owner_kinds
                .iter()
                .filter(|(_, k)| k == kind)
                .map(|(l, _)| *l)
                .collect();
            (!layers.is_empty()).then(|| format!("{prefix}/{}", layer_bitmap_hex(&layers)))
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// What the loaded bundle must look like for one un-tiered arm, given the resolved
/// host-placed trunk layers `host` (non-empty in both arms: with no host-mapped layer
/// there is nothing to compare). `d2`: exactly those layers armed, each as an un-tiered
/// owner (whole-layer host aggregate or host-mapped expert slab), the identity the core
/// renders for those owners ([`untiered_identity`]; no D1 or tier part), and the split
/// digest equal to it. `pcie`: nothing armed and no host arithmetic identity.
fn check_untiered_split(
    arm: UntieredArm,
    host: &[usize],
    armed: &[usize],
    owner_kinds: &[(usize, &str)],
    identity: &str,
    split_digest: Option<&str>,
    has_cpu_deferred: bool,
) -> Result<(), String> {
    if host.is_empty() {
        return Err(
            "the resolved placement has no host-mapped trunk layer (fully resident): nothing for the pair to compare; the product's automatic placement keeps every expert resident on this card, so set a fixed HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS=N (diagnostic override) so the card hosts experts"
                .into(),
        );
    }
    match arm {
        UntieredArm::D2 => {
            if armed != host {
                return Err(format!(
                    "un-tiered D2 armed layers {armed:?}, expected every resolved host-placed trunk layer {host:?}"
                ));
            }
            if owner_kinds.iter().map(|(l, _)| *l).collect::<Vec<_>>() != armed
                || owner_kinds
                    .iter()
                    .any(|(_, kind)| !UNTIERED_OWNERS.iter().any(|(owner, _)| owner == kind))
            {
                return Err(format!(
                    "armed split owners must all be whole-layer or slab, got {owner_kinds:?}"
                ));
            }
            let want = untiered_identity(owner_kinds);
            if identity != want || split_digest != Some(want.as_str()) {
                return Err(format!(
                    "host exec identity '{identity}' / split digest {split_digest:?}, expected '{want}'"
                ));
            }
            Ok(())
        }
        UntieredArm::Pcie => {
            if !armed.is_empty()
                || !owner_kinds.is_empty()
                || !identity.is_empty()
                || split_digest.is_some()
                || has_cpu_deferred
            {
                return Err(format!(
                    "the pcie baseline armed host arithmetic (layers {armed:?}, identity '{identity}', split digest {split_digest:?})"
                ));
            }
            Ok(())
        }
    }
}

/// Write the arm receipt beside a run's output so no measurement exists without the force,
/// explicit exec, placement and armed identity it was taken under.
fn emit_untiered_receipt(model: &Model, output: &Path) -> Result<(), String> {
    let Some(receipt) = &model.untiered_receipt else {
        return Ok(());
    };
    let mut receipt = receipt.clone();
    receipt["output"] = serde_json::Value::String(output.display().to_string());
    let path = format!("{}.d2.json", output.display());
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("write {path}: {e}"))?;
    eprintln!("qwen4_kld: untiered arm receipt -> {path}");
    Ok(())
}

fn partition_digest_hex(digest: [u8; 32]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in digest {
        write!(&mut hex, "{byte:02x}").expect("write digest to String");
    }
    hex
}

/// `--iu4-layers none|all|A-B,C,...`: the layers whose routed-expert prefill runs the A4
/// (int4-activation) numerics on the Qwen4 generic MoE route, replacing
/// `kernel.qwen4_moe_iu4_layers` for this process (`none` is every layer A8, `all` every
/// layer A4). An explicit `developer.moe_sym_iu4` still outranks it. Unset follows the
/// setting (`HIPFIRE_QWEN4_MOE_IU4_LAYERS`, default none).
static IU4_LAYERS: std::sync::OnceLock<rdna_compute::LayerSet> = std::sync::OnceLock::new();

struct Model {
    gpu: Gpu,
    bundle: Qwen4Bundle,
    logits: GpuTensor,
    vocab: usize,
    arch_id: u32,
    tokenizer: Tokenizer,
    /// `Some` for an `--untiered` arm: the receipt of the force, exec and armed identity.
    untiered_receipt: Option<serde_json::Value>,
}

impl Model {
    /// Same range-loaded path as the serve loader (`hipfire-loader` carriers).
    /// `ple_hot`: bytes of the PLE hot-row pack to prewarm; the store is
    /// attached verified before the first forward.
    fn load(
        path: &Path,
        n_ctx: usize,
        logit_rows: usize,
        ple_hot: Option<u64>,
        pin: &HotsetPin,
    ) -> Result<Self, String> {
        Self::load_for_route(path, n_ctx, logit_rows, ple_hot, pin, false)
    }

    fn load_for_route(
        path: &Path,
        n_ctx: usize,
        logit_rows: usize,
        ple_hot: Option<u64>,
        pin: &HotsetPin,
        ar_decode: bool,
    ) -> Result<Self, String> {
        // S1 selector (`HIPFIRE_QWEN4_SLOWLINK_PREFILL` unset or `1`): the
        // shared admission-first loader runs ONLY when the same selector the
        // product uses chooses S1 for this load; otherwise (selector `0`,
        // unset and declined, fast/unified/unmeasured link, a pinned
        // `HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS`) it returns before any
        // allocation and the loader below runs, placement and all, exactly as
        // before. Pinned hot sets and the PLE hot store are other routes: a
        // forced `1` refuses them, and with them the loader below is kept.
        let s1_mode = hipfire_arch_qwen4::slowlink_admission::SlowlinkMode::from_env();
        let hot_flags = ple_hot.is_some() || pin.budget_mib.is_some() || pin.sidecar.is_some();
        if hot_flags && s1_mode == hipfire_arch_qwen4::slowlink_admission::SlowlinkMode::Force {
            return Err("HIPFIRE_QWEN4_SLOWLINK_PREFILL=1 excludes --ple-hot, --hotset and --hot-budget-mib".into());
        }
        if pin.untiered.is_some()
            && s1_mode == hipfire_arch_qwen4::slowlink_admission::SlowlinkMode::Force
        {
            return Err("HIPFIRE_QWEN4_SLOWLINK_PREFILL=1 excludes --untiered".into());
        }
        // The GPU arch drives `memory.ple_format = auto` and the S1 selector;
        // initialising it allocates no model memory, so admission still
        // precedes every upload.
        // Daemon parity: keep host-mapped expert memory out of reclaim before the first HIP call (KFD userptr eviction stalls, ROCm/rocm-systems#12528).
        hipfire_loader::prepare_host_memory_for(path);
        let mut gpu = Gpu::init().map_err(|e| e.to_string())?;
        if let Some(set) = IU4_LAYERS.get() {
            // Lab override of `kernel.qwen4_moe_iu4_layers`; read at load, so it is set before
            // any loader path (the slowlink loader included) sees the flags.
            std::sync::Arc::make_mut(&mut gpu.flags).qwen4_moe_iu4_layers = Some(*set);
        }
        if s1_mode != hipfire_arch_qwen4::slowlink_admission::SlowlinkMode::Off
            && !hot_flags
            && pin.untiered.is_none()
        {
            if let Some(loaded) = hipfire_arch_qwen4::slowlink_load::slowlink_load_if_selected(
                &mut gpu, path, n_ctx, None,
            )? {
                let logits = gpu
                    .zeros(&[logit_rows * loaded.vocab], DType::F32)
                    .map_err(|e| e.to_string())?;
                eprintln!(
                    "qwen4_kld: loaded {} on {} via the slowlink loader (vocab {})",
                    path.display(),
                    gpu.arch,
                    loaded.vocab
                );
                return Ok(Self {
                    gpu,
                    bundle: loaded.bundle,
                    logits,
                    vocab: loaded.vocab,
                    arch_id: loaded.arch_id,
                    tokenizer: loaded.tokenizer,
                    // Explicit `--untiered` never enters this branch (gated above).
                    untiered_receipt: None,
                });
            }
        }
        let mut hfq =
            HfqFile::open(path).map_err(|e| format!("open HFQM {}: {e}", path.display()))?;
        let tokenizer = Tokenizer::from_hfq_metadata(&hfq.metadata_json)
            .map_err(|e| format!("tokenizer: {e}"))?;
        let arch_id = hfq.arch_id;
        // The GPU arch drives `memory.ple_format = auto`; initialising it
        // allocates no model memory, so admission still precedes every upload.
        // The evaluator never derives a missing q4: derive it with
        // `hipfire ple derive` (or a serve load) first.
        let ple_request = hipfire_arch_qwen4::artifact::effective_ple_format_request(
            &hfq.metadata_json,
            hipfire_config::memory::ple_format(),
        );
        let choice = resolve_and_attach_ple_rows(
            &mut hfq,
            path,
            ple_request,
            &gpu.arch,
            ResolvePolicy {
                derive_missing_q4: false,
                progress: None,
            },
        )
        .map_err(|e| format!("qwen4 PLE rows: {e}"))?;
        let mut receipt = hipfire_arch_qwen4::admit_hfqm_artifact_on(&hfq, Some(&gpu.arch))
            .map_err(|e| format!("qwen4 admission: {e}"))?;
        if hipfire_arch_qwen4::artifact::expert_drop_zero_requested_for(hfq.path()) {
            let (declared, drop_zero) = hipfire_arch_qwen4::artifact::apply_expert_drop_zero(
                receipt.manifest,
                &hfq,
                &gpu.arch,
                true,
            )
            .map_err(|e| format!("qwen4 expert drop-zero: {e}"))?;
            receipt.manifest = declared;
            if let hipfire_arch_qwen4::artifact::ExpertDropZero::Applied { entries } = drop_zero {
                eprintln!(
                    "qwen4_kld: expert drop-zero (single-card): {entries} routed expert stacks repack planar"
                );
            }
        }
        // `<model>.trunk-overlay` (QT44 trunk tensors + the A4 default), bound
        // to this base while it is open and applied by `attach_forward`.
        let trunk_overlay =
            hipfire_arch_qwen4::resolve_trunk_overlay(&hfq, path, &gpu.arch, &receipt.config)
                .map_err(|e| format!("qwen4 trunk overlay: {e}"))?;
        let hc8_sidecar = hipfire_arch_qwen4::resolve_hc8_sidecar(
            &hfq,
            path,
            gpu.flags.qwen4_hc8_enabled(),
            &receipt.config,
        )
        .map_err(|e| format!("qwen4 hc8 sidecar: {e}"))?;
        // A rank-order table is served through its store (no shard
        // descriptors); every other source reads through 128 descriptors.
        let rank_table = receipt.ple_rows.rank_table().is_some();
        let ple_descriptors = if rank_table {
            None
        } else {
            Some(
                receipt
                    .ple_row_descriptors(&hfq)
                    .map_err(|e| format!("qwen4 PLE rows: {e}"))?,
            )
        };
        let (ple_rows_path, ple_rows_bytes) = receipt
            .ple_rows_source(&hfq)
            .map_err(|e| format!("qwen4 PLE rows: {e}"))?;
        let (rows_encoding, rows_total) = match (&receipt.ple_rows, hfq.ple_rows()) {
            (hipfire_arch_qwen4::Qwen4PleRows::Sidecar { encoding, .. }, Some(rows)) => {
                (encoding.dtype_name().to_string(), rows.header().data_bytes)
            }
            _ => {
                let descriptors = ple_descriptors.as_deref().unwrap_or_default();
                (
                    descriptors
                        .first()
                        .map_or_else(String::new, |descriptor| descriptor.dtype.clone()),
                    descriptors.iter().map(|descriptor| descriptor.length).sum(),
                )
            }
        };
        eprintln!(
            "qwen4_kld: ple rows: {} from {} ({rows_encoding}, {} order, {:.1} GB)",
            choice.format.name(),
            match &choice.origin {
                PleRowsOrigin::Embedded => "embedded model file".to_string(),
                PleRowsOrigin::Sidecar(sidecar) => sidecar.display().to_string(),
            },
            if rank_table { "rank" } else { "row" },
            rows_total as f64 / 1e9
        );
        if let Some(note) = &choice.note {
            eprintln!("qwen4_kld: ple rows: {note}");
        }
        // The loader's forward scratch plan, decided from the actual payload
        // while the mapping is readable.
        let scratch_mode = if ar_decode
            && hipfire_arch_qwen4::artifact::admits_trunk_q8g_phase(
                &gpu,
                &receipt.config,
                &receipt.manifest,
                hc8_sidecar.as_ref(),
                trunk_overlay.as_ref(),
            ) {
            hipfire_arch_qwen4::gpu_forward::Qwen4ForwardScratchMode::Q8gPhase
        } else {
            hipfire_arch_qwen4::artifact::source_forward_scratch_mode(
                &gpu,
                &hfq,
                &receipt.config,
                &receipt.manifest,
            )
            .map_err(|e| e.to_string())?
        };
        let untiered = match pin.untiered {
            Some(arm) => {
                admit_untiered_arm(
                    arm,
                    hipfire_config::memory::offload_exec_explicit(),
                    hipfire_config::memory::qwen4_d2_default(),
                    gpu.is_uma(),
                )?;
                Some(arm)
            }
            None => None,
        };
        // Materialize the frozen hot/cold partition before the ordinary
        // manifest is fulfilled: cold experts must never get a pooled upload.
        let tier_lease = if let Some(mib) = pin.budget_mib {
            use hipfire_arch_qwen4::expert_hotset as hotsets;
            admit_pinned_control(
                hipfire_config::memory::offload_exec(),
                gpu.is_uma(),
                hipfire_dispatch::cpu_exec::cpu_exec_enabled(),
                hipfire_arch_qwen4::expert_residency::expert_vram_layers_from_env()?.is_some(),
            )?;
            let policy = match pin.sidecar.as_deref() {
                Some(path) => hotsets::HotsetPolicy::Explicit(path.to_path_buf()),
                None => hotsets::HotsetPolicy::from_env()?,
            };
            let env = hotsets::HotsetEnv {
                gpu_arch: &gpu.arch,
                unified_memory: false,
                expert_parallel: false,
                explicit_vram_layers: false,
                source: match &receipt.manifest.identity.recipe {
                    hipfire_arch_qwen4::weights::Qwen4TierRecipe::FlashNextPacked { .. } => {
                        hotsets::HotsetSource::Aggregate
                    }
                    hipfire_arch_qwen4::weights::Qwen4TierRecipe::FlashNextSlab { .. } => {
                        hotsets::HotsetSource::SlabArena
                    }
                    hipfire_arch_qwen4::weights::Qwen4TierRecipe::StockFp8 => {
                        hotsets::HotsetSource::StockFp8
                    }
                    _ => {
                        hotsets::HotsetSource::Nonaggregate("not an aggregate MQ4 artifact".into())
                    }
                },
            };
            let sidecar_path = hotsets::preflight(&policy, path, &env).map_err(|skip| {
                skip.log_line(&policy.sidecar_path(path))
                    .unwrap_or_else(|| skip.to_string())
            })?;
            let base = hotsets::HotsetBase::from_hfq(&hfq)?;
            let sidecar = hotsets::HotsetSidecar::load_bound(
                &sidecar_path,
                receipt.config.num_hidden_layers,
                receipt.config.num_experts,
                receipt.config.num_experts_per_tok,
                &base,
            )
            .map_err(|skip| skip.to_string())?;
            receipt
                .manifest
                .check_expert_tiers()
                .map_err(|e| e.to_string())?;
            let slabs = hipfire_arch_qwen4::artifact::hotset_aggregate_slabs(
                &hfq,
                &receipt.config,
                &receipt.manifest,
            )?;
            let plan = hipfire_arch_qwen4::expert_tier_plan::plan_expert_tiers_from_slabs(
                &slabs,
                sidecar.rank(),
                mib * (1 << 20),
            )
            .map_err(|e| e.to_string())?;
            hotsets::require_experts(plan.device_experts()).map_err(|skip| skip.to_string())?;
            plan.check_executable(&gpu.arch)
                .map_err(|e| e.to_string())?;
            hipfire_arch_qwen4::expert_residency::place_routed_experts(
                &mut receipt.manifest.weights,
                receipt.config.num_hidden_layers,
            );
            receipt.manifest = receipt
                .manifest
                .with_expert_tiers()
                .map_err(|e| e.to_string())?;
            {
                let keep: BTreeSet<_> = receipt.manifest.resident_keys().collect();
                receipt
                    .placements
                    .retain(|p| keep.contains(&(p.name.as_str(), p.layer)));
            }
            let lease = hipfire_arch_qwen4::expert_tier_owners::materialize(
                &mut gpu,
                std::sync::Arc::new(plan),
                &|offset, len| {
                    let offset = usize::try_from(offset)
                        .map_err(|_| "hotset source offset overflow".to_string())?;
                    let len = usize::try_from(len)
                        .map_err(|_| "hotset source length overflow".to_string())?;
                    hfq.data_range(offset, len).ok_or_else(|| {
                        format!("source span {offset}+{len} is outside the artifact mapping")
                    })
                },
            )
            .map_err(|e| format!("expert tier materialize: {e}"))?;
            lease.bind_hotset_sidecar_sha256(sidecar.sha256())?;
            eprintln!(
                "qwen4_kld: hotset {} sha256 {} fixed budget {mib} MiB",
                sidecar_path.display(),
                sidecar.sha256()
            );
            Some(lease)
        } else {
            None
        };
        // This is the real logical plan in BOTH controls, not the D2-only
        // split identity (which correctly remains absent in PCIe mode).
        let partition_digest = tier_lease
            .as_ref()
            .map(|lease| partition_digest_hex(lease.logical_digest()));
        if gpu.is_uma() {
            hfq.drop_mmap();
        }
        let mesh = DeviceMesh::single().map_err(|e| format!("qwen4 mesh: {e}"))?;
        let expected = WeightOrigin::for_single(&mesh, &gpu);
        let hot_plan =
            match (ple_hot, ple_descriptors.as_deref()) {
                (Some(_), Some(descriptors)) => Some(
                    ple_hot_plan(
                        receipt.ple.as_ref().ok_or(
                            "--ple-hot requires PLE hash metadata; this profile has no PLE",
                        )?,
                        descriptors,
                        &ple_rows_path,
                        ple_rows_bytes,
                    )?
                    .ok_or("--ple-hot: the PLE rows are neither Q8F16 nor Q4LM")?,
                ),
                (Some(_), None) => return Err(
                    "--ple-hot: the PLE rows are a rank-order table, which is its own hot-row pack"
                        .into(),
                ),
                (None, _) => None,
            };
        let npu_identity = hipfire_arch_qwen4::npu_trunk::model_index_identity(&hfq, &gpu.arch);
        let source = HfqModelSource::from_hfq(hfq);
        // `HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS=N` keeps trunk layers 0..N resident
        // and host-maps the rest (an optional diagnostic override). Unset (or `auto`)
        // resolves the product loader's automatic placement through the one shared
        // `expert_residency::incumbent_auto_resident_layers`; a hot-set tier lease
        // owns its own placement and never calls it.
        let state_format = hipfire_arch_qwen4::resolve_state_format(
            &hipfire_runtime::config::get().kv_mode,
            // Qwen3.5's DeltaNet `state_quant` knob: auto (q8) or fp32.
            &std::env::var("HIPFIRE_STATE_QUANT").unwrap_or_default(),
            &gpu,
            &receipt.config,
        )?;
        let backend = hipfire_arch_qwen4::Qwen4KvBackend::automatic(&gpu);
        let (weights, placement_source) = {
            use hipfire_arch_qwen4::expert_residency as residency;
            let mut weights = receipt.manifest.weights.clone();
            let mut placement_source = None;
            match (
                residency::expert_vram_layers_from_env()?,
                tier_lease.is_some(),
            ) {
                (Some(residency::ExpertVramLayers::Layers(layers)), _) => {
                    if gpu.is_uma() {
                        return Err("host-mapped experts are only for discrete GPUs".into());
                    }
                    let moved = residency::place_routed_experts(&mut weights, layers);
                    eprintln!(
                        "qwen4_kld: routed experts: layers 0..{layers} in VRAM, {moved} tensors host-mapped"
                    );
                    placement_source = Some("env-fixed");
                }
                (None | Some(residency::ExpertVramLayers::Auto), false) => {
                    let recipe = &receipt.manifest.identity.recipe;
                    let slab_recipe = matches!(
                        recipe,
                        hipfire_arch_qwen4::weights::Qwen4TierRecipe::FlashNextSlab { .. }
                    );
                    // Entry sizes as the product loader sizes them: a slab layer arena from
                    // the recipe's plan, anything else from the mapped tensor.
                    let bytes_of =
                        |entry: &hipfire_runtime::weight_manifest::WeightEntry| -> Option<u64> {
                            if let hipfire_arch_qwen4::weights::Qwen4TierRecipe::FlashNextSlab {
                                arenas,
                                ..
                            } = recipe
                            {
                                if entry
                                    .name
                                    .ends_with(hipfire_arch_qwen4::expert_arena::ARENA_SUFFIX)
                                {
                                    return entry
                                        .layer
                                        .and_then(|layer| arenas.layer(layer))
                                        .map(|layer| layer.bytes as u64);
                                }
                            }
                            source
                                .tensor_data(&entry.name)
                                .map(|(_, bytes)| bytes.len() as u64)
                        };
                    let vmm_granularity = match backend {
                        hipfire_arch_qwen4::Qwen4KvBackend::Vmm => gpu
                            .vmm_recommended_granularity()
                            .map_err(|e| format!("qwen4: VMM granularity: {e}"))?,
                        hipfire_arch_qwen4::Qwen4KvBackend::Legacy => 1,
                    };
                    let resolved = residency::incumbent_auto_resident_layers(
                        &gpu,
                        &receipt.config,
                        &weights,
                        &bytes_of,
                        backend,
                        n_ctx,
                        vmm_granularity,
                        state_format,
                        scratch_mode,
                        residency::dedicated_slab_stage(
                            residency::expert_stage_placement_enabled(&gpu.arch),
                            slab_recipe,
                            false,
                        ),
                        // The all-row logits `Self::load` allocates after the placement
                        // (the product keeps the last row only): left free by the placement.
                        residency::all_row_logits_bytes(logit_rows, receipt.config.vocab_size)?,
                    )?;
                    match resolved {
                        Some(layers) => {
                            let moved = residency::place_routed_experts(&mut weights, layers);
                            eprintln!(
                                "qwen4_kld: routed experts: product automatic placement (expert_residency::incumbent_auto_resident_layers): layers 0..{layers} in VRAM, {moved} tensors host-mapped"
                            );
                            placement_source = Some("product-resolver");
                        }
                        None => {
                            eprintln!(
                                "qwen4_kld: routed experts: product automatic placement keeps every expert resident"
                            );
                            placement_source = Some("product-resolver-resident");
                        }
                    }
                }
                (None | Some(residency::ExpertVramLayers::Auto), true) => {}
            }
            (weights, placement_source)
        };
        // The resolved placement, read from the weights the loader actually places.
        let trunk_layers = receipt.config.num_hidden_layers;
        let host_layers = host_placed_trunk_layers(&weights);
        let placement = placement_digest(trunk_layers, &host_layers);
        if untiered.is_some() {
            eprintln!(
                "qwen4_kld: resolved placement: {} of {trunk_layers} trunk layers host-placed {host_layers:?}, placement digest {placement}",
                host_layers.len()
            );
        }
        let transaction = fulfill_manifest_from_payloads(
            &weights,
            &mesh,
            receipt.config.num_hidden_layers,
            &mut gpu,
            expected,
            |entry| {
                if let Some(payload) = hipfire_arch_qwen4::expert_arena::recipe_arena_payload(
                    &source,
                    &receipt.manifest.identity.recipe,
                    entry,
                ) {
                    return payload;
                }
                // The store rejects a host-mapped entry as a range: borrow it
                // from the resident source bytes, as the product loader does.
                if entry.residency == hipfire_runtime::weight_manifest::WeightResidency::HostMapped
                {
                    let (info, bytes) = source
                        .tensor_data(&entry.name)
                        .ok_or_else(|| format!("missing resident tensor '{}'", entry.name))?;
                    return Ok(SourcePayload::Borrowed { info, bytes });
                }
                source
                    .tensor_range(&entry.name)
                    .map_err(|e| e.to_string())?
                    .map(SourcePayload::Range)
                    .ok_or_else(|| format!("missing tensor '{}'", entry.name))
            },
        )
        .map_err(|e| format!("qwen4 manifest fulfillment: {e}"))?;
        let vocab = receipt.config.vocab_size;
        let mut bundle = Qwen4Bundle::assemble_with_ple_rows(
            receipt.config,
            &receipt.manifest.identity.recipe,
            transaction,
            &receipt.placements,
            &mut gpu,
            n_ctx,
            receipt.ple,
            receipt.ple_rows,
            state_format,
            backend,
            tier_lease,
        )
        .map_err(|e| format!("qwen4 bundle assembly: {e}"))?;
        bundle.attach_npu_trunk_identity(npu_identity);
        if let Some(overlay) = trunk_overlay {
            bundle
                .attach_trunk_overlay(overlay)
                .map_err(|e| format!("qwen4 trunk overlay: {e}"))?;
        }
        // `<model>.hc8` (E4M3 HC mixer rows): applied on exact gfx1201 when present.
        if let Some(sidecar) = hc8_sidecar {
            bundle
                .attach_hc8_sidecar(sidecar)
                .map_err(|e| format!("qwen4 hc8 sidecar: {e}"))?;
        }
        bundle
            .attach_forward(&mut gpu, n_ctx, scratch_mode)
            .map_err(|e| format!("qwen4 forward setup: {e}"))?;
        if ar_decode {
            eprintln!(
                "qwen4_kld: AR decode scratch: {:?}",
                bundle.forward_scratch_mode()
            );
        }
        if let Some(digest) = partition_digest {
            let offload_exec = hipfire_config::memory::offload_exec();
            let has_split_layers = !bundle.split_layers().is_empty();
            let has_split_digest = bundle.split_digest().is_some();
            admit_pinned_split(offload_exec, has_split_layers, has_split_digest)?;
            eprintln!(
                "qwen4_kld: offload_exec={offload_exec} split_armed={} partition_digest={digest}",
                has_split_layers && has_split_digest
            );
            eprintln!("qwen4_kld: split_digest {:?}", bundle.split_digest());
        }
        let untiered_receipt = match untiered {
            Some(arm) => {
                let armed = bundle.split_layers();
                let owner_kinds = bundle.split_owner_kinds();
                let identity = bundle.host_exec_identity();
                let split_digest = bundle.split_digest();
                check_untiered_split(
                    arm,
                    &host_layers,
                    &armed,
                    &owner_kinds,
                    &identity,
                    split_digest.as_deref(),
                    bundle.has_cpu_deferred_experts(),
                )?;
                eprintln!(
                    "qwen4_kld: untiered arm {} d2_force={:?} offload_exec_explicit={:?} host_layers={} placement_digest={placement} armed_layers={} identity '{identity}'",
                    arm.name(),
                    hipfire_config::memory::qwen4_d2_default(),
                    hipfire_config::memory::offload_exec_explicit(),
                    host_layers.len(),
                    armed.len(),
                );
                let env = |name: &str| std::env::var(name).ok();
                Some(serde_json::json!({
                    "schema": "hipfire.qwen4.d2_untiered_arm.v2",
                    "arm": arm.name(),
                    "model": path.display().to_string(),
                    "arch": gpu.arch.to_string(),
                    "d2_force": hipfire_config::memory::qwen4_d2_default(),
                    "offload_exec_explicit": hipfire_config::memory::offload_exec_explicit().map(|v| v.to_string()),
                    "env": {
                        "HIPFIRE_QWEN4_D2_DEFAULT": env("HIPFIRE_QWEN4_D2_DEFAULT"),
                        "HIPFIRE_OFFLOAD_EXEC": env("HIPFIRE_OFFLOAD_EXEC"),
                        "HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS": env("HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS"),
                    },
                    "trunk_layers": trunk_layers,
                    "host_placed_trunk_layers": host_layers,
                    "placement_digest": placement,
                    "placement_source": placement_source,
                    "split_layers": armed,
                    "split_owner_kinds": owner_kinds.iter().map(|(l, k)| serde_json::json!([l, k])).collect::<Vec<_>>(),
                    "host_exec_identity": identity,
                    "split_digest": split_digest,
                    "has_cpu_deferred_experts": bundle.has_cpu_deferred_experts(),
                }))
            }
            None => None,
        };
        if let (Some(prewarm), Some(plan)) = (ple_hot, hot_plan) {
            bundle
                .attach_ple_hot_store(verified_hot_store(path, plan, prewarm)?)
                .map_err(|e| format!("qwen4 PLE hot store: {e}"))?;
        }
        let logits = gpu
            .zeros(&[logit_rows * vocab], DType::F32)
            .map_err(|e| e.to_string())?;
        eprintln!(
            "qwen4_kld: loaded {} on {} (vocab {vocab})",
            path.display(),
            gpu.arch
        );
        let resolved_format = bundle.state_format();
        eprintln!(
            "[qwen4_kld] resolved kv_mode={:?} qsa_state={:?} gdn_state={:?}",
            hipfire_runtime::config::get().kv_mode,
            resolved_format.qsa,
            resolved_format.gdn
        );
        Ok(Self {
            gpu,
            bundle,
            logits,
            vocab,
            arch_id,
            tokenizer,
            untiered_receipt,
        })
    }

    /// All-row logits for one chunk from a fresh state: one forward, with
    /// `Append` consecutive forwards of at most that many rows on the
    /// resident state, or with `TailSplit` exactly two forwards split that many
    /// rows before the end (each writes its own logits rows).
    fn chunk_logits(&mut self, chunk: &[u32], prefill: Prefill) -> Result<Vec<f32>, String> {
        self.bundle
            .reset(&mut self.gpu)
            .map_err(|e| e.to_string())?;
        let parts: Vec<&[u32]> = match prefill {
            Prefill::Whole => vec![chunk],
            Prefill::Append(rows) => chunk.chunks(rows).collect(),
            Prefill::TailSplit(rows) => {
                let (head, tail) = chunk.split_at(chunk.len() - rows);
                vec![head, tail]
            }
        };
        let mut at = 0;
        for part in parts {
            let logits = self
                .logits
                .sub_offset(at * self.vocab, part.len() * self.vocab);
            self.bundle
                .forward_chunk(&mut self.gpu, part, &logits, None)
                .map_err(|e| e.to_string())?;
            at += part.len();
        }
        let rows = self
            .gpu
            .download_f32(&all_logits_view(&self.logits, chunk.len(), self.vocab))
            .map_err(|e| e.to_string())?;
        if rows.iter().any(|v| !v.is_finite()) {
            return Err("non-finite logits".into());
        }
        Ok(rows)
    }

    /// Logits rows `from..to` of one chunk through the decode route: prefill
    /// `chunk[..from]` from a fresh state, then one `forward_token` per row.
    fn decode_rows(&mut self, chunk: &[u32], from: usize, to: usize) -> Result<Vec<f32>, String> {
        let row = self.logits.sub_offset(0, self.vocab);
        self.bundle
            .reset(&mut self.gpu)
            .map_err(|e| e.to_string())?;
        if from > 0 {
            self.bundle
                .forward_chunk_final(&mut self.gpu, &chunk[..from], &row, None)
                .map_err(|e| e.to_string())?;
        }
        let mut rows = Vec::with_capacity((to - from) * self.vocab);
        for &token in &chunk[from..to] {
            self.bundle
                .forward_token(&mut self.gpu, token, &row, None)
                .map_err(|e| e.to_string())?;
            rows.extend(self.gpu.download_f32(&row).map_err(|e| e.to_string())?);
        }
        if rows.iter().any(|v| !v.is_finite()) {
            return Err("non-finite logits".into());
        }
        Ok(rows)
    }
}

fn artifact_id(path: &Path) -> Result<ArtifactId, String> {
    use std::io::Read;
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buf = vec![0u8; 16 << 20];
    let mut bytes = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
        bytes += n as u64;
    }
    Ok(ArtifactId {
        path: path.display().to_string(),
        sha256: format!("{:x}", digest.finalize()),
        bytes,
    })
}

fn engine_commit() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

/// Header facts that depend on the teacher source, not on the scored data.
struct RefMeta {
    arch_id: u32,
    n_ctx: usize,
    vocab: usize,
    window: WindowSpec,
    teacher: ArtifactId,
    corpus: ArtifactId,
    arch: String,
}

/// Top-k blocks plus summed target NLL for one chunk. `rows` holds only the
/// chunk's scored rows, `window.score_from..window.score_to`.
fn score_teacher_chunk(
    rows: &[f32],
    chunk: &[u32],
    meta: &RefMeta,
    top_k: usize,
    blocks: &mut Vec<TopKBlock>,
) -> Result<f64, String> {
    let mut nll = 0.0f64;
    for (row, pos) in rows
        .chunks_exact(meta.vocab)
        .zip(meta.window.score_from..meta.window.score_to)
    {
        blocks.push(topk_block(row, top_k).map_err(|e| e.to_string())?);
        nll += nll_of(row, chunk[pos + 1] as usize).map_err(|e| e.to_string())?;
    }
    Ok(nll)
}

/// Gate the teacher on its own PPL, then write the HFKLDR v3 reference.
fn write_ref(
    output: &Path,
    meta: RefMeta,
    top_k: usize,
    tokens: &[u32],
    blocks: &[TopKBlock],
    nll_sum: f64,
) -> Result<(), String> {
    let mean_nll = nll_sum / blocks.len() as f64;
    let oracle = OracleStats {
        mean_nll,
        ppl: mean_nll.exp(),
        n_scored: blocks.len(),
    };
    if let TeacherVerdict::Implausible { reason, .. } =
        evaluate(&TeacherGate::for_vocab(meta.vocab), oracle)
    {
        return Err(format!("teacher implausible: {reason}"));
    }
    let header = RefHeader {
        version: 3,
        arch_id: meta.arch_id,
        n_ctx: meta.n_ctx,
        n_chunk: tokens.len() / meta.n_ctx,
        n_vocab: meta.vocab,
        estimator: Estimator::TopK {
            k: top_k as u32,
            bias_vs_full: None,
        },
        window: meta.window,
        teacher: meta.teacher,
        corpus: meta.corpus,
        oracle,
        engine_commit: engine_commit(),
        arch: meta.arch,
    };
    let mut writer = RefWriter::create(output, header).map_err(|e| e.to_string())?;
    writer.push_tokens(tokens).map_err(|e| e.to_string())?;
    for block in blocks {
        writer
            .push_block(block.residual_logprob, &block.top)
            .map_err(|e| e.to_string())?;
    }
    writer.finish().map_err(|e| e.to_string())?;
    eprintln!(
        "qwen4_kld: wrote {}  teacher PPL {:.4} (mean NLL {mean_nll:.6}, {} tokens)",
        output.display(),
        oracle.ppl,
        oracle.n_scored
    );
    Ok(())
}

fn build_ref(
    model: &Path,
    slice: &Path,
    output: &Path,
    n_ctx: usize,
    top_k: usize,
    max_chunks: Option<usize>,
    pin: &HotsetPin,
) -> Result<(), String> {
    let mut m = Model::load(model, n_ctx, n_ctx, None, pin)?;
    let text =
        std::fs::read_to_string(slice).map_err(|e| format!("read {}: {e}", slice.display()))?;
    // Qwen tokenizers add no BOS: chunks are plain n_ctx windows of the stream.
    let stream = m.tokenizer.encode(&text);
    let n_chunk = (stream.len() / n_ctx).min(max_chunks.unwrap_or(usize::MAX));
    if n_chunk == 0 {
        return Err(format!(
            "slice has {} tokens, fewer than n_ctx {n_ctx}",
            stream.len()
        ));
    }
    let tokens = &stream[..n_chunk * n_ctx];
    let window = WindowSpec::legacy_half(n_ctx);
    eprintln!(
        "qwen4_kld ref: {n_chunk} chunks x {n_ctx}, scoring [{}, {})",
        window.score_from, window.score_to
    );
    let meta = RefMeta {
        arch_id: m.arch_id,
        n_ctx,
        vocab: m.vocab,
        window,
        teacher: artifact_id(model)?,
        corpus: artifact_id(slice)?,
        arch: m.gpu.arch.clone(),
    };

    // Blocks are small (n_chunk * scored * (8 + 8k) bytes), so buffer them and
    // write once the oracle statistics the header carries are known.
    let started = Instant::now();
    let mut blocks = Vec::with_capacity(n_chunk * window.scored_per_chunk());
    let mut nll_sum = 0.0f64;
    for (c, chunk) in tokens.chunks_exact(n_ctx).enumerate() {
        let rows = m.chunk_logits(chunk, Prefill::Whole)?;
        let scored = &rows[window.score_from * m.vocab..window.score_to * m.vocab];
        nll_sum += score_teacher_chunk(scored, chunk, &meta, top_k, &mut blocks)?;
        eprintln!(
            "  chunk {}/{n_chunk}  running PPL {:.4}  {:.0}s",
            c + 1,
            (nll_sum / blocks.len() as f64).exp(),
            started.elapsed().as_secs_f64()
        );
    }
    write_ref(output, meta, top_k, tokens, &blocks, nll_sum)
}

/// Build a reference from externally computed teacher logits (the source
/// checkpoint teacher, `reference_oracle/kld_teacher.py`): F32
/// `[chunk][scored position][vocab]` over the token stream of `template`.
/// `teacher` is the file that identifies the teacher weights.
fn import_ref(
    logits: &Path,
    template: &Path,
    teacher: &Path,
    output: &Path,
    top_k: usize,
) -> Result<(), String> {
    let reference = KldRef::open(template).map_err(|e| e.to_string())?;
    let file = std::fs::File::open(template).map_err(|e| e.to_string())?;
    // SAFETY: read-only maps of files this process does not modify.
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let lfile =
        std::fs::File::open(logits).map_err(|e| format!("open {}: {e}", logits.display()))?;
    let lmap = unsafe { memmap2::Mmap::map(&lfile) }.map_err(|e| e.to_string())?;
    let h = &reference.header;
    let chunk_rows = h.window.scored_per_chunk() * h.n_vocab;
    // SAFETY: any bit pattern is a valid f32; the map is page-aligned and the
    // file is little-endian F32, which is this host's layout.
    let (head, rows, tail) = unsafe { lmap.align_to::<f32>() };
    if !head.is_empty() || !tail.is_empty() || rows.is_empty() || rows.len() % chunk_rows != 0 {
        return Err(format!(
            "{}: {} bytes is not a whole number of {}-row x {} chunks",
            logits.display(),
            lmap.len(),
            h.window.scored_per_chunk(),
            h.n_vocab
        ));
    }
    let n_chunk = rows.len() / chunk_rows;
    if n_chunk > h.n_chunk {
        return Err(format!(
            "{n_chunk} logit chunks but template has {}",
            h.n_chunk
        ));
    }
    let tokens = &reference.tokens(&mmap).map_err(|e| e.to_string())?[..n_chunk * h.n_ctx];
    let meta = RefMeta {
        arch_id: h.arch_id,
        n_ctx: h.n_ctx,
        vocab: h.n_vocab,
        window: h.window,
        teacher: artifact_id(teacher)?,
        corpus: h.corpus.clone(),
        arch: "pytorch-source".into(),
    };
    let mut blocks = Vec::with_capacity(n_chunk * h.window.scored_per_chunk());
    let mut nll_sum = 0.0f64;
    for (chunk_logits, chunk) in rows
        .chunks_exact(chunk_rows)
        .zip(tokens.chunks_exact(h.n_ctx))
    {
        nll_sum += score_teacher_chunk(chunk_logits, chunk, &meta, top_k, &mut blocks)?;
    }
    write_ref(output, meta, top_k, tokens, &blocks, nll_sum)
}

/// `OUT` with `.a<rows>` inserted before its extension (`out.kldseq` ->
/// `out.a145.kldseq`).
fn append_output(output: &Path, rows: usize) -> PathBuf {
    let stem = output
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let name = match output.extension() {
        Some(ext) => format!("{stem}.a{rows}.{}", ext.to_string_lossy()),
        None => format!("{stem}.a{rows}"),
    };
    output.with_file_name(name)
}

fn score(
    model: &Path,
    ref_path: &Path,
    output: &Path,
    max_chunks: Option<usize>,
    decode: bool,
    append_rows: &[usize],
    tail_split: Option<usize>,
    score_tail: Option<usize>,
    ple_hot: Option<u64>,
    dump_token_kl: Option<&Path>,
    pin: &HotsetPin,
) -> Result<(), String> {
    let reference = KldRef::open(ref_path).map_err(|e| e.to_string())?;
    let file = std::fs::File::open(ref_path).map_err(|e| e.to_string())?;
    // SAFETY: read-only map of a file this process does not modify.
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let h = &reference.header;
    let (n_ctx, window) = (h.n_ctx, h.window);
    let n_chunk = h.n_chunk.min(max_chunks.unwrap_or(usize::MAX));
    let tokens = reference.tokens(&mmap).map_err(|e| e.to_string())?;
    if tail_split.is_some_and(|k| k >= n_ctx) {
        return Err(format!(
            "--tail-split must be below the window length {n_ctx}"
        ));
    }
    // KV capacity large enough that short-context corpora (code24, n_ctx 512) load through S1
    // and exercise SP, with the PRODUCT S1 window. S1's minimum request (1537) is not enough:
    // the admitted window's route region also carries the K1+tail cohort rows (~3.1K on the
    // SymIu4 profile), so a 1537-row window is refused as degenerate. And the window is
    // `min(S1_WINDOW_ROWS, max_seq)`, so a 4096-row `max_seq` gives a 4096-row window whose
    // route region (96 MiB on the SymIu4 profile) fits only 769 hybrid-SP rows (< the 2048
    // minimum): `sp: region fit` declines and SP never runs. The product window
    // (16,896 rows, the one a 262,144-token load admits) fits 4,507 rows on SymIu4 and 5,376 on
    // the F16 route. Logit rows stay n_ctx: scores are unchanged.
    const KLD_S1_MAX_SEQ: usize = hipfire_arch_qwen4::slowlink_admission::S1_WINDOW_ROWS;
    let max_seq = n_ctx.max(KLD_S1_MAX_SEQ);
    let mut m = Model::load_for_route(model, max_seq, n_ctx, ple_hot, pin, decode)?;
    emit_untiered_receipt(&m, output)?;
    if m.vocab != h.n_vocab {
        return Err(format!(
            "candidate vocab {} != reference vocab {}",
            m.vocab, h.n_vocab
        ));
    }
    let passes: Vec<(Option<usize>, PathBuf)> = if append_rows.is_empty() {
        vec![(None, output.to_path_buf())]
    } else {
        append_rows
            .iter()
            .map(|&r| (Some(r), append_output(output, r)))
            .collect()
    };
    for (append, output) in passes {
        let prefill = match (append, tail_split) {
            (_, Some(k)) => Prefill::TailSplit(k),
            (Some(r), None) => Prefill::Append(r),
            (None, None) => Prefill::Whole,
        };
        let route = match prefill {
            _ if decode => "decode".to_string(),
            Prefill::Append(r) => format!("append <= {r} rows"),
            Prefill::TailSplit(k) => format!("tail-split at {k} rows"),
            Prefill::Whole => "all-row".to_string(),
        };
        eprintln!(
            "qwen4_kld eval: {n_chunk} chunks x {n_ctx} ({route} route); teacher PPL {:.4} ({})",
            h.oracle.ppl, h.teacher.path
        );

        let started = Instant::now();
        let mut chunks = Vec::with_capacity(n_chunk);
        let (mut kld_sum, mut nll_sum, mut top1_hits, mut scored) =
            (0.0f64, 0.0f64, 0usize, 0usize);
        // Scored rows inside the last `--score-tail` rows of the window.
        let tail_from = score_tail.map_or(usize::MAX, |k| n_ctx.saturating_sub(k));
        let (mut tail_kld_sum, mut tail_top1_hits, mut tail_scored) = (0.0f64, 0usize, 0usize);
        // Digest of every scored logits row: equal digests mean bit-identical numerics.
        let mut digest = Sha256::new();
        let (from, to) = (window.score_from, window.score_to);
        let mut per_tok_kl: Option<Vec<f32>> = dump_token_kl.map(|_| vec![0.0f32; n_chunk * n_ctx]);
        for c in 0..n_chunk {
            let chunk = &tokens[c * n_ctx..(c + 1) * n_ctx];
            let rows = if decode {
                m.decode_rows(chunk, from, to)?
            } else {
                let mut rows = m.chunk_logits(chunk, prefill)?;
                rows.truncate(to * m.vocab);
                rows.drain(..from * m.vocab);
                rows
            };
            for v in &rows {
                digest.update(v.to_le_bytes());
            }
            let mut klds = Vec::with_capacity(window.scored_per_chunk());
            let mut chunk_nll = 0.0f64;
            for (i, pos) in (from..to).enumerate() {
                let row = &rows[i * m.vocab..(i + 1) * m.vocab];
                let block = reference.block(&mmap, c, i).map_err(|e| e.to_string())?;
                let block = TopKBlock {
                    residual_logprob: block.residual_logprob,
                    top: block.top.to_vec(),
                };
                let kl_val = kld_from_block(&block, row).map_err(|e| e.to_string())?;
                klds.push(kl_val);
                if let Some(ref mut arr) = per_tok_kl {
                    arr[c * n_ctx + pos] = kl_val as f32;
                }
                chunk_nll += nll_of(row, chunk[pos + 1] as usize).map_err(|e| e.to_string())?;
                let argmax = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32);
                let hit = usize::from(argmax == Some(block.top[0].0));
                top1_hits += hit;
                if pos >= tail_from {
                    tail_kld_sum += klds[i];
                    tail_top1_hits += hit;
                    tail_scored += 1;
                }
            }
            let n = klds.len();
            kld_sum += klds.iter().sum::<f64>();
            nll_sum += chunk_nll;
            scored += n;
            let mean_kld = klds.iter().sum::<f64>() / n as f64;
            klds.sort_by(f64::total_cmp);
            let p99_kld = klds[((n as f64 * 0.99).ceil() as usize).clamp(1, n) - 1];
            chunks.push(ChunkScore {
                mean_kld,
                p99_kld,
                mean_nll: chunk_nll / n as f64,
            });
            eprintln!(
                "  chunk {}/{n_chunk}  KLD {mean_kld:.6}  running KLD {:.6}  {:.0}s",
                c + 1,
                kld_sum / scored as f64,
                started.elapsed().as_secs_f64()
            );
            eprintln!(
                "  chunk {}/{n_chunk}  scored rows {n}  p99 KLD {p99_kld:.6}  max KLD {:.6}",
                c + 1,
                klds[n - 1]
            );
        }
        kldseq::write(&output, &chunks).map_err(|e| e.to_string())?;
        if let (Some(path), Some(arr)) = (dump_token_kl, &per_tok_kl) {
            let mut bytes = Vec::with_capacity(arr.len() * 4);
            for &v in arr {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(path, &bytes)
                .map_err(|e| format!("write --dump-token-kl {}: {e}", path.display()))?;
            eprintln!(
                "qwen4_kld eval: wrote {} per-token KLD weights ({} bytes) -> {}",
                arr.len(),
                bytes.len(),
                path.display()
            );
        }
        if let Some(k) = score_tail {
            let tail = serde_json::json!({
                "rows": tail_scored,
                "mean_kld": tail_kld_sum / tail_scored as f64,
                "top1": tail_top1_hits as f64 / tail_scored as f64,
            });
            eprintln!(
                "qwen4_kld eval: tail {k} rows: mean KLD = {:.6}  top1 = {:.4}  ({tail_scored} tokens)",
                tail_kld_sum / tail_scored as f64,
                tail_top1_hits as f64 / tail_scored as f64
            );
            let receipt = serde_json::json!({
                "route": route,
                "n_chunk": n_chunk, "n_ctx": n_ctx,
                "mean_kld": kld_sum / scored as f64,
                "top1": top1_hits as f64 / scored as f64,
                "rows": scored,
                "tail_rows_requested": k,
                "tail": tail
            });
            std::fs::write(
                format!("{}.json", output.display()),
                serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())? + "\n",
            )
            .map_err(|e| e.to_string())?;
        }
        let mean_nll = nll_sum / scored as f64;
        eprintln!(
            "qwen4_kld eval: mean KLD = {:.6}  mean NLL = {mean_nll:.6}  PPL = {:.4}  top1 = {:.4}  ({scored} tokens)  logits sha256 {:x} -> {}",
            kld_sum / scored as f64,
            mean_nll.exp(),
            top1_hits as f64 / scored as f64,
            digest.finalize(),
            output.display()
        );
    }
    if let Some(store) = m.bundle.ple_hot_store() {
        eprintln!(
            "qwen4_kld eval: ple hot store served {} rows ({} pages, {} pack reads)",
            store.hot_rows(),
            store.hot_pages(),
            store.hot_reads()
        );
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct S11Header {
    schema: String,
    n_rows: usize,
    n_vocab: usize,
    k: usize,
    corpus_sha256: String,
}

struct S11Ref<'a> {
    header: S11Header,
    index: &'a [u8],
    blocks: &'a [u8],
}

impl<'a> S11Ref<'a> {
    fn parse(data: &'a [u8]) -> Result<Self, String> {
        if data.get(..8) != Some(b"S11REF\0\x01") || data.len() < 16 {
            return Err("not an S11REF v1 file".into());
        }
        let header_len = usize::try_from(u64::from_le_bytes(data[8..16].try_into().unwrap()))
            .map_err(|_| "S11REF header length overflow")?;
        let index_start = 16usize
            .checked_add(header_len)
            .ok_or("S11REF length overflow")?;
        let header: S11Header =
            serde_json::from_slice(data.get(16..index_start).ok_or("truncated S11REF header")?)
                .map_err(|e| format!("S11REF header: {e}"))?;
        if header.schema != "subq4.calib2.s11ref.v1"
            || header.n_rows == 0
            || header.k == 0
            || header.k > header.n_vocab
        {
            return Err("invalid S11REF schema or geometry".into());
        }
        let block_bytes = header
            .k
            .checked_mul(8)
            .and_then(|n| n.checked_add(8))
            .ok_or("S11REF block length overflow")?;
        let index_bytes = header
            .n_rows
            .checked_mul(12)
            .ok_or("S11REF index overflow")?;
        let blocks_start = index_start
            .checked_add(index_bytes)
            .ok_or("S11REF index overflow")?;
        let end = header
            .n_rows
            .checked_mul(block_bytes)
            .and_then(|n| blocks_start.checked_add(n))
            .ok_or("S11REF length overflow")?;
        if end != data.len() {
            return Err("S11REF size mismatch".into());
        }
        Ok(Self {
            header,
            index: &data[index_start..blocks_start],
            blocks: &data[blocks_start..],
        })
    }

    fn index(&self, row: usize) -> [u32; 3] {
        let bytes = &self.index[row * 12..(row + 1) * 12];
        std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
    }

    fn block(&self, row: usize, block: &mut TopKBlock) -> Result<(), String> {
        let stride = 8 + 8 * self.header.k;
        let bytes = &self.blocks[row * stride..(row + 1) * stride];
        block.residual_logprob = f64::from_le_bytes(bytes[..8].try_into().unwrap());
        if block.residual_logprob.is_nan() || block.residual_logprob > 0.0 {
            return Err(format!("S11REF row {row}: invalid residual"));
        }
        block.top.clear();
        for pair in bytes[8..].chunks_exact(8) {
            let id = u32::from_le_bytes(pair[..4].try_into().unwrap());
            let lp = f32::from_le_bytes(pair[4..].try_into().unwrap());
            if id as usize >= self.header.n_vocab || lp.is_nan() || lp > 0.0 {
                return Err(format!("S11REF row {row}: invalid top-k entry"));
            }
            block.top.push((id, lp));
        }
        Ok(())
    }
}

#[derive(serde::Deserialize)]
struct S11Corpus {
    schema: String,
    sequences: Vec<S11Sequence>,
}

#[derive(serde::Deserialize)]
struct S11Sequence {
    id: String,
    tokens: Vec<u32>,
    score_positions: Vec<usize>,
    reset: Option<bool>,
    stratum: String,
    role_mask: Option<Vec<u8>>,
}

fn validate_s11_corpus(reference: &S11Ref<'_>, corpus: &S11Corpus) -> Result<usize, String> {
    if corpus.schema != "hipfire.qwen4.kl_corpus.v1" || corpus.sequences.is_empty() {
        return Err("invalid S11 corpus schema or empty corpus".into());
    }
    let mut row = 0;
    let mut n_ctx = 0;
    for (seq, s) in corpus.sequences.iter().enumerate() {
        if s.tokens.len() < 2
            || s.reset == Some(false)
            || s.tokens
                .iter()
                .any(|&t| t as usize >= reference.header.n_vocab)
        {
            return Err(format!(
                "corpus sequence {}: invalid tokens or non-cold reset",
                s.id
            ));
        }
        n_ctx = n_ctx.max(s.tokens.len());
        let mut prior = None;
        for &p in &s.score_positions {
            if p >= s.tokens.len() - 1 || prior.is_some_and(|v| p <= v) {
                return Err(format!(
                    "corpus sequence {}: invalid score position {p}",
                    s.id
                ));
            }
            if s.stratum == "assistant"
                && !s
                    .role_mask
                    .as_ref()
                    .is_some_and(|mask| mask.len() == s.tokens.len() && mask[p + 1] == 1)
            {
                return Err(format!(
                    "corpus sequence {}: scored target is not assistant content",
                    s.id
                ));
            }
            if row >= reference.header.n_rows
                || reference.index(row) != [seq as u32, p as u32, s.tokens[p + 1]]
            {
                return Err(format!(
                    "corpus differs from S11REF score index at row {row}"
                ));
            }
            prior = Some(p);
            row += 1;
        }
    }
    if row != reference.header.n_rows {
        return Err(format!(
            "corpus has {row} rows, reference has {}",
            reference.header.n_rows
        ));
    }
    Ok(n_ctx)
}

fn write_kl_npy(path: &Path, rows: &[f64]) -> Result<(), String> {
    use std::io::Write;
    let mut header = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': ({},), }}",
        rows.len()
    );
    let padding = (64 - (10 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(' ', padding));
    header.push('\n');
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    file.write_all(b"\x93NUMPY\x01\x00")
        .map_err(|e| e.to_string())?;
    file.write_all(&(header.len() as u16).to_le_bytes())
        .map_err(|e| e.to_string())?;
    file.write_all(header.as_bytes())
        .map_err(|e| e.to_string())?;
    for value in rows {
        file.write_all(&value.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    file.flush().map_err(|e| e.to_string())
}

/// Parses `START:END`: zero-based corpus sequence indices, half-open
/// `[START, END)`. Bounds against the corpus are checked by `partition_rows`.
fn parse_sequence_range(text: &str) -> Result<std::ops::Range<usize>, String> {
    let bad = || {
        format!("--sequence-range {text:?}: expected START:END with START < END (zero-based, END exclusive)")
    };
    let (start, end) = text.split_once(':').ok_or_else(bad)?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(start) || !digits(end) {
        return Err(bad());
    }
    let (start, end) = (
        start.parse::<usize>().map_err(|_| bad())?,
        end.parse::<usize>().map_err(|_| bad())?,
    );
    if start >= end {
        return Err(bad());
    }
    Ok(start..end)
}

/// Canonical (full S11REF order) score-row range of the corpus sequences in
/// `range`. Rows are laid out sequence-major, so a contiguous sequence range
/// is always a contiguous row range. Refuses an out-of-bounds range and one
/// that selects no score rows; never pads or invents rows.
fn partition_rows(
    sequences: &[S11Sequence],
    range: &std::ops::Range<usize>,
) -> Result<std::ops::Range<usize>, String> {
    if range.start >= range.end || range.end > sequences.len() {
        return Err(format!(
            "--sequence-range {}:{} out of bounds for {} corpus sequences",
            range.start,
            range.end,
            sequences.len()
        ));
    }
    let rows_of =
        |seqs: &[S11Sequence]| seqs.iter().map(|s| s.score_positions.len()).sum::<usize>();
    let start = rows_of(&sequences[..range.start]);
    let rows = rows_of(&sequences[range.clone()]);
    if rows == 0 {
        return Err(format!(
            "--sequence-range {}:{} selects no score rows",
            range.start, range.end
        ));
    }
    Ok(start..start + rows)
}

/// Scores the S11 corpus. Full mode scores every sequence and writes the full
/// `hipfire.qwen4.s11ref_klrows.v1` receipt.
///
/// `--sequence-range START:END` (a partition) runs the identical loop body over
/// the borrowed slice `corpus.sequences[START..END]` and writes only the rows of
/// those sequences (canonical rows `row_start..row_end`; output allocated for
/// exactly those rows) with the distinct
/// `hipfire.qwen4.s11ref_klrows.partition.v1` receipt, never a full-gate PASS.
/// Partition equivalence: the loop body is a function of `(sequence s, reference
/// rows of s)` only. Each iteration begins with `bundle.reset` (decode route
/// directly; cold-prefill via `chunk_logits`) and feeds only `s.tokens`, so no
/// state, logits or KL of an earlier sequence is read; the logits buffer is
/// fully rewritten by this sequence's forward before it is downloaded. Model
/// load uses the full corpus `n_ctx`, so allocations match the full run. The
/// reference block index is `row_start + rows_emitted_so_far`, the same
/// canonical row the full loop reaches at that sequence. Hence each partition's
/// rows equal the corresponding slice of the full loop's rows, and fresh-process
/// partitions that tile `0..total_sequences` concatenate to the full row array.
fn score_s11ref(
    model: &Path,
    ref_path: &Path,
    corpus_path: &Path,
    output: &Path,
    decode: bool,
    ple_hot: Option<u64>,
    smoke_seqs: Option<usize>,
    sequence_range: Option<std::ops::Range<usize>>,
    pin: &HotsetPin,
) -> Result<(), String> {
    let file = std::fs::File::open(ref_path).map_err(|e| e.to_string())?;
    // SAFETY: a read-only map of the immutable reference; parsing uses LE bytes.
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let reference = S11Ref::parse(&mmap)?;
    let corpus_bytes = std::fs::read(corpus_path).map_err(|e| e.to_string())?;
    let corpus_sha = format!("{:x}", Sha256::digest(&corpus_bytes));
    if corpus_sha != reference.header.corpus_sha256 {
        return Err("corpus SHA256 differs from S11REF header".into());
    }
    let corpus: S11Corpus = serde_json::from_slice(&corpus_bytes).map_err(|e| e.to_string())?;
    let n_ctx = validate_s11_corpus(&reference, &corpus)?;
    let total_sequences = corpus.sequences.len();
    // Selected sequences and their canonical rows; validated before the GPU load.
    let (seqs, rows) = match (&sequence_range, smoke_seqs) {
        (Some(range), _) => (range.clone(), partition_rows(&corpus.sequences, range)?),
        (None, Some(n)) => (0..n.min(total_sequences), 0..reference.header.n_rows),
        (None, None) => (0..total_sequences, 0..reference.header.n_rows),
    };
    let mut m = Model::load(model, n_ctx, n_ctx, ple_hot, pin)?;
    emit_untiered_receipt(&m, output)?;
    if m.vocab != reference.header.n_vocab {
        return Err(format!(
            "candidate vocab {} != S11REF vocab {}",
            m.vocab, reference.header.n_vocab
        ));
    }
    let mut kls = Vec::with_capacity(rows.len());
    let mut block = TopKBlock {
        residual_logprob: 0.0,
        top: Vec::with_capacity(reference.header.k),
    };
    let started = Instant::now();
    let selected = &corpus.sequences[seqs.clone()];
    let mut prefix_routes: Vec<serde_json::Value> = Vec::new();
    for s in selected {
        if decode {
            m.bundle.reset(&mut m.gpu).map_err(|e| e.to_string())?;
            let row = m.logits.sub_offset(0, m.vocab);
            let from = s.score_positions.first().copied().unwrap_or(s.tokens.len());
            if from > 0 {
                m.bundle
                    .forward_chunk_final(&mut m.gpu, &s.tokens[..from], &row, None)
                    .map_err(|e| e.to_string())?;
                // Whether this unscored prefix ran the S1 layer-major route.
                prefix_routes.push(serde_json::json!({
                    "id": s.id,
                    "prefix_rows": from,
                    "slowlink": m.bundle.slowlink_receipt(),
                }));
            }
            let to = s.score_positions.last().map_or(from, |p| p + 1);
            let mut positions = s.score_positions.iter().copied().peekable();
            for (p, &token) in s.tokens.iter().enumerate().take(to).skip(from) {
                m.bundle
                    .forward_token(&mut m.gpu, token, &row, None)
                    .map_err(|e| e.to_string())?;
                if positions.peek() == Some(&p) {
                    let logits = m.gpu.download_f32(&row).map_err(|e| e.to_string())?;
                    if logits.iter().any(|v| !v.is_finite()) {
                        return Err("non-finite decode logits".into());
                    }
                    reference.block(rows.start + kls.len(), &mut block)?;
                    kls.push(kld_from_block(&block, &logits).map_err(|e| e.to_string())?);
                    positions.next();
                }
            }
        } else {
            let logits = m.chunk_logits(&s.tokens, Prefill::Whole)?;
            for &p in &s.score_positions {
                reference.block(rows.start + kls.len(), &mut block)?;
                kls.push(
                    kld_from_block(&block, &logits[p * m.vocab..(p + 1) * m.vocab])
                        .map_err(|e| e.to_string())?,
                );
            }
        }
        let seq_rows = s.score_positions.len();
        let seq_mean = kls[kls.len() - seq_rows..].iter().sum::<f64>() / seq_rows.max(1) as f64;
        eprintln!(
            "  {}: {} rows scored, seq mean KLD {:.6}, {:.0}s",
            s.id,
            kls.len(),
            seq_mean,
            started.elapsed().as_secs_f64()
        );
    }
    if smoke_seqs.is_some() {
        if kls.iter().any(|v| !v.is_finite()) {
            return Err("non-finite KL rows".into());
        }
        // The prefix rows are kept (never a receipt) so two smoke runs compare byte for byte.
        write_kl_npy(output, &kls)?;
        eprintln!("qwen4_kld s11ref SMOKE (first {} sequences, not a gate, no receipt): mean KLD = {:.12}  ({} rows)",
            smoke_seqs.unwrap_or(0), kls.iter().sum::<f64>() / kls.len().max(1) as f64, kls.len());
        return Ok(());
    }
    if kls.len() != rows.len() || kls.iter().any(|v| !v.is_finite()) {
        return Err("invalid or incomplete KL rows".into());
    }
    write_kl_npy(output, &kls)?;
    let binary = std::env::current_exe().map_err(|e| e.to_string())?;
    let forward_tokens = selected
        .iter()
        .map(|s| {
            if decode {
                s.score_positions.last().map_or(s.tokens.len(), |p| p + 1)
            } else {
                s.tokens.len()
            }
        })
        .sum::<usize>();
    let route = if decode { "decode" } else { "cold-prefill" };
    let receipt = if sequence_range.is_some() {
        // A partition is never the full gate: distinct schema, explicit selection.
        serde_json::json!({
            "schema": "hipfire.qwen4.s11ref_klrows.partition.v1",
            "partition": true,
            "full_gate_pass": false,
            "direction": "KL(ref || hipfire)",
            "estimator": "top-k + exact reference float64 residual; saddle_quant::kld_from_block",
            "model_sha256": artifact_id(model)?.sha256,
            "ref_sha256": artifact_id(ref_path)?.sha256,
            "corpus_sha256": corpus_sha,
            "binary_sha256": artifact_id(&binary)?.sha256,
            "output_sha256": artifact_id(output)?.sha256,
            "sequence_start": seqs.start, "sequence_end": seqs.end,
            "total_sequences": total_sequences,
            "selected_sequence_ids": selected.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
            "full_rows": reference.header.n_rows,
            "row_start": rows.start, "row_end": rows.end,
            "rows": kls.len(), "n_ctx": n_ctx,
            "sequences": selected.len(),
            "forward_tokens": forward_tokens,
            "route": route,
            "slowlink_prefix_routes": prefix_routes
        })
    } else {
        serde_json::json!({
            "schema": "hipfire.qwen4.s11ref_klrows.v1",
            "direction": "KL(ref || hipfire)",
            "estimator": "top-k + exact reference float64 residual; saddle_quant::kld_from_block",
            "model_sha256": artifact_id(model)?.sha256,
            "ref_sha256": artifact_id(ref_path)?.sha256,
            "corpus_sha256": corpus_sha,
            "binary_sha256": artifact_id(&binary)?.sha256,
            "output_sha256": artifact_id(output)?.sha256,
            "rows": kls.len(), "n_ctx": n_ctx,
            "sequences": total_sequences,
            "forward_tokens": forward_tokens,
            "route": route,
            "slowlink_prefix_routes": prefix_routes
        })
    };
    std::fs::write(
        format!("{}.json", output.display()),
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| e.to_string())?;
    eprintln!(
        "qwen4_kld s11ref{}: mean KLD = {:.12}  ({} rows)",
        if sequence_range.is_some() {
            " PARTITION (not a full gate)"
        } else {
            ""
        },
        kls.iter().sum::<f64>() / kls.len() as f64,
        kls.len()
    );
    Ok(())
}

/// `speed`: TTFT of one chunked prefill of a prompt file (production
/// `forward_chunk_final`, one logits row) and C1 greedy decode tok/s
/// (`forward_token_or_argmax`, the serve decode step), `reps` fresh-state
/// repetitions in one process. Rep 0 absorbs page-cache and kernel-cache
/// warmup; the receipt keeps every rep.
fn speed(
    model: &Path,
    prompt: &Path,
    output: &Path,
    decode_tokens: usize,
    warmup: usize,
    reps: usize,
    max_prompt: Option<usize>,
    product_prompt: bool,
    pin: &HotsetPin,
) -> Result<(), String> {
    let text =
        std::fs::read_to_string(prompt).map_err(|e| format!("read {}: {e}", prompt.display()))?;
    let hfq = HfqFile::open(model).map_err(|e| e.to_string())?;
    let probe =
        Tokenizer::from_hfq_metadata(&hfq.metadata_json).map_err(|e| format!("tokenizer: {e}"))?;
    let mut terminator_ids = vec![probe.eos_id];
    if let Some(id) = probe.eot_id {
        terminator_ids.push(id);
    }
    let mut tokens = if product_prompt {
        // Match render_qwen4_prompt_cold's AR answer-mode branch. A template
        // render error is fatal, never silently replaced by a raw completion.
        let text = hipfire_runtime::tokenizer::maybe_normalize_prompt(&text);
        let template = hfq.chat_template();
        if let Some(template) = template.as_ref() {
            let rendered = hipfire_runtime::prompt_frame::JinjaChatFrame {
                tokenizer: &probe,
                template,
                system: None,
                user: &text,
                enable_thinking: false,
                bos_token: None,
                reasoning_strength: None,
                // qwen_jinja_reasoning disables thinking AND omits effort
                // for the product's answer-mode request.
                reasoning_effort: None,
            }
            .render()
            .map_err(|e| format!("qwen4 Jinja render failed: {e}"))?;
            probe.encode(&rendered)
        } else {
            hipfire_runtime::prompt_frame::ChatFrame {
                tokenizer: &probe,
                system: None,
                user: &text,
                assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::ClosedThink,
                raw: false,
            }
            .build()
        }
    } else {
        probe.encode(&text)
    };
    drop(hfq);
    drop(probe);
    if let Some(cap) = max_prompt {
        tokens.truncate(cap);
    }
    if tokens.is_empty() {
        return Err("empty prompt".into());
    }
    let n_ctx = tokens.len() + warmup + decode_tokens + 8;
    let mut m = Model::load(model, n_ctx, 1, None, pin)?;
    emit_untiered_receipt(&m, output)?;
    terminator_ids.push(m.bundle.config.eos_token_id);
    terminator_ids.sort_unstable();
    terminator_ids.dedup();
    let row = m.logits.sub_offset(0, m.vocab);
    let mut rep_rows = Vec::new();
    for rep in 0..reps {
        m.bundle.reset(&mut m.gpu).map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        m.bundle
            .forward_chunk_final(&mut m.gpu, &tokens, &row, None)
            .map_err(|e| e.to_string())?;
        let first = m.gpu.download_f32(&row).map_err(|e| e.to_string())?;
        let ttft = t0.elapsed().as_secs_f64();
        if first.iter().any(|v| !v.is_finite()) {
            return Err("non-finite prefill logits".into());
        }
        let logits_sha = {
            let mut digest = Sha256::new();
            for v in &first {
                digest.update(v.to_bits().to_le_bytes());
            }
            format!("{:x}", digest.finalize())
        };
        let mut ids = Vec::with_capacity(warmup + decode_tokens);
        let mut t1 = Instant::now();
        for i in 0..warmup + decode_tokens {
            if i == warmup {
                t1 = Instant::now();
            }
            let id = m
                .bundle
                .forward_token_or_argmax(&mut m.gpu, None, &row)
                .map_err(|e| e.to_string())?;
            ids.push(id);
        }
        m.gpu.download_f32(&row).map_err(|e| e.to_string())?;
        let decode_s = t1.elapsed().as_secs_f64();
        let tps = decode_tokens as f64 / decode_s;
        eprintln!(
            "qwen4_kld speed rep {rep}: prompt {} tokens, TTFT {:.1} ms, decode {decode_tokens} tok in {:.3} s = {tps:.2} tok/s",
            tokens.len(), ttft * 1e3, decode_s
        );
        rep_rows.push(serde_json::json!({
            "rep": rep, "ttft_ms": ttft * 1e3, "decode_tok_s": tps,
            "decode_s": decode_s, "first_ids": ids.iter().take(16).collect::<Vec<_>>(),
            "generated_ids": ids,
            "prefill_logits_sha256": logits_sha,
        }));
    }
    let binary = std::env::current_exe().map_err(|e| e.to_string())?;
    let receipt = serde_json::json!({
        "schema": "hipfire.qwen4.speed.v1",
        "model": model.display().to_string(),
        "prompt": prompt.display().to_string(),
        "prompt_sha256": artifact_id(prompt)?.sha256,
        "binary_sha256": artifact_id(&binary)?.sha256,
        "prompt_tokens": tokens.len(), "decode_tokens": decode_tokens, "warmup_tokens": warmup,
        "product_prompt": product_prompt, "prompt_ids": tokens, "terminator_ids": terminator_ids,
        "expert_vram_layers": std::env::var("HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS").ok(),
        "arch": m.gpu.arch.to_string(),
        "reps": rep_rows,
    });
    std::fs::write(
        output,
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

/// Arguments of `qwen4_kld hessian`.
struct HessianArgs {
    /// Little-endian u32 token ids (the alternative to `--slice`).
    tokens: Option<PathBuf>,
    /// Layer list, e.g. `4,24,40-44`.
    layers: String,
    n_ctx: usize,
    max_chunks: Option<usize>,
    weights: HessianWeights,
    split: WindowSplit,
    layers_per_pass: usize,
}

/// Little-endian u32 token ids of a whole file.
fn read_u32_tokens(path: &Path) -> Result<Vec<u32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "{}: {} bytes is not a whole number of u32 tokens",
            path.display(),
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

/// `hessian`: stream the token windows through the production chunk forward with the
/// routed-expert Hessian capture attached (`hipfire_arch_qwen4::hessian_capture`) and write
/// one `L{LL}.{p2,unit}.hfhs` + `L{LL}.json` per selected layer into `output`. Layers are
/// captured `--layers-per-pass` at a time (default 1): each pass replays the whole
/// window stream, then writes its layers and frees their accumulators, so a caller can
/// pipeline capture -> solve -> delete per layer. Windows are consecutive `--n-ctx` slices,
/// each prefilled from a fresh state (the `ref` convention); the tail shorter than a window
/// is dropped. The capture needs the incumbent F32 grouped MoE chain, so the symmetric IU4
/// MoE route is switched off for this process (`developer.qwen4_moe_sym_iu4 = false`).
fn hessian(
    model: &Path,
    slice: Option<&Path>,
    output: &Path,
    args: &HessianArgs,
    pin: &HotsetPin,
) -> Result<(), String> {
    use hipfire_arch_qwen4::hessian_capture::{
        check_layer_capture_clean, parse_layers, plan_passes, HessianCaptureConfig,
    };
    if args.n_ctx == 0 {
        return Err("--n-ctx must be positive".into());
    }
    let mut m = Model::load(model, args.n_ctx, 1, None, pin)?;
    // The capture reads the raw SwiGLU rows of the F32 grouped chain.
    std::sync::Arc::make_mut(&mut m.gpu.flags).qwen4_moe_sym_iu4 = Some(false);
    let (stream, source) = match (&args.tokens, slice) {
        (Some(path), None) => (read_u32_tokens(path)?, path.as_path()),
        (None, Some(slice)) => {
            let text = std::fs::read_to_string(slice)
                .map_err(|e| format!("read {}: {e}", slice.display()))?;
            (m.tokenizer.encode(&text), slice)
        }
        _ => return Err("hessian needs exactly one of --tokens FILE.u32 or --slice TEXT".into()),
    };
    if let Some(&bad) = stream.iter().find(|&&t| t as usize >= m.vocab) {
        return Err(format!(
            "token id {bad} is outside the vocabulary ({})",
            m.vocab
        ));
    }
    let n_chunk = (stream.len() / args.n_ctx).min(args.max_chunks.unwrap_or(usize::MAX));
    if n_chunk == 0 {
        return Err(format!(
            "{} tokens, fewer than n_ctx {}",
            stream.len(),
            args.n_ctx
        ));
    }
    let layers = parse_layers(&args.layers, m.bundle.config.num_hidden_layers)?;
    std::fs::create_dir_all(output).map_err(|e| format!("create {}: {e}", output.display()))?;
    for &layer in &layers {
        check_layer_capture_clean(output, layer, args.weights.acts())?;
    }
    let capture = m
        .bundle
        .new_hessian_capture(HessianCaptureConfig {
            weights: args.weights,
            split: args.split,
            window_tokens: args.n_ctx,
        })
        .map_err(|e| e.to_string())?;
    let passes = plan_passes(&layers, args.layers_per_pass);
    let geometry = capture.geometry();
    let captured_windows = (0..n_chunk).filter(|&w| args.split.accumulates(w)).count() as u64;
    let captured_tokens = captured_windows.saturating_mul(args.n_ctx as u64);
    let (acc_label, acc_gib, disk_gib) = if args.weights.acts() {
        let acts_bytes = geometry.layer_acts_bytes(captured_tokens);
        let max_pass_layers = passes.iter().map(Vec::len).max().unwrap_or(1) as u64;
        (
            format!(
                "host RAM per layer (~{:.2} GiB peak host RAM for {max_pass_layers}-layer pass)",
                (acts_bytes.saturating_mul(max_pass_layers)) as f64 / (1u64 << 30) as f64
            ),
            acts_bytes as f64 / (1u64 << 30) as f64,
            acts_bytes as f64 / (1u64 << 30) as f64,
        )
    } else {
        (
            "accumulators per layer".to_string(),
            capture.pass_device_bytes(1) as f64 / (1u64 << 30) as f64,
            (geometry.layer_file_bytes(layers[0]) * args.weights.variants() as u64) as f64
                / (1u64 << 30) as f64,
        )
    };
    eprintln!(
        "qwen4_kld hessian: {n_chunk} windows x {} tokens, layers {layers:?} in {} pass(es), \
         weights {}, split {}; {:.2} GiB {acc_label}, {:.2} GiB per layer on disk",
        args.n_ctx,
        passes.len(),
        args.weights.name(),
        args.split.name(),
        acc_gib,
        disk_gib
    );
    let model_id = artifact_id(model)?;
    let source_id = artifact_id(source)?;
    let tokens = &stream[..n_chunk * args.n_ctx];
    let row = m.logits.sub_offset(0, m.vocab);
    m.bundle
        .set_hessian_capture(Some(capture.clone()))
        .map_err(|e| e.to_string())?;
    let active_windows = (0..n_chunk).filter(|&w| args.split.accumulates(w)).count();
    if active_windows == 0 {
        return Err(format!(
            "--hess-split {} selects 0 windows from {n_chunk} chunk(s); increase --max-chunks or use --hess-split all",
            args.split.name()
        ));
    }
    let started = Instant::now();
    let result = (|| -> Result<(), String> {
        for (index, pass) in passes.iter().enumerate() {
            capture.begin_pass(&mut m.gpu, pass)?;
            for (window, chunk) in tokens.chunks_exact(args.n_ctx).enumerate() {
                // A window of the other parity contributes nothing to the accumulators: no
                // forward at all (the parity counts of the skipped half are then unknown).
                if !args.split.accumulates(window) {
                    capture.skip_window(window);
                    continue;
                }
                capture.begin_window(window);
                m.bundle.reset(&mut m.gpu).map_err(|e| e.to_string())?;
                m.bundle
                    .forward_chunk_final(&mut m.gpu, chunk, &row, None)
                    .map_err(|e| e.to_string())?;
                capture.end_window(chunk.len())?;
                eprintln!(
                    "  pass {}/{} window {}/{n_chunk}  {:.1}s",
                    index + 1,
                    passes.len(),
                    window + 1,
                    started.elapsed().as_secs_f64()
                );
            }
            let run = serde_json::json!({
                "tool": "qwen4_kld hessian",
                "engine_commit": engine_commit(),
                "arch": m.gpu.arch,
                "model": {"path": model_id.path, "sha256": model_id.sha256, "bytes": model_id.bytes},
                "tokens": {"path": source_id.path, "sha256": source_id.sha256, "bytes": source_id.bytes},
                "windows": n_chunk,
                "n_ctx": args.n_ctx,
                "pass_layers": pass,
            });
            for receipt in capture.finish_pass(&mut m.gpu, output, &run)? {
                eprintln!(
                    "qwen4_kld hessian: layer {} written ({})",
                    receipt["layer"], receipt["files"]
                );
            }
        }
        Ok(())
    })();
    let detach = m
        .bundle
        .set_hessian_capture(None)
        .map_err(|e| e.to_string());
    result.and(detach)
}

/// One outer-call schedule of `chunklogits`: `single` (one forward), `c<K>` (consecutive
/// forwards of K rows), `h<K>` (a K-row forward, then the rest), `t<K>` (everything but the
/// last K rows, then those K).
fn chunk_schedule(name: &str, n: usize) -> Result<Vec<usize>, String> {
    let k = |t: &str| -> Result<usize, String> {
        let k: usize = t
            .parse()
            .map_err(|_| format!("schedule {name}: bad rows"))?;
        if k == 0 || k >= n {
            return Err(format!("schedule {name}: rows {k} out of 1..{n}"));
        }
        Ok(k)
    };
    Ok(match name {
        "single" => vec![n],
        _ if name.starts_with('c') => {
            let k = k(&name[1..])?;
            let mut v = vec![k; n / k];
            if n % k != 0 {
                v.push(n % k);
            }
            v
        }
        _ if name.starts_with('h') => {
            let k = k(&name[1..])?;
            vec![k, n - k]
        }
        _ if name.starts_with('t') => {
            let k = k(&name[1..])?;
            vec![n - k, k]
        }
        _ => return Err(format!("unknown schedule {name}")),
    })
}

/// KL(p || q) of two logit rows over the full vocabulary in f64.
fn full_vocab_kl(p: &[f32], q: &[f32]) -> f64 {
    fn log_softmax(x: &[f32]) -> Vec<f64> {
        let max = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        let lse = x.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln() + max;
        x.iter().map(|&v| v as f64 - lse).collect()
    }
    let (lp, lq) = (log_softmax(p), log_softmax(q));
    lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
}

/// G3: the final-row logits of each prompt under every outer-call schedule against the
/// single-call reference (KL over the full vocabulary, max |difference|, byte identity).
/// Each prefill is `forward_chunk_final` calls from a freshly reset state (the ordinary
/// prefill route). The reference is run twice to prove it repeats.
fn chunklogits(
    model: &Path,
    prompts: &[PathBuf],
    max_prompt: usize,
    schedules: &[String],
    output: &Path,
    pin: &HotsetPin,
) -> Result<(), String> {
    let hfq = HfqFile::open(model).map_err(|e| e.to_string())?;
    let tok =
        Tokenizer::from_hfq_metadata(&hfq.metadata_json).map_err(|e| format!("tokenizer: {e}"))?;
    let mut sets = Vec::new();
    for path in prompts {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut ids = tok.encode(&text);
        if ids.len() < max_prompt {
            return Err(format!(
                "{}: {} tokens < --max-prompt {max_prompt}",
                path.display(),
                ids.len()
            ));
        }
        ids.truncate(max_prompt);
        sets.push(ids);
    }
    drop(tok);
    drop(hfq);
    std::fs::create_dir_all(output).map_err(|e| e.to_string())?;
    // The admitted prefill chunk follows `n_ctx`: round it up to a whole number of 256-row V2B
    // tiles so a ragged (padded) projection of the longest call has its dedicated extent.
    let mut m = Model::load(model, (max_prompt + 8).next_multiple_of(256), 1, None, pin)?;
    let row = m.logits.sub_offset(0, m.vocab);
    let mut cells = Vec::new();
    let mut worst_kl = 0f64;
    for (pi, ids) in sets.iter().enumerate() {
        let mut run = |m: &mut Model, name: &str| -> Result<Vec<f32>, String> {
            let parts = chunk_schedule(name, ids.len())?;
            m.bundle.reset(&mut m.gpu).map_err(|e| e.to_string())?;
            let mut at = 0;
            for part in parts {
                m.bundle
                    .forward_chunk_final(&mut m.gpu, &ids[at..at + part], &row, None)
                    .map_err(|e| format!("{name}: {e}"))?;
                at += part;
            }
            let v = m.gpu.download_f32(&row).map_err(|e| e.to_string())?;
            if v.iter().any(|x| !x.is_finite()) {
                return Err(format!("{name}: non-finite logits"));
            }
            Ok(v)
        };
        let reference = run(&mut m, "single")?;
        let repeat = run(&mut m, "single")?;
        let repeat2 = run(&mut m, "single")?;
        println!(
            "CHUNKLOGITS prompt={pi} single_repeat2_identical_to_repeat1={}",
            repeat2 == repeat
        );
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let ref_bytes = bytes(&reference);
        std::fs::write(output.join(format!("p{pi}-single.f32")), &ref_bytes)
            .map_err(|e| e.to_string())?;
        let sha = |b: &[u8]| format!("{:x}", Sha256::digest(b));
        println!(
            "CHUNKLOGITS prompt={pi} tokens={} schedule=single repeat_identical={} sha256={}",
            ids.len(),
            repeat == reference,
            sha(&ref_bytes)
        );
        cells.push(serde_json::json!({"prompt": pi, "schedule": "single-repeat", "identical": repeat == reference}));
        for name in schedules.iter().filter(|s| s.as_str() != "single") {
            let got = run(&mut m, name)?;
            let kl = full_vocab_kl(&reference, &got);
            let maxabs = reference
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let identical = got == reference;
            worst_kl = worst_kl.max(kl);
            let argmax = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .fold((0, f32::MIN), |a, (i, &x)| if x > a.1 { (i, x) } else { a })
                    .0
            };
            println!("CHUNKLOGITS prompt={pi} tokens={} schedule={name} kl={kl:.3e} maxabs={maxabs:.3e} identical={identical} argmax_equal={} sha256={}", ids.len(), argmax(&got) == argmax(&reference), sha(&bytes(&got)));
            cells.push(serde_json::json!({"prompt": pi, "tokens": ids.len(), "schedule": name, "kl": kl, "maxabs": maxabs, "identical": identical}));
        }
    }
    let binary = std::env::current_exe().map_err(|e| e.to_string())?;
    let receipt = serde_json::json!({
        "schema": "hipfire.qwen4.chunklogits.v1",
        "model": model.display().to_string(),
        "binary_sha256": artifact_id(&binary)?.sha256,
        "arch": m.gpu.arch.to_string(),
        "prompts": prompts.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "max_prompt": max_prompt, "worst_kl": worst_kl, "cells": cells,
    });
    std::fs::write(
        output.join("receipt.json"),
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| e.to_string())?;
    println!("CHUNKLOGITS worst_kl={worst_kl:.3e}");
    Ok(())
}

/// G2: restore-and-continue at an Open GDN stream. For each prompt and cut position `p`:
/// (1) the state-arena snapshot API: prefill `ids[..p]`, snapshot, finish the prompt (A), restore
/// the snapshot, finish again (B): A == B byte for byte; (2) the session API: a turn-end token
/// at `p - 1` makes `p` a session boundary captured MID-prefill (the stream is Open there); a
/// second prompt sharing exactly that prefix restores the pooled snapshot (`session_plan` ==
/// `p`) and continues: its final logits equal a cold prefill of the same prompt byte for byte;
/// (3) multi-turn: prefill `ids[..p]` (sealed at the prompt end), decode `MULTI_TURN_DECODE`
/// teacher-forced tokens, then prefill the rest as a second turn (the serve route,
/// `prefill_final` reusing the live prefix) and again split into two calls at an off-grid
/// row: both succeed and agree byte for byte (a Sealed cursor left behind by decode starts
/// the second turn's stream at its real position).
fn g2(
    model: &Path,
    prompts: &[PathBuf],
    max_prompt: usize,
    cuts: &[String],
    output: &Path,
    pin: &HotsetPin,
) -> Result<(), String> {
    use hipfire_runtime::arch_model::ArchModel;
    use hipfire_runtime::session_cache::{SessionCache, SessionRoute};
    let hfq = HfqFile::open(model).map_err(|e| e.to_string())?;
    let tok =
        Tokenizer::from_hfq_metadata(&hfq.metadata_json).map_err(|e| format!("tokenizer: {e}"))?;
    let mut sets = Vec::new();
    for path in prompts {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut ids = tok.encode(&text);
        if ids.len() < max_prompt {
            return Err(format!(
                "{}: {} tokens < --max-prompt {max_prompt}",
                path.display(),
                ids.len()
            ));
        }
        ids.truncate(max_prompt);
        sets.push(ids);
    }
    let cuts: Vec<usize> = cuts
        .iter()
        .map(|c| c.parse().map_err(|_| format!("bad cut {c}")))
        .collect::<Result<_, _>>()?;
    std::fs::create_dir_all(output).map_err(|e| e.to_string())?;
    let mut m = Model::load(model, (max_prompt + 8).next_multiple_of(256), 1, None, pin)?;
    let domain = hipfire_runtime::serve_contract::CacheDomain::for_model(
        &hfq,
        &tok,
        None,
        "qwen4",
        m.gpu.device_id,
    );
    drop(hfq);
    let row = m.logits.sub_offset(0, m.vocab);
    let sha = |v: &[f32]| {
        format!(
            "{:x}",
            Sha256::digest(v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
        )
    };
    let mut cells = Vec::new();
    let mut failures = 0usize;
    for (pi, base) in sets.iter().enumerate() {
        // A turn-end token absent from the prompt: it marks the session boundary only.
        let turn_end = (1..u32::MAX)
            .find(|t| !base.contains(t))
            .ok_or("no free token id")?;
        for &p in &cuts {
            if p == 0 || p + 2 > base.len() {
                return Err(format!(
                    "cut {p} outside the prompt ({} tokens)",
                    base.len()
                ));
            }
            // (1) snapshot / restore through the state arena at an Open stream.
            let n = base.len();
            m.bundle.reset(&mut m.gpu).map_err(|e| e.to_string())?;
            m.bundle
                .forward_chunk_final(&mut m.gpu, &base[..p], &row, None)
                .map_err(|e| format!("g2 prefix: {e}"))?;
            let snapshot = m
                .bundle
                .snapshot(&mut m.gpu)
                .map_err(|e| format!("g2 snapshot: {e}"))?;
            m.bundle
                .forward_chunk_final(&mut m.gpu, &base[p..n], &row, None)
                .map_err(|e| format!("g2 continue: {e}"))?;
            let a = m.gpu.download_f32(&row).map_err(|e| e.to_string())?;
            m.bundle
                .restore(&mut m.gpu, snapshot)
                .map_err(|e| format!("g2 restore: {e}"))?;
            m.bundle
                .forward_chunk_final(&mut m.gpu, &base[p..n], &row, None)
                .map_err(|e| format!("g2 continue after restore: {e}"))?;
            let b = m.gpu.download_f32(&row).map_err(|e| e.to_string())?;
            let arena_ok = a == b;
            println!(
                "G2 prompt={pi} cut={p} arena_snapshot_restore_identical={arena_ok} sha256={}",
                sha(&b)
            );

            // (3) second prefill after decode, whole vs split second turn.
            let turn2 = p + MULTI_TURN_DECODE;
            if turn2 + MULTI_TURN_SPLIT + 1 > n {
                return Err(format!("cut {p} leaves no second turn ({} tokens)", n));
            }
            // Whole arm = the serve route: a session cache, the first turn committed live
            // (prompt + decoded tokens), the second turn planned as a live continuation.
            let multi = |m: &mut Model, split: bool| -> Result<Vec<f32>, String> {
                m.bundle.reset(&mut m.gpu).map_err(|e| e.to_string())?;
                if !split {
                    m.bundle.set_turn_snapshots(false);
                    m.bundle
                        .attach_session_cache(SessionCache::new(domain.clone(), u64::MAX >> 1));
                }
                m.bundle
                    .prefill_final(&mut m.gpu, &base[..p], 0, &row)
                    .map_err(|e| format!("g2 multi-turn first prefill: {e}"))?;
                for &token in &base[p..turn2] {
                    m.bundle
                        .forward_token(&mut m.gpu, token, &row, None)
                        .map_err(|e| format!("g2 multi-turn decode: {e}"))?;
                }
                if split {
                    let mid = turn2 + MULTI_TURN_SPLIT;
                    m.bundle
                        .forward_chunk_final(&mut m.gpu, &base[turn2..mid], &row, None)
                        .map_err(|e| format!("g2 multi-turn second prefill head: {e}"))?;
                    m.bundle
                        .forward_chunk_final(&mut m.gpu, &base[mid..n], &row, None)
                        .map_err(|e| format!("g2 multi-turn second prefill tail: {e}"))?;
                } else {
                    m.bundle.session_commit_live(&base[..turn2]);
                    let reused = m.bundle.session_plan(&base[..n], SessionRoute::Ar);
                    if reused != turn2 {
                        return Err(format!(
                            "g2 multi-turn: live continuation planned {reused}, want {turn2}"
                        ));
                    }
                    let result = m
                        .bundle
                        .prefill_final(&mut m.gpu, &base[..n], reused, &row)
                        .map_err(|e| format!("g2 multi-turn second prefill: {e}"));
                    m.bundle.session_clear(&mut m.gpu);
                    result?;
                }
                m.gpu.download_f32(&row).map_err(|e| e.to_string())
            };
            let (whole, split) = match (multi(&mut m, false), multi(&mut m, true)) {
                (Ok(w), Ok(s)) => (Some(w), Some(s)),
                (w, s) => {
                    for e in [w.err(), s.err()].into_iter().flatten() {
                        println!("G2 prompt={pi} cut={p} multi_turn_error={e}");
                    }
                    (None, None)
                }
            };
            let multi_ok = whole.is_some() && whole == split;
            println!(
                "G2 prompt={pi} cut={p} multi_turn_decode={MULTI_TURN_DECODE} multi_turn_ok={multi_ok} sha256={}",
                whole.as_deref().map(sha).unwrap_or_default()
            );

            // (2) session API: boundary at p captured mid-prefill, restored by a second prompt.
            let mut first = base.clone();
            first[p - 1] = turn_end;
            let mut second: Vec<u32> = first[..p].to_vec();
            second.extend(base[p..].iter().rev());
            m.bundle.set_turn_snapshots(true);
            m.bundle.set_turn_end_token(Some(turn_end));
            m.bundle
                .attach_session_cache(SessionCache::new(domain.clone(), u64::MAX >> 1));
            let run = |m: &mut Model, prompt: &[u32], reused: usize| -> Result<Vec<f32>, String> {
                m.bundle
                    .prefill_final(&mut m.gpu, prompt, reused, &row)
                    .map_err(|e| format!("g2 prefill_final: {e}"))?;
                m.gpu.download_f32(&row).map_err(|e| e.to_string())
            };
            // Cold reference of `second` (also fills the pool with the boundary at p).
            m.bundle.reset(&mut m.gpu).map_err(|e| e.to_string())?;
            let cold = run(&mut m, &second, 0)?;
            // Publish the turn-boundary snapshots captured during the cold prefill.
            m.bundle.session_commit();
            // Drop the live state, keep the pool: the next prefill restores the snapshot.
            m.bundle.reset(&mut m.gpu).map_err(|e| e.to_string())?;
            let reused = m.bundle.session_plan(&second, SessionRoute::Ar);
            let restored = run(&mut m, &second, reused)?;
            let session_ok = cold == restored && reused == p;
            println!(
                "G2 prompt={pi} cut={p} session_reused={reused} session_restore_identical={} cold_sha256={} restored_sha256={}",
                cold == restored,
                sha(&cold),
                sha(&restored)
            );
            if !(arena_ok && session_ok && multi_ok) {
                failures += 1;
            }
            cells.push(serde_json::json!({
                "prompt": pi, "cut": p, "tokens": n,
                "arena_snapshot_restore_identical": arena_ok,
                "session_reused": reused, "session_restore_identical": cold == restored,
                "multi_turn_identical": multi_ok,
            }));
            m.bundle.set_turn_snapshots(false);
            m.bundle.session_clear(&mut m.gpu);
        }
    }
    let receipt = serde_json::json!({
        "schema": "hipfire.qwen4.g2.v2", "model": model.display().to_string(),
        "arch": m.gpu.arch.to_string(), "max_prompt": max_prompt, "failures": failures, "cells": cells,
    });
    std::fs::write(
        output.join("receipt.json"),
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| e.to_string())?;
    println!("G2 failures={failures}");
    if failures > 0 {
        return Err(format!("G2: {failures} cells failed"));
    }
    Ok(())
}

/// Teacher-forced decode steps between the two turns of G2's multi-turn leg (odd: the
/// second turn starts off the 64-row tile grid).
const MULTI_TURN_DECODE: usize = 7;
/// Rows of the second turn's first call in the split arm (off-grid).
const MULTI_TURN_SPLIT: usize = 37;

/// `restore`: in-process twin of the conformance row `qwen4-ar-sampled-restore`
/// (I2, restored == fresh, sampled). `--prompt-file` is a JSON request: the row's
/// turn 1 (`messages`, `temperature`, `top_p`, `max_tokens`, `thinking`), the
/// daemon's turn-1 reply (`reply`) and ids (`turn1_ids`), the second user
/// message (`user2`), the daemon's turn-2 ids on the cold and the live daemon
/// (`turn2_reference_ids`, `turn2_candidate_ids`), `positions` and `seed_u32`
/// (the request seed `hipfire-engine::scheduler::request_seed_for` derives from
/// the wire seed). Prompts render like the daemon's AR route (normalized
/// contents, the artifact's template, `render_messages`); sampling is the
/// legacy loop's `sample_cpu` with the artifact's recommended `top_k`.
/// Arms, each followed by `positions` turn-2 decode rows teacher-forced with
/// the reference ids (row 0 is the prefill's final row):
///   cold         fresh session cache, `prefill_final` of the whole turn-2 prompt
///                (the cold daemon's route);
///   live         fresh cache, turn 1 prefilled and sampled from the seed, committed
///                live, turn 2 planned and prefilled from the reused prefix (the
///                daemon's second request on the same conversation);
///   cold_raw     one `forward_chunk_final` of the whole prompt, no session plan;
///   chunk_split  two `forward_chunk_final` calls split at the turn-1 boundary;
///   decode_split turn 1 as a prefill plus `forward_token`s, then the suffix, no
///                session plan (the live route without the cache).
/// Every arm resets the CPU sampler RNG to the seed before turn 2 and samples each
/// row from its own logits, logging the RNG state before and after each draw.
/// OUT.json holds max|Δ|, full-vocab KL(cold || arm), argmax, sample and RNG
/// equality of each arm against `cold` per position.
fn restore(model: &Path, request: &Path, output: &Path, pin: &HotsetPin) -> Result<(), String> {
    use hipfire_runtime::arch_model::ArchModel;
    use hipfire_runtime::llama::{argmax, reset_cpu_sampler_rng, sampler_rng_snapshot};
    use hipfire_runtime::prompt_frame::{JinjaChatFrame, Message};
    use hipfire_runtime::sampler::{sample_cpu, SamplerConfig};
    use hipfire_runtime::session_cache::{SessionCache, SessionRoute};
    use hipfire_runtime::tokenizer::maybe_normalize_prompt;
    use serde_json::{json, Value};
    use std::borrow::Cow;

    let req: Value = serde_json::from_str(
        &std::fs::read_to_string(request)
            .map_err(|e| format!("read {}: {e}", request.display()))?,
    )
    .map_err(|e| format!("{}: {e}", request.display()))?;
    let field = |key: &str| req.get(key).ok_or_else(|| format!("request needs `{key}`"));
    let num = |key: &str| {
        field(key)?
            .as_f64()
            .ok_or_else(|| format!("`{key}` must be a number"))
    };
    let text = |key: &str| {
        field(key)?
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| format!("`{key}` must be a string"))
    };
    let ids = |key: &str| -> Result<Vec<u32>, String> {
        serde_json::from_value(field(key)?.clone()).map_err(|e| format!("`{key}`: {e}"))
    };
    let seed = num("seed_u32")? as u32;
    let max_tokens = num("max_tokens")? as usize;
    let positions = num("positions")? as usize;
    let thinking = req
        .get("thinking")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let daemon_turn1 = ids("turn1_ids")?;
    let reference = ids("turn2_reference_ids")?;
    let candidate = ids("turn2_candidate_ids")?;
    if positions == 0 || positions > reference.len() {
        return Err(format!(
            "`positions` must be 1..={} (the reference ids)",
            reference.len()
        ));
    }
    let mut messages: Vec<Message> = serde_json::from_value(field("messages")?.clone())
        .map_err(|e| format!("`messages`: {e}"))?;
    let turn1_messages = messages.len();
    for (role, content) in [("assistant", text("reply")?), ("user", text("user2")?)] {
        messages.push(
            serde_json::from_value(json!({"role": role, "content": content}))
                .map_err(|e| format!("{role} message: {e}"))?,
        );
    }
    for message in &mut messages {
        if !message.content.is_empty() {
            if let Cow::Owned(normalized) = maybe_normalize_prompt(&message.content) {
                message.content = normalized;
            }
        }
    }

    let hfq = HfqFile::open(model).map_err(|e| e.to_string())?;
    let tok =
        Tokenizer::from_hfq_metadata(&hfq.metadata_json).map_err(|e| format!("tokenizer: {e}"))?;
    let template = hfq
        .chat_template()
        .ok_or("the artifact has no chat_template")?;
    // The daemon's fallback: request top_k > the artifact's recommended top_k > none.
    let top_k = hfq
        .recommended_sampling()
        .and_then(|r| r.top_k)
        .filter(|&k| k > 0);
    let frame = JinjaChatFrame {
        tokenizer: &tok,
        template: &template,
        system: None,
        user: "",
        enable_thinking: thinking,
        bos_token: None,
        reasoning_strength: None,
        reasoning_effort: None,
    };
    let render = |msgs: &[Message]| {
        frame
            .render_messages(msgs, None, None)
            .map(|rendered| tok.encode(&rendered))
            .map_err(|e| format!("render: {e}"))
    };
    let p1 = render(&messages[..turn1_messages])?;
    let p2 = render(&messages)?;

    let mut m = Model::load(model, 4096, 2, None, pin)?;
    let domain = hipfire_runtime::serve_contract::CacheDomain::for_model(
        &hfq,
        &tok,
        Some(&template),
        "qwen4",
        m.gpu.device_id,
    );
    drop(hfq);
    let im_end = tok.special_token_id("<|im_end|>");
    let budget = hipfire_config::memory::session_cache_bytes();
    let prefill_row = m.logits.sub_offset(0, m.vocab);
    let decode_row = m.logits.sub_offset(m.vocab, m.vocab);
    let cfg = SamplerConfig {
        temperature: num("temperature")? as f32,
        top_p: num("top_p")? as f32,
        repeat_penalty: 1.0,
        repeat_window: 128,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        blocked_tokens: Vec::new(),
        top_k,
        min_p: None,
    };
    // The carrier's attach (`hipfire-loader` qwen4 carrier): a cache of the
    // configured budget and `<|im_end|>` as the turn end; a fresh daemon's state.
    let fresh_session = |m: &mut Model| -> Result<(), String> {
        m.bundle.session_clear(&mut m.gpu);
        m.bundle
            .attach_session_cache(SessionCache::new(domain.clone(), budget));
        m.bundle.set_turn_end_token(im_end);
        m.bundle.reset(&mut m.gpu).map_err(|e| e.to_string())
    };
    let turn2_rows = |m: &mut Model, prompt_len: usize| -> Result<Vec<Vec<f32>>, String> {
        m.bundle
            .map_ahead_for_decode(&mut m.gpu, prompt_len, max_tokens, 0);
        let mut rows = vec![m
            .gpu
            .download_f32(&prefill_row)
            .map_err(|e| e.to_string())?];
        for &token in &reference[..positions - 1] {
            m.bundle
                .forward_token_or_argmax(&mut m.gpu, Some(token), &decode_row)
                .map_err(|e| format!("turn-2 decode: {e}"))?;
            rows.push(m.gpu.download_f32(&decode_row).map_err(|e| e.to_string())?);
        }
        Ok(rows)
    };
    let chunk = |m: &mut Model, tokens: &[u32]| -> Result<(), String> {
        m.bundle
            .forward_chunk_final(&mut m.gpu, tokens, &prefill_row, None)
            .map_err(|e| format!("forward_chunk_final: {e}"))
    };

    // cold
    fresh_session(&mut m)?;
    ArchModel::session_request_write_limit(&mut m.bundle, p2.len() + max_tokens + 1);
    let cold_reused = m.bundle.session_plan(&p2, SessionRoute::Ar);
    m.bundle
        .prefill_final(&mut m.gpu, &p2, cold_reused, &prefill_row)
        .map_err(|e| format!("cold prefill: {e}"))?;
    let cold = turn2_rows(&mut m, p2.len())?;

    // live: turn 1 sampled exactly as the legacy AR loop does, then turn 2.
    fresh_session(&mut m)?;
    ArchModel::session_request_write_limit(&mut m.bundle, p1.len() + max_tokens + 1);
    let turn1_reused = m.bundle.session_plan(&p1, SessionRoute::Ar);
    m.bundle
        .prefill_final(&mut m.gpu, &p1, turn1_reused, &prefill_row)
        .map_err(|e| format!("turn-1 prefill: {e}"))?;
    m.bundle
        .map_ahead_for_decode(&mut m.gpu, p1.len(), max_tokens, 0);
    reset_cpu_sampler_rng(seed);
    let mut consumed = p1.clone();
    let mut row = m
        .gpu
        .download_f32(&prefill_row)
        .map_err(|e| e.to_string())?;
    let mut turn1 = Vec::with_capacity(max_tokens);
    for i in 0..max_tokens {
        let token = sample_cpu(&mut row, &consumed, &cfg);
        turn1.push(token);
        m.bundle
            .forward_token_or_argmax(&mut m.gpu, Some(token), &decode_row)
            .map_err(|e| format!("turn-1 decode: {e}"))?;
        consumed.push(token);
        if i + 1 < max_tokens {
            row = m.gpu.download_f32(&decode_row).map_err(|e| e.to_string())?;
        }
    }
    m.bundle.session_commit_live(&consumed);
    let boundary = consumed.len();
    let prefix_matches = p2.get(..boundary) == Some(&consumed[..]);
    let mut p2_live = consumed.clone();
    p2_live.extend_from_slice(p2.get(boundary..).unwrap_or(&[]));
    ArchModel::session_request_write_limit(&mut m.bundle, p2_live.len() + max_tokens + 1);
    let live_reused = m.bundle.session_plan(&p2_live, SessionRoute::Ar);
    m.bundle
        .prefill_final(&mut m.gpu, &p2_live, live_reused, &prefill_row)
        .map_err(|e| format!("live turn-2 prefill: {e}"))?;
    let live = turn2_rows(&mut m, p2_live.len())?;

    // cold_raw: one call, no session plan.
    fresh_session(&mut m)?;
    chunk(&mut m, &p2_live)?;
    let cold_raw = turn2_rows(&mut m, p2_live.len())?;

    // chunk_split: two calls at the turn-1 boundary.
    fresh_session(&mut m)?;
    chunk(&mut m, &p2_live[..boundary])?;
    chunk(&mut m, &p2_live[boundary..])?;
    let chunk_split = turn2_rows(&mut m, p2_live.len())?;

    // decode_split: the live route's forwards without the session cache.
    fresh_session(&mut m)?;
    chunk(&mut m, &p1)?;
    for &token in &turn1 {
        m.bundle
            .forward_token_or_argmax(&mut m.gpu, Some(token), &decode_row)
            .map_err(|e| format!("decode_split turn-1 decode: {e}"))?;
    }
    chunk(&mut m, &p2_live[boundary..])?;
    let decode_split = turn2_rows(&mut m, p2_live.len())?;
    m.bundle.session_clear(&mut m.gpu);

    // Draws: the RNG reset to the seed, one `sample_cpu` per row in order.
    let draws = |rows: &[Vec<f32>], prompt: &[u32]| -> Vec<(u32, u32, u32)> {
        reset_cpu_sampler_rng(seed);
        let mut history = prompt.to_vec();
        rows.iter()
            .enumerate()
            .map(|(k, row)| {
                let before = sampler_rng_snapshot();
                let token = sample_cpu(&mut row.clone(), &history, &cfg);
                history.push(reference[k]);
                (token, before, sampler_rng_snapshot())
            })
            .collect()
    };
    let top = |row: &[f32]| {
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        order[..5]
            .iter()
            .map(|&i| json!([i, row[i]]))
            .collect::<Vec<_>>()
    };
    let cold_draws = draws(&cold, &p2);
    let arms: [(&str, &Vec<Vec<f32>>, &[u32]); 5] = [
        ("cold", &cold, &p2),
        ("live", &live, &p2_live),
        ("cold_raw", &cold_raw, &p2_live),
        ("chunk_split", &chunk_split, &p2_live),
        ("decode_split", &decode_split, &p2_live),
    ];
    let mut report_arms = Vec::new();
    for (name, rows, prompt) in arms {
        let arm_draws = draws(rows, prompt);
        let mut cells = Vec::new();
        for k in 0..positions {
            let (a, b) = (&cold[k], &rows[k]);
            let max_abs = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let kl = full_vocab_kl(a, b);
            let (token, before, after) = arm_draws[k];
            let (cold_token, cold_before, cold_after) = cold_draws[k];
            let rng_equal = before == cold_before && after == cold_after;
            println!(
                "RESTORE arm={name} pos={k} identical={} max_abs={max_abs:.6e} kl={kl:.6e} argmax={}/{} sample={token}/{cold_token} rng={before:08x}->{after:08x} cold_rng={cold_before:08x}->{cold_after:08x} rng_equal={rng_equal}",
                a == b,
                argmax(b),
                argmax(a),
            );
            cells.push(json!({
                "pos": k, "identical": a == b, "max_abs": max_abs, "kl": kl,
                "argmax": argmax(b), "cold_argmax": argmax(a),
                "sample": token, "cold_sample": cold_token,
                "rng_before": before, "rng_after": after,
                "cold_rng_before": cold_before, "cold_rng_after": cold_after,
                "rng_equal": rng_equal, "top5": top(b),
            }));
        }
        report_arms.push(json!({"arm": name, "positions": cells}));
    }
    // The daemon's candidate stream is comparable while it agrees with the
    // reference ids the rows were teacher-forced with.
    let live_draws = draws(&live, &p2_live);
    let comparable = 1 + reference
        .iter()
        .zip(&candidate)
        .take(positions - 1)
        .take_while(|(a, b)| a == b)
        .count();
    let candidate_reproduced =
        (0..comparable.min(positions)).all(|k| live_draws[k].0 == candidate[k]);
    let reference_reproduced = (0..positions).all(|k| cold_draws[k].0 == reference[k]);
    println!(
        "RESTORE p1={} p2={} boundary={boundary} prefix_matches={prefix_matches} turn1_matches_daemon={} reused cold={cold_reused} turn1={turn1_reused} live={live_reused} top_k={top_k:?} seed={seed:08x} reference_reproduced={reference_reproduced} candidate_reproduced={candidate_reproduced} (first {comparable} positions)",
        p1.len(),
        p2.len(),
        turn1 == daemon_turn1,
    );
    let receipt = json!({
        "schema": "hipfire.qwen4.restore_twin.v1", "model": model.display().to_string(),
        "arch": m.gpu.arch.to_string(), "seed_u32": seed, "top_k": top_k,
        "temperature": cfg.temperature, "top_p": cfg.top_p,
        "p1": p1, "p2": p2, "p2_live": p2_live, "boundary": boundary,
        "prefix_matches": prefix_matches,
        "turn1": turn1, "turn1_matches_daemon": turn1 == daemon_turn1,
        "reused": {"cold": cold_reused, "turn1": turn1_reused, "live": live_reused},
        "reference_reproduced": reference_reproduced,
        "candidate_reproduced": candidate_reproduced, "candidate_comparable": comparable,
        "arms": report_arms,
    });
    std::fs::write(
        output,
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("write {}: {e}", output.display()))
}

/// Little-endian f64 rows of a 1-D `.npy` as `write_kl_npy` writes them.
fn read_kl_npy(path: &Path) -> Result<Vec<f64>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" || bytes[6] != 1 {
        return Err(format!("{}: not a version-1 .npy", path.display()));
    }
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = bytes
        .get(10..10 + header_len)
        .and_then(|h| std::str::from_utf8(h).ok())
        .ok_or_else(|| format!("{}: truncated .npy header", path.display()))?;
    if !header.contains("'<f8'") || !header.contains("'fortran_order': False") {
        return Err(format!(
            "{}: not a C-order little-endian f8 array",
            path.display()
        ));
    }
    let data = &bytes[10 + header_len..];
    if data.len() % 8 != 0 {
        return Err(format!(
            "{}: payload is not a whole number of f64 rows",
            path.display()
        ));
    }
    Ok(data
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8-byte chunk")))
        .collect())
}

/// `pair`: the S1 paired candidate-minus-beta KLD verdict over two full-gate
/// s11ref decode runs on the same reference and corpus. Per-sequence mean KL
/// first (the corpus sequence is the unit, never the token), then the paired
/// 95% t interval of candidate minus base; pass when `lo <= 0`, else
/// `hi <= +0.010`. Every row and every corpus sequence is required: a partial
/// corpus, a partition receipt, a different reference/corpus/config or a
/// corpus whose SHA differs from the receipts is refused. The report is
/// written even for a failing or refused verdict (`pass` false, `problems`).
fn pair(base: &Path, cand: &Path, corpus_path: &Path, output: &Path) -> Result<(), String> {
    let receipt_of = |npy: &Path| -> Result<serde_json::Value, String> {
        let path = format!("{}.json", npy.display());
        let text = std::fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
        serde_json::from_str(&text).map_err(|e| format!("parse {path}: {e}"))
    };
    let (rb, rc) = (receipt_of(base)?, receipt_of(cand)?);
    let corpus_bytes = std::fs::read(corpus_path).map_err(|e| e.to_string())?;
    let corpus_sha = format!("{:x}", Sha256::digest(&corpus_bytes));
    let mut problems: Vec<String> = Vec::new();
    for (arm, receipt) in [("base", &rb), ("cand", &rc)] {
        for p in slowlink_receipt::kld_receipt_problems(receipt) {
            problems.push(format!("{arm}: {p}"));
        }
        if receipt["corpus_sha256"].as_str() != Some(corpus_sha.as_str()) {
            problems.push(format!(
                "{arm}: receipt corpus_sha256 differs from the supplied corpus"
            ));
        }
    }
    problems.extend(slowlink_receipt::kld_receipts_comparable(&rb, &rc));
    let write = |report: serde_json::Value| -> Result<(), String> {
        std::fs::write(
            output,
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())? + "\n",
        )
        .map_err(|e| format!("write {}: {e}", output.display()))
    };
    let fail = |problems: Vec<String>| -> Result<(), String> {
        write(serde_json::json!({
            "schema": "hipfire.qwen4.slowlink_kld_pair.v1", "pass": false, "problems": problems,
            "base_receipt": rb, "cand_receipt": rc,
        }))?;
        Err(format!("qwen4_kld pair refused: {}", problems.join("; ")))
    };
    if !problems.is_empty() {
        return fail(problems);
    }
    let corpus: S11Corpus = serde_json::from_slice(&corpus_bytes).map_err(|e| e.to_string())?;
    let counts: Vec<usize> = corpus
        .sequences
        .iter()
        .map(|s| s.score_positions.len())
        .collect();
    let (base_rows, cand_rows) = (read_kl_npy(base)?, read_kl_npy(cand)?);
    let reduce = |rows: &[f64]| slowlink_receipt::sequence_means(rows, &counts);
    let (bm, cm) = match (reduce(&base_rows), reduce(&cand_rows)) {
        (Ok(b), Ok(c)) => (b, c),
        (b, c) => {
            let mut p = Vec::new();
            p.extend(b.err());
            p.extend(c.err());
            return fail(p);
        }
    };
    if base_rows.len() as u64 != slowlink_receipt::KLD_ROWS || cand_rows.len() != base_rows.len() {
        return fail(vec![format!(
            "row vectors are {} and {} rows, {} required",
            base_rows.len(),
            cand_rows.len(),
            slowlink_receipt::KLD_ROWS
        )]);
    }
    if bm.len() as u64 != slowlink_receipt::KLD_SEQUENCES {
        return fail(vec![format!(
            "the corpus has {} sequences, {} required",
            bm.len(),
            slowlink_receipt::KLD_SEQUENCES
        )]);
    }
    let ci = match slowlink_receipt::paired_ci(&bm, &cm) {
        Ok(ci) => ci,
        Err(e) => return fail(vec![e]),
    };
    let pass = slowlink_receipt::paired_verdict(&ci);
    write(serde_json::json!({
        "schema": "hipfire.qwen4.slowlink_kld_pair.v1",
        "pass": pass, "problems": Vec::<String>::new(),
        "rule": "per-sequence means, paired candidate-minus-base 95% t interval; pass lo<=0, else hi<=0.010",
        "sequences": ci.n, "rows": base_rows.len(),
        "mean_diff": ci.mean, "se": ci.se, "lo": ci.lo, "hi": ci.hi, "hi_limit": slowlink_receipt::KLD_HI_LIMIT,
        "base_mean": bm.iter().sum::<f64>() / bm.len() as f64,
        "cand_mean": cm.iter().sum::<f64>() / cm.len() as f64,
        "corpus_sha256": corpus_sha,
        "base_receipt": rb, "cand_receipt": rc,
        "slowlink_prefix_routes": {
            "base": rb.get("slowlink_prefix_routes").cloned().unwrap_or(serde_json::Value::Null),
            "cand": rc.get("slowlink_prefix_routes").cloned().unwrap_or(serde_json::Value::Null),
        },
    }))?;
    eprintln!(
        "qwen4_kld pair: mean diff {:+.6}, 95% CI [{:+.6}, {:+.6}] over {} sequences -> {}",
        ci.mean,
        ci.lo,
        ci.hi,
        ci.n,
        if pass { "PASS" } else { "FAIL" }
    );
    if pass {
        Ok(())
    } else {
        Err(format!(
            "paired KLD verdict failed: lo {:+.6} > 0 and hi {:+.6} > {}",
            ci.lo,
            ci.hi,
            slowlink_receipt::KLD_HI_LIMIT
        ))
    }
}

fn run_args(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mode = args.next().ok_or(USAGE)?;
    let (mut model, mut slice, mut ref_path, mut output) = (None, None, None, None);
    let (mut logits, mut teacher, mut corpus) = (None, None, None);
    let (mut n_ctx, mut top_k, mut max_chunks, mut decode) = (512usize, 256usize, None, false);
    let (mut ple_hot, mut append_rows) = (None, Vec::new());
    let mut pin = HotsetPin::default();
    let mut smoke_seqs: Option<usize> = None;
    let mut sequence_range: Option<std::ops::Range<usize>> = None;
    let (mut pair_base, mut pair_cand): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    let mut prompt_file: Option<PathBuf> = None;
    let mut product_prompt = false;
    let (mut decode_tokens, mut speed_warmup, mut reps, mut max_prompt) =
        (128usize, 8usize, 2usize, None::<usize>);
    let (mut tail_split, mut score_tail) = (None, None);
    let (mut prompts, mut schedules): (Vec<PathBuf>, Vec<String>) = (Vec::new(), Vec::new());
    let mut tokens_file: Option<PathBuf> = None;
    let mut hess_layers: Option<String> = None;
    let (mut hess_weights, mut hess_split) = (HessianWeights::Both, WindowSplit::All);
    let mut layers_per_pass = 1usize;
    let mut probe_specs: Vec<String> = Vec::new();
    let mut dump_token_kl: Option<PathBuf> = None;
    let mut min_gain: f64 = 0.0;
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
        let number = |v: String| v.parse::<usize>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            "--model" => model = Some(PathBuf::from(value()?)),
            "--slice" => slice = Some(PathBuf::from(value()?)),
            "--ref" => ref_path = Some(PathBuf::from(value()?)),
            "--output" => output = Some(PathBuf::from(value()?)),
            "--logits" => logits = Some(PathBuf::from(value()?)),
            "--teacher" => teacher = Some(PathBuf::from(value()?)),
            "--corpus" => corpus = Some(PathBuf::from(value()?)),
            "--n-ctx" => n_ctx = number(value()?)?,
            "--top-k" => top_k = number(value()?)?,
            "--max-chunks" => max_chunks = Some(number(value()?)?),
            "--decode" => decode = true,
            "--ple-hot" => ple_hot = Some(number(value()?)? as u64),
            "--hotset" => pin.sidecar = Some(PathBuf::from(value()?)),
            "--hot-budget-mib" => pin.budget_mib = Some(HotsetPin::parse_budget(&value()?)?),
            "--untiered" => pin.untiered = Some(UntieredArm::parse(&value()?)?),
            "--iu4-layers" => {
                let set = rdna_compute::LayerSet::parse(&value()?)
                    .map_err(|e| format!("--iu4-layers: {e}"))?;
                IU4_LAYERS
                    .set(set)
                    .map_err(|_| "--iu4-layers given twice".to_string())?;
            }
            "--append-rows" => {
                for rows in value()?.split(',') {
                    match number(rows.to_string())? {
                        0 => return Err("--append-rows: rows must be positive".into()),
                        rows => append_rows.push(rows),
                    }
                }
            }
            "--smoke-seqs" => smoke_seqs = Some(number(value()?)?),
            "--sequence-range" => sequence_range = Some(parse_sequence_range(&value()?)?),
            "--base" => pair_base = Some(PathBuf::from(value()?)),
            "--cand" => pair_cand = Some(PathBuf::from(value()?)),
            "--prompt-file" => prompt_file = Some(PathBuf::from(value()?)),
            "--product-prompt" => product_prompt = true,
            "--decode-tokens" => decode_tokens = number(value()?)?,
            "--speed-warmup" => speed_warmup = number(value()?)?,
            "--reps" => reps = number(value()?)?,
            "--max-prompt" => max_prompt = Some(number(value()?)?),
            "--prompts" => prompts = value()?.split(',').map(PathBuf::from).collect(),
            "--schedules" => schedules = value()?.split(',').map(str::to_owned).collect(),
            "--tokens" => tokens_file = Some(PathBuf::from(value()?)),
            "--layers" => hess_layers = Some(value()?),
            "--hess-weights" => hess_weights = HessianWeights::parse(&value()?)?,
            "--hess-split" => hess_split = WindowSplit::parse(&value()?)?,
            "--layers-per-pass" => match number(value()?)? {
                0 => return Err("--layers-per-pass must be positive".into()),
                n => layers_per_pass = n,
            },
            "--tail-split" => match number(value()?)? {
                0 => return Err("--tail-split: rows must be positive".into()),
                rows => tail_split = Some(rows),
            },
            "--score-tail" => match number(value()?)? {
                0 => return Err("--score-tail: rows must be positive".into()),
                rows => score_tail = Some(rows),
            },
            "--spec" => probe_specs.push(value()?),
            "--dump-token-kl" => dump_token_kl = Some(PathBuf::from(value()?)),
            "--min-gain" => {
                min_gain = value()?
                    .parse::<f64>()
                    .map_err(|e| format!("--min-gain: {e}"))?;
            }
            _ => return Err(format!("unknown argument {flag}\n{USAGE}")),
        }
    }
    pin.validate(&mode)?;
    if pin.untiered.is_some() && mode != "speed" && !decode {
        return Err(
            "--untiered measures the decode route (the D2 split serves decode/<=4-row only): pass --decode"
                .into(),
        );
    }
    if sequence_range.is_some() {
        if mode != "s11ref" {
            return Err("--sequence-range is only for s11ref".into());
        }
        if smoke_seqs.is_some() {
            return Err("--sequence-range and --smoke-seqs are mutually exclusive".into());
        }
    }
    if mode == "s11ref"
        && (max_chunks.is_some() || slice.is_some() || logits.is_some() || teacher.is_some())
    {
        return Err("s11ref requires the full corpus; --max-chunks, --slice, --logits and --teacher are not supported (--smoke-seqs scores a prefix and is never a gate)".into());
    }
    if !append_rows.is_empty() && (mode != "eval" || decode) {
        return Err("--append-rows is an eval route and excludes --decode".into());
    }
    if tail_split.is_some() && (mode != "eval" || decode || !append_rows.is_empty()) {
        return Err("--tail-split is an eval route and excludes --decode and --append-rows".into());
    }
    if score_tail.is_some() && (mode != "eval" || decode) {
        return Err("--score-tail is an eval option and excludes --decode".into());
    }
    let score_tail = score_tail.or(tail_split);
    match (mode.as_str(), model, slice, ref_path, output) {
        ("ref", Some(model), Some(slice), None, Some(output)) => {
            build_ref(&model, &slice, &output, n_ctx, top_k, max_chunks, &pin)
        }
        ("eval", Some(model), None, Some(ref_path), Some(output)) => score(
            &model,
            &ref_path,
            &output,
            max_chunks,
            decode,
            &append_rows,
            tail_split,
            score_tail,
            ple_hot,
            dump_token_kl.as_deref(),
            &pin,
        ),
        ("rco-probe", Some(model), None, Some(ref_path), Some(output)) => {
            rco_probe(&model, &ref_path, &output, max_chunks, &probe_specs, &pin)
        }
        ("greedy-gate", Some(model), None, Some(ref_path), Some(output)) => greedy_gate(
            &model,
            &ref_path,
            &output,
            max_chunks,
            &probe_specs,
            min_gain,
            &pin,
        ),
        ("greedy-gate-shared", Some(model), None, Some(ref_path), Some(output)) => {
            greedy_gate_shared(
                &model,
                &ref_path,
                &output,
                max_chunks,
                &probe_specs,
                min_gain,
                &pin,
            )
        }
        ("dump-final-streams", Some(model), None, Some(ref_path), Some(output)) => {
            dump_final_streams(&model, &ref_path, &output, max_chunks, &pin)
        }
        ("patch-hfq", Some(model), None, None, None) => patch_hfq_tensors(&model, &probe_specs),
        ("s11ref", Some(model), None, Some(ref_path), Some(output)) => {
            let corpus = corpus.ok_or(
                "s11ref requires --corpus CORPUS.json (prefix tokens are not stored in S11REF)",
            )?;
            score_s11ref(
                &model,
                &ref_path,
                &corpus,
                &output,
                decode,
                ple_hot,
                smoke_seqs,
                sequence_range,
                &pin,
            )
        }
        ("speed", Some(model), None, None, Some(output)) => {
            let prompt = prompt_file.ok_or("speed requires --prompt-file")?;
            speed(
                &model,
                &prompt,
                &output,
                decode_tokens,
                speed_warmup,
                reps,
                max_prompt,
                product_prompt,
                &pin,
            )
        }
        ("chunklogits", Some(model), None, None, Some(output)) => {
            let max_prompt = max_prompt.ok_or("chunklogits requires --max-prompt")?;
            if prompts.is_empty() || schedules.is_empty() {
                return Err("chunklogits requires --prompts and --schedules".into());
            }
            chunklogits(&model, &prompts, max_prompt, &schedules, &output, &pin)
        }
        ("restore", Some(model), None, None, Some(output)) => {
            let request = prompt_file.ok_or("restore requires --prompt-file REQUEST.json")?;
            restore(&model, &request, &output, &pin)
        }
        ("hessian", Some(model), slice, None, Some(output)) => {
            let layers = hess_layers.ok_or("hessian requires --layers, e.g. 4,24,40-44")?;
            hessian(
                &model,
                slice.as_deref(),
                &output,
                &HessianArgs {
                    tokens: tokens_file,
                    layers,
                    n_ctx,
                    max_chunks,
                    weights: hess_weights,
                    split: hess_split,
                    layers_per_pass,
                },
                &pin,
            )
        }
        ("g2", Some(model), None, None, Some(output)) => {
            let max_prompt = max_prompt.ok_or("g2 requires --max-prompt")?;
            if prompts.is_empty() || schedules.is_empty() {
                return Err("g2 requires --prompts and --schedules (the cut positions)".into());
            }
            g2(&model, &prompts, max_prompt, &schedules, &output, &pin)
        }
        ("pair", None, None, None, Some(output)) => {
            // CPU-only: the paired candidate-minus-beta verdict over two
            // full-gate s11ref decode receipts.
            let (Some(base), Some(cand), Some(corpus)) = (pair_base, pair_cand, corpus) else {
                return Err("pair requires --base BASE.npy --cand CAND.npy --corpus CORPUS.json --output OUT.json".into());
            };
            pair(&base, &cand, &corpus, &output)
        }
        ("ple-derive", Some(model), None, None, None) => {
            // CPU-only: writes `<model>.ple-q4` (row order) from the embedded
            // Q8 rows, bound to this exact base file; refuses an existing one.
            let report = hipfire_runtime::ple_convert::derive_q4(&model, None, &mut |p| {
                if p.total_bytes > 0 && p.done_bytes % (4 << 30) < (32 << 20) {
                    eprintln!(
                        "qwen4_kld ple-derive {}: {}/{} bytes",
                        p.phase, p.done_bytes, p.total_bytes
                    );
                }
            })?;
            eprintln!(
                "qwen4_kld ple-derive: wrote {} ({} bytes), payload sha256 {}, rows sha256 {}, {:.1} s",
                report.output.display(), report.bytes, report.payload_sha256,
                report.source_rows_sha256, report.elapsed.as_secs_f64()
            );
            Ok(())
        }
        ("import", None, None, Some(template), Some(output)) => match (logits, teacher) {
            (Some(logits), Some(teacher)) => {
                import_ref(&logits, &template, &teacher, &output, top_k)
            }
            _ => Err(USAGE.into()),
        },
        _ => Err(USAGE.into()),
    }
}

fn main() {
    if let Err(error) = run_args(std::env::args().skip(1)) {
        eprintln!("qwen4_kld: {error}");
        std::process::exit(1);
    }
}

fn rco_f16_neg8_bits(scale_bits: u16) -> u16 {
    if scale_bits == 0 {
        return 0x8000;
    }
    let exp = ((scale_bits >> 10) & 0x1f) as i32;
    let mant = scale_bits & 0x03ff;
    if exp == 0 {
        // Subnormal: multiply by 8 via f32
        let f = half::f16::from_bits(scale_bits).to_f32() * -8.0;
        half::f16::from_f32(f).to_bits()
    } else {
        let new_exp = (exp + 3).min(30) as u16;
        0x8000 | (new_exp << 10) | mant
    }
}

fn load_and_pack_qxc_side(
    dir: &Path,
    layer: usize,
    n_experts: usize,
    side: &str,
    codec_str: &str,
) -> Result<(Vec<u8>, DType), String> {
    let is_gu = side == "gu";
    let dtype = match (is_gu, codec_str) {
        (true, "w2") => DType::W2G256,
        (false, "w2") => DType::W2G128,
        (true, "w3") => DType::W3G256,
        (false, "w3") => DType::W3G128,
        (true, "mq4") => DType::MQ4G256V2,
        (false, "mq4") => DType::MQ4G128V2,
        (true, "w5") => DType::W5G256,
        (false, "w5") => DType::W5G128,
        (true, "w6") => DType::W6G256,
        (false, "w6") => DType::W6G128,
        (true, "nl3") => DType::NL3G256,
        (false, "nl3") => DType::NL3G128,
        (true, "nl4") => DType::NL4G256,
        (false, "nl4") => DType::NL4G128,
        (true, "nl2") => DType::NL234G256,
        (false, "nl2") => DType::NL234G128,
        _ => return Err(format!("unknown side/codec {side}/{codec_str}")),
    };
    let ldir = dir.join(format!("L{layer:02}"));
    let mut all_out: Vec<u8> = Vec::new();
    if codec_str == "nl2" {
        let mut hdr = [0u8; 256];
        // hot_mask (bytes 0..32) = 0; cold_mask (bytes 32..64) = all 1s for 0..n_experts.
        for e in 0..n_experts {
            hdr[32 + (e >> 3)] |= 1u8 << (e & 7);
        }
        all_out.extend_from_slice(&hdr);
    }
    for e in 0..n_experts {
        let path = ldir.join(format!("E{e:03}.qxc"));
        if !path.exists() {
            // Fallback for rare dead/unvisited experts omitted by min-tokens filter:
            // emit canonical zero-scale expert of the exact wire byte size.
            let (rows, k) = if is_gu {
                (1024usize, 2048usize)
            } else {
                (2048usize, 512usize)
            };
            let count = rows * k;
            let groups = count / 128;
            let byte_len = match codec_str {
                "mq4" => {
                    if is_gu {
                        (count / 256) * 136
                    } else {
                        groups * 68
                    }
                }
                "w2" => count / 4 + groups * 2,
                "w3" => count * 3 / 8 + groups * 2,
                "w5" => count / 2 + count / 8 + groups * 2,
                "w6" => count / 2 + count / 4 + groups * 2,
                "nl3" => groups * 48 + groups * 4 + groups * 2,
                "nl4" => groups * 64 + groups * 4 + groups * 2,
                "nl2" => groups * 32 + groups * 4 + groups * 2,
                _ => unreachable!(),
            };
            all_out.resize(all_out.len() + byte_len, 0u8);
            continue;
        }
        let buf = std::fs::read(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
        if buf.len() < 40 || &buf[0..4] != b"QXC1" {
            return Err(format!("bad QXC1 magic in {}", path.display()));
        }
        let rd_u32 = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let ver = rd_u32(4);
        let gu_rows = rd_u32(24) as usize;
        let gu_k = rd_u32(28) as usize;
        let dn_rows = rd_u32(32) as usize;
        let dn_k = rd_u32(36) as usize;
        let (gu_c, dn_c, mut off) = match ver {
            1 => (0u8, 0u8, 40usize),
            2 => (1, 1, 40),
            3 => (2, 2, 40),
            5 => (buf[40], buf[41], 42),
            _ => return Err(format!("unsupported QXC1 ver {ver}")),
        };
        let matrix_len = |rows: usize, k: usize, c: u8| -> usize {
            let count = rows * k;
            let groups = count / 128;
            match c {
                2 => groups * 2 + count / 2 + count / 8,
                1 => groups * 2 + count / 2 + count / 4,
                6 => groups * 2 + count * 3 / 8 + groups * 4,
                7 => groups * 2 + count / 2 + groups * 4,
                8 => groups * 2 + count / 4 + groups * 4,
                _ => groups * 2 + count / 2,
            }
        };
        let (rows, k, c) = if is_gu {
            (gu_rows, gu_k, gu_c)
        } else {
            off += matrix_len(gu_rows, gu_k, gu_c);
            (dn_rows, dn_k, dn_c)
        };
        let count = rows * k;
        let groups = count / 128;
        let scales_bytes = &buf[off..off + groups * 2];
        off += groups * 2;
        let mut packed = match codec_str {
            "mq4" => {
                let nibs = &buf[off..off + count / 2];
                if is_gu {
                    let g256 = count / 256;
                    let mut out = vec![0u8; g256 * 136];
                    for g in 0..g256 {
                        let dst = &mut out[g * 136..(g + 1) * 136];
                        dst[8..].copy_from_slice(&nibs[g * 128..(g + 1) * 128]);
                        for h in 0..2 {
                            let sb = u16::from_le_bytes(
                                scales_bytes[(g * 2 + h) * 2..(g * 2 + h) * 2 + 2]
                                    .try_into()
                                    .unwrap(),
                            );
                            let zb = rco_f16_neg8_bits(sb);
                            dst[h * 4..h * 4 + 2].copy_from_slice(&sb.to_le_bytes());
                            dst[h * 4 + 2..h * 4 + 4].copy_from_slice(&zb.to_le_bytes());
                            if sb == 0 {
                                dst[8 + h * 64..8 + (h + 1) * 64].fill(0x88);
                            }
                        }
                    }
                    out
                } else {
                    let mut out = vec![0u8; groups * 68];
                    for g in 0..groups {
                        let dst = &mut out[g * 68..(g + 1) * 68];
                        let sb =
                            u16::from_le_bytes(scales_bytes[g * 2..g * 2 + 2].try_into().unwrap());
                        let zb = rco_f16_neg8_bits(sb);
                        dst[0..2].copy_from_slice(&sb.to_le_bytes());
                        dst[2..4].copy_from_slice(&zb.to_le_bytes());
                        if sb == 0 {
                            dst[4..].fill(0x88);
                        } else {
                            dst[4..].copy_from_slice(&nibs[g * 64..(g + 1) * 64]);
                        }
                    }
                    out
                }
            }
            "w2" => {
                let nibs = &buf[off..off + count / 2];
                let codes_bytes = count / 4;
                let mut out = vec![0u8; codes_bytes + groups * 2];
                let (cp, sp) = out.split_at_mut(codes_bytes);
                sp.copy_from_slice(scales_bytes);
                for g in 0..groups {
                    let sb = u16::from_le_bytes(scales_bytes[g * 2..g * 2 + 2].try_into().unwrap());
                    let nib = &nibs[g * 64..(g + 1) * 64];
                    let dst = &mut cp[g * 32..(g + 1) * 32];
                    for q in 0..32 {
                        if sb == 0 {
                            dst[q] = 0xAA;
                        } else {
                            let (b0, b1) = (nib[q * 2], nib[q * 2 + 1]);
                            dst[q] = (b0 & 3)
                                | (((b0 >> 4) & 3) << 2)
                                | ((b1 & 3) << 4)
                                | (((b1 >> 4) & 3) << 6);
                        }
                    }
                }
                out
            }
            "w3" => {
                let nibs = &buf[off..off + count / 2];
                let codes_bytes = count * 3 / 8;
                let mut out = vec![0u8; codes_bytes + groups * 2];
                let (cp, sp) = out.split_at_mut(codes_bytes);
                sp.copy_from_slice(scales_bytes);
                for g in 0..groups {
                    let sb = u16::from_le_bytes(scales_bytes[g * 2..g * 2 + 2].try_into().unwrap());
                    let nib = &nibs[g * 64..(g + 1) * 64];
                    let dst = &mut cp[g * 48..(g + 1) * 48];
                    for oct in 0..16 {
                        let mut cs = [4u32; 8];
                        if sb != 0 {
                            for p in 0..4 {
                                let b = nib[oct * 4 + p];
                                cs[p * 2] = u32::from(b & 7);
                                cs[p * 2 + 1] = u32::from((b >> 4) & 7);
                            }
                        }
                        let v = cs[0]
                            | (cs[1] << 3)
                            | (cs[2] << 6)
                            | (cs[3] << 9)
                            | (cs[4] << 12)
                            | (cs[5] << 15)
                            | (cs[6] << 18)
                            | (cs[7] << 21);
                        dst[oct * 3] = (v & 0xFF) as u8;
                        dst[oct * 3 + 1] = ((v >> 8) & 0xFF) as u8;
                        dst[oct * 3 + 2] = ((v >> 16) & 0xFF) as u8;
                    }
                }
                out
            }
            "w5" => {
                let nibs = &buf[off..off + count / 2];
                let hi1 = &buf[off + count / 2..off + count / 2 + count / 8];
                let mut out = Vec::with_capacity(count / 2 + count / 8 + groups * 2);
                out.extend_from_slice(nibs);
                out.extend_from_slice(hi1);
                out.extend_from_slice(scales_bytes);
                out
            }
            "w6" => {
                let nibs = &buf[off..off + count / 2];
                let hi2 = &buf[off + count / 2..off + count / 2 + count / 4];
                let mut out = Vec::with_capacity(count / 2 + count / 4 + groups * 2);
                out.extend_from_slice(nibs);
                out.extend_from_slice(hi2);
                out.extend_from_slice(scales_bytes);
                out
            }
            "nl3" => {
                if c != 6 {
                    return Err(format!(
                        "expected NL3 codec=6 in {}, got {c}",
                        path.display()
                    ));
                }
                let codes_bytes = groups * 48;
                let codes = &buf[off..off + codes_bytes];
                let subs = &buf[off + codes_bytes..off + codes_bytes + groups * 4];
                let mut out = vec![0u8; codes_bytes + groups * 4 + groups * 2];
                let (cp, rest) = out.split_at_mut(codes_bytes);
                let (subp, sp) = rest.split_at_mut(groups * 4);
                cp.copy_from_slice(codes);
                subp.copy_from_slice(subs);
                sp.copy_from_slice(scales_bytes);
                for g in 0..groups {
                    let sb = u16::from_le_bytes(scales_bytes[g * 2..g * 2 + 2].try_into().unwrap());
                    if sb == 0 {
                        cp[g * 48..(g + 1) * 48].fill(0);
                        subp[g * 4..g * 4 + 4].fill(0);
                    }
                }
                out
            }
            "nl4" => {
                if c != 7 {
                    return Err(format!(
                        "expected NL4 codec=7 in {}, got {c}",
                        path.display()
                    ));
                }
                let nibs = &buf[off..off + count / 2];
                let subs = &buf[off + count / 2..off + count / 2 + groups * 4];
                let mut out = Vec::with_capacity(count / 2 + groups * 4 + groups * 2);
                out.extend_from_slice(nibs);
                out.extend_from_slice(subs);
                out.extend_from_slice(scales_bytes);
                out
            }
            "nl2" => {
                if c != 8 {
                    return Err(format!(
                        "expected NL2 codec=8 in {}, got {c}",
                        path.display()
                    ));
                }
                let codes = &buf[off..off + count / 4];
                let subs = &buf[off + count / 4..off + count / 4 + groups * 4];
                let mut out = Vec::with_capacity(count / 4 + groups * 4 + groups * 2);
                out.extend_from_slice(codes);
                out.extend_from_slice(subs);
                out.extend_from_slice(scales_bytes);
                out
            }
            _ => unreachable!(),
        };
        all_out.append(&mut packed);
    }
    Ok((all_out, dtype))
}

fn rco_probe(
    model: &Path,
    ref_path: &Path,
    output: &Path,
    max_chunks: Option<usize>,
    specs: &[String],
    pin: &HotsetPin,
) -> Result<(), String> {
    let reference = KldRef::open(ref_path).map_err(|e| e.to_string())?;
    let file = std::fs::File::open(ref_path).map_err(|e| e.to_string())?;
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let h = &reference.header;
    let (n_ctx, window) = (h.n_ctx, h.window);
    let n_chunk = h.n_chunk.min(max_chunks.unwrap_or(8));
    let tokens = reference.tokens(&mmap).map_err(|e| e.to_string())?;
    let (from, to) = (window.score_from, window.score_to);

    // Pre-decode TopKBlocks so scoring loop has zero mmap overhead
    let mut ref_blocks: Vec<Vec<TopKBlock>> = Vec::with_capacity(n_chunk);
    for c in 0..n_chunk {
        let mut cb = Vec::with_capacity(to - from);
        for i in 0..(to - from) {
            let b = reference.block(&mmap, c, i).map_err(|e| e.to_string())?;
            cb.push(TopKBlock {
                residual_logprob: b.residual_logprob,
                top: b.top.to_vec(),
            });
        }
        ref_blocks.push(cb);
    }

    const KLD_S1_MAX_SEQ: usize = hipfire_arch_qwen4::slowlink_admission::S1_WINDOW_ROWS;
    let max_seq = n_ctx.max(KLD_S1_MAX_SEQ);
    let mut m = Model::load_for_route(model, max_seq, n_ctx, None, pin, false)?;
    m.gpu
        .prewarm_qwen4_moe_non_mq4_experts(true, true, true, true, true, true, true)
        .map_err(|e| e.to_string())?;

    let eval_kld = |m: &mut Model| -> Result<(f64, f64), String> {
        let (mut kld_sum, mut top1, mut scored) = (0.0f64, 0usize, 0usize);
        for c in 0..n_chunk {
            let chunk = &tokens[c * n_ctx..(c + 1) * n_ctx];
            let mut rows = m.chunk_logits(chunk, Prefill::Whole)?;
            rows.truncate(to * m.vocab);
            rows.drain(..from * m.vocab);
            for (i, block) in ref_blocks[c].iter().enumerate() {
                let row = &rows[i * m.vocab..(i + 1) * m.vocab];
                kld_sum += kld_from_block(block, row).map_err(|e| e.to_string())?;
                let argmax = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx as u32);
                top1 += usize::from(argmax == Some(block.top[0].0));
                scored += 1;
            }
        }
        Ok((kld_sum / scored as f64, top1 as f64 / scored as f64))
    };

    let t0 = Instant::now();
    let (base_kld, base_top1) = eval_kld(&mut m)?;
    eprintln!(
        "rco-probe base ({n_chunk} chunks, {:.1}s): KLD={base_kld:.6} top1={base_top1:.4}",
        t0.elapsed().as_secs_f64()
    );

    let n_layers = m.bundle.config.num_hidden_layers;
    let n_experts = m.bundle.config.num_experts;
    let mut results = serde_json::Map::new();
    results.insert("base_kld".into(), serde_json::json!(base_kld));
    results.insert("base_top1".into(), serde_json::json!(base_top1));
    results.insert("n_chunks".into(), serde_json::json!(n_chunk));
    let mut layer_entries = if output.exists() {
        std::fs::read_to_string(output)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("probes").and_then(|p| p.as_object()).cloned())
            .unwrap_or_default()
    } else {
        serde_json::Map::new()
    };

    for spec in specs {
        let parts: Vec<&str> = spec.splitn(4, ':').collect();
        if parts.len() != 4 {
            return Err(format!(
                "bad --spec `{spec}`: expected LABEL:SIDE:CODEC:DIR"
            ));
        }
        let (label, side, codec, dir_str) = (parts[0], parts[1], parts[2], parts[3]);
        if layer_entries.contains_key(label) {
            eprintln!(
                "  [{label}] already present in {}, skipping",
                output.display()
            );
            continue;
        }
        let dir = Path::new(dir_str);
        let mut per_layer = serde_json::Map::new();
        for layer in 0..n_layers {
            let ldir = dir.join(format!("L{layer:02}"));
            if !ldir.join("E000.qxc").exists() {
                continue;
            }
            let ts = Instant::now();
            let (gu_raw_opt, dn_raw_opt) = if side == "both" {
                let (gc, dc) = codec
                    .split_once('+')
                    .ok_or_else(|| format!("both side expects GU+DN codec, got `{codec}`"))?;
                (
                    Some(load_and_pack_qxc_side(dir, layer, n_experts, "gu", gc)?),
                    Some(load_and_pack_qxc_side(dir, layer, n_experts, "dn", dc)?),
                )
            } else if side == "gu" {
                (
                    Some(load_and_pack_qxc_side(dir, layer, n_experts, "gu", codec)?),
                    None,
                )
            } else {
                (
                    None,
                    Some(load_and_pack_qxc_side(dir, layer, n_experts, "dn", codec)?),
                )
            };
            let gu_tensor = match gu_raw_opt {
                Some((raw, dtype)) => {
                    let mut t = m
                        .gpu
                        .upload_raw(&raw, &[raw.len()])
                        .map_err(|e| e.to_string())?;
                    t.dtype = dtype;
                    Some(t)
                }
                None => None,
            };
            let dn_tensor = match dn_raw_opt {
                Some((raw, dtype)) => {
                    let mut t = m
                        .gpu
                        .upload_raw(&raw, &[raw.len()])
                        .map_err(|e| e.to_string())?;
                    t.dtype = dtype;
                    Some(t)
                }
                None => None,
            };
            let eval_res = {
                let gu_ov = gu_tensor.as_ref();
                let dn_ov = dn_tensor.as_ref();
                let bundle = &mut m.bundle;
                let gpu = &mut m.gpu;
                let logits = &m.logits;
                let vocab = m.vocab;
                bundle.with_moe_layer_override(gpu, layer, gu_ov, dn_ov, |bundle, gpu| {
                    let (mut kld_sum, mut top1, mut scored) = (0.0f64, 0usize, 0usize);
                    for c in 0..n_chunk {
                        let chunk = &tokens[c * n_ctx..(c + 1) * n_ctx];
                        bundle.reset(gpu).map_err(|e| e.to_string())?;
                        let lview = logits.sub_offset(0, chunk.len() * vocab);
                        bundle
                            .forward_chunk(gpu, chunk, &lview, None)
                            .map_err(|e| e.to_string())?;
                        let mut rows = gpu
                            .download_f32(&all_logits_view(logits, chunk.len(), vocab))
                            .map_err(|e| e.to_string())?;
                        rows.truncate(to * vocab);
                        rows.drain(..from * vocab);
                        for (i, block) in ref_blocks[c].iter().enumerate() {
                            let row = &rows[i * vocab..(i + 1) * vocab];
                            kld_sum += kld_from_block(block, row).map_err(|e| e.to_string())?;
                            let argmax = row
                                .iter()
                                .enumerate()
                                .max_by(|a, b| a.1.total_cmp(b.1))
                                .map(|(idx, _)| idx as u32);
                            top1 += usize::from(argmax == Some(block.top[0].0));
                            scored += 1;
                        }
                    }
                    Ok((kld_sum / scored as f64, top1 as f64 / scored as f64))
                })
            };
            if let Some(t) = gu_tensor {
                let _ = m.gpu.free_tensor(t);
            }
            if let Some(t) = dn_tensor {
                let _ = m.gpu.free_tensor(t);
            }
            let (kld, top1) = eval_res?;
            let dkld = kld - base_kld;
            eprintln!(
                "  [{label}] L{layer:02}: KLD={kld:.6} (dKLD={dkld:+.6}) top1={top1:.4} ({:.2}s)",
                ts.elapsed().as_secs_f64()
            );
            per_layer.insert(
                format!("{layer}"),
                serde_json::json!({"kld": kld, "dkld": dkld, "top1": top1}),
            );
        }
        layer_entries.insert(label.to_string(), serde_json::Value::Object(per_layer));
        results.insert(
            "probes".into(),
            serde_json::Value::Object(layer_entries.clone()),
        );
        let json = serde_json::to_string_pretty(&serde_json::Value::Object(results.clone()))
            .map_err(|e| e.to_string())?;
        std::fs::write(output, json).map_err(|e| e.to_string())?;
    }
    eprintln!("rco-probe DONE -> {}", output.display());
    Ok(())
}

fn load_and_pack_qxc_single_expert(
    dir: &Path,
    layer: usize,
    expert: usize,
    side: &str,
    codec_str: &str,
) -> Result<Vec<u8>, String> {
    let is_gu = side == "gu";
    let path = dir
        .join(format!("L{layer:02}"))
        .join(format!("E{expert:03}.qxc"));
    if !path.exists() {
        let (rows, k) = if is_gu {
            (1024usize, 2048usize)
        } else {
            (2048usize, 512usize)
        };
        let groups = (rows * k) / 128;
        let byte_len = match codec_str {
            "nl3" => groups * 54,
            "nl4" => groups * 70,
            _ => {
                return Err(format!(
                    "single-expert packer only supports nl3/nl4, got {codec_str}"
                ))
            }
        };
        return Ok(vec![0u8; byte_len]);
    }
    let buf = std::fs::read(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
    if buf.len() < 42 || &buf[0..4] != b"QXC1" {
        return Err(format!("bad QXC1 magic in {}", path.display()));
    }
    let rd_u32 = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
    let ver = rd_u32(4);
    if ver != 5 {
        return Err(format!(
            "expected QXC1 v5 in {}, got v{ver}",
            path.display()
        ));
    }
    let gu_rows = rd_u32(24) as usize;
    let gu_k = rd_u32(28) as usize;
    let dn_rows = rd_u32(32) as usize;
    let dn_k = rd_u32(36) as usize;
    let (gu_c, dn_c) = (buf[40], buf[41]);
    let mut off = 42usize;
    let matrix_len = |rows: usize, k: usize, c: u8| -> Result<usize, String> {
        let count = rows * k;
        let groups = count / 128;
        match c {
            6 => Ok(groups * 2 + groups * 48 + groups * 4),
            7 => Ok(groups * 2 + count / 2 + groups * 4),
            8 => Ok(groups * 2 + count / 4 + groups * 4),
            _ => Err(format!(
                "unsupported NL codec tag {c} in {}",
                path.display()
            )),
        }
    };
    let expected_len = 42 + matrix_len(gu_rows, gu_k, gu_c)? + matrix_len(dn_rows, dn_k, dn_c)?;
    if buf.len() != expected_len {
        return Err(format!(
            "{} has {} bytes, expected {expected_len} for codec tags ({gu_c}, {dn_c})",
            path.display(),
            buf.len()
        ));
    }
    let (rows, k, c) = if is_gu {
        (gu_rows, gu_k, gu_c)
    } else {
        off += matrix_len(gu_rows, gu_k, gu_c)?;
        (dn_rows, dn_k, dn_c)
    };
    let count = rows * k;
    let groups = count / 128;
    let scales_bytes = &buf[off..off + groups * 2];
    off += groups * 2;
    match codec_str {
        "nl3" => {
            if c != 6 {
                return Err(format!(
                    "expected NL3 codec=6 in {}, got {c}",
                    path.display()
                ));
            }
            let codes_bytes = groups * 48;
            let codes = &buf[off..off + codes_bytes];
            let subs = &buf[off + codes_bytes..off + codes_bytes + groups * 4];
            let mut out = vec![0u8; codes_bytes + groups * 4 + groups * 2];
            let (cp, rest) = out.split_at_mut(codes_bytes);
            let (subp, sp) = rest.split_at_mut(groups * 4);
            cp.copy_from_slice(codes);
            subp.copy_from_slice(subs);
            sp.copy_from_slice(scales_bytes);
            for g in 0..groups {
                let sb = u16::from_le_bytes(scales_bytes[g * 2..g * 2 + 2].try_into().unwrap());
                if sb == 0 {
                    cp[g * 48..(g + 1) * 48].fill(0);
                    subp[g * 4..g * 4 + 4].fill(0);
                }
            }
            Ok(out)
        }
        "nl4" => {
            if c != 7 {
                return Err(format!(
                    "expected NL4 codec=7 in {}, got {c}",
                    path.display()
                ));
            }
            let nibs = &buf[off..off + count / 2];
            let subs = &buf[off + count / 2..off + count / 2 + groups * 4];
            let mut out = Vec::with_capacity(count / 2 + groups * 4 + groups * 2);
            out.extend_from_slice(nibs);
            out.extend_from_slice(subs);
            out.extend_from_slice(scales_bytes);
            Ok(out)
        }
        _ => Err(format!("unsupported codec {codec_str}")),
    }
}

fn load_and_pack_nl34_side(
    nl3_dir: &Path,
    nl4_dir: &Path,
    layer: usize,
    n_experts: usize,
    side: &str,
    mask: [u32; 8],
) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; 256];
    for w in 0..8 {
        out[w * 4..w * 4 + 4].copy_from_slice(&mask[w].to_le_bytes());
    }
    for e in 0..n_experts {
        let is_hot = ((mask[e >> 5] >> (e & 31)) & 1) != 0;
        let mut slab = if is_hot {
            load_and_pack_qxc_single_expert(nl4_dir, layer, e, side, "nl4")?
        } else {
            load_and_pack_qxc_single_expert(nl3_dir, layer, e, side, "nl3")?
        };
        out.append(&mut slab);
    }
    Ok(out)
}

/// Live-student sequential greedy layer gating for NL3 / NL4 / NL34 models.
/// Each `--spec` is `LABEL:NL3_DIR:NL4_DIR` (use `-` for NL4_DIR on pure-NL3 layers).
/// Overwrites each layer in-place in VRAM with zero extra allocation and commits a
/// candidate arm permanently onto the live student iff it strictly lowers dev KLD.
fn greedy_gate(
    model: &Path,
    ref_path: &Path,
    output: &Path,
    max_chunks: Option<usize>,
    specs: &[String],
    min_gain: f64,
    pin: &HotsetPin,
) -> Result<(), String> {
    if specs.is_empty() {
        return Err("greedy-gate requires at least one --spec LABEL:NL3_DIR:NL4_DIR".into());
    }
    let parsed_specs: Vec<(String, PathBuf, Option<PathBuf>)> = specs
        .iter()
        .map(|s| {
            let parts: Vec<&str> = s.splitn(3, ':').collect();
            if parts.len() != 3 {
                return Err(format!("bad --spec `{s}`: expected LABEL:NL3_DIR:NL4_DIR"));
            }
            let nl4 = if parts[2].is_empty() || parts[2] == "-" {
                None
            } else {
                Some(PathBuf::from(parts[2]))
            };
            Ok((parts[0].to_string(), PathBuf::from(parts[1]), nl4))
        })
        .collect::<Result<_, _>>()?;

    let reference = KldRef::open(ref_path).map_err(|e| e.to_string())?;
    let file = std::fs::File::open(ref_path).map_err(|e| e.to_string())?;
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let h = &reference.header;
    let (n_ctx, window) = (h.n_ctx, h.window);
    let n_chunk = h.n_chunk.min(max_chunks.unwrap_or(h.n_chunk));
    let tokens = reference.tokens(&mmap).map_err(|e| e.to_string())?;
    let (from, to) = (window.score_from, window.score_to);

    let mut ref_blocks: Vec<Vec<TopKBlock>> = Vec::with_capacity(n_chunk);
    for c in 0..n_chunk {
        let mut cb = Vec::with_capacity(to - from);
        for i in 0..(to - from) {
            let b = reference.block(&mmap, c, i).map_err(|e| e.to_string())?;
            cb.push(TopKBlock {
                residual_logprob: b.residual_logprob,
                top: b.top.to_vec(),
            });
        }
        ref_blocks.push(cb);
    }

    const KLD_S1_MAX_SEQ: usize = hipfire_arch_qwen4::slowlink_admission::S1_WINDOW_ROWS;
    let max_seq = n_ctx.max(KLD_S1_MAX_SEQ);
    let mut m = Model::load_for_route(model, max_seq, n_ctx, None, pin, false)?;

    let eval_kld = |m: &mut Model| -> Result<(f64, f64), String> {
        let (mut kld_sum, mut top1, mut scored) = (0.0f64, 0usize, 0usize);
        for c in 0..n_chunk {
            let chunk = &tokens[c * n_ctx..(c + 1) * n_ctx];
            let mut rows = m.chunk_logits(chunk, Prefill::Whole)?;
            rows.truncate(to * m.vocab);
            rows.drain(..from * m.vocab);
            for (i, block) in ref_blocks[c].iter().enumerate() {
                let row = &rows[i * m.vocab..(i + 1) * m.vocab];
                kld_sum += kld_from_block(block, row).map_err(|e| e.to_string())?;
                let argmax = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx as u32);
                top1 += usize::from(argmax == Some(block.top[0].0));
                scored += 1;
            }
        }
        Ok((kld_sum / scored as f64, top1 as f64 / scored as f64))
    };

    let t0 = Instant::now();
    let (base_kld, base_top1) = eval_kld(&mut m)?;
    let mut live_kld = base_kld;
    let mut live_top1 = base_top1;
    eprintln!(
        "greedy-gate base ({n_chunk} chunks, {:.1}s): KLD={base_kld:.6} top1={base_top1:.4}",
        t0.elapsed().as_secs_f64()
    );

    let n_layers = m.bundle.config.num_hidden_layers;
    let n_experts = m.bundle.config.num_experts;
    let mut per_layer = serde_json::Map::new();
    let mut accepted = 0usize;

    for layer in 0..n_layers {
        let (gu_dt, dn_dt) = m.bundle.moe_layer_dtypes(layer)?;
        let mask_opt = m.bundle.moe_layer_nl34_mask(&m.gpu, layer)?;
        let (orig_gu, orig_dn) = m.bundle.snapshot_moe_layer_bytes(&m.gpu, layer)?;

        let mut best_label = "base".to_string();
        let mut best_kld = live_kld;
        let mut best_top1 = live_top1;
        let mut best_bytes: Option<(Vec<u8>, Vec<u8>)> = None;
        let mut arm_scores = serde_json::Map::new();

        for (label, nl3_dir, nl4_dir_opt) in &parsed_specs {
            let l_nl3 = nl3_dir.join(format!("L{layer:02}")).join("E000.qxc");
            if !l_nl3.exists() {
                continue;
            }
            let (cand_gu, cand_dn) = match (gu_dt, dn_dt, mask_opt) {
                (DType::NL34G256, DType::NL34G128, Some(mask)) => {
                    let nl4_dir = nl4_dir_opt.as_deref().ok_or_else(|| {
                        format!("L{layer:02} is NL34 but spec `{label}` has no NL4_DIR")
                    })?;
                    if !nl4_dir
                        .join(format!("L{layer:02}"))
                        .join("E000.qxc")
                        .exists()
                    {
                        continue;
                    }
                    (
                        load_and_pack_nl34_side(nl3_dir, nl4_dir, layer, n_experts, "gu", mask)?,
                        load_and_pack_nl34_side(nl3_dir, nl4_dir, layer, n_experts, "dn", mask)?,
                    )
                }
                (DType::NL3G256, DType::NL3G128, None) => (
                    load_and_pack_qxc_side(nl3_dir, layer, n_experts, "gu", "nl3")?.0,
                    load_and_pack_qxc_side(nl3_dir, layer, n_experts, "dn", "nl3")?.0,
                ),
                (DType::NL4G256, DType::NL4G128, None) => {
                    let nl4_dir = nl4_dir_opt.as_deref().unwrap_or(nl3_dir.as_path());
                    (
                        load_and_pack_qxc_side(nl4_dir, layer, n_experts, "gu", "nl4")?.0,
                        load_and_pack_qxc_side(nl4_dir, layer, n_experts, "dn", "nl4")?.0,
                    )
                }
                _ => {
                    return Err(format!(
                        "greedy-gate L{layer:02}: unsupported layer dtypes ({gu_dt:?}, {dn_dt:?})"
                    ));
                }
            };

            let ts = Instant::now();
            m.bundle
                .overwrite_moe_layer_bytes(&m.gpu, layer, &cand_gu, &cand_dn)?;
            let (kld, top1) = eval_kld(&mut m)?;
            let dkld = kld - live_kld;
            eprintln!(
                "  L{layer:02} [{label}]: KLD={kld:.6} (dKLD={dkld:+.6} vs live={live_kld:.6}) top1={top1:.4} ({:.2}s)",
                ts.elapsed().as_secs_f64()
            );
            arm_scores.insert(
                label.clone(),
                serde_json::json!({"kld": kld, "dkld": dkld, "top1": top1}),
            );
            if kld + min_gain < best_kld {
                best_kld = kld;
                best_top1 = top1;
                best_label = label.clone();
                best_bytes = Some((cand_gu, cand_dn));
            }
        }

        if let Some((win_gu, win_dn)) = best_bytes {
            m.bundle
                .overwrite_moe_layer_bytes(&m.gpu, layer, &win_gu, &win_dn)?;
            let delta = best_kld - live_kld;
            live_kld = best_kld;
            live_top1 = best_top1;
            accepted += 1;
            eprintln!(
                "  => L{layer:02} COMMIT [{best_label}]: live KLD={live_kld:.6} ({delta:+.6}, total={:+.6})",
                live_kld - base_kld
            );
        } else {
            m.bundle
                .overwrite_moe_layer_bytes(&m.gpu, layer, &orig_gu, &orig_dn)?;
            eprintln!("  => L{layer:02} KEEP [base]: live KLD={live_kld:.6}");
        }

        per_layer.insert(
            format!("{layer}"),
            serde_json::json!({
                "winner": best_label,
                "live_kld": live_kld,
                "live_top1": live_top1,
                "arms": arm_scores,
            }),
        );
        let out_obj = serde_json::json!({
            "base_kld": base_kld,
            "base_top1": base_top1,
            "final_kld": live_kld,
            "final_top1": live_top1,
            "delta_kld": live_kld - base_kld,
            "n_chunks": n_chunk,
            "accepted_layers": accepted,
            "per_layer": per_layer,
        });
        std::fs::write(
            output,
            serde_json::to_string_pretty(&out_obj).map_err(|e| e.to_string())? + "\n",
        )
        .map_err(|e| e.to_string())?;
    }
    eprintln!(
        "greedy-gate DONE: {accepted}/{n_layers} layers accepted, live KLD {base_kld:.6} -> {live_kld:.6} ({:+.6}) -> {}",
        live_kld - base_kld,
        output.display()
    );
    Ok(())
}

/// Sequential live-student greedy gate over BF16 `shared_expert` compensation arms.
/// Each `--spec LABEL:DIR` points to a root directory containing `L{layer:02}/` with
/// any subset of `{gate_proj,up_proj,down_proj,shared_expert_gate}.bf16` (omitted files
/// keep the layer's original tensor). Refreshes INT8 and F16 shadows in-place on every swap
/// and commits the winning arm permanently onto the live student iff it lowers dev KLD by
/// more than `min_gain`.
fn greedy_gate_shared(
    model: &Path,
    ref_path: &Path,
    output: &Path,
    max_chunks: Option<usize>,
    specs: &[String],
    min_gain: f64,
    pin: &HotsetPin,
) -> Result<(), String> {
    if specs.is_empty() {
        return Err("greedy-gate-shared requires at least one --spec LABEL:DIR".into());
    }
    let parsed_specs: Vec<(String, PathBuf)> = specs
        .iter()
        .map(|s| {
            let (label, dir) = s
                .split_once(':')
                .ok_or_else(|| format!("bad --spec `{s}`: expected LABEL:DIR"))?;
            Ok((label.to_string(), PathBuf::from(dir)))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let reference = KldRef::open(ref_path).map_err(|e| e.to_string())?;
    let file = std::fs::File::open(ref_path).map_err(|e| e.to_string())?;
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let h = &reference.header;
    let (n_ctx, window) = (h.n_ctx, h.window);
    let n_chunk = h.n_chunk.min(max_chunks.unwrap_or(h.n_chunk));
    let tokens = reference.tokens(&mmap).map_err(|e| e.to_string())?;
    let (from, to) = (window.score_from, window.score_to);

    let mut ref_blocks: Vec<Vec<TopKBlock>> = Vec::with_capacity(n_chunk);
    for c in 0..n_chunk {
        let mut cb = Vec::with_capacity(to - from);
        for i in 0..(to - from) {
            let b = reference.block(&mmap, c, i).map_err(|e| e.to_string())?;
            cb.push(TopKBlock {
                residual_logprob: b.residual_logprob,
                top: b.top.to_vec(),
            });
        }
        ref_blocks.push(cb);
    }

    const KLD_S1_MAX_SEQ: usize = hipfire_arch_qwen4::slowlink_admission::S1_WINDOW_ROWS;
    let max_seq = n_ctx.max(KLD_S1_MAX_SEQ);
    let mut m = Model::load_for_route(model, max_seq, n_ctx, None, pin, false)?;

    let eval_kld = |m: &mut Model| -> Result<(f64, f64), String> {
        let (mut kld_sum, mut top1, mut scored) = (0.0f64, 0usize, 0usize);
        for c in 0..n_chunk {
            let chunk = &tokens[c * n_ctx..(c + 1) * n_ctx];
            let mut rows = m.chunk_logits(chunk, Prefill::Whole)?;
            rows.truncate(to * m.vocab);
            rows.drain(..from * m.vocab);
            for (i, block) in ref_blocks[c].iter().enumerate() {
                let row = &rows[i * m.vocab..(i + 1) * m.vocab];
                kld_sum += kld_from_block(block, row).map_err(|e| e.to_string())?;
                let argmax = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx as u32);
                top1 += usize::from(argmax == Some(block.top[0].0));
                scored += 1;
            }
        }
        Ok((kld_sum / scored as f64, top1 as f64 / scored as f64))
    };

    let t0 = Instant::now();
    let (base_kld, base_top1) = eval_kld(&mut m)?;
    let mut live_kld = base_kld;
    let mut live_top1 = base_top1;
    eprintln!(
        "greedy-gate-shared base ({n_chunk} chunks, {:.1}s): KLD={base_kld:.6} top1={base_top1:.4}",
        t0.elapsed().as_secs_f64()
    );

    let n_layers = m.bundle.config.num_hidden_layers;
    let mut per_layer = serde_json::Map::new();
    let mut accepted = 0usize;

    for layer in 0..n_layers {
        let (orig_g, orig_u, orig_d, orig_s) =
            m.bundle.snapshot_shared_expert_bytes(&m.gpu, layer)?;

        let mut best_label = "base".to_string();
        let mut best_kld = live_kld;
        let mut best_top1 = live_top1;
        let mut best_bytes: Option<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> = None;
        let mut arm_scores = serde_json::Map::new();

        for (label, root_dir) in &parsed_specs {
            let ldir = root_dir.join(format!("L{layer:02}"));
            if !ldir.is_dir() {
                continue;
            }
            let load_or = |fname: &str, orig: &[u8]| -> Result<(Vec<u8>, bool), String> {
                let p = ldir.join(fname);
                if p.exists() {
                    let b = std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                    Ok((b, true))
                } else {
                    Ok((orig.to_vec(), false))
                }
            };
            let (cg, hg) = load_or("gate_proj.bf16", &orig_g)?;
            let (cu, hu) = load_or("up_proj.bf16", &orig_u)?;
            let (cd, hd) = load_or("down_proj.bf16", &orig_d)?;
            let (cs, hs) = load_or("shared_expert_gate.bf16", &orig_s)?;
            if !(hg || hu || hd || hs) {
                continue;
            }

            let ts = Instant::now();
            m.bundle
                .overwrite_shared_expert_bytes(&mut m.gpu, layer, &cg, &cu, &cd, &cs)?;
            let (kld, top1) = eval_kld(&mut m)?;
            let dkld = kld - live_kld;
            eprintln!(
                "  L{layer:02} [{label}]: KLD={kld:.6} (dKLD={dkld:+.6} vs live={live_kld:.6}) top1={top1:.4} ({:.2}s)",
                ts.elapsed().as_secs_f64()
            );
            arm_scores.insert(
                label.clone(),
                serde_json::json!({"kld": kld, "dkld": dkld, "top1": top1}),
            );
            if kld + min_gain < best_kld {
                best_kld = kld;
                best_top1 = top1;
                best_label = label.clone();
                best_bytes = Some((cg, cu, cd, cs));
            }
        }

        if let Some((wg, wu, wd, ws)) = best_bytes {
            m.bundle
                .overwrite_shared_expert_bytes(&mut m.gpu, layer, &wg, &wu, &wd, &ws)?;
            let delta = best_kld - live_kld;
            live_kld = best_kld;
            live_top1 = best_top1;
            accepted += 1;
            eprintln!(
                "  => L{layer:02} COMMIT [{best_label}]: live KLD={live_kld:.6} ({delta:+.6}, total={:+.6})",
                live_kld - base_kld
            );
        } else {
            m.bundle.overwrite_shared_expert_bytes(
                &mut m.gpu, layer, &orig_g, &orig_u, &orig_d, &orig_s,
            )?;
            eprintln!("  => L{layer:02} KEEP [base]: live KLD={live_kld:.6}");
        }

        per_layer.insert(
            format!("{layer}"),
            serde_json::json!({
                "winner": best_label,
                "live_kld": live_kld,
                "live_top1": live_top1,
                "arms": arm_scores,
            }),
        );
        let out_obj = serde_json::json!({
            "base_kld": base_kld,
            "base_top1": base_top1,
            "final_kld": live_kld,
            "final_top1": live_top1,
            "delta_kld": live_kld - base_kld,
            "n_chunks": n_chunk,
            "accepted_layers": accepted,
            "per_layer": per_layer,
        });
        std::fs::write(
            output,
            serde_json::to_string_pretty(&out_obj).map_err(|e| e.to_string())? + "\n",
        )
        .map_err(|e| e.to_string())?;
    }
    eprintln!(
        "greedy-gate-shared DONE: {accepted}/{n_layers} layers accepted, live KLD {base_kld:.6} -> {live_kld:.6} ({:+.6}) -> {}",
        live_kld - base_kld,
        output.display()
    );
    Ok(())
}

/// Dump final residual streams `[N_scored, wide]` (BF16), compact teacher top-K
/// targets `teacher.bin`, and resident `final_hyper` + `lm_head` weights into
/// `output` directory for external pure-HIP end-to-end KL tuning.
fn dump_final_streams(
    model: &Path,
    ref_path: &Path,
    output: &Path,
    max_chunks: Option<usize>,
    pin: &HotsetPin,
) -> Result<(), String> {
    use std::io::Write;

    let reference = KldRef::open(ref_path).map_err(|e| e.to_string())?;
    let file = std::fs::File::open(ref_path).map_err(|e| e.to_string())?;
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let h = &reference.header;
    let (n_ctx, window) = (h.n_ctx, h.window);
    let n_chunk = h.n_chunk.min(max_chunks.unwrap_or(h.n_chunk));
    let tokens = reference.tokens(&mmap).map_err(|e| e.to_string())?;
    let (from, to) = (window.score_from, window.score_to);
    let scored_per_chunk = to - from;
    let total_scored = n_chunk * scored_per_chunk;

    const KLD_S1_MAX_SEQ: usize = hipfire_arch_qwen4::slowlink_admission::S1_WINDOW_ROWS;
    let max_seq = n_ctx.max(KLD_S1_MAX_SEQ);
    let mut m = Model::load_for_route(model, max_seq, n_ctx, None, pin, false)?;
    std::fs::create_dir_all(output).map_err(|e| e.to_string())?;
    if !output.join("lm_head.raw").exists() {
        m.bundle.dump_final_hyper_and_lm_head(&m.gpu, output)?;
    }

    let wide = m.bundle.config.hidden_size * m.bundle.config.hc_count;
    let mut streams_f = std::io::BufWriter::new(
        std::fs::File::create(output.join("streams.bf16")).map_err(|e| e.to_string())?,
    );
    let mut teacher_f = std::io::BufWriter::new(
        std::fs::File::create(output.join("teacher.bin")).map_err(|e| e.to_string())?,
    );

    let (mut kld_sum, mut top1, mut scored) = (0.0f64, 0usize, 0usize);
    let t0 = Instant::now();
    for c in 0..n_chunk {
        let chunk = &tokens[c * n_ctx..(c + 1) * n_ctx];
        let mut rows = m.chunk_logits(chunk, Prefill::Whole)?;
        let chunk_streams = m.bundle.download_final_streams_bf16(&m.gpu, chunk.len())?;
        // Write scored rows [from..to)
        let s_slice = &chunk_streams[from * wide..to * wide];
        let s_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(s_slice.as_ptr() as *const u8, s_slice.len() * 2) };
        streams_f.write_all(s_bytes).map_err(|e| e.to_string())?;

        rows.truncate(to * m.vocab);
        rows.drain(..from * m.vocab);
        for i in 0..scored_per_chunk {
            let b = reference.block(&mmap, c, i).map_err(|e| e.to_string())?;
            let tb = TopKBlock {
                residual_logprob: b.residual_logprob,
                top: b.top.to_vec(),
            };
            let row = &rows[i * m.vocab..(i + 1) * m.vocab];
            kld_sum += kld_from_block(&tb, row).map_err(|e| e.to_string())?;
            let argmax = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx as u32);
            top1 += usize::from(argmax == Some(b.top[0].0));
            scored += 1;

            // teacher.bin record: f32 res_logp, u32 k, [u32 id; 256], [f32 logp; 256]
            let res_f32 = b.residual_logprob as f32;
            teacher_f
                .write_all(&res_f32.to_le_bytes())
                .map_err(|e| e.to_string())?;
            let mut ids = [0u32; 256];
            let mut lps = [-1e30f32; 256];
            let kk = b.top.len().min(256);
            for j in 0..kk {
                ids[j] = b.top[j].0;
                lps[j] = b.top[j].1;
            }
            for x in &ids {
                teacher_f
                    .write_all(&x.to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
            for x in &lps {
                teacher_f
                    .write_all(&x.to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
        }
        if (c + 1) % 32 == 0 || c + 1 == n_chunk {
            eprintln!(
                "dump-final-streams: {}/{n_chunk} chunks ({scored}/{total_scored} tok) KLD={:.6} top1={:.4} ({:.1}s)",
                c + 1,
                kld_sum / scored as f64,
                top1 as f64 / scored as f64,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    streams_f.flush().map_err(|e| e.to_string())?;
    teacher_f.flush().map_err(|e| e.to_string())?;
    let meta = serde_json::json!({
        "n_tokens": scored,
        "n_chunks": n_chunk,
        "wide": wide,
        "hidden": m.bundle.config.hidden_size,
        "branches": m.bundle.config.hc_count,
        "low_rank": m.bundle.config.hc_lowrank,
        "vocab": m.vocab,
        "base_kld": kld_sum / scored as f64,
        "base_top1": top1 as f64 / scored as f64,
    });
    std::fs::write(
        output.join("meta.json"),
        serde_json::to_string_pretty(&meta).unwrap() + "\n",
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

/// Patch raw tensor payloads in-place inside an existing HFQ container.
/// Each `--spec` is `TENSOR_NAME:RAW_FILE_PATH` (exact byte length verified).
fn patch_hfq_tensors(model: &Path, specs: &[String]) -> Result<(), String> {
    use std::io::{Seek, SeekFrom, Write};

    if specs.is_empty() {
        return Err("patch-hfq requires at least one --spec TENSOR_NAME:RAW_FILE".into());
    }
    let hfq = hipfire_runtime::hfq::HfqFile::open(model)
        .map_err(|e| format!("open {}: {e}", model.display()))?;
    let mut patches: Vec<(String, u64, Vec<u8>)> = Vec::new();
    for spec in specs {
        let (tname, fpath) = spec
            .split_once(':')
            .ok_or_else(|| format!("bad --spec `{spec}`: expected TENSOR_NAME:RAW_FILE"))?;
        let info = hfq
            .tensor_infos()
            .iter()
            .find(|t| t.name == tname)
            .ok_or_else(|| format!("tensor `{tname}` not found in {}", model.display()))?;
        let data = std::fs::read(fpath).map_err(|e| format!("read {fpath}: {e}"))?;
        if data.len() != info.data_size {
            return Err(format!(
                "tensor `{tname}` size mismatch: patch {} != hfq {}",
                data.len(),
                info.data_size
            ));
        }
        patches.push((tname.to_string(), info.data_offset as u64, data));
    }
    drop(hfq);
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(model)
        .map_err(|e| format!("open rw {}: {e}", model.display()))?;
    for (tname, off, data) in patches {
        f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
        f.write_all(&data).map_err(|e| e.to_string())?;
        eprintln!(
            "patch-hfq: wrote `{tname}` ({} bytes at offset {off})",
            data.len()
        );
    }
    f.sync_all().map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod pinned_control_tests {
    use super::*;

    #[test]
    fn pinned_cli_budget_is_checked_without_loading_a_model() {
        assert!(HotsetPin::default().validate("import").is_ok());
        for bad in [
            "",
            "0",
            "-1",
            "bad",
            "17592186044416",
            "18446744073709551616",
        ] {
            assert!(HotsetPin::parse_budget(bad).is_err(), "{bad}");
            assert!(run_args(
                ["eval", "--hot-budget-mib", bad]
                    .into_iter()
                    .map(str::to_owned)
            )
            .is_err());
        }
        let pin = HotsetPin {
            budget_mib: Some(HotsetPin::parse_budget("6000").unwrap()),
            sidecar: Some(PathBuf::from("bound.expert-hotset")),
            untiered: None,
        };
        assert_eq!(pin.budget_mib, Some(6000));
        for mode in ["ref", "eval", "s11ref", "speed"] {
            assert!(pin.validate(mode).is_ok(), "{mode}");
        }
        for mode in ["import", "ple-derive", "unknown"] {
            assert!(pin.validate(mode).is_err(), "{mode}");
        }
        for flag in ["--hotset", "--hot-budget-mib"] {
            assert!(run_args(["s11ref", flag].into_iter().map(str::to_owned))
                .unwrap_err()
                .contains("needs a value"));
        }
        assert!(run_args(
            ["s11ref", "--decode", "--hotset", "bound.expert-hotset"]
                .into_iter()
                .map(str::to_owned)
        )
        .unwrap_err()
        .contains("requires a nonzero"));
        // Accepted pin args reach existing mode validation, not the GPU.
        assert!(run_args(
            [
                "s11ref",
                "--model",
                "missing.hfq",
                "--ref",
                "ref.s11ref",
                "--output",
                "out.npy",
                "--decode",
                "--hot-budget-mib",
                "6000",
                "--hotset",
                "bound.expert-hotset"
            ]
            .into_iter()
            .map(str::to_owned)
        )
        .unwrap_err()
        .contains("--corpus"));
        assert!(run_args(
            [
                "eval",
                "--decode",
                "--append-rows",
                "1",
                "--hot-budget-mib",
                "6000"
            ]
            .into_iter()
            .map(str::to_owned)
        )
        .unwrap_err()
        .contains("excludes --decode"));
    }

    #[test]
    fn pinned_policy_requires_the_requested_execution_and_split() {
        use hipfire_config::memory::parse_offload_exec;
        let cpu = parse_offload_exec(Some(" CPU "));
        let pcie = parse_offload_exec(Some(" PCIE "));
        assert_eq!(cpu, OffloadExec::Cpu);
        assert_eq!(pcie, OffloadExec::Pcie);
        assert!(admit_pinned_control(cpu, false, true, false).is_ok());
        assert!(admit_pinned_control(cpu, false, false, false).is_err());
        assert!(admit_pinned_control(pcie, false, false, false).is_ok());
        for exec in [cpu, pcie, OffloadExec::Passback] {
            assert!(admit_pinned_control(exec, true, true, false).is_err());
            assert!(admit_pinned_control(exec, false, true, true).is_err());
            for layers in [false, true] {
                for digest in [false, true] {
                    let expected = match exec {
                        OffloadExec::Cpu => layers && digest,
                        OffloadExec::Pcie => !layers && !digest,
                        OffloadExec::Passback => false,
                    };
                    assert_eq!(admit_pinned_split(exec, layers, digest).is_ok(), expected);
                }
            }
        }
        assert!(admit_pinned_control(OffloadExec::Passback, false, true, false).is_err());
    }

    #[test]
    fn pinned_hotset_preflight_fails_closed_without_gpu() {
        use hipfire_arch_qwen4::expert_hotset as hotsets;
        let env = hotsets::HotsetEnv {
            gpu_arch: "gfx1201",
            unified_memory: false,
            expert_parallel: false,
            explicit_vram_layers: false,
            source: hotsets::HotsetSource::Aggregate,
        };
        let missing = std::env::temp_dir()
            .join(format!("qwen4-kld-{}", std::process::id()))
            .join("missing.expert-hotset");
        for policy in [
            hotsets::HotsetPolicy::Off,
            hotsets::HotsetPolicy::Explicit(PathBuf::new()),
            hotsets::HotsetPolicy::Explicit(missing),
        ] {
            assert!(hotsets::preflight(&policy, Path::new("model.hfq"), &env).is_err());
        }
        assert!(hotsets::require_experts(0).is_err());
    }

    #[test]
    fn partition_digest_preserves_every_byte_as_lowercase_hex() {
        let bytes = std::array::from_fn(|i| i as u8);
        let expected = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
        assert_eq!(partition_digest_hex(bytes), expected);
        let hex = partition_digest_hex([0xab; 32]);
        assert_eq!(hex, "ab".repeat(32));
        assert_eq!(hex.len(), 64);
        assert!(hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        assert_eq!(partition_digest_hex([0; 32]), "0".repeat(64));
    }
}

#[cfg(test)]
mod s11_tests {
    use super::*;
    #[test]
    fn all_output_view_matches_each_unequal_sequence() {
        let mut storage = [0.0f32; 1479 * 8];
        let backing = GpuTensor {
            // CPU storage used only for tensor metadata, never a GPU call.
            buf: unsafe {
                hip_bridge::DeviceBuffer::from_raw(
                    storage.as_mut_ptr().cast(),
                    std::mem::size_of_val(&storage),
                )
            },
            shape: vec![storage.len()],
            dtype: DType::F32,
        };
        for tokens in [166, 1479] {
            let view = all_logits_view(&backing, tokens, 8);
            assert_eq!(view.numel(), tokens * 8);
            assert_eq!(view.byte_size(), tokens * 8 * 4);
            assert_eq!(view.buf.size(), tokens * 8 * 4);
            assert_eq!(view.buf.as_ptr(), backing.buf.as_ptr());
        }
        assert_eq!(backing.numel(), 1479 * 8);
    }

    #[test]
    fn cli_rejects_missing_corpus_and_partial_rows() {
        let args = [
            "s11ref",
            "--model",
            "model.hfq",
            "--ref",
            "ref.s11ref",
            "--output",
            "out.npy",
        ];
        assert!(run_args(args.into_iter().map(str::to_string))
            .unwrap_err()
            .contains("--corpus"));
        assert!(run_args(
            args.into_iter()
                .chain(["--max-chunks", "1"])
                .map(str::to_string)
        )
        .unwrap_err()
        .contains("full corpus"));
        assert!(
            run_args(["s11ref", "--ref"].into_iter().map(str::to_string))
                .unwrap_err()
                .contains("needs a value")
        );
    }

    #[test]
    fn sequence_range_parses_start_end_exclusive() {
        assert_eq!(parse_sequence_range("0:1").unwrap(), 0..1);
        assert_eq!(parse_sequence_range("12:232").unwrap(), 12..232);
        for bad in [
            "", "3", "3:", ":3", "3:3", "4:3", "-1:3", "1:2:3", "a:2", "1:b", " 1:2", "1:2 ",
        ] {
            assert!(
                parse_sequence_range(bad).is_err(),
                "{bad:?} must be rejected"
            );
        }
    }

    fn sequences_with_rows(rows: &[usize]) -> Vec<S11Sequence> {
        rows.iter()
            .enumerate()
            .map(|(i, &n)| S11Sequence {
                id: format!("s{i}"),
                tokens: vec![0; n + 2],
                score_positions: (0..n).collect(),
                reset: Some(true),
                stratum: "text".into(),
                role_mask: None,
            })
            .collect()
    }

    #[test]
    fn partition_rows_rejects_out_of_bounds_and_empty_selections() {
        let seqs = sequences_with_rows(&[3, 0, 2, 4]);
        assert!(partition_rows(&seqs, &(0..5))
            .unwrap_err()
            .contains("out of bounds"));
        assert!(partition_rows(&seqs, &(4..5))
            .unwrap_err()
            .contains("out of bounds"));
        assert!(partition_rows(&seqs, &(9..10))
            .unwrap_err()
            .contains("out of bounds"));
        assert!(partition_rows(&seqs, &(2..2))
            .unwrap_err()
            .contains("out of bounds"));
        assert!(partition_rows(&seqs, &(1..2))
            .unwrap_err()
            .contains("no score rows"));
        assert_eq!(partition_rows(&seqs, &(0..4)).unwrap(), 0..9);
    }

    #[test]
    fn partition_rows_tile_the_full_canonical_row_order() {
        // Unequal sequences, including one with no scored rows.
        let seqs = sequences_with_rows(&[3, 0, 2, 4, 1]);
        let total: usize = seqs.iter().map(|s| s.score_positions.len()).sum();
        assert_eq!(partition_rows(&seqs, &(0..5)).unwrap(), 0..total);
        // Every contiguous split into two partitions covers each row exactly once, in order.
        for cut in 1..seqs.len() {
            let (a, b) = (
                partition_rows(&seqs, &(0..cut)),
                partition_rows(&seqs, &(cut..seqs.len())),
            );
            if let (Ok(a), Ok(b)) = (a, b) {
                assert_eq!(a.start, 0);
                assert_eq!(a.end, b.start);
                assert_eq!(b.end, total);
            }
        }
        // Per-sequence partitions (those with rows) reproduce the full row list.
        let mut covered = Vec::new();
        for i in 0..seqs.len() {
            if let Ok(r) = partition_rows(&seqs, &(i..i + 1)) {
                assert_eq!(r.len(), seqs[i].score_positions.len());
                covered.extend(r);
            }
        }
        assert_eq!(covered, (0..total).collect::<Vec<_>>());
    }

    #[test]
    fn cli_sequence_range_is_s11ref_only_and_excludes_smoke() {
        let run = |args: &[&str]| run_args(args.iter().map(|s| s.to_string())).unwrap_err();
        let base = [
            "s11ref", "--model", "m.hfq", "--ref", "r.s11ref", "--corpus", "c.json", "--output",
            "o.npy",
        ];
        let with =
            |extra: &[&'static str]| base.iter().chain(extra.iter()).copied().collect::<Vec<_>>();
        assert!(
            run(&with(&["--sequence-range", "0:2", "--smoke-seqs", "1"])).contains("--smoke-seqs")
        );
        assert!(run(&with(&["--sequence-range", "2:2"])).contains("--sequence-range"));
        assert!(run(&with(&["--sequence-range", "x"])).contains("--sequence-range"));
        assert!(run(&[
            "eval",
            "--model",
            "m.hfq",
            "--ref",
            "r.kldref",
            "--output",
            "o.kldseq",
            "--sequence-range",
            "0:1"
        ])
        .contains("only for s11ref"));
    }

    #[test]
    fn python_helper_reference_and_npy_roundtrip() {
        // Enable the external helper cross-check explicitly; no torch/GPU is
        // needed. HIPFIRE_FLOOR_ORACLE selects quality_longref.py when it is
        // not shipped beside this example. Ordinary tests need no qcal tree.
        let Some(helper) = std::env::var_os("HIPFIRE_FP8_REFS_DIR") else {
            eprintln!(
                "cross-reader test skipped: set HIPFIRE_FP8_REFS_DIR to the fp8_refs.py directory"
            );
            return;
        };
        let dir = std::env::temp_dir().join(format!("qwen4-s11ref-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let oracle = std::env::var_os("HIPFIRE_FLOOR_ORACLE")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("reference_oracle"));
        let script = r#"
import sys, json
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
import fp8_refs as f
import numpy as np
f.ORACLE = Path(sys.argv[2])
f.VOCAB = 8
d = Path(sys.argv[3])
sidx = np.array([[0,0,3],[0,2,5],[1,1,7]], dtype='<u4')
rows = SimpleNamespace(ids=np.array([[1,2],[3,4],[5,6]], dtype='<u4'),
    logprobs=np.log(np.array([[.4,.3],[.3,.2],[.5,.2]])).astype('<f4'),
    residual_logprob=np.log(np.array([.3,.5,.3])).astype('<f8'))
f.write_s11ref(d/'tiny.s11ref', {'corpus_sha256':'test'}, sidx, rows)
r = f.read_s11ref(d/'tiny.s11ref')
sys.path.insert(0, str(Path(sys.argv[1]).parent/'w3quality'/'kld'))
from score_kld import kld_from_block
candidate = np.array([-1.,.25,1.,-.5,.75,-.25,.5,0.], dtype=np.float32)
kl = [kld_from_block(r['ids'][i],r['logprobs'][i],r['residual'][i],candidate) for i in range(3)]
(d/'expected.json').write_text(json.dumps({'sidx':r['sidx'].tolist(),
    'ids':r['ids'].tolist(), 'lp_bits':r['logprobs'].view(np.uint32).tolist(),
    'res_bits':r['residual'].view(np.uint64).tolist(), 'kl':kl}))
"#;
        let status = std::process::Command::new("python3")
            .args(["-c", script])
            .arg(&helper)
            .arg(&oracle)
            .arg(&dir)
            .status()
            .unwrap();
        assert!(status.success());
        let data = std::fs::read(dir.join("tiny.s11ref")).unwrap();
        let r = S11Ref::parse(&data).unwrap();
        let expected: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("expected.json")).unwrap()).unwrap();
        assert_eq!(r.header.n_rows, 3);
        assert_eq!(r.header.n_vocab, 8);
        let mut block = TopKBlock {
            residual_logprob: 0.0,
            top: Vec::new(),
        };
        for row in 0..3 {
            assert_eq!(serde_json::json!(r.index(row)), expected["sidx"][row]);
            r.block(row, &mut block).unwrap();
            assert_eq!(
                block.residual_logprob.to_bits(),
                expected["res_bits"][row].as_u64().unwrap()
            );
            let kl =
                kld_from_block(&block, &[-1.0, 0.25, 1.0, -0.5, 0.75, -0.25, 0.5, 0.0]).unwrap();
            assert!((kl - expected["kl"][row].as_f64().unwrap()).abs() < 1e-12);
            for j in 0..2 {
                assert_eq!(serde_json::json!(block.top[j].0), expected["ids"][row][j]);
                assert_eq!(
                    u64::from(block.top[j].1.to_bits()),
                    expected["lp_bits"][row][j].as_u64().unwrap()
                );
            }
        }
        let corpus = S11Corpus {
            schema: "hipfire.qwen4.kl_corpus.v1".into(),
            sequences: vec![
                S11Sequence {
                    id: "a".into(),
                    tokens: vec![0, 3, 4, 5],
                    score_positions: vec![0, 2],
                    reset: Some(true),
                    stratum: "text".into(),
                    role_mask: None,
                },
                S11Sequence {
                    id: "b".into(),
                    tokens: vec![0, 1, 7],
                    score_positions: vec![1],
                    reset: Some(true),
                    stratum: "assistant".into(),
                    role_mask: Some(vec![0, 0, 1]),
                },
            ],
        };
        assert_eq!(validate_s11_corpus(&r, &corpus).unwrap(), 4);
        let mut bad = data.clone();
        bad.pop();
        assert!(S11Ref::parse(&bad).is_err());
        write_kl_npy(&dir.join("rows.npy"), &[0.1, 0.2, 0.3]).unwrap();
        let status = std::process::Command::new("python3").args(["-c",
            "import numpy as np,sys; a=np.load(sys.argv[1]); assert a.dtype==np.float64 and a.shape==(3,); np.testing.assert_array_equal(a,[.1,.2,.3])"])
            .arg(dir.join("rows.npy")).status().unwrap();
        assert!(status.success());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn untiered_arms_gate_on_exec_selection_not_on_placement() {
        let ok = |arm, explicit, force, uma| admit_untiered_arm(arm, explicit, force, uma);
        assert!(ok(UntieredArm::D2, None, Some(true), false).is_ok());
        assert!(ok(UntieredArm::D2, None, None, false).is_err());
        assert!(ok(UntieredArm::D2, Some(OffloadExec::Pcie), Some(true), false).is_err());
        assert!(ok(UntieredArm::D2, None, Some(true), true).is_err());
        assert!(ok(UntieredArm::Pcie, Some(OffloadExec::Pcie), None, false).is_ok());
        assert!(ok(UntieredArm::Pcie, None, None, false).is_err());
        assert!(ok(UntieredArm::Pcie, Some(OffloadExec::Cpu), None, false).is_err());
        assert!(ok(
            UntieredArm::Pcie,
            Some(OffloadExec::Pcie),
            Some(true),
            false
        )
        .is_err());
    }

    #[test]
    fn untiered_split_checks_follow_the_resolved_host_layers() {
        let host = [3usize, 4, 5];
        let id = format!("cpu-whole-split-v1/{}", layer_bitmap_hex(&host));
        assert_eq!(id, "cpu-whole-split-v1/38");
        let kinds = [
            (3usize, "whole-layer"),
            (4, "whole-layer"),
            (5, "whole-layer"),
        ];
        let d2 =
            |armed: &[usize], kinds: &[(usize, &str)], identity: &str, digest: Option<&str>| {
                check_untiered_split(UntieredArm::D2, &host, armed, kinds, identity, digest, true)
            };
        assert!(d2(&host, &kinds, &id, Some(&id)).is_ok());
        assert!(d2(&[3, 4], &kinds, &id, Some(&id)).is_err());
        assert!(d2(
            &host,
            &[(3, "tier"), (4, "whole-layer"), (5, "whole-layer")],
            &id,
            Some(&id)
        )
        .is_err());
        assert!(d2(&host, &kinds, "cpu-tier-split-v1/x", Some(&id)).is_err());
        assert!(d2(&host, &kinds, &id, None).is_err());
        let pcie = |armed: &[usize], identity: &str, deferred: bool| {
            check_untiered_split(
                UntieredArm::Pcie,
                &host,
                armed,
                &[],
                identity,
                None,
                deferred,
            )
        };
        assert!(pcie(&[], "", false).is_ok());
        assert!(pcie(&[3], "", false).is_err());
        assert!(pcie(&[], &id, false).is_err());
        assert!(pcie(&[], "", true).is_err());
        // A load that resolved fully resident has nothing to compare in either arm.
        assert!(check_untiered_split(UntieredArm::Pcie, &[], &[], &[], "", None, false).is_err());
    }

    /// Host-mapped expert-slab owners arm the un-tiered D2 arm under the slab
    /// identity; a model with both un-tiered kinds carries both parts (whole, then
    /// slab, as the core joins them), and a mismatched identity fails.
    #[test]
    fn untiered_split_checks_accept_slab_owners() {
        let host = [3usize, 4, 5];
        let d2 = |kinds: &[(usize, &str)], identity: &str| {
            check_untiered_split(
                UntieredArm::D2,
                &host,
                &host,
                kinds,
                identity,
                Some(identity),
                true,
            )
        };
        let slab = [(3usize, "slab"), (4, "slab"), (5, "slab")];
        let slab_id = "cpu-slab-split-v1/38";
        assert_eq!(untiered_identity(&slab), slab_id);
        assert!(d2(&slab, slab_id).is_ok());
        assert!(d2(&slab, "cpu-whole-split-v1/38").is_err());
        let mixed = [(3usize, "slab"), (4, "whole-layer"), (5, "slab")];
        let mixed_id = "cpu-whole-split-v1/10+cpu-slab-split-v1/28";
        assert_eq!(untiered_identity(&mixed), mixed_id);
        assert!(d2(&mixed, mixed_id).is_ok());
        assert!(d2(&mixed, slab_id).is_err());
        assert!(d2(&[(3, "slab"), (4, "tier"), (5, "slab")], slab_id).is_err());
    }
}

#[cfg(test)]
mod slowlink_pair_tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "qwen4-kld-pair-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        dir
    }

    /// A 24-sequence, 6120-row corpus (255 scored rows each) and the S11
    /// receipt of one arm over it.
    fn arm(dir: &Path, name: &str, corpus_sha: &str, rows: &[f64], sequences: usize) -> PathBuf {
        let npy = dir.join(format!("{name}.npy"));
        write_kl_npy(&npy, rows).unwrap();
        let receipt = serde_json::json!({
            "schema": "hipfire.qwen4.s11ref_klrows.v1", "direction": "KL(ref || hipfire)",
            "estimator": "e", "model_sha256": "1".repeat(64), "ref_sha256": "2".repeat(64),
            "corpus_sha256": corpus_sha, "binary_sha256": "4".repeat(64),
            "output_sha256": "5".repeat(64), "rows": rows.len(), "n_ctx": 512,
            "sequences": sequences, "forward_tokens": 1, "route": "decode",
        });
        std::fs::write(format!("{}.json", npy.display()), receipt.to_string()).unwrap();
        npy
    }

    fn corpus(dir: &Path, sequences: usize, rows_each: usize) -> (PathBuf, String) {
        let seqs: Vec<serde_json::Value> = (0..sequences)
            .map(|i| {
                serde_json::json!({
                    "id": format!("s{i}"), "tokens": vec![1u32; rows_each + 2],
                    "score_positions": (1..=rows_each).collect::<Vec<usize>>(),
                    "reset": true, "stratum": "x", "role_mask": null,
                })
            })
            .collect();
        let bytes = serde_json::json!({"schema": "hipfire.qwen4.kl_corpus.v1", "sequences": seqs})
            .to_string()
            .into_bytes();
        let path = dir.join("corpus.json");
        std::fs::write(&path, &bytes).unwrap();
        (path, format!("{:x}", Sha256::digest(&bytes)))
    }

    #[test]
    fn slowlink_pair_npy_roundtrips_what_the_scorer_writes() {
        let dir = temp_dir("npy");
        let rows = [0.25, -1.5, 3.0e-9];
        write_kl_npy(&dir.join("r.npy"), &rows).unwrap();
        assert_eq!(read_kl_npy(&dir.join("r.npy")).unwrap(), rows);
        std::fs::write(dir.join("bad.npy"), b"not numpy").unwrap();
        assert!(read_kl_npy(&dir.join("bad.npy")).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn slowlink_pair_verdict_uses_per_sequence_means_over_the_full_corpus() {
        let dir = temp_dir("full");
        let (corpus_path, sha) = corpus(&dir, 24, 255);
        let base: Vec<f64> = (0..6120)
            .map(|i| 0.05 + 0.0001 * ((i / 255) % 5) as f64)
            .collect();
        let cand: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(i, v)| v + 0.0001 * ((i / 255) % 3) as f64)
            .collect();
        let (b, c) = (
            arm(&dir, "base", &sha, &base, 24),
            arm(&dir, "cand", &sha, &cand, 24),
        );
        let out = dir.join("pair.json");
        pair(&b, &c, &corpus_path, &out).unwrap();
        let report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(report["schema"], "hipfire.qwen4.slowlink_kld_pair.v1");
        assert_eq!(report["pass"], true);
        assert_eq!(report["sequences"], 24);
        assert_eq!(report["rows"], 6120);
        // A clearly worse candidate fails the verdict and the command.
        let worse: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(i, v)| v + 0.05 + 0.0001 * ((i / 255) % 3) as f64)
            .collect();
        let w = arm(&dir, "worse", &sha, &worse, 24);
        assert!(pair(&b, &w, &corpus_path, &out).is_err());
        let report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(report["pass"], false);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn slowlink_pair_refuses_a_partial_corpus_and_a_mismatched_reference() {
        let dir = temp_dir("partial");
        let (corpus_path, sha) = corpus(&dir, 10, 255);
        let rows: Vec<f64> = vec![0.05; 2550];
        let (b, c) = (
            arm(&dir, "base", &sha, &rows, 10),
            arm(&dir, "cand", &sha, &rows, 10),
        );
        let out = dir.join("pair.json");
        let error = pair(&b, &c, &corpus_path, &out).unwrap_err();
        assert!(error.contains("partial corpus"), "{error}");
        assert!(!std::fs::read_to_string(&out)
            .unwrap()
            .contains("\"pass\": true"));
        // Full row count but another corpus SHA than the receipts name.
        let (full_corpus, full_sha) = corpus(&dir, 24, 255);
        let rows: Vec<f64> = vec![0.05; 6120];
        let (b, c) = (
            arm(&dir, "b2", "9".repeat(64).as_str(), &rows, 24),
            arm(&dir, "c2", &full_sha, &rows, 24),
        );
        let error = pair(&b, &c, &full_corpus, &out).unwrap_err();
        assert!(
            error.contains("corpus_sha256") || error.contains("not the same"),
            "{error}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
