// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

#[cfg(test)]
use hipfire_quantize::float16::bf16_to_f32;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::calibration::*;
use crate::cli::*;
use crate::dequant::*;
use crate::gguf_input;
use crate::hfq::*;
use crate::model_filter::*;
use crate::pipeline_deepseek::*;
use crate::quant_e8::*;
use crate::quant_fwht::*;
use crate::quant_hfp4::*;
use crate::quant_mq::*;
use crate::quant_mq4v2_lloyd::{
    lloyd_levels_sidecar_name, lloyd_levels_to_f32_bytes, lloyd_v2_stats_print,
    lloyd_v2_stats_record, lloyd_v2_stats_reset, quantize_mq4g256v2_lloyd,
};
use crate::quant_q4::*;
use crate::reap_overlay;
use hipfire_quantize::float16::{f16_to_f32, f32_to_f16};
use hipfire_quantize::safetensors_file::{SafetensorsFile, TensorMeta};
use hipfire_quantize::vision_sidecar::{
    eg2_sidecar_dtype, is_eg2_sidecar_tensor, is_vision_group_tensor, is_vision_tower_tensor,
    passes_include_prefix, resolve_vision_prefix, vision_dtype, VisionDtype,
};
use hipfire_runtime::hfq::{HfqFile as RuntimeHfqFile, HfqTensorInfo};

// ── Per-tensor grouping for disposition helpers ──────────────────────────
struct PerTensorCtx<'a> {
    name: &'a str,
    file_idx: usize,
    n_elements: usize,
    arch_id: u32,
    is_vision: bool,
}
struct MainQuantFlags {
    use_fast: bool,
    use_gptq_e8: bool,
    use_hfp4: bool,
    use_hfq4g256: bool,
    use_hfq6: bool,
    use_hfq_mixed: bool,
    use_mfp4e8: bool,
    use_mfp4e8soa: bool,
    use_mixed: bool,
    use_mq2g256_lloyd: bool,
    use_mq2g256_lloyd_anchored: bool,
    use_mq3g256: bool,
    use_mq3g256_lloyd: bool,
    use_mq4_mq2glexp: bool,
    use_mq4_mq2lloyd_gptq_all: bool,
    use_mq4_mq2lloyd_imatrix: bool,
    use_mq4_mq2lloyd_kmap: bool,
    use_mq4_mq2lloyd_native: bool,
    use_mq4_mq2lloydexp: bool,
    use_mq4_mq3lloyd_kmap: bool,
    use_mq4_mq6exp: bool,
    use_mq4_mqlloyd_antirez: bool,
    use_mq4_mqlloyd_antirez_gptq: bool,
    use_mq4_mqlloyd_tiered: bool,
    use_mq4g256: bool,
    use_mq4v2: bool,
    use_mq4v2_lloyd: bool,
    use_mq5g256: bool,
    use_mq6g256: bool,
    use_mq5g256v2: bool,
    use_mq6g256v2: bool,
    use_mq3g256v2: bool,
    use_mq8g256: bool,
    use_q4k_all: bool,
    use_q4k_q8embed: bool,
    use_q8: bool,
    is_gemma4_family: bool,
    q8_conv1d_default: bool,
    q8_router: bool,
    vision_quant: String,
    product_tier: Option<crate::model_filter::ProductTier>,
}

struct MainQuantOuter<'a> {
    kmap: &'a HashMap<String, QuantLevel>,
    hessian_dir: &'a Option<PathBuf>,
}

struct MainQuantState<'a> {
    hfq_tensors: &'a mut Vec<HfqTensor>,
    quantized_params: &'a mut u64,
    /// Params kept at F16 (norms, biases). Tracked separately so the summary's
    /// accounting can be made to balance — see the closure check in `run`.
    /// Without it, dropping every norm shows up only as a rounding artefact in
    /// the "100.0%" quantized figure.
    total_quant_error: &'a mut f64,
    max_quant_error: &'a mut f32,
    _n_quant_groups: &'a mut u64,
    spill: &'a mut Option<TensorSpill>,
}

/// The `hipfire_route_sku` the writer stamps (`hipfire_runtime::route_sku`):
/// `mq4r` for an MoE-class model whose fixed tier follows an MQ4 `--format`
/// (`--no-q8-router`), `mq4rs` when that MQ4V2 build is symmetric and carries
/// the MQ4G128V2-symmetric routed-expert down_proj; none otherwise.
fn route_sku_for_recipe(
    is_moe_like: bool,
    no_q8_router: bool,
    mq4_format: bool,
    mq4v2_symmetric: bool,
    down_mq4g128v2_symmetric: bool,
) -> Option<&'static str> {
    if !(is_moe_like && no_q8_router && mq4_format) {
        return None;
    }
    Some(if mq4v2_symmetric && down_mq4g128v2_symmetric {
        "mq4rs"
    } else {
        "mq4r"
    })
}

static MQ4V2_SYMMETRIC: OnceLock<bool> = OnceLock::new();
static MQ3V2_SYMMETRIC: OnceLock<bool> = OnceLock::new();
/// `--moe-expert-down mq4g128v2-symmetric`: routed-expert down_proj goes to
/// symmetric qt53 (MQ4G128V2) instead of the recipe's qt44.
static MOE_EXPERT_DOWN_MQ4G128V2_SYM: OnceLock<bool> = OnceLock::new();

fn moe_expert_down_mq4g128v2_symmetric() -> bool {
    MOE_EXPERT_DOWN_MQ4G128V2_SYM
        .get()
        .copied()
        .unwrap_or(false)
}

/// Un-stacked routed-expert down_proj: 2-D `...mlp.experts.{N}.down_proj.weight`
/// (also `mtp.layers.*.mlp.experts.{N}.down_proj.weight`). Selected by role and
/// shape only. `shared_expert`, dense `mlp.down_proj`, gate_up and every other
/// tensor are not routed-expert down_proj. Stacked 3-D `experts.down_proj` is
/// decided in `handle_moe_expert_3d` by its `base_name`.
fn is_routed_expert_down_2d(name: &str, shape: &[usize]) -> bool {
    if shape.len() != 2 {
        return false;
    }
    let Some(stem) = name.strip_suffix(".down_proj.weight") else {
        return false;
    };
    let Some((_, expert)) = stem.rsplit_once(".mlp.experts.") else {
        return false;
    };
    !expert.is_empty() && expert.bytes().all(|byte| byte.is_ascii_digit())
}

/// Encode one routed-expert down_proj `[m, k]` as symmetric MQ4G128V2 (qt53).
/// FWHT128 signs are `gen_fwht_signs(43, 128)` / `gen_fwht_signs(1043, 128)`.
/// An encoder error is fatal: there is no fallback to qt44.
fn encode_routed_expert_down_qt53(name: &str, weights: &[f32], m: usize, k: usize) -> Vec<u8> {
    let signs1 = gen_fwht_signs(43, 128);
    let signs2 = gen_fwht_signs(1043, 128);
    quantize_mq4g128v2_symmetric(weights, m, k, &signs1, &signs2).unwrap_or_else(|error| {
        eprintln!("error: symmetric qt53 encode of {name} [{m}x{k}] failed: {error}");
        std::process::exit(1);
    })
}

/// Refuse every combination `--moe-expert-down mq4g128v2-symmetric` does not
/// implement. `env` reads developer env levers (`Some(value)` when set).
fn check_moe_expert_down(
    args: &QuantizeArgs,
    route: crate::cli::Route,
    use_mq4v2: bool,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<(), String> {
    if args.moe_expert_down.is_none() {
        return Ok(());
    }
    const FLAG: &str = "--moe-expert-down mq4g128v2-symmetric";
    if route != crate::cli::Route::Main {
        return Err(format!(
            "{FLAG} only applies to the safetensors quantize path"
        ));
    }
    if !use_mq4v2 {
        return Err(format!("{FLAG} requires --format mq4"));
    }
    if !args.uniform {
        return Err(format!("{FLAG} requires --uniform (no K-map promotion)"));
    }
    if !args.mq4v2_symmetric {
        return Err(format!("{FLAG} requires --mq4v2-symmetric"));
    }
    if args.reap_overlay.is_some() || args.reap_bake.is_some() {
        return Err(format!(
            "{FLAG} cannot be combined with --reap-overlay/--reap-bake (REAP re-quant has only asymmetric encoders)"
        ));
    }
    if args.awq
        || args.awq_alpha.is_some()
        || args.awq_a4_aware
        || args.awq_a4_route_c2
        || args.awq_a4_signed_capture.is_some()
    {
        return Err(format!("{FLAG} cannot be combined with AWQ"));
    }
    if args.imatrix.is_some() {
        return Err(format!("{FLAG} cannot be combined with --imatrix"));
    }
    if args.hessian_dir.is_some() {
        return Err(format!(
            "{FLAG} cannot be combined with --hessian-dir (GPTQ/Hessian)"
        ));
    }
    if env("HIPFIRE_MOE_TIER_MAP").is_some() {
        return Err(format!(
            "{FLAG} cannot be combined with HIPFIRE_MOE_TIER_MAP"
        ));
    }
    for var in [
        "HIPFIRE_MOE_GRADED",
        "HIPFIRE_ROUTED_GL",
        "HIPFIRE_MOE_DOWN_MQ6",
        "HIPFIRE_MOE_EXPERTS_MQ6",
        "HIPFIRE_MOE_DOWN_MQ5",
        "HIPFIRE_MOE_EXPERTS_MQ5",
    ] {
        if env(var).as_deref() == Some("1") {
            return Err(format!("{FLAG} cannot be combined with {var}=1"));
        }
    }
    Ok(())
}
fn quantize_mq4g256v2_selected(
    weights: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Vec<u8> {
    if MQ4V2_SYMMETRIC.get().copied().unwrap_or(false) {
        quantize_mq4g256v2_symmetric(weights, m, k, signs1, signs2)
    } else {
        quantize_mq4g256v2(weights, m, k, signs1, signs2)
    }
}

fn quantize_mq3g256v2_selected(
    weights: &[f32],
    m: usize,
    k: usize,
    signs1: &[f32],
    signs2: &[f32],
) -> Vec<u8> {
    if MQ3V2_SYMMETRIC.get().copied().unwrap_or(false) {
        quantize_mq3g256v2_symmetric(weights, m, k, signs1, signs2)
    } else {
        quantize_mq3g256v2(weights, m, k, signs1, signs2)
    }
}

pub(crate) fn awq_sidecar_name(weight_name: &str) -> String {
    match weight_name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.awq_scale.weight"),
        None => format!("{weight_name}.awq_scale.weight"),
    }
}

fn validate_mq4v2_xt_source(
    source: &RuntimeHfqFile,
    by_name: &HashMap<&str, &HfqTensorInfo>,
    xts_layout: &crate::inkling2_xts::Layout,
) -> Result<(), String> {
    // Inkling-2-Mini (arch 24) XTS: its own type map (qt44 embed/unembed without
    // sidecars, F16 routers, padded down); the Qwen checks below stay untouched.
    if source.arch_id == crate::inkling2_xts::ARCH_ID {
        return crate::inkling2_xts::validate_template(
            xts_layout,
            &source.metadata_json,
            source.tensors(),
        );
    }
    let metadata: serde_json::Value = serde_json::from_str(&source.metadata_json)
        .map_err(|error| format!("input HFQ metadata is invalid JSON: {error}"))?;
    if metadata
        .get("hipfire_product_tier")
        .and_then(|value| value.as_str())
        != Some("xt")
    {
        return Err("final-code import requires an HFQ with hipfire_product_tier=`xt`".to_string());
    }
    if metadata
        .get("hipfire_base_format")
        .and_then(|value| value.as_str())
        != Some("mq4v2")
    {
        return Err("final-code import requires an MQ4V2 XT source artifact".to_string());
    }
    if let Some(tensor) = source.tensors().iter().find(|tensor| {
        !matches!(tensor.quant_type, 1 | 3 | MQ4V2_FINAL_CODE_QTYPE)
                // Raon keeps A_log/dt_bias/bias/eta (and non-exact gammas) as F32
                // (qt2) and the router as BF16 (qt16); the class map is arch 19's own.
                && !(source.arch_id == crate::raon::RAON_ARCH_ID
                    && (tensor.quant_type == 2
                        || (tensor.quant_type == 16 && tensor.name.ends_with(".moe.gate.weight"))
                        || (tensor.quant_type == 14 && crate::raon::is_mq8_attn_class(&tensor.name))))
    }) {
        return Err(format!(
            "input is not the MQ4V2-XT type map: `{}` has qt={}",
            tensor.name, tensor.quant_type
        ));
    }

    for sidecar in source
        .tensors()
        .iter()
        .filter(|tensor| tensor.name.ends_with(".awq_scale.weight"))
    {
        let stem = sidecar
            .name
            .strip_suffix(".awq_scale.weight")
            .expect("filtered suffix");
        let parent_name = format!("{stem}.weight");
        let parent = by_name.get(parent_name.as_str()).ok_or_else(|| {
            format!(
                "MQ4V2-XT type map has orphan AWQ sidecar `{}`",
                sidecar.name
            )
        })?;
        if sidecar.quant_type != QuantType::F16 as u8
            || sidecar.group_size != 0
            || sidecar.shape.len() != 1
            || parent.quant_type != MQ4V2_FINAL_CODE_QTYPE
            || parent.shape.len() != 2
            || sidecar.shape[0] != parent.shape[1]
        {
            return Err(format!(
                "MQ4V2-XT type map mismatch for `{parent_name}` and `{}`",
                sidecar.name
            ));
        }
    }
    for tensor in source
        .tensors()
        .iter()
        .filter(|tensor| tensor.quant_type == MQ4V2_FINAL_CODE_QTYPE)
    {
        if tensor.name == "lm_head.weight" {
            continue;
        }
        let sidecar = awq_sidecar_name(&tensor.name);
        if !by_name.contains_key(sidecar.as_str()) {
            return Err(format!(
                "MQ4V2-XT type map is missing AWQ sidecar `{sidecar}` for `{}`",
                tensor.name
            ));
        }
    }
    Ok(())
}

fn same_hfq_tensor_index(left: &RuntimeHfqFile, right: &RuntimeHfqFile) -> bool {
    left.arch_id == right.arch_id
        && left.tensors().len() == right.tensors().len()
        && left
            .tensors()
            .iter()
            .zip(right.tensors())
            .all(|(left, right)| {
                left.name == right.name
                    && left.quant_type == right.quant_type
                    && left.shape == right.shape
                    && left.group_size == right.group_size
                    && left.data_offset == right.data_offset
                    && left.data_size == right.data_size
            })
}

fn same_hfq_manifest(left: &RuntimeHfqFile, right: &RuntimeHfqFile) -> bool {
    left.metadata_json == right.metadata_json && same_hfq_tensor_index(left, right)
}

pub(crate) fn export_mq4v2_final_codes(
    input: &Path,
    records_path: &Path,
    output: &Path,
) -> Result<(usize, String), String> {
    export_mq4v2_final_codes_with(
        input,
        records_path,
        output,
        &crate::inkling2_xts::Layout::mini(),
    )
}

pub(crate) fn export_mq4v2_final_codes_with(
    input: &Path,
    records_path: &Path,
    output: &Path,
    xts_layout: &crate::inkling2_xts::Layout,
) -> Result<(usize, String), String> {
    if !input.is_file() {
        return Err(format!(
            "--mq4v2-final-codes requires --input to be an HFQ file, got {}",
            input.display()
        ));
    }
    let input_canonical = std::fs::canonicalize(input)
        .map_err(|error| format!("canonicalize input {}: {error}", input.display()))?;
    if output.exists()
        && std::fs::canonicalize(output)
            .map(|path| path == input_canonical)
            .unwrap_or(false)
    {
        return Err("--output must differ from the source HFQ".to_string());
    }

    eprintln!("MQ4V2 final-code import: hashing {}", input.display());
    let source_sha = sha256_file_hex(input)?;
    let source = RuntimeHfqFile::open_with_reap_plan(input, None)
        .map_err(|error| format!("open source HFQ {}: {error}", input.display()))?;
    let by_name: HashMap<&str, &HfqTensorInfo> = source
        .tensors()
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    validate_mq4v2_xt_source(&source, &by_name, xts_layout)?;
    let xts = source.arch_id == crate::inkling2_xts::ARCH_ID;

    let records = if xts {
        load_mq4v2_symmetric_final_code_records(records_path, &source_sha)?
    } else {
        load_mq4v2_final_code_records(records_path, &source_sha)?
    };
    let selected_by_name: HashMap<&str, usize> = records
        .iter()
        .enumerate()
        .map(|(index, mapped)| (mapped.as_record().name, index))
        .collect();
    let mut selected_groups: HashMap<String, Vec<u8>> = HashMap::new();
    let group_of = |name: &str| -> Option<String> {
        if xts {
            crate::inkling2_xts::shared_scale_group(name)
        } else {
            mq4v2_shared_scale_group(name)
        }
    };
    if xts {
        // Exactly the calibrated tensors: refuse missing/extra records, then the
        // symmetric-grid and padded-tail contracts per record.
        crate::inkling2_xts::check_record_set(
            xts_layout,
            records.iter().map(|mapped| mapped.as_record().name),
        )?;
        for mapped in &records {
            let record = mapped.as_record();
            crate::inkling2_xts::check_record(
                xts_layout,
                record.name,
                record.m,
                record.k,
                record.s_f16,
                record.d_z_f16,
            )?;
        }
    }

    for mapped in &records {
        let record = mapped.as_record();
        let tensor = by_name.get(record.name).ok_or_else(|| {
            format!(
                "{}: tensor `{}` is absent from source HFQ",
                mapped.path.display(),
                record.name
            )
        })?;
        let m =
            u32::try_from(record.m).map_err(|_| format!("{}: M does not fit u32", record.name))?;
        let k =
            u32::try_from(record.k).map_err(|_| format!("{}: K does not fit u32", record.name))?;
        let expected_bytes = record
            .m
            .checked_mul(record.k)
            .and_then(|weights| weights.checked_div(256))
            .and_then(|groups| groups.checked_mul(MQ4V2_GROUP_BYTES))
            .ok_or_else(|| format!("{}: packed size overflows", record.name))?;
        if tensor.quant_type != MQ4V2_FINAL_CODE_QTYPE
            || tensor.group_size != 256
            || tensor.shape != [m, k]
            || tensor.data_size != expected_bytes
        {
            return Err(format!(
                "{}: source type-map entry for `{}` is qt={} shape={:?} group_size={} bytes={}, \
                 expected qt=44 shape=[{},{}] group_size=256 bytes={expected_bytes}",
                mapped.path.display(),
                record.name,
                tensor.quant_type,
                tensor.shape,
                tensor.group_size,
                tensor.data_size,
                record.m,
                record.k
            ));
        }
        let sidecar_name = awq_sidecar_name(record.name);
        let sidecar = by_name.get(sidecar_name.as_str()).ok_or_else(|| {
            format!(
                "{}: source HFQ is missing selected tensor's sidecar `{sidecar_name}`",
                record.name
            )
        })?;
        if sidecar.quant_type != QuantType::F16 as u8
            || sidecar.group_size != 0
            || sidecar.shape != [k]
            || sidecar.data_size != record.s_f16.len()
        {
            return Err(format!(
                "{}: sidecar `{sidecar_name}` is not F16[{k}] in the XT type map",
                record.name
            ));
        }
        if let Some(group) = group_of(record.name) {
            match selected_groups.get(&group) {
                Some(scales) if scales.as_slice() != record.s_f16 => {
                    return Err(format!(
                        "{}: imported S_f16 differs within shared producer group `{group}`",
                        record.name
                    ));
                }
                Some(_) => {}
                None => {
                    selected_groups.insert(group, record.s_f16.to_vec());
                }
            }
        }
    }

    // Compare each selected group's effective output scales, including
    // unselected siblings whose existing sidecars will be preserved.
    for (group, expected_scales) in &selected_groups {
        for tensor in source.tensors().iter().filter(|tensor| {
            tensor.quant_type == MQ4V2_FINAL_CODE_QTYPE
                && group_of(&tensor.name).as_deref() == Some(group.as_str())
        }) {
            let effective_scales = if let Some(index) = selected_by_name.get(tensor.name.as_str()) {
                records[*index].as_record().s_f16
            } else {
                let sidecar_name = awq_sidecar_name(&tensor.name);
                source
                    .tensor_data(&sidecar_name)
                    .ok_or_else(|| {
                        format!(
                            "shared producer group `{group}` is missing sidecar `{sidecar_name}`"
                        )
                    })?
                    .1
            };
            if effective_scales != expected_scales {
                return Err(format!(
                    "shared producer group `{group}` has inconsistent S_f16 at `{}`; \
                     import every sibling when changing a tied scale",
                    tensor.name
                ));
            }
        }
    }
    // Arch 24: the manifest advances to the H2 artifact (record-set hash); the
    // longer metadata is absorbed by the 4096-aligned slack before the data section.
    let xts_metadata = if xts {
        let record_files: Vec<(String, PathBuf)> = records
            .iter()
            .map(|mapped| (mapped.as_record().name.to_string(), mapped.path.clone()))
            .collect();
        let record_set_sha = crate::inkling2_xts::record_set_sha256(&record_files)?;
        Some(crate::inkling2_xts::import_metadata(
            &source.metadata_json,
            &source_sha,
            &record_set_sha,
            records.len(),
        )?)
    } else {
        None
    };

    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        return Err(format!(
            "output parent directory does not exist: {}",
            parent.display()
        ));
    }
    let output_name = output
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("invalid output path {}", output.display()))?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| format!("system clock before Unix epoch: {error}"))?
        .as_nanos();
    let temporary = parent.join(format!(
        ".{output_name}.mq4v2-final-{}-{nonce}.tmp",
        std::process::id()
    ));

    let write_result = (|| -> Result<(), String> {
        std::fs::copy(input, &temporary).map_err(|error| {
            format!(
                "copy source HFQ {} to {}: {error}",
                input.display(),
                temporary.display()
            )
        })?;
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&temporary)
            .map_err(|error| format!("open temporary HFQ {}: {error}", temporary.display()))?;
        for mapped in &records {
            let record = mapped.as_record();
            let packed = if xts {
                crate::inkling2_xts::pack_final_codes(
                    record.m,
                    record.k,
                    record.d_z_f16,
                    record.codes_u8,
                )
            } else {
                pack_mq4g256v2_from_f16_grid(record.m, record.k, record.d_z_f16, record.codes_u8)
            }
            .map_err(|error| format!("{}: {error}", record.name))?;
            let tensor = by_name[record.name];
            if packed.len() != tensor.data_size {
                return Err(format!(
                    "{}: packed {} bytes but source slot has {}",
                    record.name,
                    packed.len(),
                    tensor.data_size
                ));
            }
            file.seek(SeekFrom::Start(tensor.data_offset as u64))
                .and_then(|_| file.write_all(&packed))
                .map_err(|error| format!("write final codes for {}: {error}", record.name))?;

            let sidecar_name = awq_sidecar_name(record.name);
            let sidecar = by_name[sidecar_name.as_str()];
            file.seek(SeekFrom::Start(sidecar.data_offset as u64))
                .and_then(|_| file.write_all(record.s_f16))
                .map_err(|error| format!("write AWQ scales for {}: {error}", record.name))?;
        }
        if let Some(metadata) = &xts_metadata {
            crate::inkling2_xts::rewrite_front_matter(&mut file, &source, metadata)?;
        }
        file.sync_all()
            .map_err(|error| format!("sync temporary HFQ {}: {error}", temporary.display()))?;
        drop(file);

        let rewritten = RuntimeHfqFile::open_with_reap_plan(&temporary, None)
            .map_err(|error| format!("reopen temporary HFQ {}: {error}", temporary.display()))?;
        let unchanged = match &xts_metadata {
            Some(metadata) => {
                &rewritten.metadata_json == metadata && same_hfq_tensor_index(&source, &rewritten)
            }
            None => same_hfq_manifest(&source, &rewritten),
        };
        if !unchanged {
            return Err(
                "final-code export changed the XT tensor type map, index, metadata, or offsets"
                    .to_string(),
            );
        }
        Ok(())
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    std::fs::rename(&temporary, output).map_err(|error| {
        let _ = std::fs::remove_file(&temporary);
        format!(
            "rename completed HFQ {} to {}: {error}",
            temporary.display(),
            output.display()
        )
    })?;
    Ok((records.len(), source_sha))
}

/// MQ3V2/MQ2V2 frozen-code import deliberately never writes fp16 headers or
/// AWQ sidecars: the record grid is checked against the source before copying.
fn export_mqn_final_codes(
    input: &Path,
    records_path: &Path,
    output: &Path,
    qt: u8,
) -> Result<(usize, String), String> {
    let (label, group_bytes, max_code) = match qt {
        49 => ("MQ3V2", MQ3V2_GROUP_BYTES, 7u8),
        50 => ("MQ2V2", MQ2V2_GROUP_BYTES, 3u8),
        _ => return Err(format!("unsupported final-code qt={qt}")),
    };
    if !input.is_file() {
        return Err(format!(
            "--input must be an HFQ file, got {}",
            input.display()
        ));
    }
    let canonical = std::fs::canonicalize(input)
        .map_err(|error| format!("canonicalize input {}: {error}", input.display()))?;
    if output.exists() && std::fs::canonicalize(output).is_ok_and(|path| path == canonical) {
        return Err("--output must differ from the source HFQ".to_string());
    }
    if output.exists() {
        return Err(format!(
            "refusing to overwrite existing output {}",
            output.display()
        ));
    }
    eprintln!("{label} final-code import: hashing {}", input.display());
    let source_sha = sha256_file_hex(input)?;
    let source = RuntimeHfqFile::open_with_reap_plan(input, None)
        .map_err(|error| format!("open source HFQ {}: {error}", input.display()))?;
    let by_name: HashMap<&str, &HfqTensorInfo> = source
        .tensors()
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let records = load_mqn_final_code_records(records_path, &source_sha, qt)?;
    for mapped in &records {
        let record = mapped.as_record();
        let tensor = by_name.get(record.name).ok_or_else(|| {
            format!(
                "{}: tensor `{}` is absent from source HFQ",
                mapped.path.display(),
                record.name
            )
        })?;
        let m =
            u32::try_from(record.m).map_err(|_| format!("{}: M does not fit u32", record.name))?;
        let k =
            u32::try_from(record.k).map_err(|_| format!("{}: K does not fit u32", record.name))?;
        let groups = record
            .m
            .checked_mul(record.k)
            .ok_or_else(|| format!("{}: shape overflows", record.name))?
            / 256;
        let expected_bytes = groups
            .checked_mul(group_bytes)
            .ok_or_else(|| format!("{}: packed size overflows", record.name))?;
        if tensor.quant_type != qt
            || tensor.group_size != 256
            || tensor.shape != [m, k]
            || tensor.data_size != expected_bytes
        {
            return Err(format!(
                "{}: source type-map entry for `{}` is qt={} shape={:?} group_size={} bytes={}, expected qt={qt} shape=[{m},{k}] group_size=256 bytes={expected_bytes}",
                mapped.path.display(), record.name, tensor.quant_type, tensor.shape, tensor.group_size, tensor.data_size
            ));
        }
        let (_, source_bytes) = source
            .tensor_data(record.name)
            .ok_or_else(|| format!("{}: missing source tensor data", record.name))?;
        for (group, bytes) in source_bytes.chunks_exact(group_bytes).enumerate() {
            if bytes[..8] != record.d_z_f16[group * 8..group * 8 + 8] {
                return Err(format!(
                    "{}: frozen d_z_f16 differs from source at group {group}",
                    record.name
                ));
            }
        }
        let sidecar = awq_sidecar_name(record.name);
        if let Some((info, data)) = source.tensor_data(&sidecar) {
            if info.quant_type != QuantType::F16 as u8 || info.shape != [k] || data != record.s_f16
            {
                return Err(format!(
                    "{}: frozen S_f16 differs from source AWQ sidecar `{sidecar}`",
                    record.name
                ));
            }
        }
        if let Some((index, code)) = record
            .codes_u8
            .iter()
            .enumerate()
            .find(|(_, code)| **code > max_code)
        {
            return Err(format!(
                "{}: code {code} at index {index} exceeds {label} range",
                record.name
            ));
        }
    }

    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        return Err(format!(
            "output parent directory does not exist: {}",
            parent.display()
        ));
    }
    let name = output
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("invalid output path {}", output.display()))?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| format!("system clock before Unix epoch: {error}"))?
        .as_nanos();
    let temporary = parent.join(format!(
        ".{name}.mqn-final-{}-{nonce}.tmp",
        std::process::id()
    ));
    let result = (|| -> Result<(), String> {
        std::fs::copy(input, &temporary)
            .map_err(|error| format!("copy source HFQ to {}: {error}", temporary.display()))?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&temporary)
            .map_err(|error| format!("open temporary HFQ {}: {error}", temporary.display()))?;
        let mut mapped = unsafe { memmap2::MmapMut::map_mut(&file) }
            .map_err(|error| format!("map temporary HFQ {}: {error}", temporary.display()))?;
        for record in records.iter().map(|entry| entry.as_record()) {
            let tensor = by_name[record.name];
            let start = tensor.data_offset;
            let bytes = &mut mapped[start..start + tensor.data_size];
            for (group, block) in bytes.chunks_exact_mut(group_bytes).enumerate() {
                let codes = &record.codes_u8[group * 256..(group + 1) * 256];
                if qt == 50 {
                    for (i, dst) in block[8..].iter_mut().enumerate() {
                        *dst = codes[i * 4]
                            | codes[i * 4 + 1] << 2
                            | codes[i * 4 + 2] << 4
                            | codes[i * 4 + 3] << 6;
                    }
                } else {
                    // Encoder quantize_mq3g256v2: eight three-bit codes
                    // form three little-endian bitstream bytes.
                    for (chunk, dst) in block[8..].chunks_exact_mut(3).enumerate() {
                        let q = &codes[chunk * 8..chunk * 8 + 8];
                        dst[0] = q[0] | q[1] << 3 | (q[2] & 3) << 6;
                        dst[1] = q[2] >> 2 | q[3] << 1 | q[4] << 4 | (q[5] & 1) << 7;
                        dst[2] = q[5] >> 1 | q[6] << 2 | q[7] << 5;
                    }
                }
            }
        }
        mapped
            .flush()
            .map_err(|error| format!("flush temporary HFQ: {error}"))?;
        drop(mapped);
        file.sync_all()
            .map_err(|error| format!("sync temporary HFQ: {error}"))?;
        let rewritten = RuntimeHfqFile::open_with_reap_plan(&temporary, None)
            .map_err(|error| format!("reopen temporary HFQ: {error}"))?;
        if !same_hfq_manifest(&source, &rewritten) {
            return Err("final-code import changed the HFQ manifest".to_string());
        }
        Ok(())
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    std::fs::rename(&temporary, output).map_err(|error| {
        format!(
            "rename completed HFQ {} to {}: {error}",
            temporary.display(),
            output.display()
        )
    })?;
    Ok((records.len(), source_sha))
}

#[cfg(test)]
mod mqn_final_code_tests {
    use super::*;
    use safetensors::tensor::{serialize_to_file, TensorView};
    use safetensors::Dtype;

    fn exercise(qt: u8, changed: bool) {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("source.hfq");
        let output = dir.path().join("result.hfq");
        let record_path = dir.path().join("codes.safetensors");
        let (m, k) = (2usize, 512usize);
        let weights: Vec<f32> = (0..m * k)
            .map(|i| ((i * 37) as f32 * 0.017).sin())
            .collect();
        let signs1 = gen_fwht_signs(42, 256);
        let signs2 = gen_fwht_signs(1042, 256);
        let (encoded, quant, stride) = if qt == 49 {
            (
                quantize_mq3g256v2(&weights, m, k, &signs1, &signs2),
                QuantType::MQ3G256V2,
                104,
            )
        } else {
            (
                quantize_mq2g256v2(&weights, m, k, &signs1, &signs2),
                QuantType::MQ2G256V2,
                72,
            )
        };
        let tensor_name = "model.layers.0.linear_attn.in_proj_a.weight";
        let sidecar_name = awq_sidecar_name(tensor_name);
        let s: Vec<u8> = (0..k).flat_map(|_| f32_to_f16(1.0).to_le_bytes()).collect();
        write_hfq(
            &input,
            1,
            "{}",
            &[
                HfqTensor {
                    name: tensor_name.into(),
                    quant_type: quant,
                    shape: vec![m as u32, k as u32],
                    group_size: 256,
                    data: encoded.clone(),
                    spilled_len: 0,
                },
                HfqTensor {
                    name: sidecar_name,
                    quant_type: QuantType::F16,
                    shape: vec![k as u32],
                    group_size: 0,
                    data: s.clone(),
                    spilled_len: 0,
                },
                HfqTensor {
                    name: "untouched.weight".into(),
                    quant_type: QuantType::F16,
                    shape: vec![4],
                    group_size: 0,
                    data: vec![7; 8],
                    spilled_len: 0,
                },
            ],
            None,
        )
        .unwrap();
        let sha = sha256_file_hex(&input).unwrap();
        let grid: Vec<u8> = encoded
            .chunks_exact(stride)
            .flat_map(|group| group[..8].to_vec())
            .collect();
        let mut codes = vec![0u8; m * k];
        for (group, block) in encoded.chunks_exact(stride).enumerate() {
            if qt == 50 {
                for (i, &byte) in block[8..].iter().enumerate() {
                    for j in 0..4 {
                        codes[group * 256 + i * 4 + j] = byte >> (j * 2) & 3;
                    }
                }
            } else {
                for (i, chunk) in block[8..].chunks_exact(3).enumerate() {
                    let word =
                        u32::from(chunk[0]) | u32::from(chunk[1]) << 8 | u32::from(chunk[2]) << 16;
                    for j in 0..8 {
                        codes[group * 256 + i * 8 + j] = (word >> (j * 3) & 7) as u8;
                    }
                }
            }
        }
        if changed {
            codes[2] ^= if qt == 49 { 7 } else { 3 };
        }
        let tensors = [
            ("S_f16", TensorView::new(Dtype::F16, vec![k], &s).unwrap()),
            (
                "d_z_f16",
                TensorView::new(Dtype::F16, vec![m, k / 256, 2, 2], &grid).unwrap(),
            ),
            (
                "codes_u8",
                TensorView::new(Dtype::U8, vec![m, k], &codes).unwrap(),
            ),
        ];
        let metadata = HashMap::from([
            ("name".into(), tensor_name.into()),
            ("M".into(), m.to_string()),
            ("K".into(), k.to_string()),
            ("qt".into(), qt.to_string()),
            ("source_sha".into(), sha.clone()),
        ]);
        serialize_to_file(tensors, Some(metadata), &record_path).unwrap();
        let (count, _) = export_mqn_final_codes(&input, &record_path, &output, qt).unwrap();
        assert_eq!(count, 1);
        if !changed {
            let mapped = load_mqn_final_code_record(&record_path, &sha, qt).unwrap();
            let record = mapped.as_record();
            assert!(validate_mqn_final_code_record(
                &Mq4v2FinalCodeRecord {
                    qt: if qt == 49 { 50 } else { 49 },
                    ..record
                },
                &sha,
                qt
            )
            .is_err());
            assert!(validate_mqn_final_code_record(
                &Mq4v2FinalCodeRecord { m: m + 1, ..record },
                &sha,
                qt
            )
            .is_err());
            assert!(validate_mqn_final_code_record(&record, &"0".repeat(64), qt).is_err());
        }
        let original = std::fs::read(&input).unwrap();
        let rewritten = std::fs::read(&output).unwrap();
        let offset = RuntimeHfqFile::open_with_reap_plan(&input, None)
            .unwrap()
            .tensors()
            .iter()
            .find(|tensor| tensor.name == tensor_name)
            .unwrap()
            .data_offset;
        let changed_offsets: Vec<usize> = original
            .iter()
            .zip(&rewritten)
            .enumerate()
            .filter_map(|(i, (a, b))| (a != b).then_some(i))
            .collect();
        let expected = if !changed {
            vec![]
        } else if qt == 49 {
            vec![offset + 8, offset + 9] // code 2 straddles MQ3 bytes 0 and 1
        } else {
            vec![offset + 8] // code 2 occupies MQ2 bits 4..5 of byte 0
        };
        assert_eq!(changed_offsets, expected);
        if !changed {
            assert_eq!(rewritten, original);
        }
    }

    #[test]
    fn mq3_final_codes_roundtrip_and_one_code() {
        exercise(49, false);
        exercise(49, true);
    }

    #[test]
    fn mq2_final_codes_roundtrip_and_one_code() {
        exercise(50, false);
        exercise(50, true);
    }
}

/// Formats `handle_early_special_formats` consumes before the main pipeline.
pub(crate) fn is_early_special_format(format: &str) -> bool {
    matches!(
        format,
        "maple"
            | "maple-preview"
            | "maple-ternary"
            | "deepseek4-dense-mfp4e8soa-overlay"
            | "ds4-dense-e8soa-overlay"
            | "deepseek4-dspark-e8soa"
            | "ds4-dspark-e8soa"
            | "deepseek4-dspark-mq2r"
            | "qwen3-dspark-q8"
            | "qwen35-dspark-q8"
    )
}

/// Which `run()` path these arguments dispatch to (same precedence as `run()`).
pub(crate) fn route_for(args: &QuantizeArgs) -> crate::cli::Route {
    use crate::cli::Route;
    #[cfg(feature = "qwen4-dev-profiles")]
    if args.qwen4_dev_tiny.is_some() {
        // clap makes this exclusive with --flux-pipe and --qwen4-flash-next.
        return Route::Qwen4DevTiny;
    }
    if args.flux_pipe.is_some() {
        Route::Flux
    } else if args.qwen4_flash_next {
        Route::Qwen4
    } else if args.recipe.as_deref() == Some("stock-fp8-mtp-sidecar") {
        Route::Qwen4StockMtpSidecar
    } else if args.recipe.is_some() {
        Route::Qwen4StockFp8
    } else if args.raon_shared_ffn.is_some() || args.raon_shared_ffn_verify.is_some() {
        // clap makes both flags exclusive with every other recipe route.
        Route::RaonSharedFfn
    } else if args.mq4v2_final_codes.is_some()
        || args.mq3v2_final_codes.is_some()
        || args.mq2v2_final_codes.is_some()
    {
        Route::FinalCodes
    } else if args.format == crate::inkling2_dspark::FORMAT {
        Route::Inkling2Dspark
    } else if is_early_special_format(&args.format) {
        Route::EarlySpecial
    } else if args
        .input
        .as_deref()
        .is_some_and(|i| crate::raon::is_raon_source_dir(Path::new(i)))
    {
        Route::Raon
    } else if args.reap_overlay.is_some() {
        Route::ReapOverlay
    } else {
        Route::Main
    }
}

pub(crate) fn run() {
    use clap::{CommandFactory, FromArgMatches};
    let matches = QuantizeArgs::command().get_matches();
    let args = QuantizeArgs::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    // Before every route: flux and qwen4 use rayon too.
    setup_thread_pool(&args);
    if let Err(e) = crate::cli::reject_unreachable(&matches, route_for(&args)) {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
    if matches!(
        route_for(&args),
        crate::cli::Route::EarlySpecial | crate::cli::Route::Raon | crate::cli::Route::Main
    ) {
        if let Err(e) = crate::removed_formats::refuse_removed_format(&args.format) {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }

    // ── FLUX.1 component pack (HFQM) — separate surface from quantizing ────
    // Packs a diffusers FLUX.1 pipe into per-component HFQ files instead of
    // running the quantize pipeline (--format is ignored on this path).
    if let Some(pipe) = &args.flux_pipe {
        let result = crate::pipeline_flux::run_flux_pack(
            std::path::Path::new(pipe),
            &args.flux_component,
            std::path::Path::new(&args.output),
        );
        match result {
            Ok(()) => return,
            Err(e) => {
                eprintln!("error: flux pack: {e}");
                std::process::exit(2);
            }
        }
    }

    // ── Native Qwen4/Qwen3.8-Flash-Next streaming artifact ──────────────
    // This is a dedicated transactional producer.  Keep it ahead of the
    // legacy format handlers so no old Qwen3.5/MTP extraction path can
    // partially consume the source.
    if args.qwen4_flash_next {
        let input = args
            .input
            .as_deref()
            .expect("--input is required with --qwen4-flash-next");
        let mode = match args.qwen4_component_mode.as_str() {
            "production" => crate::qwen4::Qwen4Mode::Production,
            "compact-fixture" => crate::qwen4::Qwen4Mode::CompactFixture,
            other => {
                eprintln!(
                    "error: --qwen4-component-mode unknown mode '{other}' \
                     (expected production|compact-fixture)"
                );
                std::process::exit(2);
            }
        };
        if args.vision_only && mode != crate::qwen4::Qwen4Mode::Production {
            eprintln!("error: --qwen4-flash-next --vision-only requires production component mode");
            std::process::exit(2);
        }
        if (args.qwen4_expert_codes.is_some()
            || args.qwen4_layer_map.is_some()
            || !args.qwen4_grid_codes.is_empty())
            && args.qwen4_expert_grid == Some(crate::cli::Qwen4ExpertGrid::Asymmetric)
        {
            eprintln!(
                "error: --qwen4-expert-codes, --qwen4-layer-map, and --qwen4-grid-codes pack \
                 symmetric experts; --qwen4-expert-grid asymmetric contradicts them"
            );
            std::process::exit(2);
        }
        if let Some(down_grid) = args.qwen4_expert_down_grid {
            if !matches!(
                down_grid,
                crate::cli::Qwen4ExpertGrid::Symmetric
                    | crate::cli::Qwen4ExpertGrid::W5
                    | crate::cli::Qwen4ExpertGrid::W6
            ) {
                eprintln!(
                    "error: --qwen4-expert-down-grid accepts only symmetric, w5, or w6 (got {down_grid:?})"
                );
                std::process::exit(2);
            }
            if args.qwen4_expert_grid == Some(crate::cli::Qwen4ExpertGrid::Asymmetric) {
                eprintln!(
                    "error: --qwen4-expert-down-grid packs symmetric down experts; \
                     --qwen4-expert-grid asymmetric contradicts it"
                );
                std::process::exit(2);
            }
        }
        let symmetric_experts = args.qwen4_expert_codes.is_some()
            || args.qwen4_layer_map.is_some()
            || !args.qwen4_grid_codes.is_empty()
            || args.qwen4_expert_down_grid.is_some()
            || matches!(
                args.qwen4_expert_grid,
                Some(
                    crate::cli::Qwen4ExpertGrid::Symmetric
                        | crate::cli::Qwen4ExpertGrid::W6
                        | crate::cli::Qwen4ExpertGrid::W5
                        | crate::cli::Qwen4ExpertGrid::HybridW6
                )
            );
        let w6_experts = args.qwen4_expert_grid == Some(crate::cli::Qwen4ExpertGrid::W6);
        let w5_experts = args.qwen4_expert_grid == Some(crate::cli::Qwen4ExpertGrid::W5);
        let parse_layer_list = |spec: &str, flag: &str| -> std::collections::BTreeSet<usize> {
            const MAX_LAYER_INDEX: usize = 1024;
            let mut set = std::collections::BTreeSet::new();
            for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some((a, b)) = tok.split_once('-') {
                    let lo: usize = a.parse().unwrap_or_else(|_| {
                        eprintln!("error: invalid layer range `{tok}` in {flag}");
                        std::process::exit(2);
                    });
                    let hi: usize = b.parse().unwrap_or_else(|_| {
                        eprintln!("error: invalid layer range `{tok}` in {flag}");
                        std::process::exit(2);
                    });
                    if hi < lo || hi > MAX_LAYER_INDEX {
                        eprintln!(
                            "error: invalid layer range `{tok}` in {flag} (need lo <= hi <= {MAX_LAYER_INDEX})"
                        );
                        std::process::exit(2);
                    }
                    for l in lo..=hi {
                        set.insert(l);
                    }
                } else {
                    let l: usize = tok.parse().unwrap_or_else(|_| {
                        eprintln!("error: invalid layer `{tok}` in {flag}");
                        std::process::exit(2);
                    });
                    if l > MAX_LAYER_INDEX {
                        eprintln!(
                            "error: layer `{tok}` in {flag} exceeds maximum {MAX_LAYER_INDEX}"
                        );
                        std::process::exit(2);
                    }
                    set.insert(l);
                }
            }
            if set.is_empty() {
                eprintln!("error: {flag} selected no layers");
                std::process::exit(2);
            }
            set
        };
        let hybrid_w6_layers =
            if args.qwen4_expert_grid == Some(crate::cli::Qwen4ExpertGrid::HybridW6) {
                let spec = args.qwen4_w6_layers.as_deref().unwrap_or_else(|| {
                    eprintln!("error: --qwen4-expert-grid hybrid-w6 requires --qwen4-w6-layers");
                    std::process::exit(2);
                });
                Some(parse_layer_list(spec, "--qwen4-w6-layers"))
            } else {
                None
            };
        let layer_map = args.qwen4_layer_map.as_deref().map(|path| {
            crate::qwen4::parse_layer_map_file(path).unwrap_or_else(|e| {
                eprintln!("error: --qwen4-layer-map {}: {e}", path.display());
                std::process::exit(2);
            })
        });
        let grid_codes = crate::qwen4::parse_grid_codes_specs(&args.qwen4_grid_codes)
            .unwrap_or_else(|e| {
                eprintln!("error: --qwen4-grid-codes: {e}");
                std::process::exit(2);
            });
        let result = if args.vision_only {
            crate::qwen4::run_vision_cli(Path::new(input), Path::new(&args.output))
        } else {
            crate::qwen4::run_cli_with_mode(
                Path::new(input),
                Path::new(&args.output),
                mode,
                args.qwen4_expert_codes.as_deref(),
                hybrid_w6_layers,
                symmetric_experts,
                w6_experts,
                w5_experts,
                args.qwen4_expert_down_grid,
                layer_map,
                grid_codes,
            )
        };
        match result {
            Ok(summary) => {
                eprintln!(
                    "qwen4: wrote {} ({} entries: {} experts, {} PLE shards; \
                     resident={} bytes, external PLE={} bytes; \
                     predicted={} bytes, scratch_high_water={} bytes)",
                    args.output,
                    summary.entries,
                    summary.expert_entries,
                    summary.ple_shards,
                    summary.resident_bytes,
                    summary.external_ple_bytes,
                    summary.predicted_output_bytes,
                    summary.scratch_high_water_bytes
                );
                if let Some(calibration) = summary.expert_codes {
                    eprintln!(
                        "qwen4: expert codes: {} expert matrices from records ({} measured, {} \
                         rtn_fallback), {} symmetric-RTN fallback without a record",
                        calibration.from_records(),
                        calibration.measured_matrices,
                        calibration.rtn_fallback_matrices,
                        calibration.no_record_matrices
                    );
                }
                return;
            }
            Err(error) => {
                eprintln!("error: qwen4 streaming pack: {error}");
                std::process::exit(2);
            }
        }
    }

    // ── Stock FP8 MTP head sidecar (`--recipe stock-fp8-mtp-sidecar`) ───
    // Production-only dedicated producer; `reject_unreachable` has already
    // refused every flag it does not read.
    if args.recipe.as_deref() == Some("stock-fp8-mtp-sidecar") {
        let input = args
            .input
            .as_deref()
            .expect("--input is required with --recipe stock-fp8-mtp-sidecar");
        let Some(base) = args.base.as_deref() else {
            eprintln!("error: --recipe stock-fp8-mtp-sidecar requires --base <model.hfq>");
            std::process::exit(2);
        };
        let output = (!args.output.is_empty()).then(|| Path::new(&args.output));
        match crate::qwen4::run_stock_fp8_mtp_sidecar_cli(
            Path::new(input),
            Path::new(base),
            output,
            args.base_sha256.as_deref(),
        ) {
            Ok(summary) => {
                eprintln!(
                    "stock-fp8-mtp-sidecar: wrote {} ({} entries: {} experts; \
                     mtp fp8 tensors scanned={}; payload={} bytes; sidecar={} bytes sha256={}; \
                     base sha256={}; receipt={}; {:.1}s)",
                    summary.output.display(),
                    summary.entries,
                    summary.expert_entries,
                    summary.mtp_fp8_scanned,
                    summary.payload_bytes,
                    summary.sidecar_bytes,
                    summary.sidecar_sha256,
                    summary.base_sha256,
                    summary.receipt_path.display(),
                    summary.elapsed_seconds
                );
                return;
            }
            Err(error) => {
                eprintln!("error: stock-fp8-mtp-sidecar: {error}");
                std::process::exit(2);
            }
        }
    }

    // ── Inkling-2 DSpark draft sidecar (`--format inkling2-dspark-bf16`) ────
    // Dedicated producer: pinned `mtp.safetensors` + the paired trunk HFQ.
    if route_for(&args) == crate::cli::Route::Inkling2Dspark {
        let input = args
            .input
            .as_deref()
            .expect("--input is required with --format inkling2-dspark-bf16");
        let Some(base) = args.base.as_deref() else {
            eprintln!("error: --format inkling2-dspark-bf16 requires --base <trunk.hfq>");
            std::process::exit(2);
        };
        let output = (!args.output.is_empty()).then(|| Path::new(&args.output));
        match crate::inkling2_dspark::run_cli(
            Path::new(input),
            Path::new(base),
            args.base_sha256.as_deref(),
            output,
        ) {
            Ok(s) => {
                eprintln!(
                    "inkling2-dspark-bf16: wrote {} (trunk layout {}, {} tensors, {} bytes, sha256={})",
                    s.output.display(),
                    s.layout,
                    s.tensors,
                    s.bytes,
                    s.sha256
                );
                return;
            }
            Err(error) => {
                eprintln!("error: inkling2-dspark-bf16: {error}");
                std::process::exit(2);
            }
        }
    }

    // ── Stock FP8 passthrough converter (`--recipe stock-fp8`) ──────────
    // Selected by the recipe flag alone; a dedicated producer with its own
    // manifest pin, receipt and writer.  It never reaches the legacy
    // handlers below, and `reject_unreachable` has already refused every
    // flag it does not read.
    if let Some(recipe) = args.recipe.as_deref() {
        debug_assert_eq!(recipe, "stock-fp8", "clap restricts --recipe to stock-fp8");
        let input = args
            .input
            .as_deref()
            .expect("--input is required with --recipe stock-fp8");
        let mode = match args.qwen4_component_mode.as_str() {
            "production" => crate::qwen4::Qwen4Mode::Production,
            "compact-fixture" => crate::qwen4::Qwen4Mode::CompactFixture,
            other => {
                eprintln!(
                    "error: --qwen4-component-mode unknown mode '{other}' \
                     (expected production|compact-fixture)"
                );
                std::process::exit(2);
            }
        };
        match crate::qwen4::run_stock_fp8_cli(Path::new(input), Path::new(&args.output), mode) {
            Ok(summary) => {
                eprintln!(
                    "stock-fp8: wrote {} ({} entries: {} experts, {} PLE shards; \
                     fp8 tensors scanned={}, mtp omitted={}, vision omitted={}; \
                     artifact={} bytes sha256={}; receipt={}; {:.1}s)",
                    args.output,
                    summary.entries,
                    summary.expert_entries,
                    summary.ple_shards,
                    summary.fp8_scanned,
                    summary.mtp_omitted,
                    summary.vision_omitted,
                    summary.artifact_bytes,
                    summary.artifact_sha256,
                    summary.receipt_path.display(),
                    summary.elapsed_seconds
                );
                return;
            }
            Err(error) => {
                eprintln!("error: stock-fp8 conversion: {error}");
                std::process::exit(2);
            }
        }
    }

    // ── Developer-only complete tiny Qwen4 checkpoint ───────────────────
    // Feature-gated; consumes only --input/--output/--qwen4-dev-tiny and is
    // dispatched to its own producer entry, never to the Flash-Next path.
    #[cfg(feature = "qwen4-dev-profiles")]
    if let Some(encoding) = args.qwen4_dev_tiny.as_deref() {
        let encoding = match encoding {
            "source-exact" => crate::qwen4::Qwen4DevTinyEncoding::SourceExact,
            "packed" => crate::qwen4::Qwen4DevTinyEncoding::Packed,
            other => {
                eprintln!(
                    "error: --qwen4-dev-tiny unknown encoding '{other}' \
                     (expected source-exact|packed)"
                );
                std::process::exit(2);
            }
        };
        let input = args
            .input
            .as_deref()
            .expect("--input is required with --qwen4-dev-tiny");
        if input.starts_with("hf://") {
            eprintln!("error: --qwen4-dev-tiny needs a local safetensors directory, not '{input}'");
            std::process::exit(2);
        }
        match crate::qwen4::run_dev_tiny_cli(Path::new(input), Path::new(&args.output), encoding) {
            Ok(summary) => {
                eprintln!(
                    "qwen4 dev-tiny: wrote {} ({} entries: {} experts; \
                     resident={} bytes; predicted={} bytes, scratch_high_water={} bytes)",
                    args.output,
                    summary.entries,
                    summary.expert_entries,
                    summary.resident_bytes,
                    summary.predicted_output_bytes,
                    summary.scratch_high_water_bytes
                );
                return;
            }
            Err(error) => {
                eprintln!("error: qwen4 dev-tiny pack: {error}");
                std::process::exit(2);
            }
        }
    }

    // ── Raon-1-mini always-active FFN swap / verify (existing qt44 artifact in) ──
    if route_for(&args) == crate::cli::Route::RaonSharedFfn {
        use crate::raon::{raon_hfq_diff, swap_shared_ffn, Scope, SharedFfn};
        let input = Path::new(args.input.as_deref().expect("--input is required"));
        let scope = match Scope::parse(args.raon_shared_ffn_scope.as_deref().unwrap_or("all")) {
            Ok(scope) => scope,
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(2);
            }
        };
        if let Some(storage) = args.raon_shared_ffn.as_deref() {
            let source = args
                .raon_source
                .as_deref()
                .expect("--raon-source is required with --raon-shared-ffn");
            match SharedFfn::parse(storage)
                .and_then(|t| swap_shared_ffn(input, source, Path::new(&args.output), t, scope))
            {
                Ok(summary) => {
                    eprintln!("{}", summary.report());
                    eprintln!("raon: OK {}", args.output);
                    return;
                }
                Err(error) => {
                    eprintln!("error: raon shared-FFN swap failed: {error}");
                    std::process::exit(2);
                }
            }
        }
        let storage = args
            .raon_shared_ffn_verify
            .as_deref()
            .expect("route implies --raon-shared-ffn-verify");
        match SharedFfn::parse(storage)
            .and_then(|t| raon_hfq_diff(input, Path::new(&args.output), t, scope))
        {
            Ok(report) => {
                eprint!("{}", report.table());
                if report.ok() {
                    eprintln!("raon: shared-FFN {storage} verify OK ({})", args.output);
                    return;
                }
                for v in report.violations.iter().take(50) {
                    eprintln!("violation: {v}");
                }
                eprintln!(
                    "error: raon shared-FFN verify failed: {} violation(s)",
                    report.violations.len()
                );
                std::process::exit(2);
            }
            Err(error) => {
                eprintln!("error: raon shared-FFN verify failed: {error}");
                std::process::exit(2);
            }
        }
    }

    if let Some(records_path) = args.mq4v2_final_codes.as_deref() {
        let input = args
            .input
            .as_deref()
            .expect("--input is required for --mq4v2-final-codes");
        match export_mq4v2_final_codes(Path::new(input), records_path, Path::new(&args.output)) {
            Ok((count, source_sha)) => {
                eprintln!(
                    "MQ4V2 final-code import complete: {count} tensor(s), source_sha={source_sha}, output={}",
                    args.output
                );
                return;
            }
            Err(error) => {
                eprintln!("error: MQ4V2 final-code import failed: {error}");
                std::process::exit(2);
            }
        }
    }

    for (qt, records_path) in [
        (49, args.mq3v2_final_codes.as_deref()),
        (50, args.mq2v2_final_codes.as_deref()),
    ] {
        if let Some(records_path) = records_path {
            let input = args
                .input
                .as_deref()
                .expect("--input is required for final-code import");
            match export_mqn_final_codes(
                Path::new(input),
                records_path,
                Path::new(&args.output),
                qt,
            ) {
                Ok((count, source_sha)) => {
                    eprintln!("MQ{}V2 final-code import complete: {count} tensor(s), source_sha={source_sha}, output={}", if qt == 49 { 3 } else { 2 }, args.output);
                    return;
                }
                Err(error) => {
                    eprintln!("error: final-code import failed: {error}");
                    std::process::exit(2);
                }
            }
        }
    }

    // ── Raon-1-mini (arch 19): dedicated symmetric qt44 control producer ──
    // Selected by the source config's `model_type == raon1_mini`. Only the
    // recipe `--format mq4 --mq4v2-symmetric --tier xt` exists for it; any
    // other combination is refused rather than silently reinterpreted.
    if route_for(&args) == crate::cli::Route::Raon {
        let input = args.input.as_deref().expect("--input is required");
        match crate::raon::run_recipe(
            Path::new(input),
            Path::new(&args.output),
            &args.format,
            args.mq4v2_symmetric,
            args.tier.as_deref(),
            args.raon_attn_mq8,
        ) {
            Ok(summary) => {
                eprintln!(
                    "raon: OK {}: {} tensors ({} qt44, {} unit AWQ sidecars, {} padded K1088->1280, \
                     {} symmetric half headers verified), {} data bytes, qt census {:?}",
                    args.output,
                    summary.tensors,
                    summary.qt44,
                    summary.sidecars,
                    summary.padded,
                    summary.halves_verified,
                    summary.bytes,
                    summary.by_qt
                );
                return;
            }
            Err(error) => {
                eprintln!("error: raon conversion failed: {error}");
                std::process::exit(2);
            }
        }
    }

    // ── Strict validation before worker threads ──────────────────────────
    // Unknown class/dtype tokens must fail before rayon spawn, and CLI/env
    // parsers must share the same strict set.
    crate::model_filter::validate_env_fixed_tier_or_exit();
    let product_tier: Option<crate::model_filter::ProductTier> = match args.tier.as_deref() {
        Some(s) => match crate::model_filter::ProductTier::from_flag(s) {
            Some(t) => Some(t),
            None => {
                eprintln!("error: --tier unknown tier '{s}' (expected xt|base|pro)");
                std::process::exit(2);
            }
        },
        None => None,
    };
    // CLI --fixed-tier overrides env; parsed and validated via the same strict parser.
    crate::model_filter::set_fixed_tier_cli(args.fixed_tier.clone());
    crate::model_filter::set_product_tier_cli(product_tier);
    if let Some(t) = product_tier {
        eprintln!(
            "product tier: {} (lifted classes: {})",
            t.label(),
            t.lifted_classes().join(",")
        );
        if let Some(map) = crate::model_filter::fixed_tier_map_cli() {
            let mut entries: Vec<String> = map.iter().map(|(k, v)| format!("{k}:{v}")).collect();
            entries.sort();
            eprintln!("fixed-tier overrides: {}", entries.join(","));
        }
    } else if crate::model_filter::fixed_tier_map_cli().is_some() {
        let map = crate::model_filter::fixed_tier_map_cli().unwrap();
        let mut entries: Vec<String> = map.iter().map(|(k, v)| format!("{k}:{v}")).collect();
        entries.sort();
        eprintln!("fixed-tier overrides (CLI): {}", entries.join(","));
    }

    let input_dir = args
        .input
        .as_deref()
        .expect("--input is required unless --flux-pipe is given");
    let output_path = args.output.as_str();
    let format = args.format.as_str();

    if handle_early_special_formats(&args) {
        return;
    }

    // SP4 selective re-quant overlay mode. `--reap-overlay <plan-dir>` activates
    // it: instead of quantizing the whole model, only the tensors named by the
    // plan's `quant_overrides` are decoded from the original safetensors and
    // re-quantized into a small `overlay.hfq` (written to `--reap-out`).
    // `--reap-arch` overrides the auto-detected arch family used for
    // tensor-name matching. See reap_overlay.rs / SP4 plan Task 4.
    let reap_overlay_dir = args.reap_overlay.clone();
    let reap_out = args.reap_out.clone();
    let reap_arch_flag = args.reap_arch.clone();
    // SP4b bake mode. `--reap-bake <plan-dir>` runs the NORMAL whole-model
    // quantize to completion BUT with a per-tensor override hook active: any
    // tensor the plan's `quant_overrides` name is re-quantized to its override
    // tier; every other tensor keeps its arch-specific default quant. The whole
    // model is written via the usual `write_hfq` to `--reap-out` (or the normal
    // `--format` output path). Mutually exclusive with `--reap-overlay`.
    let reap_bake_dir = args.reap_bake.clone();
    if reap_bake_dir.is_some() && reap_overlay_dir.is_some() {
        eprintln!("reap: --reap-bake and --reap-overlay are mutually exclusive");
        std::process::exit(1);
    }

    // Optional imatrix (llama.cpp GGUF format with .in_sum2 / .counts per-tensor).
    // When provided, MQ2-Lloyd quantization uses per-column importance weights
    // to bias centroid placement. See `quantize_mq2g256_lloyd_weighted`.
    let imatrix_path: Option<&Path> = args.imatrix.as_deref();
    let imatrix_gguf: Option<gguf_input::GgufFile> = imatrix_path.map(|p| {
        eprintln!("Loading imatrix: {}", p.display());
        gguf_input::GgufFile::open(p).unwrap_or_else(|e| {
            eprintln!("imatrix open failed: {e}");
            std::process::exit(2);
        })
    });
    if let Some(ref gg) = imatrix_gguf {
        let n_in_sum2 = gg
            .tensors
            .iter()
            .filter(|t| t.name.ends_with(".in_sum2"))
            .count();
        let n_counts = gg
            .tensors
            .iter()
            .filter(|t| t.name.ends_with(".counts"))
            .count();
        eprintln!(
            "  imatrix: {} in_sum2 + {} counts tensors",
            n_in_sum2, n_counts
        );
    }
    // q8f16 = all weights Q8 (interleaved blocks)
    // q4f16 = all weights Q4_F16_G64
    // q8-mixed = Q8 attn + Q4_K FFN (best tok/s for VRAM-constrained)
    // q8-fast = Q8 attn + Q4-as-Q8 FFN (all Q8 occupancy, most VRAM)
    let use_q8 = format == "q8f16" || format == "q8";
    // F32 oracle: full-precision passthrough. Every tensor stored
    // as QuantType::F32 (qt=2) -- weights, norms, embeddings. The bf16 source
    // is widened bf16->f32 (lossless), giving the engine a superset-precision
    // reference forward for self-sufficient KLD eval.
    let use_f32_passthrough = format == "f32" || format == "f32-passthrough" || format == "oracle";
    let use_mixed = format == "q8-mixed" || format == "mixed";
    let use_fast = format == "q8-fast" || format == "fast";
    let use_q4k_all = format == "q4k";
    let use_q4k_q8embed = format == "q4k-q8embed";
    let use_mq8g256 = format == "mq8" || format == "mq8g256";
    // DeepSeek V4 recipe (2026-05-20): routed experts → MQ2-Lloyd, every other
    // 2D weight → Q8F16, with norms/biases/HC matrices falling through
    // to the F16 fallback path via `should_quantize() == false`.
    // No K-map, no imatrix promotions, no source-dtype distinctions in
    // the quant branch — uniform Q8F16 for everything that's a real
    // matmul weight. Designed to re-quant DeepSeek-V4-Flash including
    // the MTP head at maximum precision for the dense path.
    let use_deepseek4_source_precision = format == "deepseek4-q8-mtp"
        || format == "deepseek4-q8"
        || format == "deepseek4-source-precision"
        || format == "deepseek4-source"
        || format == "deepseek4-mtp-precise"
        || format == "deepseek4-mq3lloyd";
    let use_deepseek4_mq2rxt_overlay = format == "deepseek4-mq2rxt-overlay";
    // deepseek4-mq3lloyd: identical recipe to deepseek4-q8 (non-expert 2D →
    // Q8F16, norms/HC → F16) EXCEPT routed experts ship as MQ3G256Lloyd
    // (qt=20, 112 B/group) instead of MQ2G256Lloyd.
    let use_deepseek4_mq3_experts = format == "deepseek4-mq3lloyd";
    // deepseek4-mtp-precise: addon-only build (use with --include-prefix mtp.) that
    // keeps every mtp.0.* DENSE weight at F16 instead of Q8F16. Doubles the
    // addon size (~2 GB → ~3 GB) but eliminates Q8 quant noise on the MTP
    // attn projections, e_proj, h_proj, and shared experts. MTP is small
    // enough that the precision matters disproportionately — V3 paper's
    // 60-80% acceptance benchmark assumes weights at training precision,
    // not 8-bit. Routed experts stay MQ2-Lloyd (no precision-upgrade option
    // available without a new MoE GEMV kernel).
    let use_mtp_precise = format == "deepseek4-mtp-precise";
    let use_mq4g256 = format == "mq4v1" || format == "mq4g256" || format == "magnum";
    // Experts-only Lloyd (Inkling-2 Lever 1): dense tensors stay qt44 (the
    // dense dispatch checks use_mq4v2 first), routed experts go qt52 (the
    // arch-24 expert ingest checks use_mq4v2_lloyd). Reuses both existing
    // arms; no new quant math. The symmetric-base `-mq4` recipe (symmetric
    // non-XT dense+experts for the XTS-vs-Lloyd head-to-head) hooks in here
    // later as a separate `--format` arm — it is not this recipe.
    let use_mq4l_experts_only = format == "mq4l-experts" || format == "mq4v2-lloyd-experts";
    let use_mq4v2 =
        format == "mq4v2" || format == "mq4" || format == "mq4g256v2" || use_mq4l_experts_only;
    let use_mq4v2_lloyd = format == "mq4v2-lloyd"
        || format == "mq4v2l"
        || format == "mq4l"
        || format == "mq4g256v2l"
        || format == "mq4g256v2-lloyd"
        || use_mq4l_experts_only;
    let use_hfq4g256 = format == "hfq4g256" || format == "hfq4" || format == "hf4";
    let use_hfq_mixed = format == "hfq-mixed"; // Q8 attn + HFQ4 FFN
    let use_mq6g256 = format == "mq6" || format == "mq6g256";
    let use_mq5g256 = format == "mq5" || format == "mq5g256";
    let use_mq6g256v2 = format == "mq6v2" || format == "mq6g256v2";
    let use_mq5g256v2 = format == "mq5v2" || format == "mq5g256v2";
    let use_mq3g256v2 = format == "mq3v2" || format == "mq3g256v2";
    // Native-bf16 reference. Cohere2MoE and Qwen3.5 store matmul weights as
    // the exact downloaded BF16 bytes; `f16` is a lossy-reconvert alternative
    // tier, while the all-F32 `oracle` doubles storage.
    let use_bf16 = format == "bf16" || format == "bf16-passthrough" || format == "oracle";
    let use_f16 = format == "f16" || format == "f16-passthrough";
    // ── Graded per-expert mixed precision (HIPFIRE_MOE_GRADED) ────────────
    // When set, each routed 3D-MoE expert in a layer is assigned its OWN
    // dtype: the top `HIPFIRE_MOE_HOT_FRAC` (default 0.2) experts BY IMATRIX
    // ROUTING COUNT → MQ6 (hot), the rest → MQ2-Lloyd (cold). A single
    // parent (one layer's gate_up_proj or down_proj) therefore emits MIXED
    // per-expert dtypes; the runtime builds a per-expert dtype-tag table
    // from each expert's gpu_dtype and dispatches the merged MQ6/MQ2-Lloyd
    // decode kernel. Requires --imatrix (the .counts tensor). Mutually
    // exclusive with the AWQ / Lloyd-tier expert paths (graded is the first
    // arm in the rayon dispatch). Compose with --format mq4 --no-kmap so the
    // DENSE attn/shared weights stay MQ4 and only the 3D experts are graded.
    let use_moe_graded = hipfire_config::developer_var("HIPFIRE_MOE_GRADED")
        .ok()
        .as_deref()
        == Some("1");
    let moe_hot_frac: f64 = hipfire_config::developer_var("HIPFIRE_MOE_HOT_FRAC")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map(|f| f.clamp(0.0, 1.0))
        .unwrap_or(0.2);
    if use_moe_graded && imatrix_path.is_none() {
        eprintln!(
            "error: HIPFIRE_MOE_GRADED=1 requires --imatrix <PATH> (uses per-expert .counts)"
        );
        std::process::exit(2);
    }
    if use_moe_graded {
        eprintln!(
            "note: HIPFIRE_MOE_GRADED=1 — top {:.0}% routed experts per layer (by\n\
             imatrix .counts) -> MQ6, rest -> MQ2-Lloyd. Emits MIXED per-expert\n\
             dtypes; requires the merged MQ6/MQ2-Lloyd decode kernel at runtime.",
            moe_hot_frac * 100.0
        );
    }
    // ── N-tier graded MoE (HIPFIRE_MOE_TIER_MAP) ─────────────────────────────
    // When set to a path, reads a file of "LAYER EXPERT DTYPE" lines and
    // builds a per-(layer,expert) tier assignment for BOTH gate_up and down
    // projections. Supported DTYPE values: MQ6, MQ4, MQ3L, MQ2L.
    // Placed BEFORE the graded_hot arm in the rayon dispatch (takes priority).
    // Does NOT require --imatrix; does NOT restrict to down_proj.
    // Compose with --format mq4 --no-kmap --awq (dense attn/shared keep AWQ-MQ4).
    let moe_tier_map: Option<std::collections::HashMap<(usize, usize), QuantType>> = if let Ok(
        path,
    ) =
        hipfire_config::developer_var("HIPFIRE_MOE_TIER_MAP")
    {
        let content = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("error: HIPFIRE_MOE_TIER_MAP={path}: {e}");
            std::process::exit(2);
        });
        let mut map = std::collections::HashMap::new();
        for (lineno, line) in content.lines().enumerate() {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 3 {
                continue;
            }
            let lay: usize = cols[0].parse().unwrap_or_else(|_| {
                eprintln!("error: {path}:{}: bad layer '{}'", lineno + 1, cols[0]);
                std::process::exit(2);
            });
            let exp: usize = cols[1].parse().unwrap_or_else(|_| {
                eprintln!("error: {path}:{}: bad expert '{}'", lineno + 1, cols[1]);
                std::process::exit(2);
            });
            let qt = match cols[2] {
                "MQ6" => QuantType::MQ6G256,
                "MQ4" => QuantType::MQ4G256,
                "MQ3L" => QuantType::MQ3G256Lloyd,
                "MQ2L" => QuantType::MQ2G256Lloyd,
                // GL = global codebook (one per tensor, shipped as kernel scalar
                // args) + per-block fp16 scale, SoA. 2.0625 / 3.0625 bpw vs the
                // per-block Lloyd family's 2.25 / 3.5 -- 0.1875 bpw cheaper for a
                // measured +1.16% KLD and -0.08% decode. DECODE-ONLY: no grouped
                // or batched GL kernels exist, so a GL model prefills per-token.
                "MQ2GL" => QuantType::MQ2G256GL,
                "MQ3GL" => QuantType::MQ3G256GL,
                "E8" | "MFP4E8" | "MFP4G32E8" => QuantType::MFP4G32E8,
                "MFP3E8" | "MFP3G32E8" => QuantType::MFP3G32E8,
                "MFP2E8" | "MFP2G32E8" => QuantType::MFP2G32E8,
                other => {
                    eprintln!(
                        "error: {path}:{}: unknown dtype '{}' (expected MQ6/MQ4/MQ3L/MQ2L/MQ2GL/MQ3GL/E8/MFP3E8/MFP2E8)",
                        lineno + 1,
                        other
                    );
                    std::process::exit(2);
                }
            };
            map.insert((lay, exp), qt);
        }
        eprintln!(
            "note: HIPFIRE_MOE_TIER_MAP={path} — {} (layer,expert) tier assignments loaded.",
            map.len()
        );
        Some(map)
    } else {
        None
    };
    // Mixed: MQ4 for attention/shared-expert + MQ6 for routed experts only.
    // Saves ~15 GB vs full MQ6 on 122B-A10B (75 GB vs 90 GB), fits in 125 GB UMA.
    let use_mq4_mq6exp = format == "mq4-mq6exp" || format == "mq4-mq6experts";
    // Round-trip quality probe: route routed-MoE experts through MQ2-Lloyd
    // quantize → dequantize → re-quantize as HFQ4. The .hfq ships as plain
    // MQ4 (HFQ4G256), no runtime changes. Measures whether 2-bit noise on
    // routed experts survives the MoE sparse-usage rescue, before sinking
    // a week into new MoE-2bit GEMV kernels.
    let use_mq4_mq2lloydexp = format == "mq4-mq2lloydexp"
        || format == "mq4-mq2lloydexperts"
        || format == "mq4-mq2lloyd-exp";
    // GL twin of the probe above: identical pipeline, but routed experts go
    // through the GLOBAL-codebook codec (one tensor-wide Lloyd–Max Gaussian
    // codebook + per-block fp16 scale) instead of a per-block fitted codebook.
    // Ships as HFQ4G256 exactly like `mq4-mq2lloydexp`, so both probes land in
    // the same container and a KLD delta between them isolates the codec —
    // no engine, loader, or kernel changes on either arm.
    let use_mq4_mq2glexp =
        format == "mq4-mq2glexp" || format == "mq4-mq2glexperts" || format == "mq4-mq2gl-exp";
    if use_mq4_mq2glexp {
        eprintln!(
            "note: --format mq4-mq2glexp is a quality probe — routed MoE experts\n\
             go through the GLOBAL-codebook 2-bit codec (one tensor-wide\n\
             Lloyd–Max Gaussian codebook + per-block fp16 scale) round-trip\n\
             (quantize → dequantize) and ship as HFQ4G256. Identical container\n\
             to --format mq4-mq2lloydexp, so a KLD delta between the two\n\
             isolates the codec. No engine/loader/kernel changes on either arm."
        );
    }
    if use_mq4_mq2lloydexp {
        eprintln!(
            "note: --format mq4-mq2lloydexp is a quality probe — routed MoE\n\
             experts go through MQ2-Lloyd round-trip (quantize → dequantize)\n\
             before being re-quantized as MQ4. Output is shipped as plain\n\
             MQ4 (no runtime changes needed). Measures whether MoE sparse\n\
             usage rescues MQ2-Lloyd at the experts before investing in new\n\
             MoE-2bit GEMV kernels."
        );
    }
    // Native Phase-2 form: routed MoE experts ship as native MQ2G256Lloyd
    // (qt=19). Requires runtime support — the qwen35 MoE forward path must
    // dispatch the new gemv_mq2g256_lloyd_moe_*_indexed* kernels (or fall
    // through to weight_gemv's MQ2G256Lloyd arm for the slow per-expert
    // path).
    let use_mq4_mq2lloyd_native = format == "mq4-mq2lloyd-native"
        || format == "mq4-mq2lloydexp-native"
        || format == "mq4-mq2lloyd-routed";
    // kmap-respecting variant: like mq4-mq2lloyd-native, but routed-expert
    // tensors that the kmap flags as Promote6 stay at MQ6 (instead of being
    // demoted to MQ2-Lloyd). Reduces precision-loss on the ~30% of layers
    // that the alternating K-map identifies as important. Larger file
    // (extra MQ6 layers) but expected to recover quality on attractor-prone
    // prompts that mq4-mq2lloyd-native truncated early.
    let use_mq4_mq2lloyd_kmap = format == "mq4-mq2lloyd-kmap"
        || format == "mq4-mq2lloyd-respectkmap"
        || format == "mq4-mq2lloyd-kmap-promote";
    // Imatrix-weighted variant: like mq4-mq2lloyd-kmap, but the Lloyd
    // codebook for each non-promoted expert is fit with per-column
    // importance weights from a llama.cpp imatrix file (--imatrix flag).
    // The kmap-promoted ~30 % of expert layers still stay at MQ6.
    let use_mq4_mq2lloyd_imatrix = format == "mq4-mq2lloyd-imatrix"
        || format == "mq4-mq2lloyd-kmap-imatrix"
        || format == "mq4-mq2lloyd-imatrix-kmap";
    // MQ3-Lloyd-on-routed-experts: 3 bpw alternative when 2 bpw isn't enough.
    // Kmap-respecting: promoted experts → MQ6, rest → MQ3-Lloyd (qt=20).
    // No imatrix variant for MQ3 in this commit — MQ3-Lloyd is empirically
    // production-grade on Qwen3.5-MoE A3B, so uniform Lloyd is the baseline.
    let use_mq4_mq3lloyd_kmap = format == "mq4-mq3lloyd-kmap"
        || format == "mq4-mq3lloyd-routed"
        || format == "mq4-mq3lloyd-exp";
    let allow_mq3_lloyd_for_mixed = args.allow_mq3_lloyd
        || hipfire_config::developer_var("HIPFIRE_ALLOW_MQ3_LLOYD")
            .ok()
            .as_deref()
            == Some("1");
    if use_mq4_mq3lloyd_kmap && !allow_mq3_lloyd_for_mixed {
        eprintln!(
            "note: --format mq4-mq3lloyd-kmap requires --allow-mq3-lloyd or\n\
             HIPFIRE_ALLOW_MQ3_LLOYD=1 (same gate as bare --format mq3-lloyd)."
        );
        std::process::exit(2);
    }
    if use_mq4_mq3lloyd_kmap {
        eprintln!(
            "note: --format mq4-mq3lloyd-kmap ships routed experts as MQ3G256Lloyd\n\
             (qt=20, 112 B / 256 weights, 3.5 bpw). Promoted experts stay at MQ6.\n\
             3 bpw fallback when 2 bpw can't avoid attractors on code-gen."
        );
    }
    // Phase 5: importance-aware MQ2/MQ3 layer tiering. Requires --imatrix.
    // Per-layer aggregate counts rank layers by routing activity; the top
    // `tier_ratio` fraction of NON-PROMOTED layers gets MQ3-Lloyd (3.5 bpw)
    // for higher precision on hot layers, the bottom fraction gets
    // MQ2-Lloyd (2.25 bpw) for size. K-map-promoted layers stay at MQ6.
    //
    // Granularity is PER LAYER (not per expert within a layer) because the
    // MoE-indexed kernels require uniform dtype across experts within a
    // tensor — the kernel reads expert_ptrs and assumes a fixed byte
    // stride per group (72 B for MQ2 vs 112 B for MQ3).
    let use_mq4_mqlloyd_tiered = format == "mq4-mqlloyd-tiered"
        || format == "mq4-mqlloyd-tiered-imatrix"
        || format == "mqlloyd-tiered";
    // Phase 6: antirez-style asymmetric-tensor recipe. Routed-expert
    // gate_up_proj → MQ2-Lloyd (imatrix-weighted), routed-expert
    // down_proj → MQ3-Lloyd (no imatrix, fixed-precision protection of
    // the residual-write direction). K-map promoted layers still get
    // MQ6 on both tensors.
    //
    // Rationale: antirez (V4 Flash) uses IQ2_XXS on up/gate and Q2_K
    // on down. The empirical claim is that `down` is the more sensitive
    // direction because it writes back into the residual stream — gate/up
    // errors get partially absorbed by silu. Mirror that asymmetry in
    // MQ-family: 2-bit on gate_up, 3-bit on down.
    let use_mq4_mqlloyd_antirez =
        format == "mq4-mqlloyd-antirez" || format == "mq4-mqlloyd-asym" || format == "antirez-mq";
    // HIPFIRE_ROUTED_GL=1: keep the per-projection bit allocation but swap the
    // per-block fp16 codebook for a GLOBAL one (qt=38/39). Post-FWHT blocks are
    // Gaussian by CLT, so the optimal LEVEL SHAPE is identical in every block and
    // a per-block fit re-derives it ~4000x per tensor, differing only by scale —
    // which the fp16 per-block scale already carries. Costs 0.1875 bpw less
    // (2.0625/3.0625 vs 2.25/3.5) for a measured +1.16% KLD and -0.08% decode.
    //
    // DECODE-ONLY: GL ships five kernels, all single-token indexed MoE GEMVs
    // (gemv_mq{2,3}g256gl_moe_{gate_up,down}_indexed + the sym gate_up). There
    // is no grouped-WMMA GEMM and no batched indexed GEMV for the SoA
    // global-codebook layout, and the merged dtype-tag kernel has no GL branch,
    // so a GL model still takes the per-token prefill path. The per-block Lloyd
    // pair does NOT: MQ2G256Lloyd / MQ3G256Lloyd both have grouped-WMMA GEMMs on
    // gfx11 and gfx12 and are batched-prefill admissible. Choosing GL therefore
    // trades ~0.19 bpw against prefill throughput, not just KLD.
    let routed_gl = hipfire_config::developer_var("HIPFIRE_ROUTED_GL")
        .ok()
        .as_deref()
        == Some("1");
    if routed_gl {
        eprintln!(
            "note: HIPFIRE_ROUTED_GL=1 — routed experts ship the GLOBAL-codebook\n\
             variants (MQ2G256GL qt=38 / MQ3G256GL qt=39) instead of the per-block\n\
             Lloyd ones. Decode-only: batched prefill rejects GL (no grouped-WMMA\n\
             kernel exists for the SoA layout), so prefill runs the per-token\n\
             fallback. The per-block Lloyd pair DOES batch — prefer it when\n\
             prefill throughput matters."
        );
    }
    // Lever 2: same recipe as antirez but with sequential-GPTQ Lloyd
    // on the gate_up_proj path instead of plain imatrix-weighted Lloyd.
    // Aims to reduce attractor risk at 2 bpw — if successful, opens path
    // to ALL-MQ2 routed experts (no down=MQ3 compensation needed) and
    // a further size reduction.
    let use_mq4_mqlloyd_antirez_gptq = format == "mq4-mqlloyd-antirez-gptq"
        || format == "mq4-mqlloyd-asym-gptq"
        || format == "antirez-mq-gptq";
    if use_mq4_mqlloyd_antirez_gptq && imatrix_path.is_none() {
        eprintln!("error: --format mq4-mqlloyd-antirez-gptq requires --imatrix <PATH>");
        std::process::exit(2);
    }
    if use_mq4_mqlloyd_antirez_gptq && !allow_mq3_lloyd_for_mixed {
        eprintln!(
            "note: --format mq4-mqlloyd-antirez-gptq requires --allow-mq3-lloyd or\n\
             HIPFIRE_ALLOW_MQ3_LLOYD=1 (down_proj uses MQ3-Lloyd)."
        );
        std::process::exit(2);
    }
    if use_mq4_mqlloyd_antirez_gptq {
        eprintln!(
            "note: --format mq4-mqlloyd-antirez-gptq — same routed-expert split\n\
             as antirez (gate_up=MQ2-Lloyd, down=MQ3-Lloyd), but gate_up uses\n\
             SEQUENTIAL-error-feedback Lloyd (simplified GPTQ-LDLQ) for\n\
             reduced attractor risk at 2 bpw."
        );
    }
    // All-MQ2-GPTQ: route BOTH gate_up AND down through MQ2-Lloyd-GPTQ.
    // Tests whether sequential error feedback closes the attractor gap
    // enough to drop the down=MQ3 compensation antirez uses, saving
    // ~30 % more on routed-expert size.
    let use_mq4_mq2lloyd_gptq_all = format == "mq4-mq2lloyd-gptq-all"
        || format == "mq4-mq2lloyd-gptq"
        || format == "all-mq2-gptq";
    if use_mq4_mq2lloyd_gptq_all
        && imatrix_path.is_none()
        && hipfire_config::developer_var("HIPFIRE_ALLOW_UNIT_IMATRIX")
            .ok()
            .as_deref()
            != Some("1")
    {
        eprintln!("error: --format mq4-mq2lloyd-gptq-all requires --imatrix <PATH>");
        eprintln!(
            "       (DeepSeek V4: set HIPFIRE_ALLOW_UNIT_IMATRIX=1 to use unit column weights —"
        );
        eprintln!(
            "        captures GPTQ sequential error-feedback win without imatrix calibration.)"
        );
        std::process::exit(2);
    }
    if use_mq4_mq2lloyd_gptq_all {
        eprintln!(
            "note: --format mq4-mq2lloyd-gptq-all — ALL routed experts (both\n\
             gate_up AND down) at MQ2-Lloyd with sequential-GPTQ codebook\n\
             assignment. Tests the size-reduction hypothesis from Lever 2."
        );
    }
    if use_mq4_mqlloyd_antirez {
        if imatrix_path.is_none() {
            eprintln!("error: --format mq4-mqlloyd-antirez requires --imatrix <PATH>");
            std::process::exit(2);
        }
        if !allow_mq3_lloyd_for_mixed {
            eprintln!(
                "note: --format mq4-mqlloyd-antirez requires --allow-mq3-lloyd or\n\
                 HIPFIRE_ALLOW_MQ3_LLOYD=1 (down_proj uses MQ3-Lloyd)."
            );
            std::process::exit(2);
        }
        eprintln!(
            "note: --format mq4-mqlloyd-antirez ships routed experts as\n\
             gate_up_proj → MQ2-Lloyd (imatrix-weighted, qt=19), down_proj\n\
             → MQ3-Lloyd (qt=20). K-map-promoted layers stay at MQ6 on both.\n\
             Mirrors antirez/ds4 V4 Flash recipe (IQ2_XXS gate/up, Q2_K down).\n\
             Estimated DeepSeek V4 size: 70% × MQ2 + 20% × MQ3 + 10% × MQ4 ≈ 96 GB."
        );
    }
    let tier_ratio = args.tier_ratio;
    if use_mq4_mqlloyd_tiered {
        if imatrix_path.is_none() {
            eprintln!("error: --format mq4-mqlloyd-tiered requires --imatrix <PATH>");
            std::process::exit(2);
        }
        if !allow_mq3_lloyd_for_mixed {
            eprintln!(
                "note: --format mq4-mqlloyd-tiered requires --allow-mq3-lloyd or\n\
                 HIPFIRE_ALLOW_MQ3_LLOYD=1 (uses MQ3-Lloyd on the hot layers)."
            );
            std::process::exit(2);
        }
        eprintln!(
            "note: --format mq4-mqlloyd-tiered uses imatrix .counts to rank\n\
             routed-expert layers by aggregate activation. Top {:.0}% of\n\
             non-promoted layers go to MQ3-Lloyd (3.5 bpw); the rest go to\n\
             MQ2-Lloyd (2.25 bpw). K-map-promoted layers stay at MQ6.",
            tier_ratio * 100.0
        );
    }
    if use_mq4_mq2lloyd_imatrix {
        if imatrix_path.is_none() {
            eprintln!("error: --format mq4-mq2lloyd-imatrix requires --imatrix <PATH>");
            std::process::exit(2);
        }
        eprintln!(
            "note: --format mq4-mq2lloyd-imatrix uses per-column importance\n\
             weights from the supplied calibration imatrix. Promoted experts\n\
             still stay at MQ6 (kmap-respect). Falls back to uniform Lloyd\n\
             for any expert whose imatrix tensor is missing."
        );
    }
    if use_mq4_mq2lloyd_kmap {
        eprintln!(
            "note: --format mq4-mq2lloyd-kmap respects K-map promotion —\n\
             experts flagged Promote6 (~30 % of layers) stay at MQ6G256;\n\
             remaining ~70 % get MQ2G256Lloyd (qt=19). File size is larger\n\
             than mq4-mq2lloyd-native but quality on attractor-prone prompts\n\
             should be markedly better."
        );
    }
    if use_mq4_mq2lloyd_native {
        eprintln!(
            "note: --format mq4-mq2lloyd-native ships routed MoE experts as\n\
             native MQ2G256Lloyd (qt=19, 72 B/group). Runtime must support\n\
             the MQ2-Lloyd MoE dispatch (weight_gemv arm exists; indexed\n\
             fast path requires forward-path arms in hipfire-arch-qwen35)."
        );
    }
    if use_mq4_mq6exp {
        eprintln!(
            "warning: --format mq4-mq6exp is deprecated. It writes MQ4G256 (v1, qt=13) \
             dense tensors with K-map-promoted MQ6 experts — NOT --format mq4, which is \
             MQ4G256V2 (qt=44). Use --format mq4v1 for the same v1 body."
        );
    }
    let use_mq3g256 = format == "mq3" || format == "mq3g256";
    let use_mq2g256_lloyd =
        format == "mq2-lloyd" || format == "mq2g256-lloyd" || format == "mq2lloyd";
    let use_mq2g256_lloyd_anchored = format == "mq2lloyd-anchored"
        || format == "mq2lloyd_anchored"
        || format == "mq2-lloyd-anchored"
        || format == "mq2-lloyd_anchored"
        || format == "mq2g256-lloyd-anchored"
        || format == "mq2g256-lloyd_anchored";
    let use_mq3g256_lloyd =
        format == "mq3-lloyd" || format == "mq3g256-lloyd" || format == "mq3lloyd";
    let use_hfq6 = format == "hfq6" || format == "hfq6g256" || format == "hf6";
    // HFP4G32 — RDNA-optimal FP4 (E2M1 + UE8M0 g32 + FP16 row scale). Spec at docs/quant-formats/hfp4.md.
    let use_hfp4 = format == "hfp4" || format == "hfp4g32" || format == "hf4p" || format == "fp4";
    // mfp4-E8 — mfp4+P container with E8-lattice vector quantization.
    // The `-gptq` suffix activates Hessian-aware sequential rounding (LDLQ on
    // the E8 lattice) — output bytes are IDENTICAL format (same E4M3 scale + 4
    // E8 codewords); GPTQ only changes the lattice-point assignment.
    let use_gptq_e8 = format == "mfp4e8-gptq" || format == "mfp4-e8-gptq";
    let use_mfp4e8 = format == "mfp4e8" || format == "mfp4-e8" || format == "mfp4l8" || use_gptq_e8;
    let use_mfp4e8soa = format == "mfp4e8soa" || format == "mfp4-e8-soa" || format == "mfp4e8-soa";
    // GPTQ-E8 Hessian directory: per-(tensor,expert) 256-block XX^T captured by
    // the collect_e8_hessian binary. Missing/degenerate Hessians silently fall
    // back to RTN per-block (never worse than baseline). REQUIRED when --format
    // mfp4e8-gptq is set.
    let hessian_dir = args.hessian_dir.clone();
    if use_gptq_e8 && hessian_dir.is_none() {
        eprintln!(
            "warning: --format mfp4e8-gptq without --hessian-dir; every tensor falls back to RTN E8 (== plain mfp4e8). Pass --hessian-dir <dir> to enable GPTQ."
        );
    }
    if let Some(hd) = &hessian_dir {
        if !hd.exists() {
            eprintln!("error: --hessian-dir not found: {}", hd.display());
            std::process::exit(1);
        }
    }
    let q8_router_flag = args.q8_router;
    // Conv1d (DeltaNet) defaults to Q8 regardless of --format — the tensor is
    // small (~32K elem) but runs every token and lossy 4-bit FWHT formats
    // measurably hurt the gated-delta path. Override with --no-q8-conv1d to
    // keep conv1d at the same quant as the rest of the model.
    let q8_conv1d_default = !args.no_q8_conv1d;
    let no_kmap = args.no_kmap || args.uniform;

    // ── imatrix loader (consumed by AWQ pre-scaling) ──
    // --imatrix <path>: load an llama-imatrix-produced GGUF (per `examples/
    // imatrix_collect.rs`). Populates the IMATRIX OnceLock with per-channel
    // `Σ_token act²` values keyed by ggml-style tensor name. Quantizer behavior
    // with no `--imatrix` is byte-equivalent to baseline.
    //
    // For Qwen3.5 hybrid layers, the mapper covers: ffn_{gate,up,down},
    // self_attn.{q,k,v,o}_proj (full-attention layers), and
    // linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}
    // (linear-attention layers via SSM-naming). Norms / biases / 1D scalars /
    // conv1d / lookup tables have no imatrix entry.
    // The table itself is loaded once config.json is parsed (below): the
    // `--awq-fix-la-head-order` V-head permutation needs the model's
    // linear_num_{key,value}_heads / linear_value_head_dim.
    let imatrix_path = args.imatrix.clone();
    if let Some(path) = &imatrix_path {
        if !path.exists() {
            eprintln!("error: --imatrix path not found: {}", path.display());
            std::process::exit(1);
        }
    }

    // ── Phase A Stage A: AWQ (Activation-aware Weight Quantization) ──
    // --awq           → enable AWQ at default alpha=0.55
    // --awq-alpha <f> → enable AWQ at explicit alpha (overrides default)
    // Requires --imatrix (we derive RMS_act from imatrix's in_sum2 values).
    // Per-channel scaling: W' = W · diag(s) at quantize time, sidecar
    // 1D F16 tensor <weight>.awq_scale stored alongside the parent weight.
    // Runtime path divides activations by s before the rotation kernel —
    // separate change, not in this patch. Implementation reference:
    // docs/plans/awq_hipfire.md.
    //
    // Stage A targets MQ4G256 specifically (large g=256 → AWQ's outlier-
    // mitigation works; per Egiazarian et al 2509.23202 §3.2, small-group
    // formats (g=16/32 NVFP4/MXFP4) "provably neutralize traditional
    // outlier mitigation techniques" — MR-GPTQ is the right lever there,
    // tracked as Stage C). HFP4/MFP4 are explicitly NOT awq-pre-scaled
    // in this patch.
    let awq_enabled =
        args.awq || args.awq_alpha.is_some() || args.awq_a4_aware || args.awq_a4_route_c2;
    let awq_alpha = args.awq_alpha.unwrap_or(0.55);
    let main_route = route_for(&args) == crate::cli::Route::Main;
    // ── Unknown --format ──
    // Without this check a typo would fall through the encoder chain.
    let format_known = use_q8
        || use_f32_passthrough
        || use_mixed
        || use_fast
        || use_q4k_all
        || use_q4k_q8embed
        || use_deepseek4_source_precision
        || use_deepseek4_mq2rxt_overlay
        || use_mq4g256
        || use_mq4v2
        || use_mq4v2_lloyd
        || use_mq8g256
        || use_hfp4
        || use_hfq4g256
        || use_hfq_mixed
        || use_mq6g256
        || use_mq5g256
        || use_mq6g256v2
        || use_mq5g256v2
        || use_mq3g256v2
        || use_bf16
        || use_f16
        || use_mq4_mq2lloydexp
        || use_mq4_mq2glexp
        || use_mq4_mq2lloyd_native
        || use_mq4_mq2lloyd_kmap
        || use_mq4_mq2lloyd_imatrix
        || use_mq4_mq3lloyd_kmap
        || use_mq4_mqlloyd_tiered
        || use_mq4_mqlloyd_antirez
        || use_mq4_mqlloyd_antirez_gptq
        || use_mq4_mq2lloyd_gptq_all
        || use_mq4_mq6exp
        || use_mq3g256
        || use_mq2g256_lloyd
        || use_mq2g256_lloyd_anchored
        || use_mq3g256_lloyd
        || use_hfq6
        || use_mfp4e8
        || use_mfp4e8soa;
    if main_route && !format_known {
        eprintln!("error: unknown --format '{format}' (see docs/QUANTIZE.md for the format table)");
        std::process::exit(2);
    }
    // ── --imatrix with nothing to consume it ──
    let imatrix_only_consumer = use_mq4_mqlloyd_tiered
        || use_mq4_mq2lloyd_imatrix
        || use_mq4_mqlloyd_antirez
        || use_mq4_mqlloyd_antirez_gptq
        || use_mq4_mq2lloyd_gptq_all
        || use_moe_graded;
    if main_route && args.imatrix.is_some() && !awq_enabled && !imatrix_only_consumer {
        eprintln!(
            "error: --imatrix has no effect with --format {format} unless --awq is given; remove it"
        );
        std::process::exit(2);
    }
    // ── REAP re-quant has only asymmetric encoders ──
    if (args.reap_overlay.is_some() || args.reap_bake.is_some())
        && (args.mq4v2_symmetric || args.mq3v2_symmetric)
    {
        eprintln!(
            "error: --reap-overlay/--reap-bake re-quantize with asymmetric encoders; \
             --mq*v2-symmetric would be stamped but not applied; remove it"
        );
        std::process::exit(2);
    }
    // Formats whose encoder arm applies AWQ pre-scaling to dense tensors.
    let awq_format = use_mq4g256
        || use_mq4_mq6exp
        || use_mq4_mq2lloydexp
        || use_mq4_mq2glexp
        || use_mq4_mq2lloyd_native
        || use_mq4_mq2lloyd_kmap
        || use_mq4_mq2lloyd_imatrix
        || use_mq4_mq3lloyd_kmap
        || use_mq4_mqlloyd_tiered
        || use_mq4_mqlloyd_antirez
        || use_mq4_mqlloyd_antirez_gptq
        || use_mq4_mq2lloyd_gptq_all
        || use_mq4v2
        || use_mq4v2_lloyd
        || use_mq5g256
        || use_mq6g256v2
        || use_mq5g256v2
        || use_mq3g256v2
        || use_mq3g256_lloyd
        || use_mq2g256_lloyd_anchored
        || use_mq2g256_lloyd
        || use_mq3g256;
    if (args.awq_a4_aware || args.awq_a4_route_c2) && !use_mq4v2 {
        eprintln!("error: A4-aware AWQ currently requires --format mq4v2");
        std::process::exit(1);
    }
    if args.mq4v2_symmetric && !use_mq4v2 {
        eprintln!("error: --mq4v2-symmetric currently requires --format mq4v2");
        std::process::exit(1);
    }
    if args.mq3v2_symmetric && !use_mq3g256v2 {
        eprintln!("error: --mq3v2-symmetric currently requires --format mq3v2");
        std::process::exit(1);
    }
    if let Err(message) = check_moe_expert_down(&args, route_for(&args), use_mq4v2, &|var| {
        hipfire_config::developer_var(var).ok()
    }) {
        eprintln!("error: {message}");
        std::process::exit(2);
    }
    if args.awq_a4_route_c2 {
        AWQ_A4_ROUTE_C2.set(true).expect("AWQ c2 recipe set twice");
    }
    if let Some(capture) = &args.awq_a4_signed_capture {
        let source_sha = args
            .awq_a4_source_sha
            .as_ref()
            .expect("capture requires source SHA");
        if source_sha.len() != 64 || !source_sha.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            eprintln!("error: --awq-a4-source-sha must be a 64-digit SHA-256");
            std::process::exit(1);
        }
        let manifest: serde_json::Value = serde_json::from_reader(
            File::open(capture.join("manifest.json")).unwrap_or_else(|error| {
                eprintln!("error: cannot open AWQ capture manifest: {error}");
                std::process::exit(1);
            }),
        )
        .unwrap_or_else(|error| {
            eprintln!("error: invalid AWQ capture manifest: {error}");
            std::process::exit(1);
        });
        if manifest["source"]["sha256"].as_str() != Some(source_sha.as_str())
            || manifest["source"]["path"].as_str() != args.input.as_deref()
        {
            eprintln!("error: AWQ capture source SHA/path does not match --input");
            std::process::exit(1);
        }
        AWQ_A4_SIGNED_CAPTURE
            .set(capture.clone())
            .expect("AWQ capture set twice");
        AWQ_A4_SOURCE_SHA
            .set(source_sha.clone())
            .expect("AWQ source SHA set twice");
        eprintln!(
            "AWQ signed QAT capture: {} (partial-layer c2/symmetric objective)",
            capture.display()
        );
    }
    MQ4V2_SYMMETRIC
        .set(args.mq4v2_symmetric)
        .expect("MQ4V2_SYMMETRIC set twice — should not happen");
    if args.mq4v2_symmetric {
        eprintln!("MQ4V2 symmetric headers: ENABLED (per-128 MSE scale search, zero=-8*d)");
    }
    MQ3V2_SYMMETRIC
        .set(args.mq3v2_symmetric)
        .expect("MQ3V2_SYMMETRIC set twice — should not happen");
    if args.mq3v2_symmetric {
        eprintln!("MQ3V2 symmetric headers: ENABLED (per-128 MSE scale search, zero=-4*d)");
    }
    MOE_EXPERT_DOWN_MQ4G128V2_SYM
        .set(args.moe_expert_down == Some(MoeExpertDown::Mq4g128v2Symmetric))
        .expect("MOE_EXPERT_DOWN_MQ4G128V2_SYM set twice — should not happen");
    if args.moe_expert_down.is_some() {
        eprintln!(
            "Routed-expert down_proj: symmetric MQ4G128V2 (qt53, 68 B per 128 weights, FWHT128 signs 43/1043, per-128 MSE scale search, zero=-8*d); gate_up and all other tensors unchanged"
        );
    }
    if awq_enabled {
        if imatrix_path.is_none() {
            eprintln!(
                "error: --awq requires --imatrix (we derive RMS_act per channel from imatrix in_sum2 values)"
            );
            std::process::exit(1);
        }
        if !(0.0..=1.0).contains(&awq_alpha) {
            eprintln!(
                "warning: --awq-alpha {awq_alpha} outside typical [0, 1] range; using anyway"
            );
        }
        AWQ_ALPHA
            .set(awq_alpha)
            .expect("AWQ_ALPHA set twice — should not happen");
        if args.awq_a4_aware || args.awq_a4_route_c2 {
            AWQ_A4_AWARE
                .set(true)
                .expect("AWQ_A4_AWARE set twice — should not happen");
            // `--awq-a4-grid` only selects which candidates the search may
            // pick; unset keeps the shipped grid, so an existing A4-aware
            // recipe reproduces byte for byte.
            let grid = args.awq_a4_grid.unwrap_or(AwqA4Grid::Shipped);
            select_awq_a4_grid(grid.alphas());
        }
        if args.awq_a4_aware || args.awq_a4_route_c2 {
            eprintln!(
                "AWQ pre-scaling: ENABLED (A4-aware shared-activation alpha search over {:?})",
                awq_a4_candidate_alphas()
            );
        } else {
            eprintln!(
                "AWQ pre-scaling: ENABLED (alpha={awq_alpha}, formula: s[j]=(RMS_act[j])^alpha, geo-mean normalized to 1)"
            );
        }
    }
    // K-map gate: applies to MoE models by default. Dense models opt in
    // via --kmap-dense (the K-map dense PPL effect is mixed: regression at
    // short context, win at long context — see benchmarks/results/
    // ppl_kmap_20260508.md). Maintainer directive 2026-05-08: "intends to
    // help ONLY (never on dense)" by default.
    let kmap_dense = args.kmap_dense;
    // K-map mode: 0=full (all candidates promoted), 1=alternating (edge + every 3rd),
    // 2=typed (ffn_down+attn_v everywhere). Default: alternating — same PPL as full
    // at 17% less model size on MoE (22.9 vs 27.7 GB, PPL 8K: 19.96 vs 20.07).
    let mut kmap_mode: u8 = match args.kmap_mode.as_str() {
        "full" | "0" => 0,
        "alternating" | "alt" | "1" => 1,
        "typed" | "2" => 2,
        "typed-gemma4" | "3" => 3,
        other => unreachable!("clap value_parser admitted --kmap-mode {other}"),
    };

    // ── Sub-4-bit guards (2026-04-30 sweep) ─────────────────────────────
    // MQ3-Lloyd (qt=20) and MQ2-Lloyd (qt=19) both ship in the registry (dense
    // qwen3.5 2b/4b/9b mq3; MQ2-Lloyd routed experts behind an MQ4 trunk in
    // qwen3.6 mq2/mq3p/mq4p, MiniMax and DeepSeek V4 Flash). Both stay opt-in:
    // whole-model dense MQ2-Lloyd still collapses (9B ppl=2,163 vs MQ4 ppl=10,
    // benchmarks/results/lloyd_max_findings_20260501.md), and every artifact
    // needs a PPL check against its own baseline before it is published.
    let allow_mq3_lloyd = args.allow_mq3_lloyd
        || hipfire_config::developer_var("HIPFIRE_ALLOW_MQ3_LLOYD")
            .ok()
            .as_deref()
            == Some("1");
    if use_mq3g256_lloyd && !allow_mq3_lloyd {
        eprintln!(
            "note: --format mq3-lloyd (qt=20: Lloyd-Max 8-entry codebook + 3-bit indices,\n\
             112 B/group, +7.7% over uniform MQ3) is opt-in. It ships in the registry\n\
             (qwen3.5 2b/4b/9b mq3, MQ3-Lloyd expert tiers), but validate PPL against the\n\
             target model's MQ3/MQ4 baselines before publishing an artifact.\n\
             \n\
             To proceed, pass --allow-mq3-lloyd or set HIPFIRE_ALLOW_MQ3_LLOYD=1."
        );
        std::process::exit(1);
    }
    let allow_mq2_lloyd = args.allow_mq2_lloyd
        || hipfire_config::developer_var("HIPFIRE_ALLOW_MQ2_LLOYD")
            .ok()
            .as_deref()
            == Some("1");
    if (use_mq2g256_lloyd
        || use_mq2g256_lloyd_anchored
        || use_mq4_mq2lloydexp
        || use_mq4_mq2glexp
        || use_mq4_mq2lloyd_native
        || use_mq4_mq2lloyd_kmap
        || use_mq4_mq2lloyd_imatrix
        || use_mq4_mq3lloyd_kmap
        || use_mq4_mq2lloyd_kmap
        || use_mq4_mqlloyd_tiered
        || use_mq4_mqlloyd_antirez
        || use_mq4_mqlloyd_antirez_gptq
        || use_mq4_mq2lloyd_gptq_all
        || use_deepseek4_source_precision)
        && !allow_mq2_lloyd
    {
        eprintln!(
            "error: MQ2-Lloyd (qt=19) formats are opt-in. Whole-model dense MQ2-Lloyd still\n\
             collapses (9B Qwen 3.5 wikitext2-test ppl=2,163 vs MQ4=10, MQ3=42; 0.8B\n\
             ppl=19,651), but MQ2-Lloyd routed experts behind an MQ4 trunk ship in the\n\
             registry (qwen3.6:35b-a3b-mq2, MiniMax, DeepSeek V4 Flash). Use it for MoE\n\
             expert tiers and validate PPL against the MQ4 baseline before publishing.\n\
             \n\
             To opt in, pass --allow-mq2-lloyd or set HIPFIRE_ALLOW_MQ2_LLOYD=1."
        );
        std::process::exit(1);
    }
    // MQ3 quality threshold ≈ 9B from the same sweep — 27B + 9B fluent,
    // 4B partial-collapse (intent recognised, language drifts), 0.8B
    // gibberish. Print a soft advisory so users running --format mq3
    // against small models don't think the engine is broken.
    if use_mq3g256 {
        eprintln!(
            "note: MQ3 empirical quality threshold ≈ 9B params. 27B / 9B Qwen 3.5 produce\n\
             fluent output across the coherence-gate battery; 4B partially collapses\n\
             (intent recognised, language mixes / loops); 0.8B is incoherent. For models\n\
             below ~9B, prefer --format mq4 (same kernel family, ~30% larger but\n\
             reliably coherent).\n"
        );
    }

    // A `.gguf` weight file is not an input: GGUF→mqN was lossy double
    // quantization. (`--imatrix <file.gguf>` is a calibration input and is
    // read separately.)
    if is_gguf_input(Path::new(input_dir)) {
        eprintln!(
            "error: GGUF weight input was removed in 0.5.0 (GGUF→mqN is lossy double \
             quantization); quantize from the original safetensors checkpoint, or use \
             llama.cpp for GGUF. `--imatrix <file.gguf>` is still supported."
        );
        std::process::exit(2);
    }

    // Resolve input: local path or HuggingFace model ID (e.g. "Qwen/Qwen3-8B")
    let input_dir = resolve_model_path(input_dir);
    let input_dir = Path::new(&input_dir);
    let output_path = Path::new(output_path);

    // Read model config
    let config_path = input_dir.join("config.json");
    let config_str = std::fs::read_to_string(&config_path)
        .unwrap_or_else(|_| panic!("Cannot read {}. If using a HuggingFace model ID, ensure it's downloaded: huggingface-cli download {}", config_path.display(), input_dir.display()));
    let config: serde_json::Value = serde_json::from_str(&config_str).unwrap();

    let arch_str = config
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");
    // The bare composite class `Qwen3_5Model` (the multi-vector embedding
    // encoder, arch 17) shares its `model_type` (`qwen3_5`) with the causal
    // LM (5) and is only distinguishable by the architectures field; without
    // it the quantizer would stamp 5 and the loader would refuse the .hfq.
    // Every other checkpoint keeps resolving by `model_type`
    // (`arch_mapping::quantize_arch_id`).
    let architectures = config
        .get("architectures")
        .and_then(|a| a.as_array())
        .into_iter()
        .flat_map(|a| a.iter())
        .filter_map(|v| v.as_str());
    // Single source of truth for model_type -> arch_id lives in hipfire-runtime::arch_mapping.
    // Fail-closed on unknown model_type: error naming the type and listing supported ones,
    // unless an explicit --arch-id override is supplied (operator knows best).
    let auto_arch_id: u32 = match hipfire_runtime::arch_mapping::quantize_arch_id(
        arch_str,
        architectures,
    ) {
        Some(id) => id,
        None => {
            if let Some(ov) = args.arch_id {
                eprintln!(
                    "warning: unknown model_type '{}' but --arch-id {} override supplied; proceeding with override",
                    arch_str, ov
                );
                ov
            } else {
                let supported = hipfire_runtime::arch_mapping::supported_model_types_display();
                eprintln!(
                    "error: unknown model_type '{}'; supported model_types are: [{}]. Hint: pass --arch-id <id> to override for this model",
                    arch_str, supported
                );
                std::process::exit(1);
            }
        }
    };
    // --arch-id <u32> overrides the auto-detected id. Use when the
    // model's family maps to a different crate than the default
    // (e.g. plain Qwen2 → arch_id=7 for the hipfire-arch-qwen2 crate
    // instead of the LLaMA-family default 1, which silently drops
    // Q/K/V bias on the LLaMA loader path). See docs/plans/
    // dots-ocr-devlog.md §7 (R1) for the bring-up context.
    let arch_id = args.arch_id.unwrap_or(auto_arch_id);
    let lfm3_mq4p = lfm3_mq4p_enabled(arch_id, arch_str, &config, use_mq4v2, &args, product_tier);
    guard_qwen3_arch_override(auto_arch_id, arch_id, args.force_arch_id);
    if arch_id != auto_arch_id {
        eprintln!(
            "Architecture: {arch_str} (auto id={auto_arch_id}, overridden via --arch-id to {arch_id})"
        );
    } else {
        eprintln!("Architecture: {arch_str} (id={arch_id})");
    }
    let is_moe = arch_id == 6;
    // Inkling-2-Mini recipes: the XTS layout (B) and the F16-router control (A_R).
    // Both are no-ops for every other invocation.
    let inkling2_recipe = crate::inkling2_xts::resolve_recipe(
        &args,
        arch_id,
        product_tier == Some(crate::model_filter::ProductTier::Xt),
    )
    .unwrap_or_else(|error| {
        eprintln!("error: {error}");
        std::process::exit(2);
    });
    let inkling2_xts = inkling2_recipe.xts;
    let inkling2_f16_router = inkling2_recipe.f16_router;
    let inkling2_layout = crate::inkling2_xts::Layout::mini();
    if inkling2_xts {
        eprintln!(
            "Inkling-2 XTS layout {}: symmetric qt44 attention/experts, padded down {}->{}, \
             unit AWQ sidecars, F16 routers, affine embed",
            crate::inkling2_xts::LAYOUT_NAME,
            inkling2_layout.inter,
            inkling2_layout.down_k_phys
        );
    } else if inkling2_f16_router {
        eprintln!("Inkling-2: routers kept F16 from the source (A_R control)");
    }
    if inkling2_recipe.mq4l_experts {
        eprintln!(
            "Inkling-2 MQ4L-experts layout: dense qt44, routed experts qt52 + F32[16] lloyd_levels sidecars"
        );
    }

    // Load the imatrix now that the checkpoint's config is available: the
    // grouped-V-head (GatedDeltaNet) out_proj re-index is geometry-driven, so
    // the loader needs linear_num_{key,value}_heads / linear_value_head_dim.
    if let Some(path) = &imatrix_path {
        match load_imatrix(path, la_head_geometry(&config), args.awq_fix_la_head_order) {
            Ok(loaded) => {
                for warning in &loaded.warnings {
                    eprintln!("{warning}");
                }
                IMATRIX
                    .set(loaded.table)
                    .expect("IMATRIX set twice — should not happen");
                eprintln!("imatrix loaded from {}", path.display());
            }
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
    }
    // DeepSeek V4 (arch_id=9 post-2026-05-26 upstream merge that promoted
    // Qwen2-dense to 7 and dots.ocr to 8) is also MoE but ships per-expert
    // separate 2D tensors (`layers.L.ffn.experts.E.{w1,w2,w3}.weight`)
    // instead of Qwen3.5's stacked 3D `mlp.experts.gate_up_proj`. Phase 1
    // ingest handles DeepSeek V4's per-expert tensors individually through
    // the standard 2D quant path; the routing fan-out into top-k experts
    // happens at forward time, not quant time.
    let is_deepseek4 = arch_id == 9;
    // LFM2.5 (arch_id 11): A1B routes per-expert w1/w2/w3 → MQ4G256, expert_bias
    // → F32, everything else → Q8; dense lfm2 (Lfm2ForCausalLM, e.g. 350M/1.2B)
    // has no experts so the ingest just Q8s every tensor (the loader's load_f32
    // dequantizes norms / conv-filter back to F32).
    let is_lfm2moe = arch_id == 11;
    // Cohere2-MoE (arch_id 12): per-expert pre-split tensors; experts carry the
    // bit-width knob (--format f16|q8|mq6|mq4), attention/dense/router stay Q8
    // (F16 in the oracle), tied embed stays Q8, norms -> F16.
    let is_cohere2moe = arch_id == 12;
    // MiniMax-M2 (arch_id=10): MoE like DeepSeek V4, ships per-expert pre-split
    // 2D tensors (`...block_sparse_moe.experts.E.{w1,w2,w3}.weight`). Quantized
    // as HFQ4G256 (the only 4-bit format with a complete indexed-MoE GEMV
    // kernel family). Raw HF tensor names are written verbatim (no rename);
    // the hipfire loader looks them up.
    let is_minimax = arch_id == 10;
    let is_gemma4 = arch_id == 13;
    // Covers both the dense arch-13 (12B/26B unified) and the EAGLE drafter
    // (arch-22). Both have the same AWQ-unsuitability: √d_model embedding scale
    // (not RMSNorm-anchored) corrupts AWQ saliency for FFN; embed/lm_head are
    // tied + scaled by √3840 making AWQ scale saliency meaningless there.
    let is_gemma4_family = arch_id == 13 || arch_id == 22;
    let is_moe_like =
        is_moe || is_deepseek4 || is_lfm2moe || is_minimax || is_cohere2moe || is_gemma4;
    if args.moe_expert_down.is_some() && (is_cohere2moe || is_deepseek4 || is_lfm2moe || is_minimax)
    {
        eprintln!(
            "error: --moe-expert-down mq4g128v2-symmetric is not implemented for this architecture's routed-expert tensor layout (arch_id={arch_id}); its expert handler would ignore it"
        );
        std::process::exit(2);
    }
    if (use_mq6g256v2 || use_mq5g256v2 || use_mq3g256v2) && is_moe_like {
        eprintln!(
            "error: --format mq{{3,5,6}}v2 is dense-only (gfx1201 Qwen3.8); MoE model (arch_id={arch_id}) is not supported with this format. Use legacy mq{{3,5,6}} or mq4/mq4v2 for MoE, or run on a dense checkpoint."
        );
        std::process::exit(2);
    }
    if use_mq2g256_lloyd_anchored && is_moe_like {
        eprintln!(
            "error: --format mq2lloyd-anchored is dense-only (Qwen 3.8 Lloyd rescue); MoE model (arch_id={arch_id}) is not supported with this format. Use --format mq2lloyd for MoE routed experts or a dense checkpoint."
        );
        std::process::exit(2);
    }
    // ── --awq with no encoder arm that applies it ──
    // Cohere2/LFM2 have their own handlers with no AWQ code; otherwise AWQ
    // needs an AWQ-capable --format, the 3D-MoE / MiniMax expert paths, or a
    // fixed-tier override (whose MQ4 arm pre-scales).
    if awq_enabled && main_route {
        let tier_override = product_tier.is_some()
            || crate::model_filter::fixed_tier_map_cli().is_some()
            || hipfire_config::developer_var("HIPFIRE_FIXED_TIER").is_ok();
        let consumer = awq_format || is_moe || is_gemma4 || is_minimax || tier_override;
        if is_cohere2moe || is_lfm2moe || !consumer {
            eprintln!(
                "error: --awq has no effect with --format {format} on {arch_str}; \
                 AWQ-capable formats: mq4/mq4v1/mq4v2/mq4v2-lloyd/mq5/mq{{6,5,3}}v2/mq3/mq{{3,2}}-lloyd; remove --awq"
            );
            std::process::exit(2);
        }
    }
    // Gemma4 (arch_id 13) defaults to kmap_mode=3 (typed-gemma4): promote down_proj,
    // v_proj, and edge-layer non-attn-qko tensors. Attn q/k/o are excluded even
    // in edge layers (dense attn promotion regresses PPL +3.1% on 27B).
    // The explicit --kmap-mode flag overrides this default.
    if is_gemma4 && args.kmap_mode == "alternating" {
        kmap_mode = 3;
    }
    // Q8 "router" — a misnomer: `is_q8_tensor` covers the whole FIXED tier
    // (attention q/k/v/o, linear_attn projections, conv1d, lm_head, embed, and
    // the MoE router), not just `mlp.gate.weight`. On for MoE-class models by
    // default, since the fixed tier is quality-critical and cheap relative to
    // the routed experts *by parameter count*.
    //
    // `--no-q8-router` restores the historic opt-out. It matters far more than
    // the name suggests: the fixed tier is **66% of per-token decode bytes** on
    // a3b (mq4r: 1030.8 MB fixed vs 534.8 MB routed), so forcing it to Q8
    // (1.0625 B/w) instead of MQ4 (0.53125 B/w) doubles the dominant term. That
    // is why `.mq2` reads 45% MORE bytes/token than `.mq4r` despite being 7 GB
    // smaller on disk, and why `.mq4r` — which needs this flag off — is not
    // byte-reproducible from HEAD without it.
    let no_q8_router_flag = args.no_q8_router
        || hipfire_config::developer_var("HIPFIRE_NO_Q8_ROUTER")
            .ok()
            .as_deref()
            == Some("1");
    let q8_router = (is_moe_like || q8_router_flag) && !no_q8_router_flag;
    // Muse Glimmer (arch 14): untied lm_head defaults to Q8, like embed.
    //
    // Glimmer sets `tie_word_embeddings=false`, so `lm_head.weight` is a
    // SEPARATE [202048, 6656] tensor rather than an alias of the embedding
    // table. `embed_tokens` stays Q8 through its own `is_embed` arm, but an
    // untied lm_head has no such arm — on a dense model `q8_router` is off by
    // default, so the K-map's Q8 verdict for lm_head is never reached and it
    // follows `--format` down to MQ4. That is a 4-bit output projection over a
    // 202k vocab, and nothing in the pipeline flags it. The first Glimmer MQ4
    // build shipped exactly that way while the K-map unit tests passed.
    //
    // Rather than widen the shared `is_moe_like` default (which would drag
    // attention into Q8 for every dense arch and change their artifacts), this
    // enables the fixed tier for arch 14 only and narrows it to the two classes
    // that must be Q8. `--no-q8-router` still wins, and an explicit
    // HIPFIRE_Q8_CLASSES still wins, so both levers stay available.
    //
    // Cost on the 30B: 15.51 GB -> 16.26 GB, decode 33.06 -> 31.62 tok/s
    // (gfx1201, 64 tok greedy). Both artifacts decode coherently.
    let glimmer_q8_head = arch_id == 14 && !no_q8_router_flag;
    if glimmer_q8_head {
        if hipfire_config::developer_var("HIPFIRE_Q8_CLASSES").is_err() {
            // SAFETY: single-threaded CLI setup, before any worker threads spawn.
            unsafe { std::env::set_var("HIPFIRE_Q8_CLASSES", "lm_head,embed") };
        }
        eprintln!(
            "note: muse_glimmer (arch 14) — untied lm_head + embed held at Q8F16;\n\
             all other tensors follow --format. Override with HIPFIRE_Q8_CLASSES\n\
             or disable with --no-q8-router."
        );
    }
    let q8_router = q8_router || glimmer_q8_head;
    if no_q8_router_flag {
        eprintln!(
            "note: --no-q8-router — the fixed tier (attention / lm_head / router /\n\
             embed / conv1d) follows --format instead of being forced to Q8F16.\n\
             This is the mq4r recipe and the lever for a sub-MQ4 fixed tier;\n\
             embed_tokens still stays Q8 via its own arm."
        );
    }
    if is_moe {
        eprintln!("  MoE detected — will split 3D expert tensors per-expert before quantization.");
    }
    if is_deepseek4 {
        eprintln!(
            "  DeepSeek V4 detected — per-expert tensors ship pre-split; quantizing each as 2D weight."
        );
    }
    if is_lfm2moe {
        eprintln!(
            "  LFM2.5 detected — experts → MQ4G256, expert_bias → F32, all else (conv/attn/dense/router/embed/norms) → Q8."
        );
    }
    if is_minimax {
        eprintln!(
            "  MiniMax-M2 detected — per-expert tensors ship pre-split; quantizing each as HFQ4G256 2D weight."
        );
    }
    if is_cohere2moe {
        // The cohere2moe handler only knows these tiers; any other format
        // used to fall through to Q8 experts without a word.
        if !(use_q8
            || use_f16
            || use_bf16
            || use_f32_passthrough
            || use_mq6g256
            || use_mq4g256
            || use_mq4v2)
        {
            eprintln!(
                "error: --format {format} is not supported for Cohere2-MoE; use one of q8, f16, bf16, oracle, mq6, mq4 (experts are written as MQ4G256, qt=13)"
            );
            std::process::exit(2);
        }
        eprintln!(
            "  Cohere2-MoE detected — experts → --format ({{f16|q8|mq6|mq4}}, mq4 = MQ4G256 qt=13); attn/dense → Q8 (F16 in oracle); router/embed → Q8; norms → F16."
        );
    }

    // Extract layer count for K-map edge-layer promotion.
    // Qwen3.5+ nests config under "text_config"; try both paths.
    let n_layers: usize = config
        .get("num_hidden_layers")
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|tc| tc.get("num_hidden_layers"))
        })
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    if n_layers == 0 {
        eprintln!(
            "  warning: num_hidden_layers not found in config.json — edge-layer promotion disabled"
        );
    }

    // Read tokenizer if present
    let tokenizer_json = input_dir.join("tokenizer.json");
    let tokenizer_str = if tokenizer_json.exists() {
        std::fs::read_to_string(&tokenizer_json).ok()
    } else {
        None
    };

    // Read tokenizer_config.json (has chat_template)
    let tokenizer_config_path = input_dir.join("tokenizer_config.json");
    let tokenizer_config: Option<serde_json::Value> = if tokenizer_config_path.exists() {
        std::fs::read_to_string(&tokenizer_config_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
    } else {
        None
    };

    // Some checkpoints (e.g. LFM2.5) ship the Jinja chat template in a separate
    // `chat_template.jinja` file rather than inside tokenizer_config.json. The
    // daemon extracts its template from `tokenizer_config.chat_template` (then
    // renders via minijinja); fold the sidecar in when tokenizer_config lacks
    // one, else the daemon falls back to Plain framing and a chat-tuned model
    // produces garbage (LFM2.5-350M bring-up, 2026-06-07).
    let tokenizer_config = {
        let mut tc = tokenizer_config;
        let jinja_path = input_dir.join("chat_template.jinja");
        if jinja_path.exists() {
            let has_template = tc
                .as_ref()
                .and_then(|v| v.get("chat_template"))
                .map(|v| !v.is_null())
                .unwrap_or(false);
            if !has_template {
                if let Ok(jinja) = std::fs::read_to_string(&jinja_path) {
                    let n = jinja.len();
                    let obj = tc.get_or_insert_with(|| serde_json::json!({}));
                    if let Some(map) = obj.as_object_mut() {
                        map.insert(
                            "chat_template".to_string(),
                            serde_json::Value::String(jinja),
                        );
                        eprintln!(
                            "  embedded chat_template.jinja into tokenizer_config ({n} bytes)"
                        );
                    }
                }
            }
        }
        tc
    };

    // Read generation_config.json. HF stores some sampler-side defaults
    // here (eos_token_id, pad_token_id, bos_token_id, do_sample, etc.)
    // separately from config.json. For most checkpoints these duplicate
    // config.json fields, but dots.ocr's config.json carries no
    // eos_token_id at all — the [151643, 151673] array lives only in
    // generation_config.json. Packing it here lets the arch-side parser
    // (e.g. `hipfire-arch-qwen2::Qwen2Config::from_hfq`) fall back to
    // generation_config when config.eos_token_id is absent. Resolves
    // R5 in docs/plans/dots-ocr-devlog.md §7.
    let generation_config_path = input_dir.join("generation_config.json");
    let generation_config: Option<serde_json::Value> = if generation_config_path.exists() {
        std::fs::read_to_string(&generation_config_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
    } else {
        None
    };

    // Fold the sentence-transformers sidecars (arch 17, the qwen3.5 embedding
    // encoder) into the artifact: a .hfq load has no model dir to overlay
    // from, and the encoder's query/document truncation limits live in these
    // files (`sentence_bert_config.json` on the pplx release), not in
    // config.json. Same key schema the loader's `apply_st_config` /
    // `apply_mask_config` read, so the loader consumes the fold with no
    // second parser.
    let st_sidecar: Option<serde_json::Value> = if arch_id == 17 || arch_id == 18 {
        let read = |rel: &str| -> Option<serde_json::Value> {
            std::fs::read_to_string(input_dir.join(rel))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
        };
        let mut folded = serde_json::Map::new();
        // The ST ≤ v3 file first; the newer config_sentence_transformers.json
        // wins per key where both define one — the same precedence the dir
        // loader's overlay order gives.
        for rel in [
            "sentence_bert_config.json",
            "config_sentence_transformers.json",
        ] {
            if let Some(v) = read(rel) {
                for k in ["prompts", "query_length", "document_length"] {
                    if let Some(val) = v.get(k) {
                        folded.insert(k.to_string(), val.clone());
                    }
                }
            }
        }
        if let Some(v) = read("2_MultiVectorMask/config.json") {
            for k in ["skiplist_words", "skiplist_tasks"] {
                if let Some(val) = v.get(k) {
                    folded.insert(k.to_string(), val.clone());
                }
            }
        }
        (!folded.is_empty()).then(|| serde_json::Value::Object(folded))
    } else {
        None
    };

    // Build metadata JSON for .hfq
    let mut metadata = serde_json::json!({
        "architecture": arch_str,
        "config": config,
        "tokenizer": tokenizer_str.as_deref().unwrap_or("{}"),
        "tokenizer_config": tokenizer_config,
        "generation_config": generation_config,
    });
    if let Some(st) = st_sidecar {
        metadata["sentence_transformers"] = st;
    }
    if args.mq4v2_symmetric {
        metadata["mq4v2.symmetric"] = serde_json::json!(1);
    }
    if args.moe_expert_down == Some(MoeExpertDown::Mq4g128v2Symmetric) {
        metadata["moe.expert_down"] = serde_json::json!("mq4g128v2-symmetric");
    }
    if args.mq3v2_symmetric {
        metadata["mq3v2.symmetric"] = serde_json::json!(1);
    }
    if let Some(prov) = provenance(
        args.input.as_deref().unwrap_or_default(),
        format,
        args.source_url.as_deref(),
        args.license.as_deref(),
    ) {
        metadata["hipfire_provenance"] = prov;
    }
    if args.awq_fix_la_head_order {
        metadata["awq_la_out_head_order"] = serde_json::json!("qwen3.8-hf-kmajor-vminor");
    }
    // Only the wider grid changes bytes, so only it is recorded: an explicit
    // `--awq-a4-grid shipped` (and no flag at all) must reproduce the
    // historical artifact exactly, metadata included.
    if matches!(args.awq_a4_grid, Some(AwqA4Grid::Wide)) {
        metadata["awq_a4_grid"] = serde_json::json!("wide");
    }
    if args.awq_a4_route_c2 {
        metadata["awq_a4_recipe"] = serde_json::json!({
            "producer": "gfx1201-fused-c2",
            "weight_grid": "mq4v2-symmetric-qt44",
            "alpha_grid": awq_a4_candidate_alphas(),
            "fallback_activation": "imatrix-positive-rms",
        });
    }
    if let Some(capture) = &args.awq_a4_signed_capture {
        let manifest_path = capture.join("manifest.json");
        let manifest: serde_json::Value = serde_json::from_reader(
            File::open(&manifest_path).expect("AWQ capture manifest disappeared"),
        )
        .expect("AWQ capture manifest changed");
        metadata["awq_a4_capture"] = serde_json::json!({
            "source_sha256": manifest["source"]["sha256"],
            "prompt_sha256": manifest["corpus"]["token_stream"]["sha256"],
            "manifest_sha256": sha256_file_hex(&manifest_path).expect("unable to hash AWQ capture manifest"),
            "base_alpha": awq_alpha,
            "captured_candidate_count": 2,
            "captured_weight_grid": "mq4v2-symmetric-qt44",
            "uncaptured": "imatrix-positive-rms-c2-symmetric",
        });
    }
    // `mut` so the SP4b bake-prune path can patch the routed-expert count down to
    // the kept count before write_hfq (so the baked model loads with the compact
    // count and NO env var). Untouched in every non-prune path.
    let mut metadata_json = serde_json::to_string(&metadata).unwrap();

    // Load all safetensors files. The qwen3.5 embedding encoder (arch 17,
    // e.g. pplx-embed-v2) keeps its sentence-transformers Dense head in a
    // `1_Dense/model.safetensors` subdirectory rather than the trunk shard,
    // so fold that shard in for arch 17 — without it the .hfq would carry no
    // `linear.weight` and the loader's Dense-head read would fail.
    let mut shard_paths = find_safetensors(input_dir);
    if arch_id == 24 {
        // Inkling-2's `mtp.safetensors` is a separate DSpark sidecar with a
        // generic tensor namespace (`fuse_weight`, `layers.0.*`). Phase 1 is
        // text-only AR; folding it into the trunk would emit colliding,
        // unconsumed tensors. `--format inkling2-dspark-bf16` packs it.
        shard_paths.retain(|p| p.file_name().and_then(|n| n.to_str()) != Some("mtp.safetensors"));
    }
    if arch_id == 17 {
        let dense = input_dir.join("1_Dense/model.safetensors");
        if dense.is_file() {
            shard_paths.push(dense);
        }
    }
    let st_files: Vec<SafetensorsFile> = shard_paths
        .iter()
        .map(|p| {
            eprintln!("Loading: {}", p.display());
            SafetensorsFile::open(p).unwrap()
        })
        .collect();

    // Collect all tensor names.
    //
    // DeepSeek V4 note: tensors come in `<name>.weight` (I8 = E4M3) + `<name>.scale`
    // (F8_E8M0) pairs. We index the `.scale` siblings into a side map
    // keyed by the weight tensor's full name and skip them in the main
    // iteration. When we encounter the `.weight` half we look up the
    // sibling and call `dequantize_e4m3_ue8m0_to_f32` to recover f32
    // before the existing MQ-family pipeline runs.
    let mut all_tensors: Vec<(&str, usize)> = Vec::new();
    let mut fp8_scale_for: HashMap<String, (usize, String)> = HashMap::new();
    // A `.scale` name is an FP8 sibling ONLY when a matching `<stem>.weight`
    // actually exists. Inkling-2's `q_l2_clip.scale` / `rel_l2_clip.scale` are
    // bare learned parameters with no `.weight` companion — treating them as
    // siblings silently drops them (they are small F32 keep tensors).
    let all_names: std::collections::HashSet<String> = st_files
        .iter()
        .flat_map(|st| st.tensor_names().into_iter().map(str::to_string))
        .collect();
    for (fi, st) in st_files.iter().enumerate() {
        for name in st.tensor_names() {
            // MiniMax-M2 FP8: `<w>.weight` (e4m3) + `<w>.weight_scale_inv` (F32
            // block-[128,128] scale). Strip the longer suffix FIRST.
            if let Some(stem) = name.strip_suffix(".weight_scale_inv") {
                let w_name = format!("{stem}.weight");
                fp8_scale_for.insert(w_name, (fi, name.to_string()));
                continue;
            }
            if let Some(stem) = name.strip_suffix(".scale") {
                // FP8 scale siblings: `foo.scale` is the per-tensor scale for
                // `foo.weight`. Skip from quantization; attach at quant time.
                // A real FP8 sibling needs an existing `<stem>.weight`.
                // `router.scale` and Inkling-2's `*_l2_clip.scale` are bare
                // learned parameters (no `.weight`) — keep them as tensors.
                let w_name = format!("{stem}.weight");
                if name.contains("router.scale") || !all_names.contains(&w_name) {
                    all_tensors.push((name, fi));
                } else {
                    fp8_scale_for.insert(w_name, (fi, name.to_string()));
                }
                continue;
            }
            all_tensors.push((name, fi));
        }
    }

    // ── Inkling-2-Mini expert companions (NVFP4 / MXFP8) ─────────────────────
    // The checkpoint ships 3-D stacked expert weights plus separate scale and
    // (for NVFP4) amax / outer-scale-denominator tensors. Index the companions
    // by the weight name and drop them from the main tensor list. The weight
    // itself is dequantized and split per-expert in the main loop.
    #[derive(Clone)]
    struct Inkling2Companion {
        file_idx: usize,
        scale: String,
        amax: Option<String>,
        denominator: Option<String>,
    }
    let mut inkling2_experts: HashMap<String, Inkling2Companion> = HashMap::new();
    for (fi, st) in st_files.iter().enumerate() {
        for name in st.tensor_names() {
            // `...w13_weight_scale` -> stem `...w13_weight` (strip `_scale`).
            let Some(stem) = name.strip_suffix("_scale") else {
                continue;
            };
            if !(stem.contains(".mlp.experts.")
                && (stem.ends_with(".w13_weight") || stem.ends_with(".w2_weight")))
            {
                continue;
            }
            let amax_name = format!("{stem}_amax");
            let denom_name = format!("{stem}_outer_scale_denominator");
            let has_amax = st_files.iter().any(|s| s.tensors.contains_key(&amax_name));
            let has_denom = st_files.iter().any(|s| s.tensors.contains_key(&denom_name));
            if has_amax != has_denom {
                eprintln!(
                    "inkling2: incomplete companion set for {stem} (amax={has_amax}, denominator={has_denom})"
                );
                std::process::exit(2);
            }
            inkling2_experts.insert(
                stem.to_string(),
                Inkling2Companion {
                    file_idx: fi,
                    scale: name.to_string(),
                    amax: has_amax.then_some(amax_name),
                    denominator: has_denom.then_some(denom_name),
                },
            );
        }
    }
    if !inkling2_experts.is_empty() {
        let mut companion_names: Vec<String> = Vec::new();
        for c in inkling2_experts.values() {
            companion_names.push(c.scale.clone());
            if let Some(a) = &c.amax {
                companion_names.push(a.clone());
            }
            if let Some(d) = &c.denominator {
                companion_names.push(d.clone());
            }
        }
        all_tensors.retain(|(n, _)| !companion_names.iter().any(|s| s == n));
        eprintln!(
            "Inkling-2: indexed {} expert weight tensors (NVFP4 + MXFP8)",
            inkling2_experts.len()
        );
    }

    if args.awq_a4_aware || args.awq_a4_route_c2 {
        // Runtime fusion applies one inverse AWQ scale to each shared input.
        // Visit the largest fused projection first so it chooses the alpha
        // cached for its qkvza/gate-up siblings.
        const A4_ANCHOR_ORDER: [(&str, &str); 7] = [
            (
                ".linear_attn.in_proj_qkv.weight",
                ".linear_attn.in_proj_0_qkv.weight",
            ),
            (
                ".linear_attn.in_proj_z.weight",
                ".linear_attn.in_proj_1_z.weight",
            ),
            (
                ".linear_attn.in_proj_a.weight",
                ".linear_attn.in_proj_2_a.weight",
            ),
            (
                ".linear_attn.in_proj_b.weight",
                ".linear_attn.in_proj_3_b.weight",
            ),
            (".self_attn.q_proj.weight", ".self_attn.0_q_proj.weight"),
            (".self_attn.k_proj.weight", ".self_attn.1_k_proj.weight"),
            (".self_attn.v_proj.weight", ".self_attn.2_v_proj.weight"),
        ];
        all_tensors.sort_by_key(|(name, _)| {
            A4_ANCHOR_ORDER
                .iter()
                .find_map(|(suffix, ordered_suffix)| {
                    name.strip_suffix(suffix)
                        .map(|prefix| format!("{prefix}{ordered_suffix}"))
                })
                .unwrap_or_else(|| name.to_string())
        });
    } else {
        all_tensors.sort_by_key(|(name, _)| name.to_string());
    }
    eprintln!(
        "Found {} tensors ({} FP8 scale siblings indexed)",
        all_tensors.len(),
        fp8_scale_for.len()
    );

    // ── SP4: selective re-quant overlay mode ────────────────────────────────
    // When `--reap-overlay <plan-dir>` is set, this branch fully replaces the
    // normal whole-model quantize: it loads the reap plan, resolves the arch
    // family (auto from arch_id, or `--reap-arch` override), then iterates the
    // model tensors and — for ONLY the tensors the plan overrides — decodes
    // f32 and re-quantizes via `quantize_to_format`. Non-matched tensors skip
    // the (expensive) f32 decode entirely. The subset is written to
    // `--reap-out` via the existing `write_hfq`, keyed by original tensor name
    // so a load-time splice (SP3) can overlay them onto the base model.
    if let Some(plan_dir) = reap_overlay_dir.as_deref() {
        let reap_out_path = reap_out.as_deref().unwrap_or_else(|| {
            eprintln!("--reap-overlay requires --reap-out <overlay.hfq path>");
            std::process::exit(1);
        });
        // Resolve arch: explicit --reap-arch overrides the auto-detection.
        let arch: reap_overlay::ReapArch = match reap_arch_flag.as_deref() {
            Some(s) => reap_overlay::ReapArch::from_flag(s).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            }),
            None => reap_overlay::ReapArch::from_arch_id(arch_id).unwrap_or_else(|| {
                eprintln!(
                    "reap overlay: could not auto-detect arch family from arch_id={arch_id}; \
                     pass --reap-arch <deepseek4|qwen35|lfm2moe|minimax>"
                );
                std::process::exit(1);
            }),
        };
        let plan = hipfire_reap::plan::ReapPlan::load_unchecked(plan_dir).unwrap_or_else(|e| {
            eprintln!("reap overlay: failed to load plan from {plan_dir}: {e}");
            std::process::exit(1);
        });
        eprintln!(
            "REAP overlay mode: arch={arch:?}, {} quant_overrides, out={reap_out_path}",
            plan.quant_overrides.len()
        );

        let mut hfq_tensors: Vec<HfqTensor> = Vec::new();
        for (name, file_idx) in &all_tensors {
            // Check the plan BEFORE decoding f32 — skipping the decode of
            // non-matched tensors is the whole point of an overlay build.
            if reap_overlay::reap_override_for(name, arch, &plan).is_none() {
                continue;
            }
            let (meta, raw_data) = st_files[*file_idx].tensor_data(name).unwrap();
            let f32 = tensor_to_f32_with_optional_fp8_scale(
                name,
                raw_data,
                &meta,
                &fp8_scale_for,
                &st_files,
            );
            let shape: Vec<usize> = meta.shape.clone();
            let tier = reap_overlay::reap_override_for(name, arch, &plan).unwrap();
            match reap_overlay::quantize_to_format(name, tier, &f32, &shape) {
                Ok(t) => {
                    eprintln!("  overlay: {name} → {tier} ({} bytes)", t.data.len());
                    hfq_tensors.push(t);
                }
                Err(e) => {
                    eprintln!("reap overlay: {e}");
                    std::process::exit(2);
                }
            }
        }

        if hfq_tensors.is_empty() {
            eprintln!(
                "reap overlay: no tensors matched the plan's quant_overrides \
                 (check arch/layer/expert names)"
            );
            std::process::exit(1);
        }

        eprintln!(
            "REAP overlay: {} tensors quantized; writing {reap_out_path}",
            hfq_tensors.len()
        );
        write_hfq(
            Path::new(reap_out_path),
            arch_id,
            &metadata_json,
            &hfq_tensors,
            None,
        )
        .unwrap_or_else(|e| {
            eprintln!("reap overlay: failed to write {reap_out_path}: {e}");
            std::process::exit(2);
        });
        eprintln!("REAP overlay written: {reap_out_path}");
        return;
    }

    // ── SP4b: bake-mode setup ────────────────────────────────────────────────
    // `--reap-bake <plan-dir>` keeps the normal whole-model quantize loop but
    // activates the per-tensor override hook (at the top of the loop below).
    // Resolve the plan + arch family up front; the loop reads `reap_bake_plan`
    // and `reap_arch`. When bake is inactive these are unused / None and the
    // loop is byte-identical to today. If `--reap-out` is given, the whole
    // baked model is written there instead of the normal `--output` path.
    let reap_bake_plan: Option<hipfire_reap::plan::ReapPlan> = match reap_bake_dir.as_deref() {
        Some(plan_dir) => Some(
            hipfire_reap::plan::ReapPlan::load_unchecked(plan_dir).unwrap_or_else(|e| {
                eprintln!("reap bake: failed to load plan from {plan_dir}: {e}");
                std::process::exit(1);
            }),
        ),
        None => None,
    };
    // Arch family for tensor-name matching: explicit --reap-arch overrides the
    // auto-detection from arch_id (only consulted when bake is active).
    let reap_arch: reap_overlay::ReapArch = if reap_bake_plan.is_some() {
        match reap_arch_flag.as_deref() {
            Some(s) => reap_overlay::ReapArch::from_flag(s).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            }),
            None => reap_overlay::ReapArch::from_arch_id(arch_id).unwrap_or_else(|| {
                eprintln!(
                    "reap bake: could not auto-detect arch family from arch_id={arch_id}; \
                     pass --reap-arch <deepseek4|qwen35|lfm2moe|minimax>"
                );
                std::process::exit(1);
            }),
        }
    } else {
        // Placeholder (never read when reap_bake_plan is None).
        reap_overlay::ReapArch::Qwen35
    };
    // Redirect the whole-model output to --reap-out when baking with that flag.
    let bake_out_path = reap_bake_plan
        .as_ref()
        .and(reap_out.as_deref())
        .map(Path::new);
    let output_path: &Path = bake_out_path.unwrap_or(output_path);
    if let Some(plan) = &reap_bake_plan {
        eprintln!(
            "REAP bake mode: arch={reap_arch:?}, {} quant_overrides, out={}",
            plan.quant_overrides.len(),
            output_path.display()
        );
    }
    // Is expert pruning active? (A bake plan with a per-layer keep-map.) When
    // active, the loop's prune hook drops pruned per-expert tensors, the kept
    // per-expert tensors are recorded in `bake_rename` for a post-loop renumber
    // to compact slots, routers/biases are row-gathered to the kept set, and the
    // output metadata's expert count is patched to `kept_per_layer`.
    let bake_keep_active = reap_bake_plan
        .as_ref()
        .map(|p| p.keep.is_some())
        .unwrap_or(false);
    // original-name → compact-renamed-name for kept per-expert tensors
    // (ds4 score layers / lfm2 / minimax). Applied as a post-loop rename pass so
    // the per-expert quant branches keep using the ORIGINAL name to read source
    // bytes, then we rewrite `HfqTensor.name` to the compact slot before write.
    let mut bake_rename: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();

    // Task A0: original gate_proj name → fused `experts.{N}.gate_up_proj.weight`,
    // for ORNITH-class Qwen3.5-MoE checkpoints that ship experts un-stacked.
    // Applied as an UNCONDITIONAL post-loop rename pass (see below).
    let mut expert_fuse_rename: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();

    // ── K-map pre-pass ──────────────────────────────────────────────────────
    // Build per-tensor quant level map. Gated to MoE models by default
    // (maintainer directive 2026-05-08): K-map's dense PPL effect is mixed
    // (+1.5% to +2.5% at 2K, -4.8% at 8K — crossover at ~3K context). To
    // avoid silently changing dense quantization output, dense models opt
    // out by default and require `--kmap-dense` to enable. MoE models keep
    // the K-map default-on path because the routed-expert promotion is
    // the headline win and the empirical regression there is tighter
    // (+1.7% PPL at 2K, gated below the dense regression threshold).
    // K-map is enabled for: MoE models (default), gemma4 (arch_id 13,
    // default mode=2), or any dense model with --kmap-dense.
    // Suppress with --no-kmap / --uniform.
    let kmap: HashMap<String, QuantLevel> = if no_kmap || (!is_moe && !is_gemma4 && !kmap_dense) {
        HashMap::new()
    } else {
        let mut map = HashMap::new();
        let mut counts = [0u32; 4]; // F16, Q8, Promote6, Base
        for (name, _fi) in &all_tensors {
            let level = kmap_resolve_mode(name, n_layers, is_moe, kmap_mode);
            match level {
                QuantLevel::F16 => counts[0] += 1,
                QuantLevel::Q8 => counts[1] += 1,
                QuantLevel::Promote6 => counts[2] += 1,
                QuantLevel::Base => counts[3] += 1,
            }
            map.insert(name.to_string(), level);
        }
        if !map.is_empty() {
            let mode_label = match kmap_mode {
                0 => "full",
                1 => "alternating",
                2 => "typed",
                _ => "?",
            };
            eprintln!(
                "K-map plan ({format} base, {n_layers} layers{}, mode={mode_label}):",
                if is_moe { ", MoE" } else { "" }
            );
            eprintln!("  F16:       {:>4} tensors (norms, biases)", counts[0]);
            eprintln!(
                "  Q8:        {:>4} tensors (embed, lm_head, routers)",
                counts[1]
            );
            eprintln!("  Promote6:  {:>4} tensors", counts[2]);
            eprintln!("  Base:      {:>4} tensors (remaining)", counts[3]);
        }
        map
    };

    // Phase 5: per-layer tier set — which routed-expert layers go MQ3-Lloyd
    // vs MQ2-Lloyd. Only populated for `--format mq4-mqlloyd-tiered`.
    // Computed once from imatrix .counts; kmap-promoted layers are excluded
    // (they always go MQ6).
    let mq3_tier_layers: std::collections::HashSet<usize> = if use_mq4_mqlloyd_tiered {
        if let Some(ref gguf) = imatrix_gguf {
            if let Some(layer_counts) = imatrix_layer_activation_counts(gguf, n_layers) {
                // Indexes of layers NOT promoted by K-map. We need a name
                // representative of each layer's expert tensor to query
                // kmap; use the canonical safetensors name format.
                let candidates: Vec<usize> = (0..n_layers)
                    .filter(|&l| {
                        let probe_name =
                            format!("model.language_model.layers.{}.mlp.experts.gate_up_proj", l);
                        kmap.get(&probe_name) != Some(&QuantLevel::Promote6)
                    })
                    .collect();
                let mut ranked: Vec<(usize, f64)> = candidates
                    .iter()
                    .filter(|&&l| layer_counts[l].is_finite())
                    .map(|&l| (l, layer_counts[l]))
                    .collect();
                // Sort by count DESC (hot layers first).
                ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let n_mq3 = ((ranked.len() as f64) * tier_ratio).round() as usize;
                let n_mq3 = n_mq3.min(ranked.len());
                let set: std::collections::HashSet<usize> =
                    ranked.iter().take(n_mq3).map(|&(l, _)| l).collect();
                eprintln!(
                    "Tiered MQ-Lloyd: {} candidate non-promoted layers; \
                     {} (top {:.0}%) → MQ3-Lloyd, {} → MQ2-Lloyd",
                    ranked.len(),
                    set.len(),
                    tier_ratio * 100.0,
                    ranked.len().saturating_sub(set.len())
                );
                if set.len() <= 16 {
                    eprintln!(
                        "  MQ3-Lloyd layers (by count): {:?}",
                        ranked
                            .iter()
                            .take(n_mq3)
                            .map(|&(l, c)| (l, c as u64))
                            .collect::<Vec<_>>()
                    );
                }
                set
            } else {
                eprintln!("warning: imatrix has no ffn_gate_exps counts — tiering disabled");
                std::collections::HashSet::new()
            }
        } else {
            std::collections::HashSet::new()
        }
    } else {
        std::collections::HashSet::new()
    };

    // Quantize
    let mut hfq_tensors = Vec::new();
    let mut total_params = 0u64;
    let mut quantized_params = 0u64;
    // Spill file for large models — keeps peak RSS bounded by flushing
    // completed tensor data to disk when accumulated memory exceeds 32 GB.
    // HIPFIRE_SPILL_DIR overrides the spill location (default = output dir).
    // Point it at a RAM-backed tmpfs (e.g. /dev/shm) to keep peak DISK usage
    // = output size only, when disk is tight but RAM is ample.
    let spill_dir_override = std::env::var("HIPFIRE_SPILL_DIR").ok();
    let spill_dir = match spill_dir_override.as_deref() {
        Some(d) => Path::new(d),
        None => output_path.parent().unwrap_or(Path::new(".")),
    };
    // HIPFIRE_NO_SPILL=1 disables the disk spill entirely (hold all tensors in
    // RAM, write output directly). Needed for huge f32 oracles where spill+output
    // would be ~2x the output size on disk — but RAM is ample.
    let mut spill = if hipfire_config::developer_var("HIPFIRE_NO_SPILL")
        .ok()
        .as_deref()
        == Some("1")
    {
        None
    } else {
        match TensorSpill::new(spill_dir) {
            Ok(spill) => Some(spill),
            Err(e) => {
                eprintln!(
                    "error: cannot create tensor spill file in {}: {e} \
                     (set HIPFIRE_SPILL_DIR to a writable dir, or HIPFIRE_NO_SPILL=1 to hold everything in RAM)",
                    spill_dir.display()
                );
                std::process::exit(2);
            }
        }
    };
    let mut total_quant_error = 0.0f64;
    let mut max_quant_error = 0.0f32;
    let mut _n_quant_groups = 0u64;

    // --vision-only implies --include-vision (tower-only sidecar build).
    // The qwen3.5 embedding encoder (arch 17) is multimodal by definition —
    // its SigLIP tower is part of the model, not an optional VL add-on, so
    // never silently drop it the way the default VL artifact contract does.
    let include_vision = args.include_vision || args.vision_only || arch_id == 17;
    // Set when a vision-module tensor is actually emitted (loop-level F16
    // short-circuit) — spill-safe input for the has_vision metadata flag.
    let mut emitted_vision = false;
    let vision_quant = args.vision_quant.as_str();
    // --include-prefix <prefix>: when set, ONLY tensors whose name starts
    // with this prefix are ingested; everything else is silently skipped.
    // Used to produce side-car HFQs (e.g. `--include-prefix mtp.` builds an
    // MTP-only addon that pairs with an existing base HFQ via the loader's
    // `.mtp-addon.hfq` discovery). When unset (default), all tensors pass
    // this gate and the usual mtp/vision skip rules below apply.
    let include_prefix = resolve_vision_prefix(args.include_prefix.as_deref(), args.vision_only);
    if let Some(p) = include_prefix {
        eprintln!(
            "  [filter] --include-prefix {p:?} — only tensors with this prefix will be ingested"
        );
    }
    let mut skipped_params = 0u64;
    let mut mq2rxt_overlay_count = 0usize;
    // MiniMax AWQ: shared-per-layer expert scales, cached + sidecars emitted once.
    let mut mm_awq_cache: std::collections::HashMap<usize, Option<(Vec<f32>, Vec<f32>)>> =
        std::collections::HashMap::new();
    let mut mm_awq_emitted: std::collections::HashSet<usize> = std::collections::HashSet::new();
    // Task A0: name → shard index, so the pre-split expert fusion can fetch a
    // gate_proj's up_proj sibling (which may live in a different shard).
    let name_to_file: std::collections::HashMap<&str, usize> =
        all_tensors.iter().map(|(n, fi)| (*n, *fi)).collect();
    // Gemma4 (arch 13): unified multimodal checkpoints prefix the text decoder
    // with `model.language_model.`; text-only checkpoints (model_type
    // "gemma4_text") use flat `model.*` names. Only arm the tower-skip when the
    // multimodal prefix actually exists, else a text-only checkpoint would be
    // skipped wholesale.
    let gemma4_skip_non_lm = arch_id == 13
        && all_tensors
            .iter()
            .any(|(n, _)| n.starts_with("model.language_model."));

    // EmbeddingGemma 2 (arch 18): same text-only bring-up — the checkpoint
    // is a bare composite, so the trunk tensors start at `language_model.`
    // and the vision/audio towers + projectors (`vision_tower.*`,
    // `audio_tower.*`, `embed_vision.*`, `embed_audio.*`) leave the trunk.
    // They are not dropped: the checkpoint ships the towers as part of the
    // model, so they are collected here and written as the arch-18 `.vl`
    // sidecar beside the output (see `emit_eg2_sidecar_tensor` and the
    // sidecar write at the end of `run`). The trunk stays tower-less — the
    // tensors are still skipped from the main artifact, same
    // `skipped_params` accounting as before.
    let eg2_skip_non_lm = arch_id == 18
        && all_tensors
            .iter()
            .any(|(n, _)| n.starts_with("language_model."));
    // 963 tower tensors (~660M params, ~1.4 GB at the sidecar's F16/F32
    // containers). Held in RAM rather than spilled: `TensorSpill`'s path is
    // PID-unique, so a second spill in this process would collide with the
    // trunk's.
    let mut eg2_sidecar_tensors: Vec<HfqTensor> = Vec::new();

    if use_mq4v2_lloyd {
        lloyd_v2_stats_reset();
    }
    for (name, file_idx) in &all_tensors {
        // --include-prefix filter (highest priority — runs before mtp/vision skips).
        if !passes_include_prefix(name, include_prefix) {
            let (meta, _) = st_files[*file_idx].tensor_data(name).unwrap();
            let n: usize = meta.shape.iter().product();
            skipped_params += n as u64;
            continue;
        }
        // Skip MTP head; optionally include vision encoder for VL inference.
        // Tower prefixes live in `vision_sidecar::is_vision_tower_tensor`
        // (Qwen3.5-VL `model.visual.*`, dots.ocr, Glimmer aliases). All fall
        // through to the F16 fallback path (see should_quantize) when
        // --include-vision is set.
        let is_vision = is_vision_tower_tensor(name);
        // VL artifact contract: the vision group is the tower/adapter/projection
        // tensors plus the LFM2/Idefics-style multi_modal_projector MLP. With
        // --include-vision they ride the existing F16 fallback path
        // (should_quantize() == false); without it they are skipped with the
        // rest of the module. Towers always behaved this way — the projector
        // is the fix (it used to land on the text-quantize tail).
        let vision_group = is_vision_group_tensor(name);
        // EmbeddingGemma 2 (arch 18): every tensor outside `language_model.`
        // leaves the text trunk here — BEFORE the vision-group skip below,
        // because the arch-18 towers are spelled `vision_tower.*` (which that
        // gate would otherwise swallow) and they are never inlined in the
        // trunk. The tower groups are not lost: they ride the same emit path
        // the qwen35 `--vision-only` pack uses, into the arch-18 `.vl` sidecar
        // written beside the output. The trunk accounting is unchanged —
        // `skipped_params` grows by exactly what it grew by before.
        if eg2_skip_non_lm && !name.starts_with("language_model.") {
            let (meta, raw_data) = st_files[*file_idx].tensor_data(name).unwrap();
            let n: usize = meta.shape.iter().product();
            if is_eg2_sidecar_tensor(name) {
                emit_eg2_sidecar_tensor(
                    &PerTensorCtx {
                        name,
                        file_idx: *file_idx,
                        n_elements: n,
                        arch_id,
                        is_vision,
                    },
                    meta,
                    raw_data,
                    &mut eg2_sidecar_tensors,
                    &fp8_scale_for,
                    &st_files,
                );
                st_files[*file_idx].drop_tensor_pages(name);
            }
            skipped_params += n as u64;
            continue;
        }
        if vision_group && !include_vision {
            let (meta, _) = st_files[*file_idx].tensor_data(name).unwrap();
            let n: usize = meta.shape.iter().product();
            skipped_params += n as u64;
            continue;
        }
        // Gemma4 unified (arch 13): text-only bring-up — skip the vision/audio
        // towers + multimodal projectors; quantize only the text decoder.
        if gemma4_skip_non_lm && !name.starts_with("model.language_model.") {
            let (meta, _) = st_files[*file_idx].tensor_data(name).unwrap();
            let n: usize = meta.shape.iter().product();
            skipped_params += n as u64;
            continue;
        }
        if vision_group {
            // include_vision is implied here and every name-based skip gate
            // (include-prefix, gemma4 text-only) is now past: this tensor
            // genuinely reaches the bottom-of-loop F16 fallback. Only now may
            // the has_vision metadata flag latch — setting it earlier would
            // mark gemma4-unified artifacts `has_vision: true` while the
            // gemma4 gate above silently drops every vision tensor.
            emitted_vision = true;
        }
        // MTP (Multi-Token Prediction) head: pre-Phase-5 quants skipped these
        // because no forward path consumed them. deepseek4-q8-mtp is the first format
        // that ingests the MTP layer; v3 spec-decode requires it. For other
        // formats we still skip to avoid bloating the HFQ with unused tensors.
        if name.starts_with("mtp.")
            && !use_deepseek4_source_precision
            && !use_deepseek4_mq2rxt_overlay
        {
            let (meta, _) = st_files[*file_idx].tensor_data(name).unwrap();
            let n: usize = meta.shape.iter().product();
            skipped_params += n as u64;
            continue;
        }

        let (meta, raw_data) = st_files[*file_idx].tensor_data(name).unwrap();
        let mut n_elements: usize = meta.shape.iter().product();
        total_params += n_elements as u64;

        // ── Inkling-2-Mini expert ingest ────────────────────────────────────────
        // Dequantize the 3-D packed tensor to F32, split it per expert, apply
        // the gate/up interleave for w13, and emit MQ4G256 per-expert weights.
        // Companion tensors were removed from `all_tensors` above.
        if let Some(inc) = inkling2_experts.get(*name) {
            let (smeta, sbytes) = st_files[inc.file_idx]
                .tensor_data(&inc.scale)
                .unwrap_or_else(|| panic!("inkling2 scale tensor missing: {}", inc.scale));
            let f32_all = match (&inc.amax, &inc.denominator) {
                (Some(a), Some(d)) => {
                    let (_, ab) = st_files[inc.file_idx].tensor_data(a).unwrap();
                    let (_, db) = st_files[inc.file_idx].tensor_data(d).unwrap();
                    dequantize_nvfp4_amax_denominator(
                        raw_data,
                        &meta.shape,
                        sbytes,
                        &smeta.shape,
                        ab,
                        db,
                    )
                }
                (None, None) => {
                    // The strict MXFP8 decoder is 2-D; feed it one expert slice
                    // at a time and concatenate into one logical F32 buffer.
                    let experts = meta.shape[0];
                    let rows = meta.shape[1];
                    let cols = meta.shape[2];
                    let sc = smeta.shape[2];
                    let mut acc = Vec::with_capacity(experts * rows * cols);
                    for e in 0..experts {
                        let wb = &raw_data[e * rows * cols..(e + 1) * rows * cols];
                        let sb = &sbytes[e * rows * sc..(e + 1) * rows * sc];
                        acc.extend(
                            dequantize_mxfp8_e8m0_strict(wb, &[rows, cols], sb, &[rows, sc], 32)
                                .unwrap_or_else(|e| {
                                    panic!("inkling2 MXFP8 dequant expert {e}: {e}")
                                }),
                        );
                    }
                    Ok(acc)
                }
                _ => unreachable!(),
            }
            .unwrap_or_else(|e| {
                eprintln!("inkling2: dequant failed for {name}: {e}");
                std::process::exit(2);
            });

            let experts = meta.shape[0];
            let rows = meta.shape[1];
            let is_nvfp4 = inc.amax.is_some();
            let cols = if is_nvfp4 {
                meta.shape[2] * 2
            } else {
                meta.shape[2]
            };
            let per_expert = rows * cols;
            if f32_all.len() != experts * per_expert {
                eprintln!("inkling2: dequant length mismatch for {name}");
                std::process::exit(2);
            }
            let is_w13 = name.ends_with(".w13_weight");
            let base = name
                .strip_suffix(".experts.w13_weight")
                .or_else(|| name.strip_suffix(".experts.w2_weight"))
                .unwrap_or_else(|| panic!("unexpected inkling2 expert name {name}"));
            if inkling2_xts {
                // XTS layout: symmetric qt44 experts, down zero-padded 1152->1280
                // before the FWHT, one all-ones F16 sidecar per tensor.
                let tensors = crate::inkling2_xts::encode_experts(
                    &inkling2_layout,
                    base,
                    &f32_all,
                    experts,
                    rows,
                    cols,
                    is_w13,
                )
                .unwrap_or_else(|error| {
                    eprintln!("inkling2 xts: {error}");
                    std::process::exit(2);
                });
                hfq_tensors.extend(tensors);
                total_params += (experts * per_expert) as u64 - n_elements as u64;
                quantized_params += (experts * per_expert) as u64;
                eprintln!(
                    "  {:>8}: {} -> {} per-expert qt44 symmetric{}",
                    if is_nvfp4 { "NVFP4" } else { "MXFP8" },
                    name,
                    experts,
                    if is_w13 { "" } else { " (padded K 1152->1280)" }
                );
                st_files[*file_idx].drop_tensor_pages(name);
                continue;
            }
            let signs1 = gen_fwht_signs(42, 256);
            let signs2 = gen_fwht_signs(1042, 256);
            for e in 0..experts {
                let mut f32_e = f32_all[e * per_expert..(e + 1) * per_expert].to_vec();
                if is_w13 {
                    // Converter stores w13 rows as [gate0, up0, gate1, up1, …];
                    // the loader expects [gate…, up…] of shape [2*inter, hidden].
                    let inter = rows / 2;
                    let mut grouped = vec![0.0f32; per_expert];
                    for j in 0..inter {
                        for c in 0..cols {
                            grouped[j * cols + c] = f32_e[(2 * j) * cols + c];
                            grouped[(inter + j) * cols + c] = f32_e[(2 * j + 1) * cols + c];
                        }
                    }
                    f32_e = grouped;
                }
                let leaf = if is_w13 { "gate_up_proj" } else { "down_proj" };
                let weight_name = format!("{base}.experts.{e}.{leaf}.weight");
                if use_mq4v2_lloyd {
                    // MQ4L experts-only (and full `mq4v2-lloyd`): byte-identical
                    // 136 B V2 group container plus a per-tensor F32[16]
                    // `lloyd_levels` sidecar, judged by the end-of-run ≥12%
                    // family gate. Dense keeps the `use_mq4v2` arm above, so
                    // `mq4l-experts` stays dense-qt44 by construction.
                    let r = quantize_mq4g256v2_lloyd(&f32_e, rows, cols, &signs1, &signs2);
                    lloyd_v2_stats_record(&weight_name, &r);
                    hfq_tensors.push(HfqTensor {
                        name: weight_name.clone(),
                        quant_type: QuantType::MQ4G256V2L,
                        shape: vec![rows as u32, cols as u32],
                        group_size: 256,
                        data: r.data,
                        spilled_len: 0,
                    });
                    hfq_tensors.push(HfqTensor {
                        name: lloyd_levels_sidecar_name(&weight_name),
                        quant_type: QuantType::F32,
                        shape: vec![16],
                        group_size: 0,
                        data: lloyd_levels_to_f32_bytes(&r.levels),
                        spilled_len: 0,
                    });
                    continue;
                }
                let data = quantize_mq4g256(&f32_e, &signs1, &signs2);
                hfq_tensors.push(HfqTensor {
                    name: format!("{base}.experts.{e}.{leaf}.weight"),
                    quant_type: QuantType::MQ4G256,
                    shape: vec![rows as u32, cols as u32],
                    group_size: 256,
                    data,
                    spilled_len: 0,
                });
            }
            // total_params counted the packed element count; emitted tensors
            // are logical (NVFP4 doubles the columns). Correct the denominator
            // so the end-of-run accounting gate closes.
            total_params += (experts * per_expert) as u64 - n_elements as u64;
            quantized_params += (experts * per_expert) as u64;
            eprintln!(
                "  {:>8}: {} -> {} per-expert MQ4G256",
                if is_nvfp4 { "NVFP4" } else { "MXFP8" },
                name,
                experts
            );
            st_files[*file_idx].drop_tensor_pages(name);
            continue;
        }

        // ── Inkling-2 XTS (arch 24): calibrated attention + token IO ─────────────
        // Attention: symmetric qt44 + unit sidecar. Embed: the incumbent affine
        // encoder (the global symmetric flag and the xt tier's embed lift must
        // not touch it). Unembed: symmetric qt44 RTN, no sidecar.
        if inkling2_xts {
            let attn_k = crate::inkling2_xts::attn_site_k(&inkling2_layout, name);
            let embed = crate::inkling2_xts::is_embed(name);
            let unembed = crate::inkling2_xts::is_unembed(name);
            if attn_k.is_some() || embed || unembed {
                if meta.shape.len() != 2 || attn_k.is_some_and(|k| k != meta.shape[1]) {
                    eprintln!("inkling2 xts: unexpected shape {:?} for {name}", meta.shape);
                    std::process::exit(2);
                }
                let (rows, k) = (meta.shape[0], meta.shape[1]);
                let f32_data = tensor_to_f32_with_optional_fp8_scale(
                    name,
                    raw_data,
                    meta,
                    &fp8_scale_for,
                    &st_files,
                );
                let tensors = if attn_k.is_some() {
                    crate::inkling2_xts::encode_attn(name, &f32_data, rows, k)
                } else if embed {
                    Ok(crate::inkling2_xts::encode_embed(name, &f32_data, rows, k))
                } else {
                    crate::inkling2_xts::encode_unembed(name, &f32_data, rows, k)
                }
                .unwrap_or_else(|error| {
                    eprintln!("inkling2 xts: {error}");
                    std::process::exit(2);
                });
                quantized_params += n_elements as u64;
                eprintln!(
                    "  {:>8}: {} {:?} ({} elements){}",
                    "XTS-qt44",
                    name,
                    meta.shape,
                    n_elements,
                    if embed {
                        " [affine, copied encoder]"
                    } else {
                        ""
                    }
                );
                hfq_tensors.extend(tensors);
                st_files[*file_idx].drop_tensor_pages(name);
                continue;
            }
        }

        if use_deepseek4_mq2rxt_overlay {
            let sidecar = include_prefix.is_some_and(|prefix| prefix == "mtp.");
            let in_requested_artifact = if sidecar {
                name.starts_with("mtp.")
            } else {
                !name.starts_with("mtp.")
            };
            if !in_requested_artifact || !is_deepseek4_mq2rxt_dense(name) {
                skipped_params += n_elements as u64;
                st_files[*file_idx].drop_tensor_pages(name);
                continue;
            }
            if meta.shape.len() != 2 || meta.shape[1] % 256 != 0 {
                eprintln!(
                    "MQ2RXT overlay: '{name}' must be rank-2 with K divisible by 256, got {:?}",
                    meta.shape
                );
                std::process::exit(2);
            }
            let f32_data = tensor_to_f32_with_optional_fp8_scale(
                name,
                raw_data,
                meta,
                &fp8_scale_for,
                &st_files,
            );
            let signs1 = gen_fwht_signs(42, 256);
            let signs2 = gen_fwht_signs(1042, 256);
            let data = quantize_mq4g256(&f32_data, &signs1, &signs2);
            hfq_tensors.push(HfqTensor {
                name: name.to_string(),
                quant_type: QuantType::MQ4G256,
                shape: meta
                    .shape
                    .iter()
                    .map(|&dimension| dimension as u32)
                    .collect(),
                group_size: 256,
                data,
                spilled_len: 0,
            });
            mq2rxt_overlay_count += 1;
            quantized_params += n_elements as u64;
            st_files[*file_idx].drop_tensor_pages(name);
            if let Some(ref mut spill) = spill {
                spill_or_exit(&mut hfq_tensors, spill, 2 * 1024 * 1024 * 1024);
            }
            continue;
        }

        // ── SP4b: bake prune hook ──────────────────────────────────────────────
        // BEFORE the override hook. When `--reap-bake`'s plan carries a keep-map,
        // prune routed experts not in `keep[L]`, renumber kept experts to compact
        // slots, and row-gather routers / per-expert biases to the kept set so the
        // baked model loads with the compact expert count and NO load-time
        // keep-map. `meta`/`raw_data` may be shadowed below with gathered owned
        // copies so the override hook + arch branches transparently quantize the
        // gathered tensor with the arch's normal encoder.
        //
        // Two owned holders are pre-declared so a gather can rebind the borrowed
        // (`meta`, `raw_data`) to point at gathered data for the rest of the body.
        let _gathered_meta: TensorMeta;
        let _gathered_bytes: Vec<u8>;
        let mut meta: &TensorMeta = meta;
        let mut raw_data: &[u8] = raw_data;
        if let Some(res) = handle_bake_keep_active(
            name,
            *file_idx,
            meta,
            raw_data,
            bake_keep_active,
            &reap_bake_plan,
            reap_arch,
            &mut bake_rename,
            &st_files,
        ) {
            match res {
                BakeKeepResult::Pruned => continue,
                BakeKeepResult::Gathered {
                    meta: gm,
                    bytes: gb,
                } => {
                    _gathered_meta = gm;
                    _gathered_bytes = gb;
                    meta = &_gathered_meta;
                    raw_data = &_gathered_bytes;
                }
            }
        }

        // ── SP4b: bake override hook ───────────────────────────────────────────
        // When `--reap-bake` is active and the plan overrides this tensor,
        // re-quantize it to the override tier and skip the arch-specific default
        // branch below. Non-overridden tensors fall through UNCHANGED. The hook
        // is entirely behind `if let Some(plan) = &reap_bake_plan`, so default
        // mode (no `--reap-bake`) is byte-identical to before. Bookkeeping
        // mirrors the arch branches: f32-decode → push → drop_tensor_pages →
        // quantized_params → maybe_spill → continue.
        if let Some(plan) = &reap_bake_plan {
            if let Some(fmt) = reap_overlay::reap_override_for(name, reap_arch, plan) {
                let f32 = tensor_to_f32_with_optional_fp8_scale(
                    name,
                    raw_data,
                    meta,
                    &fp8_scale_for,
                    &st_files,
                );
                let shape: Vec<usize> = meta.shape.clone();
                match reap_overlay::quantize_to_format(name, fmt, &f32, &shape) {
                    Ok(t) => {
                        eprintln!("  {:>8}: {} {:?} → {fmt}", "BAKE", name, meta.shape);
                        hfq_tensors.push(t);
                    }
                    Err(e) => {
                        eprintln!("reap bake: {e}");
                        std::process::exit(2);
                    }
                }
                quantized_params += n_elements as u64;
                st_files[*file_idx].drop_tensor_pages(name);
                if let Some(ref mut s) = spill {
                    spill_or_exit(&mut hfq_tensors, s, 2 * 1024 * 1024 * 1024);
                }
                continue;
            }
        }

        // ── Task A0: Qwen3.5-MoE pre-split routed-expert fusion (arch_id 6) ──
        // Canonical Qwen3.5-MoE ships routed experts stacked-3D as
        // `mlp.experts.gate_up_proj` (the paths below split it per-expert).
        // ORNITH-class finetunes instead ship them UN-stacked as separate 2D
        // `mlp.experts.{N}.{gate,up,down}_proj.weight` (DeepSeek-V4 layout). The
        // qwen35 loader only knows the fused per-expert
        // `mlp.experts.{N}.gate_up_proj.weight` ([2*inter, hidden], gate||up), so
        // fuse gate+up here and rename the output post-loop; the normal quant
        // path below encodes the [2*inter, hidden] tensor (k-map still selects
        // the level by the gate_proj name). `down_proj` already matches the
        // loader name and takes the normal path unchanged; `shared_expert` (kept
        // un-fused by the loader) is excluded by the `.mlp.experts.` guard.
        let _fused_meta: TensorMeta;
        let _fused_bytes: Vec<u8>;
        if is_moe && meta.shape.len() == 2 && name.contains(".mlp.experts.") {
            if name.ends_with(".up_proj.weight") {
                // Consumed by its gate_proj sibling (fused below).
                st_files[*file_idx].drop_tensor_pages(name);
                continue;
            }
            if let Some(stem) = name.strip_suffix(".gate_proj.weight") {
                let up_name = format!("{stem}.up_proj.weight");
                let up_fi = match name_to_file.get(up_name.as_str()) {
                    Some(fi) => *fi,
                    None => {
                        eprintln!("qwen35 expert fusion: missing sibling {up_name} for {name}");
                        std::process::exit(2);
                    }
                };
                let (up_meta, up_raw) = st_files[up_fi].tensor_data(&up_name).unwrap();
                if up_meta.shape != meta.shape || up_meta.dtype != meta.dtype {
                    eprintln!(
                        "qwen35 expert fusion: gate {:?}/{} vs up {:?}/{} mismatch at {name}",
                        meta.shape, meta.dtype, up_meta.shape, up_meta.dtype
                    );
                    std::process::exit(2);
                }
                // gate rows first, then up rows → [2*inter, hidden]. Same source
                // dtype ⇒ a raw byte concat is lossless. Order is load-bearing:
                // loader stores gate_up = gate||up; forward is silu(gate)*up.
                let mut fused = Vec::with_capacity(raw_data.len() + up_raw.len());
                fused.extend_from_slice(raw_data);
                fused.extend_from_slice(up_raw);
                _fused_bytes = fused;
                _fused_meta = TensorMeta {
                    dtype: meta.dtype.clone(),
                    shape: vec![meta.shape[0] * 2, meta.shape[1]],
                    data_offsets: meta.data_offsets,
                };
                n_elements *= 2; // fused tensor carries gate + up params
                meta = &_fused_meta;
                raw_data = &_fused_bytes;
                expert_fuse_rename.insert(name.to_string(), format!("{stem}.gate_up_proj.weight"));
                st_files[up_fi].drop_tensor_pages(&up_name);
                eprintln!(
                    "  {:>8}: {name} + up_proj → {stem}.gate_up_proj.weight {:?}",
                    "FUSE", _fused_meta.shape
                );
            }
        }

        // ── F1 native-bf16 oracle passthrough ──────────────────────────────
        // Store EVERY tensor as F32 (qt=2): no quantization, bf16/f16->f32
        // widened losslessly. This bypasses every per-format branch below so
        // the produced .hfq is a full-precision reference the qwen35 loader
        // reads via its qt=2 arm and the engine forwards through the existing
        // F32 GEMV / attention_f32 path.
        {
            let __ctx = PerTensorCtx {
                name,
                file_idx: *file_idx,
                n_elements,
                arch_id,
                is_vision,
            };
            if handle_f32_passthrough(
                &__ctx,
                meta,
                raw_data,
                is_cohere2moe,
                is_moe,
                use_f32_passthrough,
                &fp8_scale_for,
                &st_files,
                &mut hfq_tensors,
                &mut quantized_params,
                &mut spill,
            ) {
                continue;
            }
        }

        // Source-precision BF16 passthrough for non-vision model tensors.
        // Unlike the F32 oracle above, this preserves the checkpoint's native
        // two-byte representation on disk. The qwen35 loader can consume
        // qt=16 losslessly; vision remains on the established F16 ingest path
        // because its kernels consume F16 matrices.
        {
            let __ctx = PerTensorCtx {
                name,
                file_idx: *file_idx,
                n_elements,
                arch_id,
                is_vision,
            };
            if handle_bf16_passthrough(
                &__ctx,
                meta,
                raw_data,
                use_bf16,
                arch_id,
                is_vision,
                is_moe,
                &fp8_scale_for,
                &st_files,
                &mut hfq_tensors,
                &mut quantized_params,
                &mut spill,
            ) {
                continue;
            }
        }

        // ── LFM2.5 ingest (arch_id 11) — extracted to try_handle_lfm2moe
        if try_handle_lfm2moe(
            is_lfm2moe,
            use_mq4g256,
            use_mq4v2,
            name,
            meta,
            raw_data,
            &fp8_scale_for,
            &st_files,
            &mut hfq_tensors,
            &mut quantized_params,
            &mut spill,
            *file_idx,
            n_elements,
        ) {
            {
                continue;
            }
        }
        // ── Cohere2-MoE ingest (arch_id 12) ─────────────────────────────────
        // North-Mini-Code-1.0. Sweep tiers via --format: f16 (BF16-class oracle)
        // | q8 | mq6 | mq4. The EXPERTS carry the bit-width knob; attention/dense
        // stay Q8 (F16 in the oracle); the router (mlp.gate.weight) and the tied
        // embed_tokens stay Q8 (selection- / lookup-sensitive, held constant
        // across the sweep so KLD isolates expert/attention precision); all
        // *norm* tensors -> F16. Experts ship per-expert pre-split (gate_proj/
        // up_proj/down_proj); the loader byte-fuses gate_proj||up_proj.
        if handle_cohere2moe(
            name,
            meta,
            raw_data,
            n_elements,
            is_cohere2moe,
            use_bf16,
            use_f16,
            use_mq6g256,
            use_mq4g256 || use_mq4v2,
            &fp8_scale_for,
            &st_files,
            &mut hfq_tensors,
            &mut quantized_params,
            &mut spill,
            *file_idx,
        ) {
            continue;
        }

        // DeepSeek V4's `tid2eid` hash-routing tables: source I64 in safetensors,
        // shape [vocab=129280, k=6]. The values are token-id × expert-id
        // pairs that all fit in i32 (vocab < 2^31, n_experts < 2^31), so
        // we downcast I64 → U32 (4 bytes/element) before write — antirez
        // does the same and the DeepSeek V4 loader at arch.rs reads them as U32
        // (`bytes.chunks_exact(4)`). Without these in the HFQ, the loader
        // sees an empty `tid2eid_host` and `ffn_hash_routed` falls back
        // to shared-only on the first `num_hash_layers` (3) layers —
        // measured 2× wikitext2 PPL regression on deepseek4-q8-mtp (21.85
        // vs 11.42 antirez) before this fix landed.
        //
        // QuantType=22 is "reserved-but-unused" in our enum (HFP4G16
        // ablation slot, never built); we use it for tid2eid storage to
        // stay byte-compatible with antirezQ8.hfq which also writes 22.
        // The loader is name-gated (looks for "tid2eid" substring), so
        // qt value doesn't actually steer dispatch — only matters for
        // cross-tooling identification.
        if meta.dtype == "I64" {
            if name.ends_with("tid2eid") {
                if n_elements * 8 != raw_data.len() {
                    panic!(
                        "tid2eid '{name}': expected {} bytes (8 × {}), got {}",
                        n_elements * 8,
                        n_elements,
                        raw_data.len()
                    );
                }
                let mut u32_bytes: Vec<u8> = Vec::with_capacity(n_elements * 4);
                for i in 0..n_elements {
                    let off = i * 8;
                    let v = i64::from_le_bytes(raw_data[off..off + 8].try_into().unwrap());
                    let v_u32 = v as u32; // downcast — values fit
                    u32_bytes.extend_from_slice(&v_u32.to_le_bytes());
                }
                let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();
                eprintln!(
                    "  {:>8}: {} {:?} (I64 → U32, {} elements, {:.1} KB)",
                    "TID2EID",
                    name,
                    meta.shape,
                    n_elements,
                    u32_bytes.len() as f64 / 1024.0
                );
                quantized_params += n_elements as u64;
                hfq_tensors.push(HfqTensor {
                    name: name.to_string(),
                    quant_type: QuantType::TidI32,
                    shape,
                    group_size: 0,
                    data: u32_bytes,
                    spilled_len: 0,
                });
                st_files[*file_idx].drop_tensor_pages(name);
                continue;
            }
            // Other I64 (none expected in DeepSeek V4): skip with explicit warning.
            eprintln!(
                "  [skip-I64] {} {:?} ({} elements) — unexpected I64 tensor, not ingested",
                name, meta.shape, n_elements
            );
            skipped_params += n_elements as u64;
            continue;
        }

        // ── MiniMax-M2 router: keep Q8 ─────────────────────────────────────────
        // The MoE router (`block_sparse_moe.gate.weight`) is precision-sensitive
        // (4-bit noise flips top-k on borderline tokens) but must NOT be F16:
        // weight_gemv's F16 arm dispatches gemm_f16_batched_lmhead, which is a
        // WMMA lm-head kernel that produces garbage for the router's tiny m
        // (=n_exp). Q8 (gemv_q8_0) is well-behaved at any m and ~0.4% noise.
        if is_minimax && name.ends_with("block_sparse_moe.gate.weight") {
            let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();
            let f32_data = tensor_to_f32_with_optional_fp8_scale(
                name,
                raw_data,
                meta,
                &fp8_scale_for,
                &st_files,
            );
            let q = quantize_q8f16(&f32_data);
            eprintln!("  {:>8}: {} {:?} (router Q8)", "Q8-MM", name, meta.shape);
            hfq_tensors.push(HfqTensor {
                name: name.to_string(),
                quant_type: QuantType::Q8F16,
                shape,
                group_size: 32,
                data: q,
                spilled_len: 0,
            });
            quantized_params += (meta.shape[0] * meta.shape[1]) as u64;
            st_files[*file_idx].drop_tensor_pages(name);
            continue;
        }

        // ── MiniMax-M2 per-expert pre-split path ───────────────────────────────
        // Experts ship as 2D `...block_sparse_moe.experts.E.{w1,w2,w3}.weight`
        // (F32 in the tiny oracle; FP8 e4m3 + F32 weight_scale_inv in the 229B
        // ckpt — handled transparently by tensor_to_f32_with_optional_fp8_scale).
        // Quantize each as MQ4G256 (FWHT-pre-rotated 4-bit): byte-compatible with
        // the gemv_hfq4g256_moe_* indexed kernels — passing FWHT-rotated input to
        // those kernels is mathematically equivalent to gemv_mq4g256 (the exact
        // path qwen35's MoE uses). This IS the user-facing "mq4" format. Names
        // are written verbatim; the loader fuses w1||w3 into the gate_up blob.
        if is_minimax
            && name.contains(".block_sparse_moe.experts.")
            && name.ends_with(".weight")
            && meta.shape.len() == 2
        {
            let mut f32_data = tensor_to_f32_with_optional_fp8_scale(
                name,
                raw_data,
                meta,
                &fp8_scale_for,
                &st_files,
            );
            let k = meta.shape[1];
            let m = meta.shape[0];
            if k % 256 == 0 {
                // AWQ shared-per-layer pre-scaling of the routed experts (--awq +
                // --imatrix). w1/w3 use s_gate_up (MoE-input channels), w2 uses
                // s_down (intermediate channels). Math W·s @ x/s = W·x is exact;
                // the forward divides the activation by experts[0]'s scale.
                if awq_enabled {
                    if let (Some(layer_n), Some(gg)) =
                        (minimax_layer_index(name), imatrix_gguf.as_ref())
                    {
                        let alpha = AWQ_ALPHA.get().copied().unwrap_or(0.55);
                        let entry = mm_awq_cache
                            .entry(layer_n)
                            .or_insert_with(|| minimax_layer_awq_scales(gg, layer_n, alpha));
                        if let Some((s_gu, s_dn)) = entry.as_ref() {
                            let scale = if name.ends_with(".w2.weight") {
                                s_dn
                            } else {
                                s_gu
                            };
                            if scale.len() == k {
                                awq_pre_scale_weights(&mut f32_data, m, k, scale);
                            } else {
                                eprintln!(
                                    "  minimax AWQ L{layer_n}: scale len {} != k {} ({name}); skipped",
                                    scale.len(),
                                    k
                                );
                            }
                            if mm_awq_emitted.insert(layer_n) {
                                let p = name.split(".block_sparse_moe.").next().unwrap();
                                hfq_tensors.push(HfqTensor {
                                    name: format!("{p}.block_sparse_moe.awq_scale_gate_up.weight"),
                                    quant_type: QuantType::F16,
                                    shape: vec![s_gu.len() as u32],
                                    group_size: 0,
                                    data: awq_scales_to_f16_bytes(s_gu),
                                    spilled_len: 0,
                                });
                                hfq_tensors.push(HfqTensor {
                                    name: format!("{p}.block_sparse_moe.awq_scale_down.weight"),
                                    quant_type: QuantType::F16,
                                    shape: vec![s_dn.len() as u32],
                                    group_size: 0,
                                    data: awq_scales_to_f16_bytes(s_dn),
                                    spilled_len: 0,
                                });
                                eprintln!("  AWQ-MM: emitted shared expert scales for L{layer_n}");
                            }
                        }
                    }
                }
                let signs1 = gen_fwht_signs(42, 256);
                let signs2 = gen_fwht_signs(1042, 256);
                // Expert format by --format: mq2-lloyd (MQ2G256Lloyd, hipx sub-4-bit
                // target — has deepseek4 indexed-MoE kernels), mq3-lloyd / mq6 (oracle
                // check / HIPFIRE_MINIMAX_EXPERT_*), else mq4 (MQ4G256, default + validated).
                let mm_mq6 = use_mq6g256
                    || hipfire_config::developer_var_os("HIPFIRE_MINIMAX_EXPERT_MQ6").is_some();
                let mm_mq2l = use_mq2g256_lloyd
                    || hipfire_config::developer_var_os("HIPFIRE_MINIMAX_EXPERT_MQ2L").is_some();
                let mm_mq3l = use_mq3g256_lloyd
                    || hipfire_config::developer_var_os("HIPFIRE_MINIMAX_EXPERT_MQ3L").is_some();
                // Per-layer mixed-precision promotion. HIPFIRE_MINIMAX_PROMOTE_MQ4 /
                // _MQ6 hold comma-separated layer ranges ("12-45,50") whose experts are
                // forced UP to MQ4 / MQ6 regardless of the base --format. The forward
                // dispatches expert dtype per-layer (experts[0].gpu_dtype), so the model
                // carries an MQ2-Lloyd base with MQ4 on the quant-sensitive middle layers.
                let mm_layer = minimax_layer_index(name);
                let promote_mq6 = mm_layer.map_or(false, |l| {
                    minimax_layer_in_config_set("HIPFIRE_MINIMAX_PROMOTE_MQ6", l)
                });
                let promote_mq4 = mm_layer.map_or(false, |l| {
                    minimax_layer_in_config_set("HIPFIRE_MINIMAX_PROMOTE_MQ4", l)
                });
                let (q, qt, label) = if promote_mq6 {
                    (
                        quantize_mq6g256(&f32_data, &signs1, &signs2),
                        QuantType::MQ6G256,
                        "MQ6-PROMO",
                    )
                } else if promote_mq4 {
                    (
                        quantize_mq4g256(&f32_data, &signs1, &signs2),
                        QuantType::MQ4G256,
                        "MQ4-PROMO",
                    )
                } else if mm_mq3l {
                    (
                        quantize_mq3g256_lloyd(&f32_data, &signs1, &signs2),
                        QuantType::MQ3G256Lloyd,
                        "MQ3L-MM",
                    )
                } else if mm_mq2l {
                    (
                        quantize_mq2g256_lloyd(&f32_data, &signs1, &signs2),
                        QuantType::MQ2G256Lloyd,
                        "MQ2L-MM",
                    )
                } else if mm_mq6 {
                    (
                        quantize_mq6g256(&f32_data, &signs1, &signs2),
                        QuantType::MQ6G256,
                        "MQ6-MM",
                    )
                } else {
                    (
                        quantize_mq4g256(&f32_data, &signs1, &signs2),
                        QuantType::MQ4G256,
                        "MQ4-MM",
                    )
                };
                let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();
                eprintln!(
                    "  {label:>8}: {} {:?} ({:.1} KB → {:.1} KB)",
                    name,
                    meta.shape,
                    raw_data.len() as f64 / 1024.0,
                    q.len() as f64 / 1024.0
                );
                hfq_tensors.push(HfqTensor {
                    name: name.to_string(),
                    quant_type: qt,
                    shape,
                    group_size: 256,
                    data: q,
                    spilled_len: 0,
                });
                quantized_params += (meta.shape[0] * meta.shape[1]) as u64;
                st_files[*file_idx].drop_tensor_pages(name);
                if let Some(ref mut s) = spill {
                    spill_or_exit(&mut hfq_tensors, s, 2 * 1024 * 1024 * 1024);
                }
                continue;
            }
            // k not %256 → fall through to standard path (real MiniMax inter=1536,
            // hidden=3072 are both %256, so this only guards degenerate tinies).
        }

        // ── MoE 3D-stacked expert tensor split ─────────────────────────────────
        // Qwen3.5-MoE stores routed experts as 3D tensors:
        //   model.language_model.layers.{N}.mlp.experts.gate_up_proj
        //     shape: [num_experts, 2 * moe_intermediate, hidden_size]
        //   model.language_model.layers.{N}.mlp.experts.down_proj
        //     shape: [num_experts, hidden_size, moe_intermediate]
        // Note: no `.weight` suffix on these, so should_quantize() returns false
        // and the standard path would store them as F16 — defeating the purpose.
        // We split into per-expert 2D MQ4G256 quantized tensors named
        //   model.language_model.layers.{N}.mlp.experts.{X}.{base}.weight
        // so the engine loader can fish them out by expert index.
        // ── DeepSeek V4 per-expert tensor path ─────────────────────────────────────
        // DeepSeek V4 ships per-expert 2D tensors at `layers.L.ffn.experts.E.{w1,w2,w3}.weight`.
        // (Not 3D-stacked like Qwen3.5 MoE.) Route them through the MQ-family
        // quant path directly. No imatrix yet for DeepSeek V4 — pass unit column
        // weights so the underlying Lloyd codebook fit is uniform; the
        // GPTQ sequential error-feedback assignment still applies and is
        // worth +1-2 % coherence (project_gptq_lloyd_mq2_win.md).
        if is_deepseek4
            && name.contains(".ffn.experts.")
            && name.ends_with(".weight")
            && meta.shape.len() == 2
        {
            // DeepSeek V4 routed experts are FP4 (E2M1) per upstream `inference/
            // model.py:132-137` and config `expert_dtype:"fp4"`. Safetensors
            // shape is [out, in/2] with each byte packing two nibbles; the
            // paired scale tensor is `<name>.scale` UE8M0 with block size 32
            // along logical K.
            //
            // The outer condition `name.contains(".ffn.experts.")` already
            // excludes shared_experts (which use the non-routed `.shared_
            // experts.` infix). So everything reaching here is a routed
            // expert → unconditionally FP4 unpack. Logical K dim doubles.
            let name_owned = name.to_string();
            let (f32_data, logical_shape) = if (meta.dtype == "I8" || meta.dtype == "F8_E4M3")
                && fp8_scale_for.contains_key(&name_owned)
            {
                let (sfi, sname) = &fp8_scale_for[&name_owned];
                let (smeta, sbytes) = st_files[*sfi]
                    .tensor_data(sname)
                    .unwrap_or_else(|| panic!("FP scale tensor missing: {sname}"));
                dequantize_e2m1_ue8m0_to_f32(raw_data, &meta.shape, sbytes, &smeta.shape)
            } else {
                let vals = tensor_to_f32_with_optional_fp8_scale(
                    name,
                    raw_data,
                    meta,
                    &fp8_scale_for,
                    &st_files,
                );
                (vals, meta.shape.clone())
            };
            let k = logical_shape[1];
            if k % 256 == 0
                && (use_mq4_mq2lloyd_gptq_all
                    || use_mq4_mqlloyd_antirez_gptq
                    || use_mq4_mq2lloyd_native
                    || use_mq4_mq2lloyd_imatrix
                    || use_mq4_mqlloyd_antirez
                    || use_deepseek4_source_precision)
            {
                let signs1 = gen_fwht_signs(42, 256);
                let signs2 = gen_fwht_signs(1042, 256);
                let unit_col_weights: Vec<f32> = vec![1.0; k];
                let (q, expert_qt, expert_label): (Vec<u8>, QuantType, &str) =
                    if use_deepseek4_mq3_experts {
                        (
                            quantize_mq3g256_lloyd(&f32_data, &signs1, &signs2),
                            QuantType::MQ3G256Lloyd,
                            "MQ3L-DeepSeek V4",
                        )
                    } else if use_mq4_mq2lloyd_gptq_all || use_mq4_mqlloyd_antirez_gptq {
                        (
                            quantize_mq2g256_lloyd_gptq(
                                &f32_data,
                                &unit_col_weights,
                                &signs1,
                                &signs2,
                            ),
                            QuantType::MQ2G256Lloyd,
                            "MQ2L-DeepSeek V4",
                        )
                    } else {
                        (
                            quantize_mq2g256_lloyd(&f32_data, &signs1, &signs2),
                            QuantType::MQ2G256Lloyd,
                            "MQ2L-DeepSeek V4",
                        )
                    };
                let shape: Vec<u32> = logical_shape.iter().map(|&s| s as u32).collect();
                eprintln!(
                    "  {:>8}: {} storage{:?} → logical{:?} ({:.1} KB → {:.1} KB)",
                    expert_label,
                    name,
                    meta.shape,
                    logical_shape,
                    raw_data.len() as f64 / 1024.0,
                    q.len() as f64 / 1024.0
                );
                hfq_tensors.push(HfqTensor {
                    name: name.to_string(),
                    quant_type: expert_qt,
                    shape,
                    group_size: 256,
                    data: q,
                    spilled_len: 0,
                });
                quantized_params += (logical_shape[0] * logical_shape[1]) as u64;
                st_files[*file_idx].drop_tensor_pages(name);
                if let Some(ref mut s) = spill {
                    spill_or_exit(&mut hfq_tensors, s, 2 * 1024 * 1024 * 1024);
                }
                continue;
            }
            // Fall through to standard path for non-MQ2 formats.
        }

        // Gemma 4 26B-A4B uses the SAME layout but at a different prefix
        // (no `mlp.` — tensors live directly under `.experts.`):
        //   model.language_model.layers.{N}.experts.gate_up_proj
        //   model.language_model.layers.{N}.experts.down_proj
        // Name-suffix match + shape check handles both qwen3.5 (mlp.experts.*)
        // and gemma4 (experts.*) without prefix-specific conditions.
        let is_moe_expert_3d = moe_expert_3d_applies(is_moe, is_gemma4, name, &meta.shape);
        if is_moe_expert_3d {
            let __ctx = PerTensorCtx {
                name,
                file_idx: *file_idx,
                n_elements,
                arch_id,
                is_vision,
            };
            if handle_moe_expert_3d(
                &__ctx,
                meta,
                raw_data,
                is_moe,
                is_gemma4,
                &kmap,
                &mq3_tier_layers,
                &imatrix_gguf,
                &moe_tier_map,
                use_moe_graded,
                moe_hot_frac,
                &hessian_dir,
                use_gptq_e8,
                use_mq6g256,
                use_mq4g256,
                use_mq4v2,
                use_mq4v2_lloyd,
                use_mq4_mq6exp,
                use_mq4_mq2lloydexp,
                use_mq4_mq2glexp,
                use_mq4_mq2lloyd_native,
                use_mq4_mq2lloyd_kmap,
                use_mq4_mq2lloyd_imatrix,
                use_mq4_mq3lloyd_kmap,
                use_mq4_mqlloyd_tiered,
                use_mq4_mqlloyd_antirez,
                use_mq4_mqlloyd_antirez_gptq,
                use_mq4_mq2lloyd_gptq_all,
                use_mq5g256,
                use_hfq6,
                use_hfq4g256,
                use_hfq_mixed,
                use_mfp4e8,
                use_mfp4e8soa,
                use_mq3g256,
                use_mq2g256_lloyd,
                use_mq3g256_lloyd,
                routed_gl,
                moe_expert_down_mq4g128v2_symmetric(),
                &imatrix_path,
                bake_keep_active,
                &reap_bake_plan,
                reap_arch,
                &st_files,
                &fp8_scale_for,
                &mut hfq_tensors,
                &mut quantized_params,
                &mut spill,
            ) {
                continue;
            }
        }

        // ── deepseek4-q8-mtp short-circuit ───────────────────────────────────────
        // Routed experts (.ffn.experts.*) were claimed by the MQ2-Lloyd
        // branch above. Here we handle everything else:
        //
        //   - antirez-precision-sensitive (compressor / indexer /
        //     router gate.weight): keep as F16 on disk. The compressor
        //     class alone regresses PPL +40-81% if dropped to MQ4
        //     (memory: project_deepseek4_compressor_must_stay_f16); F16 → Q8
        //     on these classes is a smaller hit but still unnecessary.
        //   - All other weights: uniform Q8F16.
        //   - Norms / biases / HC matrices: should_quantize() returns
        //     false → fall through to F16 fallback at the bottom.
        // deepseek4-mtp-precise: all mtp.0.* dense weights (anything that goes
        // through gemv_auto in mtp_forward — wq_a/b, wkv, wo_a/b, e_proj,
        // h_proj, shared experts, gate.weight) stay F16 to eliminate Q8
        // quant noise on the MTP block. Routed experts (".ffn.experts.")
        // are excluded — they MUST stay MQ2-Lloyd because the MoE GEMV
        // kernel (`deepseek4_gemv_mq2g256_lloyd_moe_gate_up_indexed`) only
        // handles that format.
        let keep_f16_mtp = use_mtp_precise
            && name.starts_with("mtp.")
            && !name.contains(".ffn.experts.")
            && should_quantize(name);
        if (use_deepseek4_source_precision && is_deepseek4_keep_f16(name)
            || is_inkling2_keep_f16(name)
            || (inkling2_f16_router && crate::inkling2_xts::is_router(name))
            || keep_f16_mtp)
            && n_elements >= 32
        {
            let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();
            let src_dtype = meta.dtype.as_str();
            let f32_data = tensor_to_f32_with_optional_fp8_scale(
                name,
                raw_data,
                meta,
                &fp8_scale_for,
                &st_files,
            );
            quantized_params += n_elements as u64;
            let f16_bytes: Vec<u8> = f32_data
                .iter()
                .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                .collect();
            eprintln!(
                "  {:>8}: {} {:?} ({} elements, {:.1} KB → {:.1} KB) [src={src_dtype}, keep-F16]",
                "F16",
                name,
                meta.shape,
                n_elements,
                raw_data.len() as f64 / 1024.0,
                f16_bytes.len() as f64 / 1024.0
            );
            hfq_tensors.push(HfqTensor {
                name: name.to_string(),
                quant_type: QuantType::F16,
                shape,
                group_size: 0,
                data: f16_bytes,
                spilled_len: 0,
            });
            st_files[*file_idx].drop_tensor_pages(name);
            if let Some(ref mut s) = spill {
                spill_or_exit(&mut hfq_tensors, s, 2 * 1024 * 1024 * 1024);
            }
            continue;
        }
        if use_deepseek4_source_precision && should_quantize(name) && n_elements >= 32 {
            let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();
            let src_dtype = meta.dtype.as_str();
            let f32_data = tensor_to_f32_with_optional_fp8_scale(
                name,
                raw_data,
                meta,
                &fp8_scale_for,
                &st_files,
            );
            quantized_params += n_elements as u64;
            let q = quantize_q8f16(&f32_data);
            eprintln!(
                "  {:>8}: {} {:?} ({} elements, {:.1} KB → {:.1} KB) [src={src_dtype}]",
                "Q8_F16",
                name,
                meta.shape,
                n_elements,
                raw_data.len() as f64 / 1024.0,
                q.len() as f64 / 1024.0
            );
            hfq_tensors.push(HfqTensor {
                name: name.to_string(),
                quant_type: QuantType::Q8F16,
                shape,
                group_size: 32,
                data: q,
                spilled_len: 0,
            });
            st_files[*file_idx].drop_tensor_pages(name);
            if let Some(ref mut s) = spill {
                spill_or_exit(&mut hfq_tensors, s, 2 * 1024 * 1024 * 1024);
            }
            continue;
        }

        {
            let flags = MainQuantFlags {
                use_fast: use_fast,
                use_gptq_e8: use_gptq_e8,
                use_hfp4: use_hfp4,
                use_hfq4g256: use_hfq4g256,
                use_hfq6: use_hfq6,
                use_hfq_mixed: use_hfq_mixed,
                use_mfp4e8: use_mfp4e8,
                use_mfp4e8soa: use_mfp4e8soa,
                use_mixed: use_mixed,
                use_mq2g256_lloyd: use_mq2g256_lloyd,
                use_mq2g256_lloyd_anchored: use_mq2g256_lloyd_anchored,
                use_mq3g256: use_mq3g256,
                use_mq3g256_lloyd: use_mq3g256_lloyd,
                use_mq4_mq2glexp: use_mq4_mq2glexp,
                use_mq4_mq2lloyd_gptq_all: use_mq4_mq2lloyd_gptq_all,
                use_mq4_mq2lloyd_imatrix: use_mq4_mq2lloyd_imatrix,
                use_mq4_mq2lloyd_kmap: use_mq4_mq2lloyd_kmap,
                use_mq4_mq2lloyd_native: use_mq4_mq2lloyd_native,
                use_mq4_mq2lloydexp: use_mq4_mq2lloydexp,
                use_mq4_mq3lloyd_kmap: use_mq4_mq3lloyd_kmap,
                use_mq4_mq6exp: use_mq4_mq6exp,
                use_mq4_mqlloyd_antirez: use_mq4_mqlloyd_antirez,
                use_mq4_mqlloyd_antirez_gptq: use_mq4_mqlloyd_antirez_gptq,
                use_mq4_mqlloyd_tiered: use_mq4_mqlloyd_tiered,
                use_mq4g256: use_mq4g256,
                use_mq4v2: use_mq4v2,
                use_mq4v2_lloyd: use_mq4v2_lloyd,
                use_mq5g256: use_mq5g256,
                use_mq6g256: use_mq6g256,
                use_mq5g256v2: use_mq5g256v2,
                use_mq6g256v2: use_mq6g256v2,
                use_mq3g256v2: use_mq3g256v2,
                use_mq8g256: use_mq8g256,
                use_q4k_all: use_q4k_all,
                use_q4k_q8embed: use_q4k_q8embed,
                use_q8: use_q8,
                is_gemma4_family,
                q8_conv1d_default,
                q8_router,
                vision_quant: vision_quant.to_string(),
                product_tier,
            };
            let outer = MainQuantOuter {
                kmap: &kmap,
                hessian_dir: &hessian_dir,
            };
            let mut state = MainQuantState {
                hfq_tensors: &mut hfq_tensors,
                quantized_params: &mut quantized_params,
                total_quant_error: &mut total_quant_error,
                max_quant_error: &mut max_quant_error,
                _n_quant_groups: &mut _n_quant_groups,
                spill: &mut spill,
            };
            let ctx = PerTensorCtx {
                name,
                file_idx: *file_idx,
                n_elements,
                arch_id,
                is_vision,
            };
            handle_main_quant(
                &ctx,
                meta,
                raw_data,
                &flags,
                &outer,
                &mut state,
                &fp8_scale_for,
                &st_files,
            );
        } // Release source file page cache after each tensor to prevent
          // mmap'd pages from starving GPU allocations on UMA systems.
        st_files[*file_idx].drop_tensor_pages(name);
    }

    // Summary
    if use_deepseek4_mq2rxt_overlay {
        if arch_id != 9 {
            eprintln!("MQ2RXT overlay requires DeepSeek V4 arch_id=9, got {arch_id}");
            std::process::exit(2);
        }
        let sidecar = include_prefix.is_some_and(|prefix| prefix == "mtp.");
        let expected = if sidecar { 24 } else { 554 };
        if mq2rxt_overlay_count != expected {
            eprintln!(
                "MQ2RXT {} overlay selected {} tensors, expected {expected}; refusing partial recipe",
                if sidecar { "DSpark" } else { "trunk" },
                mq2rxt_overlay_count
            );
            std::process::exit(2);
        }
        eprintln!(
            "MQ2RXT {} overlay: exact {expected}-tensor P3 map encoded directly from the parent",
            if sidecar { "DSpark" } else { "trunk" }
        );
        metadata_json =
            stamp_deepseek4_mq2rxt_metadata(&metadata_json, sidecar).unwrap_or_else(|error| {
                eprintln!("MQ2RXT metadata: {error}");
                std::process::exit(2);
            });
    }
    let total_bytes: usize = hfq_tensors
        .iter()
        .map(|t| {
            if t.spilled_len > 0 {
                t.spilled_len as usize
            } else {
                t.data.len()
            }
        })
        .sum();
    {
        let fired = GPTQ_E8_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let fb = GPTQ_E8_FALLBACK.load(std::sync::atomic::Ordering::Relaxed);
        if fired + fb > 0 {
            eprintln!(
                "  GPTQ-on-E8: {fired} tensors FIRED (Hessian-aware LDLQ), {fb} RTN-fallback (missing/singular H). {:.1}% fired.",
                100.0 * fired as f64 / (fired + fb) as f64
            );
            if fired == 0 {
                eprintln!(
                    "  WARNING: 0 GPTQ tensors fired with --hessian-dir set — likely a KEY-MISMATCH (.hblk filenames != hessian_key), NOT a flat result."
                );
            }
        }
    }
    let mean_quant_error = if quantized_params > 0 {
        total_quant_error / quantized_params as f64
    } else {
        0.0
    };

    eprintln!("\n=== Quantization Summary ===");
    if skipped_params > 0 {
        // Arch 18 ships its towers in the `.vl` sidecar, so the VL hint is
        // wrong there: nothing about `--include-vision` changes the trunk.
        eprintln!(
            "  Skipped params:   {skipped_params} ({})",
            if eg2_skip_non_lm {
                "text trunk only — the tower groups rode into the .vl sidecar"
            } else {
                "mtp/visual — use --include-vision for VL"
            }
        );
    }
    eprintln!("  Total params:     {total_params}");
    eprintln!(
        "  Quantized params: {quantized_params} ({:.1}%)",
        100.0 * quantized_params as f64 / total_params as f64
    );
    eprintln!("  Mean quant error: {mean_quant_error:.8}");
    eprintln!("  Max quant error:  {max_quant_error:.8}");
    eprintln!("  Output size:      {:.1} MB", total_bytes as f64 / 1e6);

    // Accounting must close: every input param is quantized, kept at F16, or
    // deliberately skipped. A gap means tensors were silently dropped.
    //
    // This check exists because `d1d172e9c` deleted the F16 fallback arm and
    // every norm and bias vanished from the artifact. Nothing caught it — the
    // quantizer exited 0, tensor count and byte size looked plausible, and the
    // only symptom was `Quantized params` sitting 176,768 below `Total params`,
    // printed as "100.0%" after rounding. The failure surfaced a whole task
    // later, at model load, with an error naming the loader rather than the
    // quantizer that caused it.
    // NB: `total_params` counts only ingested tensors — `skipped_params` is
    // accumulated on the `continue` paths before a tensor ever reaches the
    // total, so it must NOT appear on this side of the equation. Adding it
    // double-counts and the check fires on a healthy run.
    if quantized_params != total_params {
        let gap = total_params as i128 - quantized_params as i128;
        eprintln!(
            "\nERROR: param accounting does not close — {gap} params unaccounted for.\n  \
             total={total_params} quantized={quantized_params} (skipped={skipped_params}, excluded from total)\n  \
             Tensors were silently dropped; refusing to write a model that cannot load."
        );
        std::process::exit(2);
    }

    if use_mq4v2_lloyd {
        let ok = lloyd_v2_stats_print(12.0);
        if !ok {
            eprintln!(
                "\nERROR: MQ4V2-Lloyd E4M3-constrained weighted-MSE gain is below the 12% floor on one or more families.\n  \
                 Unconstrained target ~15-20%; constrained+polish expected ~13-14% (see E4M3 snap).\n  \
                 Refusing to write the artifact."
            );
            std::process::exit(2);
        }
    }

    // Inkling-2 XTS: certify the exact census before anything is written
    // (6,288 qt44+sidecar pairs, qt44 embed/unembed, F16 routers, 13,078 tensors).
    if inkling2_xts {
        let entries: Vec<crate::inkling2_xts::Entry<'_>> = hfq_tensors
            .iter()
            .map(crate::inkling2_xts::Entry::from)
            .collect();
        if let Err(error) = crate::inkling2_xts::check_template(&inkling2_layout, &entries) {
            eprintln!("error: inkling2 xts census: {error}; refusing to write");
            std::process::exit(2);
        }
        if hfq_tensors.len() != crate::inkling2_xts::MINI_TOTAL_TENSORS {
            eprintln!(
                "error: inkling2 xts census: {} tensors, expected {}; refusing to write",
                hfq_tensors.len(),
                crate::inkling2_xts::MINI_TOTAL_TENSORS
            );
            std::process::exit(2);
        }
        eprintln!(
            "  Inkling-2 XTS census OK: {} tensors, {} AWQ sidecars",
            hfq_tensors.len(),
            inkling2_layout.sidecars()
        );
    }

    // ── Deterministic recipe census/metadata ─────────────────────────────
    {
        use std::collections::BTreeMap;
        let mut census: BTreeMap<String, usize> = BTreeMap::new();
        for t in &hfq_tensors {
            let label = format!("{:?}", t.quant_type);
            *census.entry(label).or_insert(0) += 1;
        }
        eprintln!("  Recipe census (deterministic):");
        for (k, v) in &census {
            eprintln!("    {k}: {v}");
        }
        if let Some(tier) = product_tier {
            eprintln!("  Product tier: {}", tier.label());
        }
        if let Some(map) = crate::model_filter::fixed_tier_map_cli() {
            let mut entries: Vec<String> = map.iter().map(|(k, v)| format!("{k}:{v}")).collect();
            entries.sort();
            eprintln!("  Fixed-tier: {}", entries.join(","));
        }
        // Inject into metadata_json deterministically sorted
        let mut meta_val: serde_json::Value =
            serde_json::from_str(&metadata_json).unwrap_or(serde_json::json!({}));
        if let Some(obj) = meta_val.as_object_mut() {
            obj.insert(
                "hipfire_recipe_census".to_string(),
                serde_json::to_value(&census).unwrap_or(serde_json::json!({})),
            );
            if let Some(tier) = product_tier {
                obj.insert("hipfire_product_tier".to_string(), tier.label().into());
            }
            if let Some(map) = crate::model_filter::fixed_tier_map_cli() {
                let mut sorted: BTreeMap<String, String> = BTreeMap::new();
                for (k, v) in map {
                    sorted.insert(k, v);
                }
                obj.insert(
                    "hipfire_fixed_tier".to_string(),
                    serde_json::to_value(sorted).unwrap(),
                );
            }
            obj.insert("hipfire_base_format".to_string(), format.to_string().into());
            if inkling2_xts {
                crate::inkling2_xts::stamp_metadata(obj, &inkling2_layout);
            }
            // Explicit route identity: the runtime selects the MQ4R / MQ4RS
            // retained-Redline SKU from this key (0.5.0 removed the file
            // extension). The claim is the recipe `--no-q8-router` documents:
            // an MoE-class model whose fixed tier follows an MQ4 `--format`
            // instead of Q8F16 (MQ4RS adds symmetric MQ4V2 plus the
            // MQ4G128V2-symmetric routed-expert down_proj).
            if let Some(sku) = route_sku_for_recipe(
                is_moe_like,
                no_q8_router_flag,
                use_mq4g256 || use_mq4v2,
                use_mq4v2 && args.mq4v2_symmetric,
                args.moe_expert_down == Some(MoeExpertDown::Mq4g128v2Symmetric),
            ) {
                obj.insert("hipfire_route_sku".to_string(), sku.into());
                eprintln!("  Route SKU: {sku} (hipfire_route_sku)");
            }
            if lfm3_mq4p {
                if !lfm3_mq4p_layout(&hfq_tensors) {
                    eprintln!("error: LFM3-1.7B MQ4P tensor layout mismatch; refusing to write");
                    std::process::exit(2);
                }
                obj.insert(
                    "hipfire_quant_recipe".into(),
                    "lfm3-1.7b-mq4p-rtn-symmetric/v1".into(),
                );
                obj.insert(
                    "modification_notice".into(),
                    "hipfire converted and quantized the original Liquid AI weights to MQ4P."
                        .into(),
                );
            }
            metadata_json = serde_json::to_string(&meta_val).unwrap_or(metadata_json);
        }
    }

    // ── VL artifact contract (docs/qwen35-vl-mq4v2-spec.md §4) ──────────────
    // has_vision marks artifacts that carry a vision module. The pixel budget
    // rides in config.vision_config — alongside the tower params already
    // carried from the source config.json — as additive keys current readers
    // ignore. It does not open a second top-level schema under the same name.
    if emitted_vision {
        let budget = load_vl_processor_budget(input_dir);
        if let Ok(mut meta_val) = serde_json::from_str::<serde_json::Value>(&metadata_json) {
            let mut merged_budget = false;
            if let Some(obj) = meta_val.as_object_mut() {
                obj.insert("has_vision".to_string(), true.into());
                if !budget.is_empty() {
                    // Sources without a config.json object (config: null) keep
                    // has_vision only; there is no vision_config home to extend.
                    if let Some(cfg) = obj.get_mut("config").and_then(|c| c.as_object_mut()) {
                        let vc = cfg
                            .entry("vision_config".to_string())
                            .or_insert_with(|| serde_json::json!({}));
                        if let serde_json::Value::Object(vc_obj) = vc {
                            for (k, v) in budget {
                                vc_obj.entry(k).or_insert(v);
                            }
                            merged_budget = true;
                        }
                    }
                }
                metadata_json = serde_json::to_string(&meta_val).unwrap_or(metadata_json);
            }
            eprintln!(
                "  has_vision: true{}",
                if merged_budget {
                    " (pixel budget merged into config.vision_config)"
                } else {
                    ""
                }
            );
        }
    }

    // ── SP4b: bake prune finalize (rename kept per-expert tensors + patch count) ──
    // kept tensors (ds4 score layers / lfm2 / minimax) recorded during the loop to
    // their compact slots, then patches the output metadata's routed-expert count
    // to `kept_per_layer` so the baked model loads standalone (no env var, no
    // load-time keep-map). Spill preserves `.name`, so rename order vs. spill is
    // irrelevant. (Qwen3.5 stacked experts + all routers/biases were already
    // pruned/gathered in-loop.)
    // Task A0: apply Qwen3.5-MoE pre-split expert fusion renames. Unconditional
    // (unlike the bake rename below, which is gated on `bake_keep_active`):
    // rewrite each fused gate_proj output tensor to the loader's
    // `experts.{N}.gate_up_proj.weight`. The in-loop quant path kept the original
    // gate_proj name so k-map/encoding used it. Spill preserves `.name`, so this
    // works regardless of spill order. No-op (byte-identical) for every model
    // that isn't a pre-split Qwen3.5-MoE.
    if !expert_fuse_rename.is_empty() {
        for t in hfq_tensors.iter_mut() {
            if let Some(new_name) = expert_fuse_rename.get(&t.name) {
                t.name = new_name.clone();
            }
        }
        eprintln!(
            "qwen35 expert fusion: renamed {} fused gate_up_proj tensors",
            expert_fuse_rename.len()
        );
    }

    if bake_keep_active {
        let plan = reap_bake_plan.as_ref().unwrap();
        if !bake_rename.is_empty() {
            for t in hfq_tensors.iter_mut() {
                if let Some(new_name) = bake_rename.get(&t.name) {
                    t.name = new_name.clone();
                }
            }
            eprintln!(
                "REAP bake: renamed {} kept per-expert tensors to compact slots",
                bake_rename.len()
            );
        }
        let kept = plan.kept_per_layer();
        match patch_expert_count_metadata(&metadata_json, reap_arch, kept) {
            Ok(patched) => {
                metadata_json = patched;
                eprintln!("REAP bake: patched output metadata expert count → {kept}");
            }
            Err(e) => {
                eprintln!("reap bake: failed to patch expert-count metadata: {e}");
                std::process::exit(2);
            }
        }
    }

    if inkling2_xts {
        // Room for the final-code import's longer manifest (see reserve_front_slack).
        metadata_json = crate::inkling2_xts::reserve_front_slack(&metadata_json, &hfq_tensors)
            .unwrap_or_else(|error| {
                eprintln!("error: inkling2 xts metadata: {error}");
                std::process::exit(2);
            });
    }

    // Write .hfq file
    eprintln!("\nWriting: {}", output_path.display());
    // Final spill before writing
    if let Some(ref mut s) = spill {
        spill_or_exit(&mut hfq_tensors, s, 0); // spill everything remaining
    }
    write_hfq(
        output_path,
        arch_id,
        &metadata_json,
        &hfq_tensors,
        spill.as_mut(),
    )
    .unwrap_or_else(|e| {
        eprintln!(
            "error: writing {} failed: {e}; no output written",
            output_path.display()
        );
        if let Some(s) = spill.as_ref() {
            let _ = std::fs::remove_file(s.path());
        }
        std::process::exit(2);
    });
    if let Some(s) = spill {
        s.cleanup();
    }

    // EmbeddingGemma-2 (arch 18): the tower pack rides beside the trunk in
    // this same invocation. There is no second command to forget — the
    // checkpoint's tower names are flat (`vision_tower.*` / `audio_tower.*`),
    // so no `--include-prefix` can select them and a separate build could
    // never produce this pack.
    if !eg2_sidecar_tensors.is_empty() {
        write_eg2_sidecar(output_path, arch_id, &metadata_json, &eg2_sidecar_tensors);
    }

    let file_size = std::fs::metadata(output_path).unwrap().len();
    eprintln!("Done: {:.1} MB written", file_size as f64 / 1e6);
}

fn setup_thread_pool(args: &QuantizeArgs) {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    let default_threads = ((cores * 8) / 10).max(1);
    let threads = args.threads.unwrap_or(default_threads);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global();
    eprintln!(
        "Rayon: {threads} worker threads ({cores} cores available, default 80% = {default_threads})"
    );
}

fn handle_early_special_formats(args: &QuantizeArgs) -> bool {
    let input_dir = args
        .input
        .as_deref()
        .expect("--input is required unless --flux-pipe is given");
    let output_path = args.output.as_str();
    let format = args.format.as_str();
    // ── maple: Maple-Preview native-ternary onboarding ──────────────────────
    // Packs the already-ternary linears EXACTLY into qt=51 MQ2G256LloydU and
    // carries the router / embeddings / lm_head / norms as BF16. Refuses any
    // "ternary" tensor that is not actually ternary rather than falling back to
    // a lossy encode. Input is the safetensors DIRECTORY.
    //   hipfire-quantize --format maple --input <maple-dir> --output <out.hfq>
    if matches!(format, "maple" | "maple-preview" | "maple-ternary") {
        let cfg_path = Path::new(input_dir).join("config.json");
        let config_json = std::fs::read_to_string(&cfg_path).unwrap_or_else(|e| {
            eprintln!("error: read {}: {e}", cfg_path.display());
            std::process::exit(2);
        });
        let head_quant: crate::maple::MapleHeadQuant =
            args.head_quant.parse().unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(2);
            });
        let convert = if args.head_only {
            crate::pipeline_maple::convert_maple_head_only
        } else {
            crate::pipeline_maple::convert_maple_safetensors
        };
        match convert(
            Path::new(input_dir),
            Path::new(output_path),
            &config_json,
            head_quant,
        ) {
            // The head-only path prints its own line; the full path does not.
            Ok(_) if args.head_only => {}
            Ok(_) => eprintln!("maple: wrote {output_path}"),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
        return true;
    }
    if matches!(
        format,
        "deepseek4-dense-mfp4e8soa-overlay" | "ds4-dense-e8soa-overlay"
    ) {
        if let Err(e) =
            build_deepseek4_dense_e8soa_overlay(Path::new(input_dir), Path::new(output_path))
        {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
        return true;
    }
    // ── deepseek4-dspark-e8soa: re-quantize an EXISTING DSpark/MTP sidecar's
    // dense projections Q8F16 -> MFP4-E8-SoA so the drafter matches its MQ2R
    // trunk. Input is the sidecar .hfq itself (NOT a checkpoint dir), so this
    // needs no source safetensors. Routed experts stay MQ2-Lloyd; the
    // `mq2r_sidecar` identity is stamped at build time.
    //   hipfire-quantize --format deepseek4-dspark-e8soa \
    //     --input <sidecar-in.mq2r> --output <sidecar-out.mq2r>
    if matches!(
        format,
        "deepseek4-dspark-e8soa" | "ds4-dspark-e8soa" | "deepseek4-dspark-mq2r"
    ) {
        if let Err(e) =
            build_deepseek4_dspark_e8soa_sidecar(Path::new(input_dir), Path::new(output_path))
        {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
        return true;
    }
    // ── qwen3-dspark-q8: Qwen3DSparkModel drafter sidecar emission ──────────
    if format == "qwen3-dspark-q8" || format == "qwen35-dspark-q8" {
        run_qwen3_dspark(args);
        return true;
    }
    false
}

fn run_qwen3_dspark(args: &QuantizeArgs) {
    let input_dir = Path::new(
        args.input
            .as_deref()
            .expect("--input is required unless --flux-pipe is given"),
    );
    let output_path = Path::new(args.output.as_str());

    // Read config
    let config_path = input_dir.join("config.json");
    let config_str = std::fs::read_to_string(&config_path).unwrap_or_else(|e| {
        eprintln!(
            "qwen3-dspark-q8: cannot read {}: {e}",
            config_path.display()
        );
        std::process::exit(1);
    });
    let config: serde_json::Value = serde_json::from_str(&config_str).unwrap_or_else(|e| {
        eprintln!("qwen3-dspark-q8: config.json parse error: {e}");
        std::process::exit(1);
    });

    // Verify architecture
    let archs = config.get("architectures").and_then(|v| v.as_array());
    let is_dspark = archs
        .map(|a| {
            a.iter().any(|v| {
                matches!(
                    v.as_str(),
                    Some("Qwen3DSparkModel" | "DSparkDraftModel" | "DSparkSpeculator")
                )
            })
        })
        .unwrap_or(false);
    if !is_dspark {
        eprintln!(
            "dspark-q8: architectures is not a DSpark drafter \
             (Qwen3DSparkModel / DSparkDraftModel / DSparkSpeculator); got {:?}",
            archs
        );
        std::process::exit(1);
    }

    // Read DSpark config fields. speculators v0.6.0 (DSparkDraftModel) nests
    // the body dims under `transformer_layer_config` and names the target
    // taps `aux_hidden_state_layer_ids`; the legacy Qwen3DSparkModel puts
    // dims / `target_layer_ids` at the top level. Handle both.
    let tlc = config.get("transformer_layer_config");
    let cfg_u64 = |k: &str, d: u64| -> u64 {
        config
            .get(k)
            .or_else(|| tlc.and_then(|t| t.get(k)))
            .and_then(|v| v.as_u64())
            .unwrap_or(d)
    };
    let block_size = config
        .get("block_size")
        .and_then(|v| v.as_u64())
        .unwrap_or(7) as usize;
    let target_layer_ids: Vec<u64> = config
        .get("target_layer_ids")
        .or_else(|| config.get("aux_hidden_state_layer_ids"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
        .unwrap_or_else(|| vec![1, 9, 17, 25, 33]);
    let markov_rank = config
        .get("markov_rank")
        .and_then(|v| v.as_u64())
        .unwrap_or(256) as usize;
    let noise_token_id = config
        .get("mask_token_id")
        .and_then(|v| v.as_u64())
        .unwrap_or(151669) as u32;
    let draft_vocab_size = cfg_u64("draft_vocab_size", 0);
    let confidence_with_markov = config
        .get("confidence_head_with_markov")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let hidden_size = cfg_u64("hidden_size", 2048);
    let head_dim = cfg_u64("head_dim", 128);
    let num_hidden_layers = cfg_u64("num_hidden_layers", 0);
    let num_attention_heads = cfg_u64("num_attention_heads", 0);
    let num_key_value_heads = cfg_u64("num_key_value_heads", 0);
    let intermediate_size = cfg_u64("intermediate_size", 0);
    let vocab_size = cfg_u64("vocab_size", 0);
    // rope params nest under transformer_layer_config.rope_parameters in v0.6.0.
    let rope = tlc
        .and_then(|t| t.get("rope_parameters"))
        .or_else(|| config.get("rope_parameters"));
    let partial_rotary_factor = rope
        .and_then(|r| r.get("partial_rotary_factor"))
        .or_else(|| config.get("partial_rotary_factor"))
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    let rope_theta = rope
        .and_then(|r| r.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .unwrap_or(10000000.0);

    eprintln!(
        "qwen3-dspark-q8: block_size={block_size} target_layer_ids={target_layer_ids:?} \
         markov_rank={markov_rank} noise_token_id={noise_token_id}"
    );

    // Build metadata JSON — mirrors the keys DsparkConfig::from_metadata_json reads.
    let metadata = serde_json::json!({
        "architecture": "qwen3",
        "config": {
            "dspark_block_size": block_size,
            "dspark_target_layer_ids": target_layer_ids,
            "dspark_num_targets": target_layer_ids.len(),
            "dspark_markov_rank": markov_rank,
            "dspark_noise_token_id": noise_token_id,
            "dspark_enable_confidence": true,
            "dspark_confidence_with_markov": confidence_with_markov,
            "dspark_draft_vocab_size": draft_vocab_size,
            "dspark_hidden_size": hidden_size,
            "dspark_head_dim": head_dim,
            "dspark_num_hidden_layers": num_hidden_layers,
            "dspark_num_attention_heads": num_attention_heads,
            "dspark_num_key_value_heads": num_key_value_heads,
            "dspark_intermediate_size": intermediate_size,
            "dspark_vocab_size": vocab_size,
            "dspark_partial_rotary_factor": partial_rotary_factor,
            "dspark_rope_theta": rope_theta,
        },
    });
    let metadata_json = serde_json::to_string(&metadata).unwrap();

    // Load safetensors
    let st_paths = find_safetensors(input_dir);
    if st_paths.is_empty() {
        eprintln!(
            "qwen3-dspark-q8: no safetensors found in {}",
            input_dir.display()
        );
        std::process::exit(1);
    }
    let st_files: Vec<SafetensorsFile> = st_paths
        .iter()
        .map(|p| {
            eprintln!("Loading: {}", p.display());
            SafetensorsFile::open(p).unwrap()
        })
        .collect();

    let mut all_tensors: Vec<(&str, usize)> = Vec::new();
    for (fi, st) in st_files.iter().enumerate() {
        for name in st.tensor_names() {
            all_tensors.push((name, fi));
        }
    }
    all_tensors.sort_by_key(|(name, _)| name.to_string());
    eprintln!("qwen3-dspark-q8: {} tensors found", all_tensors.len());

    // Determine which 2D weights get Q8F16 (attn projections + MLP projections)
    let is_dspark_matmul_weight = |name: &str| -> bool {
        // Attn projections: q/k/v/o_proj
        let is_attn = name.contains("self_attn.")
            && (name.ends_with("q_proj.weight")
                || name.ends_with("k_proj.weight")
                || name.ends_with("v_proj.weight")
                || name.ends_with("o_proj.weight"));
        // MLP projections: gate/up/down_proj
        let is_mlp = name.contains("mlp.")
            && (name.ends_with("gate_proj.weight")
                || name.ends_with("up_proj.weight")
                || name.ends_with("down_proj.weight"));
        is_attn || is_mlp
    };

    let mut hfq_tensors: Vec<HfqTensor> = Vec::new();
    let mut total_params = 0u64;
    let mut q8_params = 0u64;
    let mut f16_params = 0u64;

    for (name, file_idx) in &all_tensors {
        let (meta, raw_data) = st_files[*file_idx].tensor_data(name).unwrap();
        let n_elements: usize = meta.shape.iter().product();
        total_params += n_elements as u64;

        // Map source tensor name → sidecar name
        let sidecar_name = if *name == "fc.weight" {
            "main_proj.weight".to_string()
        } else if *name == "hidden_norm.weight" {
            "main_norm.weight".to_string()
        } else {
            name.to_string()
        };

        let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();

        // Reduced-vocab maps: `d2t` (draft→target token id, I64) and `t2d`
        // (target→draft membership, BOOL). Store as F32 — token indices are
        // < 2^24 so exact; the DSpark loader casts d2t→u32, t2d→bool. The
        // float `to_f32` path can't read I64/BOOL.
        if *name == "d2t" || *name == "t2d" {
            let f32_data: Vec<f32> = if meta.dtype == "I64" {
                raw_data
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32)
                    .collect()
            } else if meta.dtype == "BOOL" || meta.dtype == "U8" {
                raw_data
                    .iter()
                    .map(|&b| if b != 0 { 1.0 } else { 0.0 })
                    .collect()
            } else {
                to_f32(raw_data, &meta.dtype)
            };
            let bytes: Vec<u8> = f32_data.iter().flat_map(|&v| v.to_le_bytes()).collect();
            eprintln!(
                "  {:>8}: {} {:?} ({} elems) [reduced-vocab map]",
                "F32", sidecar_name, meta.shape, n_elements
            );
            f16_params += n_elements as u64;
            hfq_tensors.push(HfqTensor {
                name: sidecar_name,
                quant_type: QuantType::F32,
                shape,
                group_size: 0,
                data: bytes,
                spilled_len: 0,
            });
            continue;
        }

        if is_dspark_matmul_weight(name) && n_elements >= 32 {
            // 2D matmul weight → Q8F16 (body layers, trained precision preserved)
            let f32_data = to_f32(raw_data, &meta.dtype);
            let q = quantize_q8f16(&f32_data);
            eprintln!(
                "  {:>8}: {} {:?} ({} elems, {:.1} KB → {:.1} KB)",
                "Q8_F16",
                sidecar_name,
                meta.shape,
                n_elements,
                raw_data.len() as f64 / 1024.0,
                q.len() as f64 / 1024.0
            );
            q8_params += n_elements as u64;
            hfq_tensors.push(HfqTensor {
                name: sidecar_name,
                quant_type: QuantType::Q8F16,
                shape,
                group_size: 32,
                data: q,
                spilled_len: 0,
            });
        } else {
            // Everything else → F16 (norms, embeds, main_proj, markov, confidence, lm_head)
            let f32_data = to_f32(raw_data, &meta.dtype);
            let f16_bytes: Vec<u8> = f32_data
                .iter()
                .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                .collect();
            eprintln!(
                "  {:>8}: {} {:?} ({} elems, {:.1} KB → {:.1} KB)",
                "F16",
                sidecar_name,
                meta.shape,
                n_elements,
                raw_data.len() as f64 / 1024.0,
                f16_bytes.len() as f64 / 1024.0
            );
            f16_params += n_elements as u64;
            hfq_tensors.push(HfqTensor {
                name: sidecar_name,
                quant_type: QuantType::F16,
                shape,
                group_size: 0,
                data: f16_bytes,
                spilled_len: 0,
            });
        }
    }

    eprintln!(
        "\n=== qwen3-dspark-q8 Summary ===\n\
         Total params:  {total_params}\n\
         Q8F16 params:  {q8_params} ({:.1}%)\n\
         F16 params:    {f16_params} ({:.1}%)\n\
         Tensors:       {}",
        100.0 * q8_params as f64 / total_params as f64,
        100.0 * f16_params as f64 / total_params as f64,
        hfq_tensors.len()
    );

    eprintln!("\nWriting: {}", output_path.display());
    write_hfq(output_path, 1u32, &metadata_json, &hfq_tensors, None).unwrap_or_else(|e| {
        eprintln!("qwen3-dspark-q8: write_hfq failed: {e}");
        std::process::exit(2);
    });

    let file_size = std::fs::metadata(output_path).unwrap().len();
    eprintln!("Done: {:.1} MB written", file_size as f64 / 1e6);
}

/// Copy pixel-budget + LFM2 processor contract keys from a processor JSON
/// value. Qwen-family processors put fields at the top level; LFM2/NaFlex
/// nests them under `image_processor`. First-seen wins so a top-level key
/// is not overwritten by a nested duplicate.
fn collect_vl_processor_fields(
    pcv: &serde_json::Value,
) -> serde_json::Map<String, serde_json::Value> {
    let mut budget = serde_json::Map::new();
    const BUDGET_KEYS: [&str; 12] = [
        "min_pixels",
        "max_pixels",
        "patch_size",
        "merge_size",
        "encoder_patch_size",
        "downsample_factor",
        "max_tiles",
        "max_image_tokens",
        "max_num_patches",
        "image_mean",
        "image_std",
        "resample",
    ];
    for scope in [Some(pcv), pcv.get("image_processor")]
        .into_iter()
        .flatten()
    {
        for key in BUDGET_KEYS {
            if let Some(v) = scope.get(key) {
                budget.entry(key.to_string()).or_insert(v.clone());
            }
        }
    }
    budget
}

/// Load VL processor fields from the input model dir.
///
/// Prefers Qwen-family `preprocessor_config.json` when present, then merges
/// any still-missing supported fields from LFM2/legacy `processor_config.json`.
/// First-seen key wins across files; neither file replaces the other wholesale.
fn load_vl_processor_budget(
    input_dir: &std::path::Path,
) -> serde_json::Map<String, serde_json::Value> {
    let mut budget = serde_json::Map::new();
    for name in ["preprocessor_config.json", "processor_config.json"] {
        let Ok(pc) = std::fs::read_to_string(input_dir.join(name)) else {
            continue;
        };
        let Ok(pcv) = serde_json::from_str::<serde_json::Value>(&pc) else {
            continue;
        };
        for (k, v) in collect_vl_processor_fields(&pcv) {
            budget.entry(k).or_insert(v);
        }
    }
    budget
}

/// Names claimed by the LFM2 dense MQ bulk branch.
///
/// Proj/FFN matrices stay on the bulk path for mq4-v1 / mq4v2.
/// `embed_tokens` is admitted only under MQ4G256V2 (`use_mq4v2`); mq4-v1
/// keeps the historical Q8 embed so the tensor stays loadable.
fn lfm2_dense_mq_name_matches(name: &str, use_mq4v2: bool) -> bool {
    if name.ends_with("embed_tokens.weight") {
        return use_mq4v2;
    }
    name.ends_with("_proj.weight")
        || name.ends_with(".w1.weight")
        || name.ends_with(".w2.weight")
        || name.ends_with(".w3.weight")
}

fn lfm3_mq4p_enabled(
    arch_id: u32,
    arch_str: &str,
    config: &serde_json::Value,
    use_mq4v2: bool,
    args: &QuantizeArgs,
    product_tier: Option<ProductTier>,
) -> bool {
    arch_id == 26
        && arch_str == "lfm3"
        && config["hidden_size"] == 2048
        && config["num_hidden_layers"] == 24
        && config["vocab_size"] == 128000
        && config["tie_word_embeddings"] == true
        && use_mq4v2
        && args.uniform
        && args.mq4v2_symmetric
        && !args.awq
        && args.imatrix.is_none()
        && args.hessian_dir.is_none()
        && product_tier.is_none()
        && args.fixed_tier.is_none()
        && !args.q8_router
        && !args.no_q8_conv1d
}

fn lfm3_mq4p_layout(tensors: &[HfqTensor]) -> bool {
    let mut counts = [0; 4];
    for t in tensors {
        let (slot, qt) = match (t.name.as_str(), t.shape.as_slice()) {
            ("model.embed_tokens.weight", [128000, 2048]) => (0, QuantType::Q8F16),
            (n, [2048, 1, 7]) if n.ends_with(".conv.conv.weight") => (1, QuantType::Q8F16),
            (n, [128 | 2048]) if n.ends_with("norm.weight") => (2, QuantType::F16),
            (n, [_, 2048 | 7680]) if n.ends_with(".weight") => (3, QuantType::MQ4G256V2),
            _ => return false,
        };
        if t.quant_type != qt {
            return false;
        }
        counts[slot] += 1;
    }
    counts == [1, 13, 119, 153]
}

fn try_handle_lfm2moe(
    is_lfm2moe: bool,
    use_mq4g256: bool,
    use_mq4v2: bool,
    name: &str,
    meta: &TensorMeta,
    raw_data: &[u8],
    fp8_scale_for: &HashMap<String, (usize, String)>,
    st_files: &[SafetensorsFile],
    hfq_tensors: &mut Vec<HfqTensor>,
    quantized_params: &mut u64,
    spill: &mut Option<TensorSpill>,
    file_idx: usize,
    n_elements: usize,
) -> bool {
    // ── LFM2.5 ingest (arch_id 11) ─────────────────────────────────────────
    // Routed experts (A1B only) → MQ4G256; expert_bias → F32; everything else
    // (conv in/out_proj, conv depthwise filter, attn q/k/v/out_proj + qk-norm,
    // dense w1/w2/w3, router gate, operator/ffn/embedding norms, tied embed/
    // lm_head) → Q8 (qt=3 Q8F16). Dense lfm2 (350M/1.2B) has no experts, so
    // every tensor takes the final Q8 path. The loader's load_f32 dequantizes
    // Q8 norms / conv-filter back to F32 on load.
    //
    // Vision-module tensors are DECLINED here: this handler claims every
    // lfm2moe-named tensor including a catch-all Q8 path, so tower/projector
    // weights must return unclaimed to reach the bottom-of-loop F16 fallback
    // (VL artifact contract — vision stays F16; see should_quantize()).
    if is_lfm2moe
        && (name.starts_with("model.vision_tower.")
            || name.starts_with("model.vision_adapter.")
            || name.starts_with("model.vision_projection.")
            || name.starts_with("model.multi_modal_projector.")
            || name.starts_with("model.visual."))
    {
        return false;
    }
    if is_lfm2moe {
        let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();
        if name.contains(".feed_forward.experts.")
            && (name.ends_with(".w1.weight")
                || name.ends_with(".w2.weight")
                || name.ends_with(".w3.weight"))
            && meta.shape.len() == 2
            && meta.shape[1] % 256 == 0
        {
            let f32_data = tensor_to_f32_with_optional_fp8_scale(
                name,
                raw_data,
                meta,
                &fp8_scale_for,
                &st_files,
            );
            let signs1 = gen_fwht_signs(42, 256);
            let signs2 = gen_fwht_signs(1042, 256);
            let q = quantize_mq4g256(&f32_data, &signs1, &signs2);
            eprintln!(
                "  {:>8}: {} {:?} ({:.1} KB → {:.1} KB)",
                "MQ4-LFM",
                name,
                meta.shape,
                raw_data.len() as f64 / 1024.0,
                q.len() as f64 / 1024.0
            );
            hfq_tensors.push(HfqTensor {
                name: name.to_string(),
                quant_type: QuantType::MQ4G256,
                shape,
                group_size: 256,
                data: q,
                spilled_len: 0,
            });
            *quantized_params += (meta.shape[0] * meta.shape[1]) as u64;
            st_files[file_idx].drop_tensor_pages(name);
            if let Some(s) = spill.as_mut() {
                spill_or_exit(hfq_tensors, s, 2 * 1024 * 1024 * 1024);
            }
            return true;
        }
        if name.ends_with(".feed_forward.expert_bias") {
            let f32_data = tensor_to_f32_with_optional_fp8_scale(
                name,
                raw_data,
                meta,
                &fp8_scale_for,
                &st_files,
            );
            let mut bytes = Vec::with_capacity(f32_data.len() * 4);
            for v in &f32_data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            eprintln!(
                "  {:>8}: {} {:?} (expert_bias F32)",
                "F32-LFM", name, meta.shape
            );
            hfq_tensors.push(HfqTensor {
                name: name.to_string(),
                quant_type: QuantType::F32,
                shape,
                group_size: 1,
                data: bytes,
                spilled_len: 0,
            });
            // The bias rides F32 (precision-sensitive router input), but it is
            // still a handled tensor: count it or the load-bearing
            // "param accounting does not close" check refuses the artifact
            // (caught live quantizing LFM2.5-24B-A2B: 38 MoE layers × 64
            // experts = 2432 dropped params).
            *quantized_params += n_elements as u64;
            st_files[file_idx].drop_tensor_pages(name);
            return true;
        }
        // Dense mq4 (--format mq4): route the big 2D proj/FFN weight matrices
        // (conv in/out_proj, attn q/k/v/out_proj, dense w1/w2/w3) → MQ4G256.
        // The loader's weight_gemv / weight_gemv_residual auto-FWHT-rotate
        // MQ4G256, so no forward change is needed. Keep the router gate, norms,
        // and the depthwise conv filter at Q8/F32 (small + precision-sensitive).
        // `embed_tokens` is MQ4G256V2-only: mq4-v1 must not emit an
        // unloadable embed (legacy formats stay on the Q8 tail). Default (no
        // mq4 format) keeps the full-precision Q8 bring-up recipe.
        if (use_mq4g256 || use_mq4v2)
            && meta.shape.len() == 2
            && meta.shape[1] % 256 == 0
            && lfm2_dense_mq_name_matches(name, use_mq4v2)
        {
            // Tied lm_head reuses embed_tokens, so routing embed through mq4v2
            // also covers the output head (lfm2_vl sets tie_word_embeddings=true).
            let f32_data = tensor_to_f32_with_optional_fp8_scale(
                name,
                raw_data,
                meta,
                &fp8_scale_for,
                &st_files,
            );
            let signs1 = gen_fwht_signs(42, 256);
            let signs2 = gen_fwht_signs(1042, 256);
            let (q, qt, label) = if use_mq4v2 {
                let m = meta.shape[0];
                let k = meta.shape[1];
                let qq = quantize_mq4g256v2_selected(&f32_data, m, k, &signs1, &signs2);
                (qq, QuantType::MQ4G256V2, "MQ4V2-LFM")
            } else {
                let qq = quantize_mq4g256(&f32_data, &signs1, &signs2);
                (qq, QuantType::MQ4G256, "MQ4-LFM")
            };
            eprintln!(
                "  {:>8}: {} {:?} ({:.1} KB → {:.1} KB)",
                label,
                name,
                meta.shape,
                raw_data.len() as f64 / 1024.0,
                q.len() as f64 / 1024.0
            );
            hfq_tensors.push(HfqTensor {
                name: name.to_string(),
                quant_type: qt,
                shape,
                group_size: 256,
                data: q,
                spilled_len: 0,
            });
            *quantized_params += (meta.shape[0] * meta.shape[1]) as u64;
            st_files[file_idx].drop_tensor_pages(name);
            if let Some(s) = spill.as_mut() {
                spill_or_exit(hfq_tensors, s, 2 * 1024 * 1024 * 1024);
            }
            return true;
        }

        // All remaining LFM2 tensors → Q8 (qt=3). quantize_q8f16 handles any
        // 1D/2D/3D shape elementwise (conv.conv.weight is [hidden,1,K]).
        let f32_data =
            tensor_to_f32_with_optional_fp8_scale(name, raw_data, meta, &fp8_scale_for, &st_files);
        let q = quantize_q8f16(&f32_data);
        eprintln!("  {:>8}: {} {:?} (Q8)", "Q8-LFM", name, meta.shape);
        hfq_tensors.push(HfqTensor {
            name: name.to_string(),
            quant_type: QuantType::Q8F16,
            shape,
            group_size: 32,
            data: q,
            spilled_len: 0,
        });
        *quantized_params += n_elements as u64;
        st_files[file_idx].drop_tensor_pages(name);
        return true;
    }

    false
}

enum BakeKeepResult {
    Pruned,
    Gathered { meta: TensorMeta, bytes: Vec<u8> },
}

fn handle_bake_keep_active(
    name: &str,
    file_idx: usize,
    meta: &TensorMeta,
    raw_data: &[u8],
    bake_keep_active: bool,
    reap_bake_plan: &Option<hipfire_reap::plan::ReapPlan>,
    reap_arch: reap_overlay::ReapArch,
    bake_rename: &mut HashMap<String, String>,
    st_files: &[SafetensorsFile],
) -> Option<BakeKeepResult> {
    if !bake_keep_active {
        return None;
    }
    let plan = reap_bake_plan.as_ref().unwrap();
    let keep = plan.keep.as_ref().unwrap();
    let layer = reap_overlay::bake_layer_of(name);
    if reap_overlay::expert_index_of(name, reap_arch).is_some() {
        let l = layer.unwrap_or_else(|| {
            eprintln!("reap bake: routed-expert tensor '{name}' has no parseable layer");
            std::process::exit(2);
        });
        if reap_arch == reap_overlay::ReapArch::Deepseek4 && l <= 2 {
            eprintln!(
                "reap bake: ds4 hash-layer (0-2) tid2eid remap not supported in bake;                  use the load-time keep-map for pruned ds4 hash layers"
            );
            std::process::exit(2);
        }
        if l >= keep.len() {
            eprintln!("reap bake: layer {l} for '{name}' out of keep-map range");
            std::process::exit(2);
        }
        match reap_overlay::bake_expert_rename(name, reap_arch, l, &keep[l]) {
            None => {
                st_files[file_idx].drop_tensor_pages(name);
                return Some(BakeKeepResult::Pruned);
            }
            Some(new_name) => {
                if &new_name != name {
                    bake_rename.insert(name.to_string(), new_name);
                }
            }
        }
    } else if let Some(l) = layer {
        let is_router_w = reap_overlay::is_reap_router_weight(name, reap_arch)
            && meta.shape.len() == 2
            && meta.shape[0] == plan.original_experts;
        let is_expert_bias = reap_overlay::is_reap_expert_bias(name, reap_arch)
            && meta.shape.len() == 1
            && meta.shape[0] == plan.original_experts;
        if is_router_w || is_expert_bias {
            if reap_arch == reap_overlay::ReapArch::Deepseek4 && l <= 2 {
                eprintln!(
                    "reap bake: ds4 hash-layer (0-2) router/tid2eid remap not supported                      in bake; use the load-time keep-map for pruned ds4 hash layers"
                );
                std::process::exit(2);
            }
            if l >= keep.len() {
                eprintln!("reap bake: layer {l} for router/bias '{name}' out of keep-map range");
                std::process::exit(2);
            }
            let keep_l = &keep[l];
            match hipfire_reap::gather::gather_rows(&meta.shape, raw_data, keep_l) {
                Ok((new_shape, gathered)) => {
                    let gathered_meta = TensorMeta {
                        dtype: meta.dtype.clone(),
                        shape: new_shape,
                        data_offsets: meta.data_offsets,
                    };
                    eprintln!(
                        "  {:>8}: {} {:?} → rows[{}] (kept {} of {})",
                        "GATHER",
                        name,
                        meta.shape,
                        keep_l.len(),
                        keep_l.len(),
                        plan.original_experts
                    );
                    return Some(BakeKeepResult::Gathered {
                        meta: gathered_meta,
                        bytes: gathered,
                    });
                }
                Err(e) => {
                    eprintln!("reap bake: router/bias gather '{name}': {e}");
                    std::process::exit(2);
                }
            }
        }
    }
    None
}

fn handle_f32_passthrough(
    ctx: &PerTensorCtx,
    meta: &TensorMeta,
    raw_data: &[u8],
    is_cohere2moe: bool,
    is_moe: bool,
    use_f32_passthrough: bool,
    fp8_scale_for: &HashMap<String, (usize, String)>,
    st_files: &[SafetensorsFile],
    hfq_tensors: &mut Vec<HfqTensor>,
    quantized_params: &mut u64,
    spill: &mut Option<TensorSpill>,
) -> bool {
    if !use_f32_passthrough || is_cohere2moe {
        return false;
    }
    if is_moe
        && ctx.name.contains("mlp.experts.")
        && (ctx.name.ends_with("gate_up_proj") || ctx.name.ends_with("down_proj"))
        && meta.shape.len() == 3
    {
        let n_exp = meta.shape[0];
        let inner_n: usize = meta.shape[1..].iter().product();
        let base_name = if ctx.name.ends_with("gate_up_proj") {
            "gate_up_proj"
        } else {
            "down_proj"
        };
        let parent = &ctx.name[..ctx.name.len() - base_name.len()];
        let inner_shape: Vec<u32> = meta.shape[1..].iter().map(|&d| d as u32).collect();
        let f32_all = tensor_to_f32_with_optional_fp8_scale(
            ctx.name,
            raw_data,
            meta,
            fp8_scale_for,
            st_files,
        );
        for x in 0..n_exp {
            let slice = &f32_all[x * inner_n..(x + 1) * inner_n];
            let bytes: Vec<u8> = slice.iter().flat_map(|&v| v.to_le_bytes()).collect();
            hfq_tensors.push(HfqTensor {
                name: format!("{parent}{x}.{base_name}.weight"),
                quant_type: QuantType::F32,
                shape: inner_shape.clone(),
                group_size: 0,
                data: bytes,
                spilled_len: 0,
            });
        }
        *quantized_params += ctx.n_elements as u64;
        eprintln!(
            "  {:>8}: {} {:?} -> {} per-expert F32 [oracle split]",
            "F32", ctx.name, meta.shape, n_exp
        );
        st_files[ctx.file_idx].drop_tensor_pages(ctx.name);
        if let Some(sp) = spill.as_mut() {
            spill_or_exit(hfq_tensors, sp, 2 * 1024 * 1024 * 1024);
        }
        return true;
    }
    let f32_data =
        tensor_to_f32_with_optional_fp8_scale(ctx.name, raw_data, meta, fp8_scale_for, st_files);
    let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();
    let bytes: Vec<u8> = f32_data.iter().flat_map(|&v| v.to_le_bytes()).collect();
    *quantized_params += ctx.n_elements as u64;
    eprintln!(
        "  {:>8}: {} {:?} ({} elements, {:.1} KB -> {:.1} KB) [F32 oracle passthrough]",
        "F32",
        ctx.name,
        meta.shape,
        ctx.n_elements,
        raw_data.len() as f64 / 1024.0,
        bytes.len() as f64 / 1024.0
    );
    hfq_tensors.push(HfqTensor {
        name: ctx.name.to_string(),
        quant_type: QuantType::F32,
        shape,
        group_size: 0,
        data: bytes,
        spilled_len: 0,
    });
    st_files[ctx.file_idx].drop_tensor_pages(ctx.name);
    if let Some(sp) = spill.as_mut() {
        spill_or_exit(hfq_tensors, sp, 2 * 1024 * 1024 * 1024);
    }
    true
}

fn handle_bf16_passthrough(
    ctx: &PerTensorCtx,
    meta: &TensorMeta,
    raw_data: &[u8],
    use_bf16: bool,
    arch_id: u32,
    is_vision: bool,
    is_moe: bool,
    fp8_scale_for: &HashMap<String, (usize, String)>,
    st_files: &[SafetensorsFile],
    hfq_tensors: &mut Vec<HfqTensor>,
    quantized_params: &mut u64,
    spill: &mut Option<TensorSpill>,
) -> bool {
    if !use_bf16 || !matches!(arch_id, 5 | 6) || is_vision {
        return false;
    }
    let bf16_bytes = if meta.dtype == "BF16" {
        raw_data.to_vec()
    } else {
        tensor_to_f32_with_optional_fp8_scale(ctx.name, raw_data, meta, fp8_scale_for, st_files)
            .iter()
            .flat_map(|&value| {
                let bits = value.to_bits();
                let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                ((rounded >> 16) as u16).to_le_bytes()
            })
            .collect()
    };

    if is_moe
        && ctx.name.contains("mlp.experts.")
        && (ctx.name.ends_with("gate_up_proj") || ctx.name.ends_with("down_proj"))
        && meta.shape.len() == 3
    {
        let n_exp = meta.shape[0];
        let inner_n: usize = meta.shape[1..].iter().product();
        let base_name = if ctx.name.ends_with("gate_up_proj") {
            "gate_up_proj"
        } else {
            "down_proj"
        };
        let parent = &ctx.name[..ctx.name.len() - base_name.len()];
        let inner_shape: Vec<u32> = meta.shape[1..].iter().map(|&d| d as u32).collect();
        for expert in 0..n_exp {
            let start = expert * inner_n * 2;
            let end = start + inner_n * 2;
            hfq_tensors.push(HfqTensor {
                name: format!("{parent}{expert}.{base_name}.weight"),
                quant_type: QuantType::BF16,
                shape: inner_shape.clone(),
                group_size: 0,
                data: bf16_bytes[start..end].to_vec(),
                spilled_len: 0,
            });
        }
        eprintln!(
            "  {:>8}: {} {:?} -> {} per-expert BF16 [source split]",
            "BF16", ctx.name, meta.shape, n_exp
        );
    } else {
        eprintln!(
            "  {:>8}: {} {:?} ({} elements, {:.1} KB) [source passthrough]",
            "BF16",
            ctx.name,
            meta.shape,
            ctx.n_elements,
            bf16_bytes.len() as f64 / 1024.0
        );
        hfq_tensors.push(HfqTensor {
            name: ctx.name.to_string(),
            quant_type: QuantType::BF16,
            shape: meta.shape.iter().map(|&s| s as u32).collect(),
            group_size: 0,
            data: bf16_bytes,
            spilled_len: 0,
        });
    }
    *quantized_params += ctx.n_elements as u64;
    st_files[ctx.file_idx].drop_tensor_pages(ctx.name);
    if let Some(sp) = spill.as_mut() {
        spill_or_exit(hfq_tensors, sp, 2 * 1024 * 1024 * 1024);
    }
    true
}

fn handle_cohere2moe(
    name: &str,
    meta: &TensorMeta,
    raw_data: &[u8],
    n_elements: usize,
    is_cohere2moe: bool,
    use_bf16: bool,
    use_f16: bool,
    use_mq6g256: bool,
    // Any MQ4 spelling (`mq4`, `mq4v2`, `mq4v1`, ...). The cohere2moe loader
    // only has MQ4G256 (qt=13) expert kernels, so every spelling encodes v1.
    use_mq4: bool,
    fp8_scale_for: &HashMap<String, (usize, String)>,
    st_files: &[SafetensorsFile],
    hfq_tensors: &mut Vec<HfqTensor>,
    quantized_params: &mut u64,
    spill: &mut Option<TensorSpill>,
    file_idx: usize,
) -> bool {
    if !is_cohere2moe {
        return false;
    }
    let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();
    if name.contains("norm") {
        let f32_data =
            tensor_to_f32_with_optional_fp8_scale(name, raw_data, meta, fp8_scale_for, st_files);
        let f16_bytes: Vec<u8> = f32_data
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect();
        eprintln!("  {:>8}: {} {:?} (norm F16)", "F16-COH", name, meta.shape);
        hfq_tensors.push(HfqTensor {
            name: name.to_string(),
            quant_type: QuantType::F16,
            shape,
            group_size: 0,
            data: f16_bytes,
            spilled_len: 0,
        });
        *quantized_params += n_elements as u64;
        st_files[file_idx].drop_tensor_pages(name);
        return true;
    }

    if name.ends_with("embed_tokens.weight") {
        let f32_data =
            tensor_to_f32_with_optional_fp8_scale(name, raw_data, meta, fp8_scale_for, st_files);
        let q = quantize_q8f16(&f32_data);
        eprintln!(
            "  {:>8}: {} {:?} (tied embed Q8)",
            "Q8-COH", name, meta.shape
        );
        hfq_tensors.push(HfqTensor {
            name: name.to_string(),
            quant_type: QuantType::Q8F16,
            shape,
            group_size: 32,
            data: q,
            spilled_len: 0,
        });
        *quantized_params += n_elements as u64;
        st_files[file_idx].drop_tensor_pages(name);
        return true;
    }

    if meta.shape.len() == 2 && meta.shape[1] % 256 == 0 {
        let is_expert = name.contains(".mlp.experts.");
        let is_router = name.ends_with(".mlp.gate.weight");
        if use_bf16 && !is_router && meta.dtype == "BF16" {
            eprintln!(
                "  {:>8}: {} {:?} (native bf16)",
                "BF16-COH", name, meta.shape
            );
            hfq_tensors.push(HfqTensor {
                name: name.to_string(),
                quant_type: QuantType::BF16,
                shape,
                group_size: 0,
                data: raw_data.to_vec(),
                spilled_len: 0,
            });
            *quantized_params += (meta.shape[0] * meta.shape[1]) as u64;
            st_files[file_idx].drop_tensor_pages(name);
            if let Some(s) = spill.as_mut() {
                spill_or_exit(hfq_tensors, s, 2 * 1024 * 1024 * 1024);
            }
            return true;
        }

        let dt = if is_router {
            QuantType::Q8F16
        } else if use_f16 {
            QuantType::F16
        } else if is_expert {
            if use_mq6g256 {
                QuantType::MQ6G256
            } else if use_mq4 {
                QuantType::MQ4G256
            } else {
                QuantType::Q8F16
            }
        } else {
            QuantType::Q8F16
        };
        let f32_data =
            tensor_to_f32_with_optional_fp8_scale(name, raw_data, meta, fp8_scale_for, st_files);
        let (data, gs, tag): (Vec<u8>, u32, &str) = match dt {
            QuantType::F16 => (
                f32_data
                    .iter()
                    .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                    .collect(),
                0,
                "F16-COH",
            ),
            QuantType::MQ6G256 => {
                let s1 = gen_fwht_signs(42, 256);
                let s2 = gen_fwht_signs(1042, 256);
                (quantize_mq6g256(&f32_data, &s1, &s2), 256, "MQ6-COH")
            }
            QuantType::MQ4G256 => {
                let s1 = gen_fwht_signs(42, 256);
                let s2 = gen_fwht_signs(1042, 256);
                (quantize_mq4g256(&f32_data, &s1, &s2), 256, "MQ4-COH")
            }
            _ => (quantize_q8f16(&f32_data), 32, "Q8-COH"),
        };
        eprintln!(
            "  {:>8}: {} {:?} ({:.1} KB -> {:.1} KB)",
            tag,
            name,
            meta.shape,
            raw_data.len() as f64 / 1024.0,
            data.len() as f64 / 1024.0
        );
        hfq_tensors.push(HfqTensor {
            name: name.to_string(),
            quant_type: dt,
            shape,
            group_size: gs,
            data,
            spilled_len: 0,
        });
        *quantized_params += (meta.shape[0] * meta.shape[1]) as u64;
        st_files[file_idx].drop_tensor_pages(name);
        if let Some(s) = spill.as_mut() {
            spill_or_exit(hfq_tensors, s, 2 * 1024 * 1024 * 1024);
        }
        return true;
    }

    let f32_data =
        tensor_to_f32_with_optional_fp8_scale(name, raw_data, meta, fp8_scale_for, st_files);
    let q = quantize_q8f16(&f32_data);
    eprintln!("  {:>8}: {} {:?} (Q8)", "Q8-COH", name, meta.shape);
    hfq_tensors.push(HfqTensor {
        name: name.to_string(),
        quant_type: QuantType::Q8F16,
        shape,
        group_size: 32,
        data: q,
        spilled_len: 0,
    });
    *quantized_params += n_elements as u64;
    st_files[file_idx].drop_tensor_pages(name);
    true
}

/// Does the stacked-3D routed-expert path apply to this tensor?
///
/// Single source of truth for the `handle_moe_expert_3d` precondition, used
/// both at the call site and as that function's own fail-closed guard.
///
/// The `shape.len() == 3` term is load-bearing and easy to lose. `d1d172e9c`
/// ("decompose quantize run(), byte-identical output") extracted the body into
/// a function and replaced `if is_moe_expert_3d { … }` with a bare block, so
/// the predicate was computed and discarded. The function then indexes
/// `shape[1..][1]` unconditionally and panics on any 2-D tensor whose name ends
/// in `experts.gate_up_proj` / `experts.down_proj`.
///
/// It stayed latent because models whose expert tensors are all stacked-3D
/// never present a 2-D tensor here. Ornith 1.5 does: its MTP module ships
/// experts UN-stacked, as 2-D `mtp.layers.0.mlp.experts.{N}.*` tensors.
fn moe_expert_3d_applies(is_moe: bool, is_gemma4: bool, name: &str, shape: &[usize]) -> bool {
    (is_moe || is_gemma4)
        && (name.ends_with("experts.gate_up_proj") || name.ends_with("experts.down_proj"))
        && shape.len() == 3
}

fn handle_moe_expert_3d(
    ctx: &PerTensorCtx,
    meta: &TensorMeta,
    raw_data: &[u8],
    _is_moe: bool,
    _is_gemma4: bool,
    kmap: &HashMap<String, QuantLevel>,
    mq3_tier_layers: &std::collections::HashSet<usize>,
    imatrix_gguf: &Option<gguf_input::GgufFile>,
    moe_tier_map: &Option<std::collections::HashMap<(usize, usize), QuantType>>,
    use_moe_graded: bool,
    moe_hot_frac: f64,
    hessian_dir: &Option<PathBuf>,
    use_gptq_e8: bool,
    use_mq6g256: bool,
    use_mq4g256: bool,
    // Routed experts are ~99% of an A3B MoE's tensors, so if this flag never
    // reach here, `--format mq4` silently yields a qt13 model with a handful of
    // qt44 tensors bolted on. See the default `supports_g256` arm below.
    use_mq4v2: bool,
    use_mq4v2_lloyd: bool,
    use_mq4_mq6exp: bool,
    use_mq4_mq2lloydexp: bool,
    use_mq4_mq2glexp: bool,
    use_mq4_mq2lloyd_native: bool,
    use_mq4_mq2lloyd_kmap: bool,
    use_mq4_mq2lloyd_imatrix: bool,
    use_mq4_mq3lloyd_kmap: bool,
    use_mq4_mqlloyd_tiered: bool,
    use_mq4_mqlloyd_antirez: bool,
    use_mq4_mqlloyd_antirez_gptq: bool,
    use_mq4_mq2lloyd_gptq_all: bool,
    use_mq5g256: bool,
    use_hfq6: bool,
    use_hfq4g256: bool,
    _use_hfq_mixed: bool,
    use_mfp4e8: bool,
    use_mfp4e8soa: bool,
    _use_mq3g256: bool,
    _use_mq2g256_lloyd: bool,
    _use_mq3g256_lloyd: bool,
    routed_gl: bool,
    // `--moe-expert-down mq4g128v2-symmetric`: stacked routed-expert
    // down_proj → symmetric qt53 (group 128). gate_up is untouched.
    moe_expert_down_sym: bool,
    imatrix_path: &Option<PathBuf>,
    bake_keep_active: bool,
    reap_bake_plan: &Option<hipfire_reap::plan::ReapPlan>,
    _reap_arch: reap_overlay::ReapArch,
    st_files: &[SafetensorsFile],
    _fp8_scale_for: &HashMap<String, (usize, String)>,
    hfq_tensors: &mut Vec<HfqTensor>,
    quantized_params: &mut u64,
    spill: &mut Option<TensorSpill>,
) -> bool {
    let name = ctx.name;
    let file_idx = ctx.file_idx;
    let _n_elements = ctx.n_elements;
    let arch_id = ctx.arch_id;
    let _is_vision = ctx.is_vision;

    // Guard: this handler is only valid for stacked 3D MoE expert tensors
    // ([n_experts, ..., ...] named *.experts.{gate_up,down}_proj). Anything
    // else (e.g. dense rank-2 tensors like lm_head on multimodal qwen3_5
    // checkpoints) must fall through to the standard quantization path.
    if meta.shape.len() < 3
        || !(name.ends_with("experts.gate_up_proj") || name.ends_with("experts.down_proj"))
    {
        return false;
    }

    let n_experts = meta.shape[0];
    let inner_n: usize = meta.shape[1..].iter().product();
    let elem_size = match meta.dtype.as_str() {
        "F32" => 4,
        "F16" | "BF16" => 2,
        other => panic!("unsupported expert tensor dtype: {other}"),
    };
    let inner_bytes = inner_n * elem_size;
    let inner_shape: Vec<u32> = meta.shape[1..].iter().map(|&s| s as u32).collect();
    let base_name = if name.ends_with("gate_up_proj") {
        "gate_up_proj"
    } else {
        "down_proj"
    };
    // Strip the trailing base; what remains is the parent path with `experts.` already on the end
    let parent = &name[..name.len() - base_name.len()];

    // Inner quantization for experts — respects --format flag.
    // MQ6 reduces quantization error that compounds across 48 MoE
    // layers × 9 expert contributions per layer at the cost of ~50%
    // more VRAM per expert. MQ4 is the default for VRAM efficiency.
    let signs1 = gen_fwht_signs(42, 256);
    let signs2 = gen_fwht_signs(1042, 256);
    let inner_k = inner_shape[1] as usize;
    let supports_g256 = inner_k % 256 == 0;
    // K-map: check the parent tensor name directly. The parent
    // (e.g. "...mlp.experts.gate_up_proj") contains "mlp.experts."
    // so kmap_resolve rule 4 matches it. The kmap HashMap was built
    // from all_tensors which has these parent names as keys.
    let kmap_promote = kmap.get(name) == Some(&QuantLevel::Promote6);
    // Phase 5 tiering decision needs the layer index for this parent.
    // Computed once here and reused by both expert_mq2lloyd_native
    // and expert_mq3lloyd_native below.
    let parent_layer: Option<usize> = {
        let marker = ".layers.";
        parent.rfind(marker).and_then(|i| {
            let rest = &parent[i + marker.len()..];
            rest.split('.').next().and_then(|s| s.parse().ok())
        })
    };
    let tiered_layer_is_mq3 = use_mq4_mqlloyd_tiered
        && !kmap_promote
        && parent_layer
            .map(|l| mq3_tier_layers.contains(&l))
            .unwrap_or(false);
    let tiered_layer_is_mq2 = use_mq4_mqlloyd_tiered
        && !kmap_promote
        && parent_layer
            .map(|l| !mq3_tier_layers.contains(&l))
            .unwrap_or(false);
    // Antirez-style: gate_up → MQ2, down → MQ3 (kmap-respecting).
    // Selects based on `base_name` ("gate_up_proj" vs "down_proj").
    let is_gate_up = base_name == "gate_up_proj";
    let antirez_mq3 =
        (use_mq4_mqlloyd_antirez || use_mq4_mqlloyd_antirez_gptq) && !kmap_promote && !is_gate_up;
    let antirez_mq2 =
        (use_mq4_mqlloyd_antirez || use_mq4_mqlloyd_antirez_gptq) && !kmap_promote && is_gate_up;
    // Lever 2: GPTQ-style sequential Lloyd specifically for the
    // gate_up MQ2 path. Sets a flag the inner quant dispatch will
    // honor (separate from the imatrix-only path).
    let use_gptq_for_gate_up = use_mq4_mqlloyd_antirez_gptq && antirez_mq2;
    // For the kmap-respecting MQ2-Lloyd variants, kmap_promote experts
    // get MQ6 instead of MQ2-Lloyd. Falls through to expert_mq6 below.
    let expert_mq6 = (use_mq6g256
        || use_mq4_mq6exp
        || (kmap_promote && use_mq4g256)
        // qt44/qt45 must promote too. Without these two terms `--format mq4`
        // (which sets use_mq4v2, NOT use_mq4g256) silently drops every K-map
        // Promote6 routed expert from 6-bit to 4-bit. Measured on Ornith 1.5
        // 35B-A3B: `--format mq4v1` emits 8,235 Mq6G256 tensors, `--format mq4`
        // emitted 43 — a loss of 8,192 expert tensors' worth of precision.
        //
        // #599's description states "K-map Promote6 now emits MQ6 for qt44/qt45
        // when K%256==0". That holds on the non-expert path; this arm is where
        // routed experts are decided, and it was never updated.
        || (kmap_promote && use_mq4v2)
        || (kmap_promote && use_mq4v2_lloyd && mq6v2_promote_supported(arch_id))
        || (kmap_promote && use_mq4_mq2lloyd_kmap)
        || (kmap_promote && use_mq4_mq2lloyd_imatrix)
        || (kmap_promote && use_mq4_mq2lloyd_gptq_all)
        || (kmap_promote && use_mq4_mq3lloyd_kmap))
        && supports_g256;
    // MQ5 routed experts: `--format mq5` ships ALL experts at MQ5
    // (mirrors expert_mq6's use_mq6g256 base-format case). The env-var
    // levers (HIPFIRE_MOE_EXPERTS_MQ5 / _DOWN_MQ5) below add the
    // gate_up-stays-MQ4 + down-only-MQ5 recipe via `down_mq5`.
    let expert_mq5 = use_mq5g256 && supports_g256;
    let expert_hfq6 = (use_hfq6 || (kmap_promote && use_hfq4g256)) && supports_g256;
    let expert_hfq4 = use_hfq4g256 && !kmap_promote && supports_g256;
    // HIPFIRE_MOE_DOWN_MQ6=1: promote ONLY the expert down_proj to MQ6
    // (gate_up stays MQ4) — the "mq6-down" precision lever, composable
    // with down-AWQ. Kept OUT of `expert_mq6` so `expert_awq_active` still
    // fires; the AWQ branch below switches its output format to MQ6.
    // HIPFIRE_MOE_EXPERTS_MQ6=1 promotes BOTH gate_up + down to MQ6 (the
    // experts-level "+P" / kmap-experts recipe, minus the gfx12-only dense
    // attn promotion). HIPFIRE_MOE_DOWN_MQ6=1 promotes only down. `down_mq6`
    // means "promote THIS expert tensor to MQ6" (gate_up or down).
    let experts_mq6_all = hipfire_config::developer_var("HIPFIRE_MOE_EXPERTS_MQ6")
        .ok()
        .as_deref()
        == Some("1");
    let down_mq6 = supports_g256
        && (experts_mq6_all
            || (hipfire_config::developer_var("HIPFIRE_MOE_DOWN_MQ6")
                .ok()
                .as_deref()
                == Some("1")
                && base_name == "down_proj"));
    // HIPFIRE_MOE_EXPERTS_MQ5=1 promotes BOTH gate_up + down to MQ5; the
    // experts-level 5-bit recipe (5.25 bpw, between MQ4 and MQ6).
    // HIPFIRE_MOE_DOWN_MQ5=1 promotes ONLY the expert down_proj to MQ5
    // (gate_up stays MQ4). Kept OUT of `expert_mq5` so `expert_awq_active`
    // still fires; the AWQ branch switches its output format to MQ5.
    let experts_mq5_all = hipfire_config::developer_var("HIPFIRE_MOE_EXPERTS_MQ5")
        .ok()
        .as_deref()
        == Some("1");
    let down_mq5 = supports_g256
        && (experts_mq5_all
            || (hipfire_config::developer_var("HIPFIRE_MOE_DOWN_MQ5")
                .ok()
                .as_deref()
                == Some("1")
                && base_name == "down_proj"));
    // mq4-mq2lloydexp round-trip probe: ALWAYS hits routed experts
    // (overrides any kmap promotion). The intent is to inject MQ2
    // noise specifically on the routed-expert tensors, so even
    // K-map "Promote6" experts get the MQ2-Lloyd round-trip here.
    let expert_mq2lloyd_roundtrip = use_mq4_mq2lloydexp && supports_g256;
    // GL twin — same "always hits routed experts" intent as above.
    let expert_mq2gl_roundtrip = use_mq4_mq2glexp && supports_g256;
    // Native MQ2-Lloyd: ship qt=19 bytes directly, no round-trip.
    // Requires runtime support for DType::MQ2G256Lloyd on experts.
    // For -native (no kmap respect): always MQ2-Lloyd on every expert.
    // For -kmap / -imatrix (kmap respect): only non-promoted experts
    // go MQ2-Lloyd; promoted ones hit `expert_mq6` above.
    // All-MQ2-GPTQ test: ALL routed experts at MQ2-Lloyd, both
    // gate_up and down. Respects kmap_promote (promoted layers
    // still get MQ6). Uses sequential-GPTQ Lloyd everywhere via
    // the `use_gptq_for_all_mq2` flag below.
    let all_mq2_gptq = use_mq4_mq2lloyd_gptq_all && !kmap_promote;
    let expert_mq2lloyd_native = (use_mq4_mq2lloyd_native
        || (use_mq4_mq2lloyd_kmap && !kmap_promote)
        || (use_mq4_mq2lloyd_imatrix && !kmap_promote)
        || tiered_layer_is_mq2
        || antirez_mq2
        || all_mq2_gptq)
        && supports_g256;
    // GPTQ assignment fires for both gate_up and down when in
    // all-MQ2-GPTQ mode (not just gate_up like the antirez split).
    let use_gptq_for_gate_up = use_gptq_for_gate_up || (all_mq2_gptq && imatrix_path.is_some());
    // MQ3-Lloyd asymmetric: non-promoted experts → qt=20 (3.5 bpw).
    // Promoted ones hit `expert_mq6` above (note: kmap_promote already
    // includes use_mq4_mq3lloyd_kmap via the expert_mq6 expression).
    //
    // Phase 5 tiered variant: also MQ3-Lloyd on hot non-promoted
    // layers (the ones in `mq3_tier_layers`, decided above by imatrix
    // .counts ranking).
    let expert_mq3lloyd_native =
        ((use_mq4_mq3lloyd_kmap && !kmap_promote) || tiered_layer_is_mq3 || antirez_mq3)
            && supports_g256;
    // Per-expert column-weights from the imatrix file, used only by
    // the imatrix variant. Built once per parent (cheap), then sliced
    // per expert inside the rayon loop. Falls back to None when the
    // imatrix tensor for this parent isn't found (e.g. a non-expert
    // tensor we accidentally route here, or a layer that wasn't in
    // the calibration set).
    let imatrix_lookup_name = format!("{}{}", parent, base_name);
    let imatrix_per_expert: Option<Vec<Vec<f32>>> = if (use_mq4_mq2lloyd_imatrix
        || use_mq4_mqlloyd_antirez
        || use_mq4_mqlloyd_antirez_gptq
        || use_mq4_mq2lloyd_gptq_all)
        && imatrix_gguf.is_some()
        && expert_mq2lloyd_native
    {
        imatrix_col_weights_for_parent(
            imatrix_gguf.as_ref().unwrap(),
            &imatrix_lookup_name,
            n_experts,
        )
    } else {
        None
    };
    if use_mq4_mq2lloyd_imatrix && expert_mq2lloyd_native && imatrix_per_expert.is_none() {
        eprintln!(
            "  imatrix: no entry for {} → falling back to uniform Lloyd",
            imatrix_lookup_name
        );
    }

    // ── SP4b bake prune (3D-stacked experts) ───────────────────────────
    // Qwen3.5-MoE (and any 3D-stacked MoE) ships routed experts as one
    // `[n_experts, ...]` tensor that this branch splits per-expert. Under
    // an active bake keep, emit ONLY kept slices, renumbered to compact
    // slots: `slots[slot] = orig_expert`. The slice offset + imatrix
    // lookup key off `orig`; the output name uses `slot`. No keep ⇒
    // identity (`slots[i] = (i, i)`), byte-identical to baseline.
    let bake_slots: Vec<(usize, usize)> = if bake_keep_active {
        let plan = reap_bake_plan.as_ref().unwrap();
        let keep = plan.keep.as_ref().unwrap();
        let l = parent_layer.unwrap_or_else(|| {
            eprintln!("reap bake: 3D-stacked expert tensor '{name}' has no parseable layer");
            std::process::exit(2);
        });
        if l >= keep.len() {
            eprintln!("reap bake: layer {l} for stacked experts '{name}' out of keep-map range");
            std::process::exit(2);
        }
        keep[l]
            .iter()
            .enumerate()
            .map(|(slot, &orig)| (slot, orig as usize))
            .collect()
    } else {
        (0..n_experts).map(|i| (i, i)).collect()
    };
    let n_out_experts = bake_slots.len();

    // ── Per-expert AWQ (Route A) ──────────────────────────────────────
    // When `--awq` is active with a GGUF imatrix, MQ4 experts get
    // activation-aware per-expert pre-scaling + a per-expert
    // `.awq_scale.weight` sidecar (length K). The runtime divides x by
    // the per-expert scale inside the indexed/grouped expert GEMM. Takes
    // priority over plain MQ4G256; the Lloyd branches above are mutually
    // exclusive (selected by their own flags), so AWQ only fires when
    // none of them claimed this expert.
    // HIPFIRE_AWQ_EXPERTS=down restricts expert AWQ to down_proj (the
    // sensitive residual-write projection + the free runtime kernel);
    // unset/=all does both gate_up and down (default).
    let awq_down_only = hipfire_config::developer_var("HIPFIRE_AWQ_EXPERTS")
        .ok()
        .as_deref()
        == Some("down");
    // HIPFIRE_AWQ_EXPERTS=none keeps DENSE AWQ (attn/lm_head) but emits
    // NO per-expert AWQ — the clean baseline for isolating the expert
    // contribution against an HIPFIRE_AWQ_EXPERTS=down treatment.
    let awq_experts_none = hipfire_config::developer_var("HIPFIRE_AWQ_EXPERTS")
        .ok()
        .as_deref()
        == Some("none");
    let expert_awq_active = AWQ_ALPHA.get().is_some()
                && !awq_experts_none
                && imatrix_gguf.is_some()
                && supports_g256
                && !(awq_down_only && base_name == "gate_up_proj")
                && !expert_mq3lloyd_native
                && !expert_mq2lloyd_native
                && !expert_mq2lloyd_roundtrip
                // GL twin of the line above. Without it, `--format mq4-mq2glexp
                // --awq --imatrix` takes the AWQ arm and the GL codec never runs,
                // so the probe silently measures AWQ-MQ4 instead of GL.
                && !expert_mq2gl_roundtrip
                && !expert_mq6
                && !expert_hfq6
                && !expert_hfq4;
    let awq_in_sum2_per_expert: Option<Vec<Vec<f32>>> = if expert_awq_active {
        imatrix_in_sum2_for_parent(
            imatrix_gguf.as_ref().unwrap(),
            &imatrix_lookup_name,
            n_experts,
        )
    } else {
        None
    };
    let awq_alpha_e = AWQ_ALPHA.get().copied().unwrap_or(0.5);
    let inner_m = inner_shape[0] as usize; // out features
    let inner_k_e = inner_shape[1] as usize; // in features (K, awq scale length)
    if expert_awq_active && awq_in_sum2_per_expert.is_none() {
        eprintln!(
            "  imatrix(awq): no entry for {} → plain MQ4G256 experts (no AWQ)",
            imatrix_lookup_name
        );
    }

    // ── Graded mixed-precision hot-set (HIPFIRE_MOE_GRADED) ───────────
    // Rank this parent's experts by imatrix routing count; the top
    // `moe_hot_frac` (DESC) get MQ6, the rest MQ2-Lloyd. Mirrors the
    // per-layer tier formula (n_hot = round(frac*n), sort DESC, take
    // top-n) but applied PER-PARENT over experts. Read-only; captured
    // by reference into the rayon closure below.
    // De-risk (Verify): the runtime wires the merged dtype-tag kernel
    // for the DOWN projection only — gate_up stays uniform MQ4. Grade
    // ONLY down_proj so the emitted file matches the wired decode path
    // (mixed MQ6/MQ2-Lloyd down, uniform MQ4 gate_up). Grading gate_up
    // would emit mixed bytes the single-dtype gate_up GEMV cannot read,
    // producing NaN logits.
    let graded_hot: Option<std::collections::HashSet<usize>> = if use_moe_graded
        && base_name == "down_proj"
    {
        let counts = imatrix_gguf
            .as_ref()
            .and_then(|g| imatrix_expert_counts_for_parent(g, &imatrix_lookup_name, n_experts));
        match counts {
            Some(c) => {
                let mut ranked: Vec<(usize, f32)> = c
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.is_finite())
                    .map(|(e, &v)| (e, v))
                    .collect();
                ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let n_hot = ((n_experts as f64) * moe_hot_frac).round() as usize;
                let n_hot = n_hot.min(ranked.len());
                let set: std::collections::HashSet<usize> =
                    ranked.iter().take(n_hot).map(|&(e, _)| e).collect();
                eprintln!(
                    "  Graded {}{}: {} hot (MQ6) / {} cold (MQ2-Lloyd) experts",
                    parent,
                    base_name,
                    set.len(),
                    n_experts - set.len()
                );
                Some(set)
            }
            None => {
                eprintln!(
                    "  Graded: no imatrix .counts for {} → ALL experts MQ2-Lloyd",
                    imatrix_lookup_name
                );
                Some(std::collections::HashSet::new())
            }
        }
    } else {
        None
    };

    // Parallelize across the expert slices via rayon. Each slice
    // dequant→FWHT→quant→pack is a CPU-bound, self-contained job.
    // The outer Rayon pool size is set in main() before this runs.
    use rayon::prelude::*;
    let dtype = meta.dtype.clone();
    let parent_owned = parent.to_string();
    let inner_shape_clone = inner_shape.clone();
    let base_owned = base_name.to_string();
    // GPTQ-E8: borrow the Hessian dir into the rayon closure. Each
    // expert reads its own per-(tensor,expert) 256-block file; missing
    // -> RTN fallback. None unless --format mfp4e8-gptq + --hessian-dir.
    let hessian_dir_ref: Option<&Path> = if use_gptq_e8 {
        hessian_dir.as_deref()
    } else {
        None
    };
    let new_pairs: Vec<(HfqTensor, Option<HfqTensor>)> = bake_slots
        .into_par_iter()
        .map(|(slot, x)| {
            let slice_off = x * inner_bytes;
            let slice = &raw_data[slice_off..slice_off + inner_bytes];
            let f32_slice = to_f32(slice, &dtype);
            // Per-expert AWQ override (Route A): when this expert has a
            // raw in_sum2 row, pre-scale W·s and remember s for the
            // sidecar. Falls through to the format branches otherwise.
            //
            // The exponent is always the caller's fixed `--awq-alpha`, never the
            // `--awq-a4-aware` per-tensor search. Under `--format mq4` / `mq4v2`
            // this arm writes MQ4G256V2 (qt44); MQ5G256 / MQ6G256 still apply
            // under HIPFIRE_MOE_{DOWN_,EXPERTS_}MQ5/6. `grouped_moe_site_tiers`
            // admits symmetric-verified qt44 experts with no AWQ condition, so a
            // `--mq4v2-symmetric --awq` MoE build can reach the
            // quantized-activation grouped prefill. Keep the fixed alpha anyway:
            // the search is noise around that exponent. Measurements:
            // https://github.com/warpfront/hipfire/pull/1065. The dense MQ4G256
            // arm in `handle_main_quant` keeps the fixed alpha for the same
            // reason. `expert_awq_active` requires supports_g256.
            let awq_scales: Option<Vec<f32>> = awq_in_sum2_per_expert
                .as_ref()
                .and_then(|t| t.get(x))
                .filter(|v| v.len() == inner_k_e)
                .map(|v| compute_awq_scales(v, awq_alpha_e));
            // The `awq_scale` sidecar tells the runtime to divide x by `s`, so it
            // may only ship for weights that were actually pre-scaled by `s`. The
            // arms ahead of the AWQ arm (symmetric qt53, HIPFIRE_MOE_TIER_MAP,
            // HIPFIRE_MOE_GRADED) encode UN-scaled weights even when
            // `awq_scales` is Some; only the AWQ arm sets this.
            let mut prescaled_by: Option<Vec<f32>> = None;
            let (quantized, qt, gs) = if moe_expert_down_sym && base_name == "down_proj" {
                // Validated recipe (uniform symmetric MQ4, no promotion / AWQ /
                // Lloyd / graded / tier-map) — the override is exclusive.
                (
                    encode_routed_expert_down_qt53(name, &f32_slice, inner_m, inner_k_e),
                    QuantType::MQ4G128V2,
                    128u32,
                )
            } else if let (Some(tm), Some(lay)) = (moe_tier_map.as_ref(), parent_layer) {
                // N-tier TIER_MAP dispatch: look up (layer, expert) -> QuantType.
                // Fires for BOTH gate_up and down (unlike graded_hot which is down-only).
                // Falls back to uniform MQ4 for unmapped (layer,expert) pairs.
                // Uses the outer-scope signs1/signs2 captured by the rayon closure.
                match tm.get(&(lay, x)).copied().unwrap_or(QuantType::MQ4G256) {
                    QuantType::MQ6G256 => (
                        quantize_mq6g256(&f32_slice, &signs1, &signs2),
                        QuantType::MQ6G256,
                        256u32,
                    ),
                    QuantType::MQ4G256 => (
                        quantize_mq4g256(&f32_slice, &signs1, &signs2),
                        QuantType::MQ4G256,
                        256u32,
                    ),
                    QuantType::MQ3G256Lloyd => (
                        quantize_mq3g256_lloyd(&f32_slice, &signs1, &signs2),
                        QuantType::MQ3G256Lloyd,
                        256u32,
                    ),
                    QuantType::MQ2G256Lloyd => (
                        quantize_mq2g256_lloyd(&f32_slice, &signs1, &signs2),
                        QuantType::MQ2G256Lloyd,
                        256u32,
                    ),
                    // GL = GLOBAL codebook: one codebook for the whole tensor
                    // (GL_CB2/GL_CB3, passed to the kernel as scalar args) plus a
                    // per-block fp16 scale, in a two-region SoA blob. Saves the
                    // 0.1875 bpw the per-block fp16 codebook costs — measured at
                    // +1.16% KLD and -0.08% decode, i.e. size for free.
                    //
                    // NOTE these take the 2D (m, k) form like the E8 encoders, NOT
                    // the flat form the Lloyd ones use — the SoA layout needs the
                    // row count to place the scale region.
                    QuantType::MQ2G256GL => (
                        quantize_mq2g256gl(&f32_slice, inner_m, inner_k_e, &signs1, &signs2),
                        QuantType::MQ2G256GL,
                        256u32,
                    ),
                    QuantType::MQ3G256GL => (
                        quantize_mq3g256gl(&f32_slice, inner_m, inner_k_e, &signs1, &signs2),
                        QuantType::MQ3G256GL,
                        256u32,
                    ),
                    // T3-3L-E8 experiment: mfp4-E8 mid tier (4.25 bpw,
                    // MQ6-class quality) in place of MQ4. group_size 32.
                    QuantType::MFP4G32E8 => (
                        quantize_mfp4g32_e8_2d(&f32_slice, inner_m, inner_k_e, &signs1, &signs2),
                        QuantType::MFP4G32E8,
                        32u32,
                    ),
                    // [NaN-CRITICAL] mfp3-E8 cold tier: 3-bit lattice, 13 B/blk, 3.25 bpw.
                    // Drop-in for MQ3G256Lloyd (tag 3 → tag 5 in the kernel tag table).
                    QuantType::MFP3G32E8 => {
                        // GPTQ/LDLQ when a Hessian is available (graded cold
                        // tier), else RTN. Same per-tensor key + fallback
                        // accounting as the uniform mfp3e8-gptq path.
                        // Use the RAW --hessian-dir (not the format-gated
                        // hessian_dir_ref): graded base --format is mq4, so
                        // the gptq-format flags are off, but a passed Hessian
                        // still means "GPTQ the E8 cold tier".
                        let q = if let Some(hdir) = hessian_dir.as_deref() {
                            let tname = format!("{parent_owned}{x}.{base_owned}.weight");
                            let hblk = load_hessian_blocks(hdir, &tname);
                            if hblk.is_empty() {
                                GPTQ_E8_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                GPTQ_E8_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            quantize_mfp3g32_e8_gptq_2d(
                                &f32_slice, inner_m, inner_k_e, &signs1, &signs2, &hblk,
                            )
                        } else {
                            quantize_mfp3g32_e8_2d(&f32_slice, inner_m, inner_k_e, &signs1, &signs2)
                        };
                        (q, QuantType::MFP3G32E8, 32u32)
                    }
                    // [NaN-CRITICAL] mfp2-E8 cold tier: 2-bit lattice, 9 B/blk, 2.25 bpw.
                    // Drop-in for MQ2G256Lloyd (tag 1 → tag 6 in the kernel tag table).
                    QuantType::MFP2G32E8 => {
                        // GPTQ/LDLQ when a Hessian is available (graded cold
                        // tier), else RTN. Raw --hessian-dir (see MFP3 arm).
                        let q = if let Some(hdir) = hessian_dir.as_deref() {
                            let tname = format!("{parent_owned}{x}.{base_owned}.weight");
                            let hblk = load_hessian_blocks(hdir, &tname);
                            if hblk.is_empty() {
                                GPTQ_E8_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                GPTQ_E8_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            quantize_mfp2g32_e8_gptq_2d(
                                &f32_slice, inner_m, inner_k_e, &signs1, &signs2, &hblk,
                            )
                        } else {
                            quantize_mfp2g32_e8_2d(&f32_slice, inner_m, inner_k_e, &signs1, &signs2)
                        };
                        (q, QuantType::MFP2G32E8, 32u32)
                    }
                    // Any other QuantType in the map → MQ4 safe fallback
                    _ => (
                        quantize_mq4g256(&f32_slice, &signs1, &signs2),
                        QuantType::MQ4G256,
                        256u32,
                    ),
                }
            } else if let Some(hot) = graded_hot.as_ref() {
                // Graded mixed precision: hot expert -> MQ6, cold ->
                // MQ2-Lloyd. Each expert's HfqTensor carries its own qt
                // so this single parent emits MIXED dtypes; the runtime
                // builds the per-expert dtype-tag table from gpu_dtype.
                if hot.contains(&x) {
                    (
                        quantize_mq6g256(&f32_slice, &signs1, &signs2),
                        QuantType::MQ6G256,
                        256u32,
                    )
                } else {
                    (
                        quantize_mq2g256_lloyd(&f32_slice, &signs1, &signs2),
                        QuantType::MQ2G256Lloyd,
                        256u32,
                    )
                }
            } else if let Some(scales) = awq_scales {
                let mut scaled = f32_slice.clone();
                awq_pre_scale_weights(&mut scaled, inner_m, inner_k_e, &scales);
                prescaled_by = Some(scales);
                if down_mq6 {
                    (
                        quantize_mq6g256(&scaled, &signs1, &signs2),
                        QuantType::MQ6G256,
                        256u32,
                    )
                } else if down_mq5 || expert_mq5 {
                    (
                        quantize_mq5g256(&scaled, &signs1, &signs2),
                        QuantType::MQ5G256,
                        256u32,
                    )
                } else if supports_g256 && use_mq4v2 {
                    // `--format mq4v2` must mean qt44 for routed experts with
                    // AWQ too. The plain V2 arm below is unreachable while
                    // `awq_scales` is set, so without this arm an AWQ MoE body
                    // silently falls to the qt13 encoder.
                    let q =
                        quantize_mq4g256v2_selected(&scaled, inner_m, inner_k_e, &signs1, &signs2);
                    (q, QuantType::MQ4G256V2, 256u32)
                } else {
                    (
                        quantize_mq4g256(&scaled, &signs1, &signs2),
                        QuantType::MQ4G256,
                        256u32,
                    )
                }
            } else if expert_mq3lloyd_native && routed_gl {
                // GL swap: same 3-bit allocation, global codebook instead of
                // a per-block fp16 one. 3.0625 vs 3.5 bpw.
                let q = quantize_mq3g256gl(&f32_slice, inner_m, inner_k_e, &signs1, &signs2);
                (q, QuantType::MQ3G256GL, 256u32)
            } else if expert_mq3lloyd_native {
                let q = quantize_mq3g256_lloyd(&f32_slice, &signs1, &signs2);
                (q, QuantType::MQ3G256Lloyd, 256u32)
            } else if expert_mq2lloyd_native && routed_gl {
                // GL swap: 2.0625 vs 2.25 bpw. NOTE the imatrix-weighted and
                // GPTQ arms below are DELIBERATELY not mirrored here — the
                // weighted fit is provably inert after the FWHT (every
                // R[i][j]^2 = 1/256, so a rotated diagonal importance vector
                // is constant), so plain Lloyd is the honest baseline and
                // there is nothing to lose by taking it.
                let q = quantize_mq2g256gl(&f32_slice, inner_m, inner_k_e, &signs1, &signs2);
                (q, QuantType::MQ2G256GL, 256u32)
            } else if expert_mq2lloyd_native {
                // Native MQ2-Lloyd: ship qt=19 bytes (72 B / 256 weights).
                // Selection order:
                //   1. GPTQ-Lloyd (sequential error feedback) — Lever 2
                //      path, requires imatrix.
                //   2. Imatrix-weighted Lloyd — standard Phase 3b path.
                //   3. Uniform Lloyd — fallback when no imatrix available.
                let q = match imatrix_per_expert.as_ref() {
                    Some(table)
                        if x < table.len() && !table[x].is_empty() && use_gptq_for_gate_up =>
                    {
                        quantize_mq2g256_lloyd_gptq(&f32_slice, &table[x], &signs1, &signs2)
                    }
                    Some(table) if x < table.len() && !table[x].is_empty() => {
                        quantize_mq2g256_lloyd_weighted(&f32_slice, &table[x], &signs1, &signs2)
                    }
                    _ => quantize_mq2g256_lloyd(&f32_slice, &signs1, &signs2),
                };
                (q, QuantType::MQ2G256Lloyd, 256u32)
            } else if expert_mq2lloyd_roundtrip {
                // MQ2-Lloyd → F32 → HFQ4 round-trip. The MQ2 step injects
                // the 2-bit Lloyd-codebook noise; the HFQ4 step re-packs
                // for runtime. Final on-disk format is HFQ4G256, no
                // engine changes required.
                let mq2_bytes = quantize_mq2g256_lloyd(&f32_slice, &signs1, &signs2);
                let dequant =
                    dequantize_mq2g256_lloyd_to_f32(&mq2_bytes, f32_slice.len(), &signs1, &signs2);
                let q = quantize_hfq4g256(&dequant);
                (q, QuantType::HFQ4G256, 256u32)
            } else if expert_mq2gl_roundtrip {
                // MQ2-GL → F32 → HFQ4 round-trip. Identical to the arm
                // above except the 2-bit step uses ONE tensor-global
                // codebook + per-block fp16 scale rather than a
                // per-block fitted codebook. Same HFQ4G256 output, so
                // the two arms differ ONLY in the injected codec noise.
                let dequant = mq2g256gl_roundtrip_f32(&f32_slice, &signs1, &signs2);
                let q = quantize_hfq4g256(&dequant);
                (q, QuantType::HFQ4G256, 256u32)
            } else if expert_mq5 || down_mq5 {
                let q = quantize_mq5g256(&f32_slice, &signs1, &signs2);
                (q, QuantType::MQ5G256, 256u32)
            } else if expert_mq6 || down_mq6 {
                if kmap_promote
                    && (use_mq4v2 || use_mq4v2_lloyd)
                    && mq6v2_promote_supported(arch_id)
                {
                    let q = quantize_mq6g256v2(&f32_slice, inner_m, inner_k_e, &signs1, &signs2);
                    (q, QuantType::MQ6G256V2, 256u32)
                } else {
                    let q = quantize_mq6g256(&f32_slice, &signs1, &signs2);
                    (q, QuantType::MQ6G256, 256u32)
                }
            } else if expert_hfq6 {
                let q = quantize_hfq6g256(&f32_slice);
                (q, QuantType::HFQ6G256, 256u32)
            } else if expert_hfq4 {
                let q = quantize_hfq4g256(&f32_slice);
                (q, QuantType::HFQ4G256, 256u32)
            } else if use_mfp4e8 && supports_g256 {
                let q = if let Some(hdir) = hessian_dir_ref {
                    let tname = format!("{parent_owned}{x}.{base_owned}.weight");
                    let hblk = load_hessian_blocks(hdir, &tname);
                    if hblk.is_empty() {
                        GPTQ_E8_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        GPTQ_E8_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    quantize_mfp4g32_e8_gptq_2d(
                        &f32_slice, inner_m, inner_k_e, &signs1, &signs2, &hblk,
                    )
                } else {
                    quantize_mfp4g32_e8_2d(&f32_slice, inner_m, inner_k_e, &signs1, &signs2)
                };
                (q, QuantType::MFP4G32E8, 32u32)
            } else if use_mfp4e8soa && supports_g256 {
                let q =
                    quantize_mfp4g32_e8_soa_2d(&f32_slice, inner_m, inner_k_e, &signs1, &signs2);
                (q, QuantType::MFP4G32E8SOA, 32u32)
            } else if supports_g256 && use_mq4v2 {
                // qt44 MQ4 v2 — two fp16 scale/zero pairs per 256-weight group.
                // This arm is what makes `--format mq4` mean qt44 for routed
                // experts. Without it the experts fall to the qt13 arm below,
                // and on an A3B MoE that is ~99% of the model by tensor count.
                let q =
                    quantize_mq4g256v2_selected(&f32_slice, inner_m, inner_k_e, &signs1, &signs2);
                (q, QuantType::MQ4G256V2, 256u32)
            } else if supports_g256 {
                let q = quantize_mq4g256(&f32_slice, &signs1, &signs2);
                (q, QuantType::MQ4G256, 256u32)
            } else {
                // Keep every HFQ4-G128 group within one matrix row. Gemma4's
                // routed-expert down_proj has K=704: flat packing joins the
                // last 64 values of one row to the first 64 of the next while
                // GPU kernels address rows independently, corrupting every
                // row after the first. The 2-D packer emits a padded tail
                // group and the kernels predicate those padding lanes.
                let q = quantize_hfq4g128_2d(&f32_slice, inner_m, inner_k_e);
                (q, QuantType::HFQ4G128, 128u32)
            };
            let weight = HfqTensor {
                name: format!("{parent_owned}{slot}.{base_owned}.weight"),
                quant_type: qt,
                shape: inner_shape_clone.clone(),
                group_size: gs,
                data: quantized,
                spilled_len: 0,
            };
            let sidecar = prescaled_by.map(|s| HfqTensor {
                name: format!("{parent_owned}{slot}.{base_owned}.awq_scale.weight"),
                quant_type: QuantType::F16,
                shape: vec![inner_k_e as u32],
                group_size: 0,
                data: awq_scales_to_f16_bytes(&s),
                spilled_len: 0,
            });
            (weight, sidecar)
        })
        .collect();
    // Flatten weight+sidecar pairs; each AWQ expert emits two tensors.
    let n_awq = new_pairs.iter().filter(|(_, s)| s.is_some()).count();
    let mut new_tensors: Vec<HfqTensor> = Vec::with_capacity(new_pairs.len() + n_awq);
    for (w, s) in new_pairs {
        new_tensors.push(w);
        if let Some(sc) = s {
            new_tensors.push(sc);
        }
    }
    *quantized_params += inner_n as u64 * n_out_experts as u64;
    // Single eprintln to summarize the whole expert sweep.
    let label = if moe_expert_down_sym && base_name == "down_proj" {
        "MQ4G128V2-sym"
    } else if moe_tier_map.is_some() && parent_layer.is_some() {
        "TierMap"
    } else if graded_hot.is_some() {
        "Graded(MQ6/MQ2L)"
    } else if expert_awq_active && awq_in_sum2_per_expert.is_some() {
        if down_mq6 {
            "MQ6G256+AWQ"
        } else if down_mq5 || expert_mq5 {
            "MQ5G256+AWQ"
        } else {
            "MQ4G256+AWQ"
        }
    } else if expert_mq3lloyd_native {
        "MQ3G256L"
    } else if expert_mq2lloyd_native {
        if imatrix_per_expert.is_some() {
            "MQ2L+imatrix"
        } else {
            "MQ2G256L"
        }
    } else if expert_mq2lloyd_roundtrip {
        "MQ2L→HFQ4"
    } else if expert_mq5 || down_mq5 {
        "MQ5G256"
    } else if expert_mq6 || down_mq6 {
        "MQ6G256"
    } else if expert_hfq6 {
        "HFQ6G256"
    } else if expert_hfq4 {
        "HFQ4G256"
    } else if use_mfp4e8 && supports_g256 {
        if use_gptq_e8 {
            "MFP4E8-GPTQ"
        } else {
            "MFP4G32E8"
        }
    } else if use_mfp4e8soa && supports_g256 {
        "MFP4G32E8SOA"
    } else if supports_g256 {
        "MQ4G256"
    } else {
        "HFQ4G128"
    };
    let bytes_per = new_tensors.first().map(|t| t.data.len()).unwrap_or(0);
    eprintln!(
        "  {label:>8}: {parent_owned}{{0..{n_out_experts}}}.{base_owned}.weight {:?} (×{n_out_experts} experts of {n_experts} || {:.1} KB/expert, parallel)",
        inner_shape,
        bytes_per as f64 / 1024.0
    );
    hfq_tensors.append(&mut new_tensors);
    // Drop source pages and spill quantized data after each expert batch.
    st_files[file_idx].drop_tensor_pages(name);
    if let Some(s) = spill.as_mut() {
        spill_or_exit(hfq_tensors, s, 2 * 1024 * 1024 * 1024); // 2 GB threshold
    }
    true
}

/// Vision-sidecar dtype policy: vision vectors (norm weights/biases,
/// projection biases) and the learned pos-embed table ride F32 (qt=2,
/// lossless widen from the BF16/F16 source); matrices stay on the F16
/// fallback below. Returns true when the tensor was emitted — the caller
/// must not fall through to F16.
///
/// Applies to every `--include-vision` build, full VL artifacts and
/// vision-only sidecars alike. The loader's `load_f32_*` arms consume qt=2
/// directly, so this is strictly more faithful than F16 truncation for
/// ~6 MB extra on the 222 Qwen3.8 tower vectors. Name-selected by
/// `vision_sidecar::vision_dtype`, not rank-selected: `pos_embed.weight`
/// is a 2-D table but loads through `load_f32_cpu`.
///
/// EmbeddingGemma-2 (arch 18) rides the same predicate chain: its towers are
/// emitted through this function too, so `eg2_sidecar_dtype` is consulted
/// first — it is the only one that knows the arch-18 spelling of the
/// positional table (3-D `position_embedding_table`) and that the audio
/// tower's clip bounds are 0-d scalars.
fn emit_vision_f32_vector(
    ctx: &PerTensorCtx,
    meta: &TensorMeta,
    raw_data: &[u8],
    state: &mut MainQuantState,
    fp8_scale_for: &HashMap<String, (usize, String)>,
    st_files: &[SafetensorsFile],
) -> bool {
    let dtype = eg2_sidecar_dtype(ctx.name, meta.shape.len())
        .or_else(|| vision_dtype(ctx.name, meta.shape.len()));
    if dtype != Some(VisionDtype::F32Vector) {
        return false;
    }
    let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();
    let f32_data =
        tensor_to_f32_with_optional_fp8_scale(ctx.name, raw_data, meta, fp8_scale_for, st_files);
    let bytes: Vec<u8> = f32_data.iter().flat_map(|&v| v.to_le_bytes()).collect();
    *state.quantized_params += ctx.n_elements as u64;
    eprintln!(
        "  {:>8}: {} {:?} ({} elements, {:.1} KB -> {:.1} KB) [F32 vision vector]",
        "F32",
        ctx.name,
        meta.shape,
        ctx.n_elements,
        raw_data.len() as f64 / 1024.0,
        bytes.len() as f64 / 1024.0
    );
    state.hfq_tensors.push(HfqTensor {
        name: ctx.name.to_string(),
        quant_type: QuantType::F32,
        shape,
        group_size: 0,
        data: bytes,
        spilled_len: 0,
    });
    if let Some(sp) = state.spill.as_mut() {
        spill_or_exit(state.hfq_tensors, sp, 2 * 1024 * 1024 * 1024);
    }
    true
}

fn handle_main_quant(
    ctx: &PerTensorCtx,
    meta: &TensorMeta,
    raw_data: &[u8],
    flags: &MainQuantFlags,
    outer: &MainQuantOuter,
    state: &mut MainQuantState,
    fp8_scale_for: &HashMap<String, (usize, String)>,
    st_files: &[SafetensorsFile],
) {
    let name = ctx.name;
    let n_elements = ctx.n_elements;
    let _is_vision = ctx.is_vision;
    let arch_id = ctx.arch_id;
    let _vision_quant = flags.vision_quant.as_str();
    let _is_gemma4_family = flags.is_gemma4_family;
    let _q8_conv1d_default = flags.q8_conv1d_default;
    // The qwen3.5 embedding encoder's sentence-transformers Dense head
    // (`linear.weight`, 128×hidden) must stay raw — the arch crate reads it
    // as f16 and refuses a compressed tier. Everything else quantizes as
    // usual; norms already fall out via should_quantize.
    let keep_dense_head = arch_id == 17 && name == "linear.weight";
    // EmbeddingGemma 2's `embedding_projection` is the final pooled-vector
    // head — kept raw like arch 17's Dense. (768×512 ≈ 0.4M params: no size
    // win worth a retrieval-quality cost.)
    let keep_eg2_head = arch_id == 18
        && name.ends_with("embedding_projection.weight")
        && !name.starts_with("embed_");
    if keep_eg2_head {
        // fall through to the raw path below unchanged
    }
    if !keep_dense_head && !keep_eg2_head && should_quantize(name) && n_elements >= 32 {
        let f32_data =
            tensor_to_f32_with_optional_fp8_scale(name, raw_data, meta, &fp8_scale_for, &st_files);
        *state.quantized_params += n_elements as u64;

        let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();

        {
            // ── K-map override ──────────────────────────────────────────────
            let kmap_level = outer.kmap.get(name).copied().unwrap_or(QuantLevel::Base);

            // AWQ sidecar scales for this tensor — populated only inside the
            // MQ4G256 arm when --awq is enabled and an imatrix entry exists
            // for this tensor's ggml-translated name. After the main tensor
            // push, we emit an `<name>.awq_scale` 1D F16 sidecar tensor so
            // the runtime can apply `x / s` before the rotation kernel at
            // inference time.
            let mut awq_sidecar_scales: Option<Vec<f32>> = None;
            let mut lloyd_sidecar_levels: Option<[f32; 16]> = None;

            let (quantized, qt, gs, label) = if moe_expert_down_mq4g128v2_symmetric()
                && is_routed_expert_down_2d(name, &meta.shape)
            {
                // Un-stacked routed-expert down_proj → symmetric qt53.
                let q =
                    encode_routed_expert_down_qt53(name, &f32_data, meta.shape[0], meta.shape[1]);
                (q, QuantType::MQ4G128V2, 128u32, "MQ4G128V2-sym")
            } else if flags.q8_conv1d_default
                && (is_conv1d_tensor(name)
                    || (arch_id == 26 && flags.use_mq4v2 && name.ends_with(".conv.conv.weight")))
            {
                // LFM3 consumes the seven taps as raw coefficients, not a rotated matrix.
                let q = quantize_q8f16(&f32_data);
                (q, QuantType::Q8F16, 32u32, "Q8_F16")
            } else if kmap_level == QuantLevel::Q8 {
                // K-map says Q8 (embed, lm_head, router)
                let q = quantize_q8f16(&f32_data);
                (q, QuantType::Q8F16, 32u32, "Q8_F16")
            } else if kmap_level == QuantLevel::F16 {
                // K-map says F16 (should not normally reach here — should_quantize filters first)
                let f16_bytes: Vec<u8> = f32_data
                    .iter()
                    .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                    .collect();
                (f16_bytes, QuantType::F16, 0u32, "F16")
            } else if kmap_level == QuantLevel::Promote6 {
                // K-map says promote to 6-bit
                let k_dim = if meta.shape.len() == 2 {
                    meta.shape[1]
                } else {
                    n_elements
                };
                if (flags.use_mq4g256
                    || flags.use_mq4v2
                    || flags.use_mq4v2_lloyd
                    || flags.use_mq4_mq6exp
                    || flags.use_mq4_mq2lloydexp
                    || flags.use_mq4_mq2glexp
                    || flags.use_mq4_mq2lloyd_native
                    || flags.use_mq4_mq2lloyd_kmap
                    || flags.use_mq4_mq2lloyd_imatrix
                    || flags.use_mq4_mq3lloyd_kmap
                    || flags.use_mq4_mqlloyd_tiered
                    || flags.use_mq4_mqlloyd_antirez
                    || flags.use_mq4_mqlloyd_antirez_gptq
                    || flags.use_mq4_mq2lloyd_gptq_all
                    || flags.use_mq3g256
                    || flags.use_mq2g256_lloyd
                    || flags.use_mq2g256_lloyd_anchored
                    || flags.use_mq3g256_lloyd)
                    && k_dim % 256 == 0
                {
                    let signs1 = gen_fwht_signs(42, 256);
                    let signs2 = gen_fwht_signs(1042, 256);
                    if (flags.use_mq4v2 || flags.use_mq4v2_lloyd)
                        && mq6v2_promote_supported(arch_id)
                    {
                        let m = n_elements / k_dim;
                        let q = quantize_mq6g256v2(&f32_data, m, k_dim, &signs1, &signs2);
                        (q, QuantType::MQ6G256V2, 256u32, "MQ6G256V2")
                    } else {
                        let q = quantize_mq6g256(&f32_data, &signs1, &signs2);
                        (q, QuantType::MQ6G256, 256u32, "MQ6G256")
                    }
                } else if flags.use_hfq4g256 && k_dim % 256 == 0 {
                    let q = quantize_hfq6g256(&f32_data);
                    (q, QuantType::HFQ6G256, 256u32, "HFQ6G256")
                } else if flags.use_mq6g256 && k_dim % 256 == 0 {
                    // Already 6-bit MQ — no-op promotion
                    let signs1 = gen_fwht_signs(42, 256);
                    let signs2 = gen_fwht_signs(1042, 256);
                    let q = quantize_mq6g256(&f32_data, &signs1, &signs2);
                    (q, QuantType::MQ6G256, 256u32, "MQ6G256")
                } else if flags.use_hfq6 && k_dim % 256 == 0 {
                    // Already 6-bit HFQ — no-op promotion
                    let q = quantize_hfq6g256(&f32_data);
                    (q, QuantType::HFQ6G256, 256u32, "HFQ6G256")
                } else {
                    // Non-256-aligned fallback: Q8
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                }
            } else {
                // QuantLevel::Base — product-tier lift takes precedence over base format.
                // XT: embed only, Base: +lm_head, Pro: +ssm_out. Embed/conv1d are already
                // handled above via is_embed / q8_conv1d_default, but tier also declares them.
                // Fixed-tier per-class dtype overrides (e.g. lm_head:mq6v2) route through real encoder.
                // Lifted tensors have AWQ sidecars removed.
                // Choose quant format per tensor
                let this_q8 = if flags.use_q4k_all {
                    false // everything Q4_K
                } else if flags.use_q4k_q8embed {
                    name.contains("embed") || name.contains("lm_head") // only embed/output Q8
                } else if flags.use_mixed || flags.use_fast {
                    is_q8_tensor(name)
                } else {
                    flags.use_q8
                };
                let this_q4as8 = flags.use_fast && !this_q8; // FFN tensors in q8-fast mode
                let this_q4k = flags.use_q4k_all || flags.use_q4k_q8embed || flags.use_mixed;

                // Embeddings stored as Q8 in HFQ4 mode — Q4 is too lossy for
                // large-dim models (9B: dim=4096, values ~0.016, Q4 step ~0.007)
                let is_embed = name.contains("embed_tokens");

                let tier_lift = flags
                    .product_tier
                    .is_some_and(|t| q8_class_of(name).is_some_and(|cls| t.lifts(cls)))
                    || crate::model_filter::fixed_tier_override_applies(name);
                if tier_lift {
                    awq_sidecar_scales = None;
                    if let Some(dt) = fixed_tier_dtype_for(name) {
                        let m = meta.shape[0];
                        let k = meta.shape[1];
                        if k % 256 != 0
                            && matches!(dt, "mq2v2" | "mq3v2" | "mq4v2" | "mq5v2" | "mq6v2")
                        {
                            eprintln!(
                                "error: fixed-tier dtype {dt} requires K%256==0 for {name} (K={k})"
                            );
                            std::process::exit(2);
                        }
                        let s1 = gen_fwht_signs(42, 256);
                        let s2 = gen_fwht_signs(1042, 256);
                        match dt {
                            "mq6v2" => {
                                let q = quantize_mq6g256v2(&f32_data, m, k, &s1, &s2);
                                (q, QuantType::MQ6G256V2, 256u32, "MQ6G256V2")
                            }
                            "mq5v2" => {
                                let q = quantize_mq5g256v2(&f32_data, m, k, &s1, &s2);
                                (q, QuantType::MQ5G256V2, 256u32, "MQ5G256V2")
                            }
                            "mq4v2" => {
                                let q = quantize_mq4g256v2_selected(&f32_data, m, k, &s1, &s2);
                                (q, QuantType::MQ4G256V2, 256u32, "MQ4G256V2")
                            }
                            "mq3v2" => {
                                let q = quantize_mq3g256v2_selected(&f32_data, m, k, &s1, &s2);
                                (q, QuantType::MQ3G256V2, 256u32, "MQ3G256V2")
                            }
                            "mq2v2" => {
                                let q = quantize_mq2g256v2(&f32_data, m, k, &s1, &s2);
                                (q, QuantType::MQ2G256V2, 256u32, "MQ2G256V2")
                            }
                            "mq4" => {
                                let q = quantize_mq4g256(&f32_data, &s1, &s2);
                                (q, QuantType::MQ4G256, 256u32, "MQ4G256")
                            }
                            "mq3l" => {
                                let q = quantize_mq3g256_lloyd(&f32_data, &s1, &s2);
                                (q, QuantType::MQ3G256Lloyd, 256u32, "MQ3G256Lloyd")
                            }
                            "mfp4e8" => {
                                let q = quantize_mfp4g32_e8_2d(&f32_data, m, k, &s1, &s2);
                                (q, QuantType::MFP4G32E8, 32u32, "MFP4G32E8")
                            }
                            "mfp4e8soa" => {
                                let q = quantize_mfp4g32_e8_soa_2d(&f32_data, m, k, &s1, &s2);
                                (q, QuantType::MFP4G32E8SOA, 32u32, "MFP4G32E8SOA")
                            }
                            "q8" => {
                                let q = quantize_q8f16(&f32_data);
                                (q, QuantType::Q8F16, 32u32, "Q8_F16")
                            }
                            _ => {
                                let q = quantize_mq4g256(&f32_data, &s1, &s2);
                                (q, QuantType::MQ4G256, 256u32, "MQ4G256")
                            }
                        }
                    } else {
                        let q = quantize_q8f16(&f32_data);
                        (q, QuantType::Q8F16, 32u32, "Q8_F16")
                    }
                } else if flags.use_hfq_mixed {
                    // hfq-mixed: Q8 for attention, HFQ4 for FFN (fits 9B in 8GB VRAM)
                    let is_ffn = name.contains("mlp.") || name.contains("ffn");
                    if !is_ffn {
                        let q = quantize_q8f16(&f32_data);
                        (q, QuantType::Q8F16, 32u32, "Q8_F16")
                    } else {
                        let k_dim = if meta.shape.len() == 2 {
                            meta.shape[1]
                        } else {
                            n_elements
                        };
                        if k_dim % 256 == 0 {
                            let q = quantize_hfq4g256(&f32_data);
                            (q, QuantType::HFQ4G256, 256u32, "HFQ4G256")
                        } else {
                            let q = if meta.shape.len() == 2 {
                                let m = meta.shape[0];
                                let k = meta.shape[1];
                                quantize_hfq4g128_2d(&f32_data, m, k)
                            } else {
                                quantize_hfq4g128(&f32_data)
                            };
                            (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                        }
                    }
                } else if flags.use_hfq6 {
                    // HFQ6-G256: all weights 6-bit, embeddings Q8
                    if is_embed {
                        let q = quantize_q8f16(&f32_data);
                        (q, QuantType::Q8F16, 32u32, "Q8_F16")
                    } else {
                        let q = quantize_hfq6g256(&f32_data);
                        (q, QuantType::HFQ6G256, 256u32, "HFQ6G256")
                    }
                } else if flags.use_mq8g256 && is_embed {
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                } else if flags.use_mq8g256 {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        let q = quantize_mq8g256(&f32_data, &signs1, &signs2);
                        (q, QuantType::MQ8G256, 256u32, "MQ8G256")
                    } else {
                        // Fallback to Q8 for non-256-aligned
                        let q = quantize_q8f16(&f32_data);
                        (q, QuantType::Q8F16, 32u32, "Q8_F16")
                    }
                } else if flags.q8_router && is_q8_tensor(name) {
                    // Fixed tier (attention / lm_head / embed / router) held above
                    // --format. Default Q8F16; `HIPFIRE_FIXED_TIER=<class>:<dtype>`
                    // overrides per class — the bit-allocation lever.
                    //
                    // Why this matters: the fixed tier is 66% of per-token decode
                    // bytes on a3b, and dropping the WHOLE tier Q8 -> MQ4 measured
                    // +35.2% KLD (0.1742 -> 0.2356) for 1.75x speed. MFP4G32E8SOA
                    // is the interesting middle: ~same bytes as MQ4 (4.3 vs 4.25
                    // bpw) but E8 lattice VQ instead of scalar affine, and it is
                    // already dispatchable for lm_head (plain GEMV, gemv_table.rs
                    // registers it Plain + Prerotated). NOTE it is NOT a whole-tier
                    // replacement: FusedQkvza's E8 arm is gfx1151-decode-only and
                    // there is no E8 residual GEMV for o_proj.
                    match fixed_tier_dtype_for(name) {
                        Some(dt) => {
                            let s1 = gen_fwht_signs(42, 256);
                            let s2 = gen_fwht_signs(1042, 256);
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            if k % 256 != 0
                                && matches!(dt, "mq2v2" | "mq3v2" | "mq4v2" | "mq5v2" | "mq6v2")
                            {
                                eprintln!(
                                    "error: fixed-tier dtype {dt} requires K%256==0 for {name} (K={k})"
                                );
                                std::process::exit(2);
                            }
                            match dt {
                                "mfp4e8soa" => {
                                    let q = quantize_mfp4g32_e8_soa_2d(&f32_data, m, k, &s1, &s2);
                                    (q, QuantType::MFP4G32E8SOA, 32u32, "MFP4G32E8SOA")
                                }
                                "mfp4e8" => {
                                    let q = quantize_mfp4g32_e8_2d(&f32_data, m, k, &s1, &s2);
                                    (q, QuantType::MFP4G32E8, 32u32, "MFP4G32E8")
                                }
                                "mq3l" => {
                                    let q = quantize_mq3g256_lloyd(&f32_data, &s1, &s2);
                                    (q, QuantType::MQ3G256Lloyd, 256u32, "MQ3G256L")
                                }
                                "mq6v2" => {
                                    let q = quantize_mq6g256v2(&f32_data, m, k, &s1, &s2);
                                    (q, QuantType::MQ6G256V2, 256u32, "MQ6G256V2")
                                }
                                "mq5v2" => {
                                    let q = quantize_mq5g256v2(&f32_data, m, k, &s1, &s2);
                                    (q, QuantType::MQ5G256V2, 256u32, "MQ5G256V2")
                                }
                                "mq4v2" => {
                                    let q = quantize_mq4g256v2_selected(&f32_data, m, k, &s1, &s2);
                                    (q, QuantType::MQ4G256V2, 256u32, "MQ4G256V2")
                                }
                                "mq3v2" => {
                                    let q = quantize_mq3g256v2_selected(&f32_data, m, k, &s1, &s2);
                                    (q, QuantType::MQ3G256V2, 256u32, "MQ3G256V2")
                                }
                                "mq2v2" => {
                                    let q = quantize_mq2g256v2(&f32_data, m, k, &s1, &s2);
                                    (q, QuantType::MQ2G256V2, 256u32, "MQ2G256V2")
                                }
                                "q8" => {
                                    let q = quantize_q8f16(&f32_data);
                                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                                }
                                _ => {
                                    let q = quantize_mq4g256(&f32_data, &s1, &s2);
                                    (q, QuantType::MQ4G256, 256u32, "MQ4G256")
                                }
                            }
                        }
                        None => {
                            let q = quantize_q8f16(&f32_data);
                            (q, QuantType::Q8F16, 32u32, "Q8_F16")
                        }
                    }
                } else if (flags.use_mq4g256
                    || flags.use_mq4v2
                    || flags.use_mq4v2_lloyd
                    || flags.use_mq4_mq6exp
                    || flags.use_mq4_mq2lloydexp
                    || flags.use_mq4_mq2glexp
                    || flags.use_mq4_mq2lloyd_native
                    || flags.use_mq4_mq2lloyd_kmap
                    || flags.use_mq4_mq2lloyd_imatrix
                    || flags.use_mq4_mq3lloyd_kmap
                    || flags.use_mq4_mqlloyd_tiered
                    || flags.use_mq4_mqlloyd_antirez
                    || flags.use_mq4_mqlloyd_antirez_gptq
                    || flags.use_mq4_mq2lloyd_gptq_all)
                    && is_embed
                {
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                } else if flags.use_mq4g256
                    || flags.use_mq4_mq6exp
                    || flags.use_mq4_mq2lloydexp
                    || flags.use_mq4_mq2glexp
                    || flags.use_mq4_mq2lloyd_native
                    || flags.use_mq4_mq2lloyd_kmap
                    || flags.use_mq4_mq2lloyd_imatrix
                    || flags.use_mq4_mq3lloyd_kmap
                    || flags.use_mq4_mqlloyd_tiered
                    || flags.use_mq4_mqlloyd_antirez
                    || flags.use_mq4_mqlloyd_antirez_gptq
                    || flags.use_mq4_mq2lloyd_gptq_all
                {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        // Phase A Stage A — AWQ pre-scaling, when --awq is enabled
                        // AND we have imatrix data for this tensor AND the tensor
                        // is on the AWQ whitelist (see `awq_eligible`). Mutates a
                        // local copy of the weights so the original f32_data
                        // returned by to_f32() is left intact for downstream
                        // consumers (we don't currently have any here, but this
                        // is hygienic).
                        //
                        // The `awq_eligible(name)` guard is critical: pre-scaling
                        // weights whose runtime path lacks the inverse divide
                        // produces `(W·s)·x ≠ W·x` and catastrophically corrupts
                        // logits (KLD 0.67 → 13.5 measured on 0.8B Qwen3.5 before
                        // this guard landed). See `docs/plans/awq_fix_claude.md`.
                        let q = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                debug_assert_eq!(
                                    im_weights.len(),
                                    k_dim,
                                    "imatrix length ({}) != K dim ({}) for {}",
                                    im_weights.len(),
                                    k_dim,
                                    name
                                );
                                let scales = compute_awq_scales(im_weights, alpha);
                                // Stash for sidecar emission after the main tensor push.
                                awq_sidecar_scales = Some(scales.clone());
                                let m_dim = meta.shape[0];
                                // Copy weights so we don't mutate to_f32's buffer
                                // (might be shared/borrowed depending on dtype path).
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                quantize_mq4g256(&scaled, &signs1, &signs2)
                            } else {
                                // Runtime path for this weight has no AWQ inverse
                                // (rotate_x_mq for o_proj/out_proj/wo, or
                                // fused_silu_mul_rotate_mq for down_proj/w_down).
                                // Skip AWQ for this tensor — emit plain MQ4 and
                                // no sidecar.
                                quantize_mq4g256(&f32_data, &signs1, &signs2)
                            }
                        } else {
                            quantize_mq4g256(&f32_data, &signs1, &signs2)
                        };
                        (q, QuantType::MQ4G256, 256u32, "MQ4G256")
                    } else {
                        // Fallback to standard HFQ4-G128 for non-256-aligned
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    }
                } else if flags.use_mq4v2 {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    // For non-2-D tensors the encoder only needs the flat group
                    // count: m*k must equal the element count. shape[0] can be a
                    // middle dimension (e.g. [1024,1,4]) and would overstate m.
                    let m_dim = if meta.shape.len() == 2 {
                        meta.shape[0]
                    } else {
                        1
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        let q = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                let selected = compute_awq_scales_for_weight(
                                    name, im_weights, alpha, &f32_data, m_dim, k_dim, &signs1,
                                    &signs2,
                                );
                                if selected.relative_output_mse.is_finite() {
                                    eprintln!(
                                        "    AWQ A4: {} alpha={:.2} relative_output_mse={:.8e}",
                                        name, selected.alpha, selected.relative_output_mse
                                    );
                                }
                                let scales = selected.scales;
                                awq_sidecar_scales = Some(scales.clone());
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                quantize_mq4g256v2_selected(&scaled, m_dim, k_dim, &signs1, &signs2)
                            } else {
                                let k = k_dim;
                                quantize_mq4g256v2_selected(&f32_data, m_dim, k, &signs1, &signs2)
                            }
                        } else {
                            let k = k_dim;
                            quantize_mq4g256v2_selected(&f32_data, m_dim, k, &signs1, &signs2)
                        };
                        (q, QuantType::MQ4G256V2, 256u32, "MQ4G256V2")
                    } else {
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    }
                } else if flags.use_mq4v2_lloyd {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        let m_dim = meta.shape[0];
                        let r = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                let scales = compute_awq_scales(im_weights, alpha);
                                awq_sidecar_scales = Some(scales.clone());
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                quantize_mq4g256v2_lloyd(&scaled, m_dim, k_dim, &signs1, &signs2)
                            } else {
                                quantize_mq4g256v2_lloyd(&f32_data, m_dim, k_dim, &signs1, &signs2)
                            }
                        } else {
                            quantize_mq4g256v2_lloyd(&f32_data, m_dim, k_dim, &signs1, &signs2)
                        };
                        lloyd_v2_stats_record(name, &r);
                        lloyd_sidecar_levels = Some(r.levels);
                        (r.data, QuantType::MQ4G256V2L, 256u32, "MQ4G256V2L")
                    } else {
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    }
                } else if flags.use_hfp4 && is_embed {
                    // accuracy-sensitive, FP4 codes too lossy for vocab-sized tables).
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                } else if flags.use_hfp4 {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 32 == 0 && meta.shape.len() == 2 {
                        let m = meta.shape[0];
                        let q = quantize_hfp4g32_2d(&f32_data, m, k_dim);
                        (q, QuantType::HFP4G32, 32u32, "HFP4G32")
                    } else {
                        // Fallback to HFQ4-G128 for non-32-aligned ragged dims (rare).
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    }
                } else if (flags.use_mfp4e8 || flags.use_mfp4e8soa) && is_embed {
                    // mfp4-E8 embeddings stay Q8F16 (embedding lookup is accuracy-
                    // sensitive).
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                } else if flags.use_mfp4e8 {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 && meta.shape.len() == 2 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        let m = meta.shape[0];
                        // GPTQ-E8 for dense tensors: keyed by the full
                        // safetensors name (no expert idx). Missing Hessian
                        // -> RTN fallback (byte-identical to plain mfp4e8).
                        let q = if flags.use_gptq_e8 {
                            if let Some(hdir) = outer.hessian_dir.as_deref() {
                                let hblk = load_hessian_blocks(hdir, name);
                                if hblk.is_empty() {
                                    GPTQ_E8_FALLBACK
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                } else {
                                    GPTQ_E8_FIRED
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                                quantize_mfp4g32_e8_gptq_2d(
                                    &f32_data, m, k_dim, &signs1, &signs2, &hblk,
                                )
                            } else {
                                quantize_mfp4g32_e8_2d(&f32_data, m, k_dim, &signs1, &signs2)
                            }
                        } else {
                            quantize_mfp4g32_e8_2d(&f32_data, m, k_dim, &signs1, &signs2)
                        };
                        (q, QuantType::MFP4G32E8, 32u32, "MFP4G32E8")
                    } else {
                        // Ragged dim fallback — matches mfp4+P (HFQ4-G128, no rotation).
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    }
                } else if flags.use_mfp4e8soa {
                    // mfp4-E8-SoA: same E8 encoding permuted to SoA layout for coalesced GEMV.
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 && meta.shape.len() == 2 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        let m = meta.shape[0];
                        let q = quantize_mfp4g32_e8_soa_2d(&f32_data, m, k_dim, &signs1, &signs2);
                        (q, QuantType::MFP4G32E8SOA, 32u32, "MFP4G32E8SOA")
                    } else {
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    }
                } else if flags.use_mq5g256 && is_embed {
                    // MQ5 embeddings stay Q8F16 (embedding lookup is accuracy-
                    // sensitive; matches MQ4 / MQ6 / HFQ4 pattern).
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                } else if flags.use_mq5g256 {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        // AWQ pre-scaling for the MQ5 base body (mirrors the MQ4
                        // base arm). MQ5G256 is on DType::supports_awq_sidecar, so
                        // the runtime applies the inverse divide via rotate_x_mq.
                        // awq_eligible gates to tensors whose runtime path has the
                        // inverse (skips o_proj / down_proj which lack it).
                        let q = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                let scales = compute_awq_scales(im_weights, alpha);
                                awq_sidecar_scales = Some(scales.clone());
                                let m_dim = meta.shape[0];
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                quantize_mq5g256(&scaled, &signs1, &signs2)
                            } else {
                                quantize_mq5g256(&f32_data, &signs1, &signs2)
                            }
                        } else {
                            quantize_mq5g256(&f32_data, &signs1, &signs2)
                        };
                        (q, QuantType::MQ5G256, 256u32, "MQ5G256")
                    } else {
                        // Fallback to HFQ4-G128 for non-256-aligned (no MQ5G128).
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    }
                } else if flags.use_mq6g256 && is_embed {
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                } else if flags.use_mq6g256 {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        let q = quantize_mq6g256(&f32_data, &signs1, &signs2);
                        (q, QuantType::MQ6G256, 256u32, "MQ6G256")
                    } else {
                        // Fallback to HFQ6-G256 for non-256-aligned (no rotation)
                        let q = quantize_hfq6g256(&f32_data);
                        (q, QuantType::HFQ6G256, 256u32, "HFQ6G256")
                    }
                } else if flags.use_mq6g256v2 && is_embed {
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                } else if flags.use_mq6g256v2 {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        let m_dim = meta.shape[0];
                        let q = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                let scales = compute_awq_scales(im_weights, alpha);
                                awq_sidecar_scales = Some(scales.clone());
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                quantize_mq6g256v2(&scaled, m_dim, k_dim, &signs1, &signs2)
                            } else {
                                quantize_mq6g256v2(&f32_data, m_dim, k_dim, &signs1, &signs2)
                            }
                        } else {
                            quantize_mq6g256v2(&f32_data, m_dim, k_dim, &signs1, &signs2)
                        };
                        (q, QuantType::MQ6G256V2, 256u32, "MQ6G256V2")
                    } else {
                        let q = quantize_hfq6g256(&f32_data);
                        (q, QuantType::HFQ6G256, 256u32, "HFQ6G256")
                    }
                } else if flags.use_mq5g256v2 && is_embed {
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                } else if flags.use_mq5g256v2 {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        let m_dim = meta.shape[0];
                        let q = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                let scales = compute_awq_scales(im_weights, alpha);
                                awq_sidecar_scales = Some(scales.clone());
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                quantize_mq5g256v2(&scaled, m_dim, k_dim, &signs1, &signs2)
                            } else {
                                quantize_mq5g256v2(&f32_data, m_dim, k_dim, &signs1, &signs2)
                            }
                        } else {
                            quantize_mq5g256v2(&f32_data, m_dim, k_dim, &signs1, &signs2)
                        };
                        (q, QuantType::MQ5G256V2, 256u32, "MQ5G256V2")
                    } else {
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    }
                } else if flags.use_mq3g256v2 && is_embed {
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                } else if flags.use_mq3g256v2 {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        let m_dim = meta.shape[0];
                        let q = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                let scales = compute_awq_scales(im_weights, alpha);
                                awq_sidecar_scales = Some(scales.clone());
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                quantize_mq3g256v2_selected(&scaled, m_dim, k_dim, &signs1, &signs2)
                            } else {
                                quantize_mq3g256v2_selected(
                                    &f32_data, m_dim, k_dim, &signs1, &signs2,
                                )
                            }
                        } else {
                            quantize_mq3g256v2_selected(&f32_data, m_dim, k_dim, &signs1, &signs2)
                        };
                        (q, QuantType::MQ3G256V2, 256u32, "MQ3G256V2")
                    } else {
                        let q = quantize_hfq3g128(&f32_data);
                        (q, QuantType::HFQ3G128, 128u32, "HFQ3G128")
                    }
                } else if (flags.use_mq3g256
                    || flags.use_mq2g256_lloyd
                    || flags.use_mq2g256_lloyd_anchored
                    || flags.use_mq3g256_lloyd)
                    && is_embed
                {
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_F16")
                } else if flags.use_mq3g256_lloyd {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        // AWQ × MQ3-Lloyd composition (MQ3G256Lloyd is forward-path-ready +
                        // now in supports_awq_sidecar). Pre-scale by imatrix, then Lloyd-fit.
                        let q = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                let scales = compute_awq_scales(im_weights, alpha);
                                awq_sidecar_scales = Some(scales.clone());
                                let m_dim = meta.shape[0];
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                quantize_mq3g256_lloyd(&scaled, &signs1, &signs2)
                            } else {
                                quantize_mq3g256_lloyd(&f32_data, &signs1, &signs2)
                            }
                        } else {
                            quantize_mq3g256_lloyd(&f32_data, &signs1, &signs2)
                        };
                        (q, QuantType::MQ3G256Lloyd, 256u32, "MQ3G256Lloyd")
                    } else {
                        let q = quantize_hfq3g128(&f32_data);
                        (q, QuantType::HFQ3G128, 128u32, "HFQ3G128")
                    }
                } else if flags.use_mq2g256_lloyd_anchored {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        // AWQ × anchored MQ2-Lloyd: same sidecar dance as the
                        // plain MQ2-Lloyd arm — AWQ is supported because
                        // MQ2G256Lloyd is in DType::supports_awq_sidecar and the
                        // runtime's rotate_x_mq path handles the inverse divide.
                        // Interior codepoints 1,2 are Lloyd-refined; endpoints
                        // are fixed to block min/max (fp16-rounded) so the
                        // artifact remains 72 B/qt19 and decode-identical.
                        let awq_scaled: Option<Vec<f32>> = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                let scales = compute_awq_scales(im_weights, alpha);
                                awq_sidecar_scales = Some(scales.clone());
                                let m_dim = meta.shape[0];
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                Some(scaled)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let data: &[f32] = awq_scaled.as_deref().unwrap_or(&f32_data);
                        let q = quantize_mq2g256_lloyd_anchored(data, &signs1, &signs2);
                        (q, QuantType::MQ2G256Lloyd, 256u32, "MQ2G256Lloyd")
                    } else {
                        let q = quantize_hfq2g128(&f32_data);
                        (q, QuantType::HFQ2G128, 128u32, "HFQ2G128")
                    }
                } else if flags.use_mq2g256_lloyd {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        // AWQ × MQ2-Lloyd (MQ2G256Lloyd is in supports_awq_sidecar): pre-scale
                        // by imatrix first, then Lloyd-fit (K=4, or K=3-ternary under the flag).
                        let awq_scaled: Option<Vec<f32>> = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                let scales = compute_awq_scales(im_weights, alpha);
                                awq_sidecar_scales = Some(scales.clone());
                                let m_dim = meta.shape[0];
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                Some(scaled)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let data: &[f32] = awq_scaled.as_deref().unwrap_or(&f32_data);
                        // HIPFIRE_LLOYD_K3=1 → ternary "MQ1.58" (3-level codebook, reuses kernel).
                        let q = if hipfire_config::developer_var("HIPFIRE_LLOYD_K3")
                            .ok()
                            .as_deref()
                            == Some("1")
                        {
                            quantize_mq2g256_lloyd_k3(data, &signs1, &signs2)
                        } else {
                            quantize_mq2g256_lloyd(data, &signs1, &signs2)
                        };
                        (q, QuantType::MQ2G256Lloyd, 256u32, "MQ2G256Lloyd")
                    } else {
                        // Fallback to HFQ2-G128 for non-256-aligned (no rotation)
                        let q = quantize_hfq2g128(&f32_data);
                        (q, QuantType::HFQ2G128, 128u32, "HFQ2G128")
                    }
                } else if flags.use_mq3g256 {
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let signs1 = gen_fwht_signs(42, 256);
                        let signs2 = gen_fwht_signs(1042, 256);
                        // AWQ pre-scaling for MQ3 base body (mirrors the MQ4 base arm).
                        // MQ3G256 is on DType::supports_awq_sidecar, so the runtime applies
                        // the inverse divide via rotate_x_mq. Without this, `--format mq3
                        // --awq` was a silent no-op on body tensors (md5(mq3-awq)==md5(mq3)).
                        // awq_eligible gates to tensors whose runtime path has the inverse.
                        let q = if let (Some(alpha), Some(im_weights)) =
                            (AWQ_ALPHA.get().copied(), imatrix_weights_for(name))
                        {
                            if awq_eligible(name) {
                                let scales = compute_awq_scales(im_weights, alpha);
                                awq_sidecar_scales = Some(scales.clone());
                                let m_dim = meta.shape[0];
                                let mut scaled = f32_data.clone();
                                awq_pre_scale_weights(&mut scaled, m_dim, k_dim, &scales);
                                quantize_mq3g256(&scaled, &signs1, &signs2)
                            } else {
                                quantize_mq3g256(&f32_data, &signs1, &signs2)
                            }
                        } else {
                            quantize_mq3g256(&f32_data, &signs1, &signs2)
                        };
                        (q, QuantType::MQ3G256, 256u32, "MQ3G256")
                    } else {
                        // Fallback to HFQ3-G128 for non-256-aligned (no rotation)
                        let q = quantize_hfq3g128(&f32_data);
                        (q, QuantType::HFQ3G128, 128u32, "HFQ3G128")
                    }
                } else if flags.use_hfq4g256 && is_embed {
                    // HFQ4 embeddings: half the size of Q8, same 18-VGPR lookup kernel
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let q = quantize_hfq4g256(&f32_data);
                        (q, QuantType::HFQ4G256, 256u32, "HFQ4G256")
                    } else {
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            if k % 128 != 0 {
                                eprintln!(
                                    "error: ragged HFQ4-G128 embedding {name} has K={k} not divisible by 128 (no tail-safe kernel)"
                                );
                                std::process::exit(2);
                            }
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    }
                } else if flags.use_hfq4g256 {
                    // Auto-select G128 vs G256 based on K dimension
                    // G256 preferred: better coalescing, fewer scale/zero overheads
                    // G128 only as fallback when K isn't divisible by 256
                    let k_dim = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    if k_dim % 256 == 0 {
                        let q = quantize_hfq4g256(&f32_data);
                        (q, QuantType::HFQ4G256, 256u32, "HFQ4G256")
                    } else if k_dim % 128 == 0 {
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    } else {
                        // Pad to 128-element boundary
                        let q = if meta.shape.len() == 2 {
                            let m = meta.shape[0];
                            let k = meta.shape[1];
                            quantize_hfq4g128_2d(&f32_data, m, k)
                        } else {
                            quantize_hfq4g128(&f32_data)
                        };
                        (q, QuantType::HFQ4G128, 128u32, "HFQ4G128")
                    }
                } else if this_q8 {
                    let q = quantize_q8f16(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q8_FP16")
                } else if this_q4as8 {
                    let q = quantize_q4_as_q8(&f32_data);
                    (q, QuantType::Q8F16, 32u32, "Q4asQ8")
                } else if this_q4k {
                    let q = quantize_q4k(&f32_data);
                    (q, QuantType::Q4K, 256u32, "Q4_K")
                } else {
                    let q = quantize_q4f16_g64(&f32_data);
                    (q, QuantType::Q4F16G64, 64u32, "Q4_F16")
                }
            }; // end K-map outer if-else
               // Regression guard: Q4F16G64 is legacy fallback — fail loudly unless explicitly requested.
            if qt == QuantType::Q4F16G64 {
                let is_q4_opt_in = flags.use_q4k_all || flags.use_q4k_q8embed || flags.use_mixed;
                if !is_q4_opt_in
                    && (flags.use_mq4g256
                        || flags.use_mq4v2
                        || flags.use_mq4v2_lloyd
                        || flags.use_mq5g256
                        || flags.use_mq6g256)
                {
                    let k_dim_dbg = if meta.shape.len() == 2 {
                        meta.shape[1]
                    } else {
                        n_elements
                    };
                    eprintln!(
                        "error: tensor '{}' fell through to QuantType::Q4F16G64 (qt=0, G64 \
                             legacy fallback) with mq4 family flags: use_mq4v2={} use_mq4v2_lloyd={} use_mq4g256={}.\n  \
                             shape={:?} k_dim={} k%256={} kmap_level={:?} is_embed={}",
                        name,
                        flags.use_mq4v2,
                        flags.use_mq4v2_lloyd,
                        flags.use_mq4g256,
                        meta.shape,
                        k_dim_dbg,
                        k_dim_dbg % 256,
                        kmap_level,
                        name.contains("embed_tokens"),
                    );
                    std::process::exit(1);
                }
            }
            // These encoders pack groups flat across rows, but their kernels
            // read `K / group` groups per row, so a `[rows, K]` matrix with a
            // ragged K would decode as garbage. Re-encode it in a row-padded
            // format: Q8 keeps HFQ6's precision and is the embedding format
            // (Q8 itself needs K % 32 == 0; a ragged embedding is refused),
            // HFQ4-G128 pads each row. Higher ranks (conv1d) stay flat.
            let floor_stride_group = match qt {
                QuantType::HFQ6G256 | QuantType::HFQ4G256 | QuantType::Q4K => 256,
                QuantType::HFQ2G128 | QuantType::HFQ3G128 => 128,
                QuantType::Q4F16G64 => 64,
                QuantType::Q8F16 => 32,
                _ => 0,
            };
            let (quantized, qt, gs, label) = if meta.shape.len() == 2
                && floor_stride_group != 0
                && !meta.shape[1].is_multiple_of(floor_stride_group)
            {
                awq_sidecar_scales = None;
                let (m, k) = (meta.shape[0], meta.shape[1]);
                let is_embed = name.contains("embed_tokens");
                if (qt == QuantType::HFQ6G256 || is_embed) && k.is_multiple_of(32) {
                    eprintln!("  {name}: K={k} % {floor_stride_group} != 0, {label} -> Q8_F16");
                    (quantize_q8f16(&f32_data), QuantType::Q8F16, 32u32, "Q8_F16")
                } else if is_embed {
                    eprintln!("error: embedding {name} has K={k} not divisible by 32 (no tail-safe lookup kernel)");
                    std::process::exit(2);
                } else {
                    eprintln!("  {name}: K={k} % {floor_stride_group} != 0, {label} -> HFQ4G128");
                    (
                        quantize_hfq4g128_2d(&f32_data, m, k),
                        QuantType::HFQ4G128,
                        128u32,
                        "HFQ4G128",
                    )
                }
            } else {
                (quantized, qt, gs, label)
            };

            // Compute quantization error (skip for Q8 embeddings — always negligible)
            let block_size = gs as usize;
            let is_hfq4 = label == "HFQ4G256" || label == "HFQ4G128";
            // Only compute detailed error for HFQ4 tensors — Q8/HFQ6 error is negligible
            let skip_error = !is_hfq4;
            let n_blocks = if !skip_error {
                (n_elements + block_size - 1) / block_size
            } else {
                0
            };
            for b in 0..n_blocks {
                let start = b * block_size;
                let end = (start + block_size).min(n_elements);
                if is_hfq4 {
                    // Both G128 (72B) and G256 (136B): [f32 scale][f32 zero][nibbles]
                    let block_bytes = if block_size == 256 { 136 } else { 72 };
                    let off = b * block_bytes;
                    let scale = f32::from_le_bytes([
                        quantized[off],
                        quantized[off + 1],
                        quantized[off + 2],
                        quantized[off + 3],
                    ]);
                    let zero = f32::from_le_bytes([
                        quantized[off + 4],
                        quantized[off + 5],
                        quantized[off + 6],
                        quantized[off + 7],
                    ]);
                    for i in 0..(end - start) {
                        let byte_idx = i / 2;
                        let nibble = if i % 2 == 0 {
                            quantized[off + 8 + byte_idx] & 0xF
                        } else {
                            quantized[off + 8 + byte_idx] >> 4
                        };
                        let dequant = scale * nibble as f32 + zero;
                        let err = (dequant - f32_data[start + i]).abs();
                        *state.total_quant_error += err as f64;
                        *state.max_quant_error = (*state.max_quant_error).max(err);
                    }
                } else if label == "Q8_FP16" || label == "Q4asQ8" || label == "Q8_F16" {
                    // NB: string match because this_q8/this_q4as8 are scoped inside Base block.
                    let off = b * 34;
                    let scale =
                        f16_to_f32(u16::from_le_bytes([quantized[off], quantized[off + 1]]));
                    for i in 0..(end - start) {
                        let qval = quantized[off + 2 + i] as i8;
                        let dequant = scale * qval as f32;
                        let err = (dequant - f32_data[start + i]).abs();
                        *state.total_quant_error += err as f64;
                        *state.max_quant_error = (*state.max_quant_error).max(err);
                    }
                } else {
                    let off = b * 36;
                    let scale =
                        f16_to_f32(u16::from_le_bytes([quantized[off], quantized[off + 1]]));
                    let min_val =
                        f16_to_f32(u16::from_le_bytes([quantized[off + 2], quantized[off + 3]]));
                    for i in 0..(end - start) {
                        let byte_idx = if i < 32 { i } else { i - 32 };
                        let nibble = if i < 32 {
                            quantized[off + 4 + byte_idx] & 0xF
                        } else {
                            quantized[off + 4 + byte_idx] >> 4
                        };
                        let dequant = nibble as f32 * scale + min_val;
                        let err = (dequant - f32_data[start + i]).abs();
                        *state.total_quant_error += err as f64;
                        *state.max_quant_error = (*state.max_quant_error).max(err);
                    }
                }
                *state._n_quant_groups += 1;
            }

            eprintln!(
                "  {label:>8}: {} {:?} ({} elements, {:.1} KB → {:.1} KB)",
                name,
                meta.shape,
                n_elements,
                raw_data.len() as f64 / 1024.0,
                quantized.len() as f64 / 1024.0
            );

            state.hfq_tensors.push(HfqTensor {
                name: name.to_string(),
                quant_type: qt,
                shape: shape.clone(),
                group_size: gs,
                data: quantized,
                spilled_len: 0,
            });
            // Phase A Stage A — emit AWQ scale sidecar tensor immediately
            // after the parent weight. Naming convention:
            // `<weight_name>.awq_scale` (strip the trailing `.weight` and
            // append `.awq_scale.weight` so the runtime loader recognizes
            // it as a 1D F16 tensor of length K). 1D shape [K]; runtime
            // pairs it with the parent weight at model open.
            if let Some(scales) = awq_sidecar_scales.take() {
                let sidecar_name = match name.strip_suffix(".weight") {
                    Some(stem) => format!("{stem}.awq_scale.weight"),
                    None => format!("{name}.awq_scale.weight"),
                };
                let bytes = awq_scales_to_f16_bytes(&scales);
                eprintln!(
                    "    AWQ:    {} [{}] (1D F16, {} B)",
                    sidecar_name,
                    scales.len(),
                    bytes.len()
                );
                state.hfq_tensors.push(HfqTensor {
                    name: sidecar_name,
                    quant_type: QuantType::F16,
                    shape: vec![scales.len() as u32],
                    group_size: 0,
                    data: bytes,
                    spilled_len: 0,
                });
            }
            if let Some(levels) = lloyd_sidecar_levels.take() {
                let sidecar_name = lloyd_levels_sidecar_name(name);
                let bytes = lloyd_levels_to_f32_bytes(&levels);
                eprintln!(
                    "    Lloyd:  {} [16] (1D F32 levels, {} B)",
                    sidecar_name,
                    bytes.len()
                );
                state.hfq_tensors.push(HfqTensor {
                    name: sidecar_name,
                    quant_type: QuantType::F32,
                    shape: vec![16],
                    group_size: 0,
                    data: bytes,
                    spilled_len: 0,
                });
            }
        }
    } else {
        // Vision-sidecar dtype policy (F32 norms/biases/pos-embed) takes
        // precedence over the F16 fallback; matrices fall through.
        if emit_vision_f32_vector(ctx, meta, raw_data, state, fp8_scale_for, st_files) {
            return;
        }
        emit_f16_fallback(ctx, meta, raw_data, state, fp8_scale_for, st_files);
    }
}

/// ── F16 fallback for non-quantizable tensors ───────────────────────────────
/// Every included tensor not handled by `should_quantize(name) && n_elements >= 32`
/// must still be emitted so the dense artifact is loadable. Historical source
/// stored these as F16 verbatim when source already F16, otherwise numerically
/// converting BF16/F32 → F16 (using the truncating encoder). No model-specific
/// name list; the general predicate above controls routing.
///
/// Shared by the dense artifact and the EmbeddingGemma-2 (arch 18) `.vl`
/// tower sidecar — see `emit_eg2_sidecar_tensor`.
fn emit_f16_fallback(
    ctx: &PerTensorCtx,
    meta: &TensorMeta,
    raw_data: &[u8],
    state: &mut MainQuantState,
    fp8_scale_for: &HashMap<String, (usize, String)>,
    st_files: &[SafetensorsFile],
) {
    let name = ctx.name;
    let n_elements = ctx.n_elements;
    let shape: Vec<u32> = meta.shape.iter().map(|&s| s as u32).collect();
    let f16_bytes: Vec<u8> = if meta.dtype == "F16" {
        // Preserve exact F16 bits when source already F16.
        raw_data.to_vec()
    } else {
        let f32_data =
            tensor_to_f32_with_optional_fp8_scale(name, raw_data, meta, fp8_scale_for, st_files);
        f32_data
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect()
    };
    *state.quantized_params += n_elements as u64;
    eprintln!(
        "  {:>8}: {} {:?} ({} elements, {:.1} KB → {:.1} KB) [F16 fallback]",
        "F16",
        name,
        meta.shape,
        n_elements,
        raw_data.len() as f64 / 1024.0,
        f16_bytes.len() as f64 / 1024.0
    );
    state.hfq_tensors.push(HfqTensor {
        name: name.to_string(),
        quant_type: QuantType::F16,
        shape,
        group_size: 0,
        data: f16_bytes,
        spilled_len: 0,
    });
    if let Some(sp) = state.spill.as_mut() {
        spill_or_exit(state.hfq_tensors, sp, 2 * 1024 * 1024 * 1024);
    }
}

/// Emit one EmbeddingGemma-2 (arch 18) tower tensor into the `.vl` sidecar
/// container: the arch-18 checkpoint's towers are part of the model, so they
/// leave the text trunk (which stays byte-identical) and land in the sibling
/// pack the loader resolves for the arch-18 carrier.
///
/// The emit path is the qwen35 vision-sidecar one verbatim —
/// `emit_vision_f32_vector` for the F32 containers (norms, biases,
/// `per_dim_scale`, 0-d clip scalars, the positional lookup table) and the
/// shared `emit_f16_fallback` for the F16 matrices and conv kernels — only
/// the destination list differs.
///
/// The scratch counters are per-tensor and discarded: the tower's params are
/// already booked as `skipped_params` (the trunk does not carry them), and
/// the sidecar's own size is reported when the pack is written.
fn emit_eg2_sidecar_tensor(
    ctx: &PerTensorCtx,
    meta: &TensorMeta,
    raw_data: &[u8],
    tensors: &mut Vec<HfqTensor>,
    fp8_scale_for: &HashMap<String, (usize, String)>,
    st_files: &[SafetensorsFile],
) {
    let mut params = 0u64;
    let mut quant_error = 0.0f64;
    let mut max_error = 0.0f32;
    let mut n_groups = 0u64;
    // No spill: the pack is written from memory once the trunk is complete.
    let mut no_spill: Option<TensorSpill> = None;
    let mut state = MainQuantState {
        hfq_tensors: tensors,
        quantized_params: &mut params,
        total_quant_error: &mut quant_error,
        max_quant_error: &mut max_error,
        _n_quant_groups: &mut n_groups,
        spill: &mut no_spill,
    };
    if !emit_vision_f32_vector(ctx, meta, raw_data, &mut state, fp8_scale_for, st_files) {
        emit_f16_fallback(ctx, meta, raw_data, &mut state, fp8_scale_for, st_files);
    }
}

/// `.vl` sidecar path for the EmbeddingGemma-2 (arch 18) tower pack written
/// beside `trunk`: the most specific candidate of the loader's own
/// `hipfire_runtime::sidecar` probe list (`<trunk with its extension
/// replaced>`), so the pack is what `resolve_vl_sidecar` picks ahead of every
/// quant-suffix form and two quant tags of one model keep distinct towers.
fn eg2_vl_sidecar_path(trunk: &Path) -> PathBuf {
    hipfire_runtime::sidecar::vl_sidecar_candidates(trunk)
        .into_iter()
        .next()
        .unwrap_or_else(|| trunk.with_extension("vl"))
}

/// Write the EmbeddingGemma-2 (arch 18) tower pack beside the trunk, stamped
/// with the same `arch_id` (18) so the loader's admission — which keys the
/// pack's family off that stamp — admits it for this trunk and refuses a
/// Qwen3.5-VL pack whose tower names would never resolve here.
fn write_eg2_sidecar(trunk: &Path, arch_id: u32, metadata_json: &str, tensors: &[HfqTensor]) {
    let vl_path = eg2_vl_sidecar_path(trunk);
    if vl_path == trunk {
        eprintln!(
            "error: --output {} already ends in .vl, the EmbeddingGemma-2 tower \
             sidecar's own path — write the trunk to a .hfq path (the arch-18 pack \
             always emits the trunk plus its tower sidecar); no tower pack written",
            trunk.display()
        );
        std::process::exit(2);
    }
    eprintln!(
        "\nWriting: {} (EmbeddingGemma-2 tower sidecar, {} tensors)",
        vl_path.display(),
        tensors.len()
    );
    write_hfq(&vl_path, arch_id, metadata_json, tensors, None).unwrap_or_else(|e| {
        eprintln!(
            "error: writing {} failed: {e}; {} is written but its \
             EmbeddingGemma-2 tower pack is missing",
            vl_path.display(),
            trunk.display()
        );
        std::process::exit(2);
    });
    let size = std::fs::metadata(&vl_path).map(|m| m.len()).unwrap_or(0);
    eprintln!(
        "Done: {} ({:.1} MB, EmbeddingGemma-2 tower pack)",
        vl_path.display(),
        size as f64 / 1e6
    );
}

#[cfg(test)]
mod handle_main_quant_f16_fallback_tests {
    use super::*;
    use std::collections::HashMap;

    fn meta(dtype: &str, shape: Vec<usize>) -> TensorMeta {
        TensorMeta {
            dtype: dtype.to_string(),
            shape,
            data_offsets: [0, 0],
        }
    }

    fn flags_for_mq4() -> MainQuantFlags {
        MainQuantFlags {
            use_fast: false,
            use_gptq_e8: false,
            use_hfp4: false,
            use_hfq4g256: false,
            use_hfq6: false,
            use_hfq_mixed: false,
            use_mfp4e8: false,
            use_mfp4e8soa: false,
            use_mixed: false,
            use_mq2g256_lloyd: false,
            use_mq2g256_lloyd_anchored: false,
            use_mq3g256: false,
            use_mq3g256_lloyd: false,
            use_mq4_mq2glexp: false,
            use_mq4_mq2lloyd_gptq_all: false,
            use_mq4_mq2lloyd_imatrix: false,
            use_mq4_mq2lloyd_kmap: false,
            use_mq4_mq2lloyd_native: false,
            use_mq4_mq2lloydexp: false,
            use_mq4_mq3lloyd_kmap: false,
            use_mq4_mq6exp: false,
            use_mq4_mqlloyd_antirez: false,
            use_mq4_mqlloyd_antirez_gptq: false,
            use_mq4_mqlloyd_tiered: false,
            use_mq4g256: true,
            use_mq4v2: false,
            use_mq4v2_lloyd: false,
            use_mq5g256: false,
            use_mq6g256: false,
            use_mq5g256v2: false,
            use_mq6g256v2: false,
            use_mq3g256v2: false,
            use_mq8g256: false,
            use_q4k_all: false,
            use_q4k_q8embed: false,
            use_q8: false,
            is_gemma4_family: false,
            q8_conv1d_default: false,
            q8_router: false,
            vision_quant: String::new(),
            product_tier: None,
        }
    }

    fn f16_bytes_of(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect()
    }

    fn bf16_bytes_of(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| {
                let bits = v.to_bits();
                let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                ((rounded >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    #[test]
    fn lfm3_mq4p_gate_accepts_only_uniform_symmetric_mq4v2_lfm3() {
        use clap::Parser;
        let mut args = QuantizeArgs::try_parse_from([
            "hipfire-quantize",
            "--input",
            "fixture",
            "--output",
            "fixture.hfq",
            "--format",
            "mq4v2",
        ])
        .unwrap();
        let config = serde_json::json!({
            "hidden_size": 2048,
            "num_hidden_layers": 24,
            "vocab_size": 128000,
            "tie_word_embeddings": true,
        });
        for (label, arch_id, arch_str, use_mq4v2, uniform, symmetric, expected) in [
            ("eligible recipe", 26, "lfm3", true, true, true, true),
            ("different arch id", 25, "lfm3", true, true, true, false),
            ("different arch family", 26, "lfm2", true, true, true, false),
            ("different format", 26, "lfm3", false, true, true, false),
            ("not uniform", 26, "lfm3", true, false, true, false),
            ("not symmetric", 26, "lfm3", true, true, false, false),
        ] {
            args.uniform = uniform;
            args.mq4v2_symmetric = symmetric;
            assert_eq!(
                lfm3_mq4p_enabled(arch_id, arch_str, &config, use_mq4v2, &args, None),
                expected,
                "{label}",
            );
        }
    }

    fn lfm3_layout_tensor(name: String, shape: &[u32], quant_type: QuantType) -> HfqTensor {
        HfqTensor {
            name,
            quant_type,
            shape: shape.to_vec(),
            group_size: 0,
            data: Vec::new(),
            spilled_len: 0,
        }
    }

    #[test]
    fn lfm3_mq4p_manifest_checks_types_and_counts() {
        let mut tensors = Vec::with_capacity(286);
        tensors.push(lfm3_layout_tensor(
            "model.embed_tokens.weight".into(),
            &[128000, 2048],
            QuantType::Q8F16,
        ));
        for (count, suffix, shape, qt) in [
            (13, "conv.conv.weight", &[2048, 1, 7][..], QuantType::Q8F16),
            (153, "q_proj.weight", &[2048, 2048], QuantType::MQ4G256V2),
            (119, "input_layernorm.weight", &[2048], QuantType::F16),
        ] {
            tensors.extend(
                (0..count).map(|i| lfm3_layout_tensor(format!("model.{i}.{suffix}"), shape, qt)),
            );
        }
        assert!(lfm3_mq4p_layout(&tensors));

        tensors[1].quant_type = QuantType::MQ4G256V2;
        assert!(!lfm3_mq4p_layout(&tensors), "qt44 filter");
        tensors[1].quant_type = QuantType::Q8F16;

        let norm = tensors.pop().unwrap();
        assert!(!lfm3_mq4p_layout(&tensors), "missing norm");
        tensors.push(norm);
        tensors.push(lfm3_layout_tensor(
            "extra.weight".into(),
            &[1, 2048],
            QuantType::MQ4G256V2,
        ));
        assert!(!lfm3_mq4p_layout(&tensors), "extra projection");
    }

    #[test]
    fn lfm3_depthwise_filter_stays_q8_in_mq4v2() {
        let values = vec![0.25; 2048 * 7];
        let raw = f16_bytes_of(&values);
        for (arch_id, use_mq4v2, expected) in [
            (26, true, QuantType::Q8F16),
            (25, true, QuantType::MQ4G256V2),
            (26, false, QuantType::MQ4G256),
        ] {
            let mut flags = flags_for_mq4();
            flags.use_mq4g256 = !use_mq4v2;
            flags.use_mq4v2 = use_mq4v2;
            flags.q8_conv1d_default = true;
            let mut tensors = Vec::new();
            let ctx = PerTensorCtx {
                name: "model.layers.0.conv.conv.weight",
                file_idx: 0,
                n_elements: values.len(),
                arch_id,
                is_vision: false,
            };
            handle_main_quant(
                &ctx,
                &meta("F16", vec![2048, 1, 7]),
                &raw,
                &flags,
                &MainQuantOuter {
                    kmap: &HashMap::new(),
                    hessian_dir: &None,
                },
                &mut MainQuantState {
                    hfq_tensors: &mut tensors,
                    quantized_params: &mut 0,
                    total_quant_error: &mut 0.0,
                    max_quant_error: &mut 0.0,
                    _n_quant_groups: &mut 0,
                    spill: &mut None,
                },
                &HashMap::new(),
                &[],
            );
            assert_eq!(
                tensors[0].quant_type, expected,
                "{arch_id} mq4v2={use_mq4v2}"
            );
            if expected == QuantType::Q8F16 {
                assert_eq!(tensors[0].data, quantize_q8f16(&values));
            }
        }
    }

    #[test]
    fn norm_and_bias_retained_while_weight_quantized() {
        let flags = flags_for_mq4();
        let kmap: HashMap<String, QuantLevel> = HashMap::new();
        let outer = MainQuantOuter {
            kmap: &kmap,
            hessian_dir: &None,
        };
        let mut hfq_tensors: Vec<HfqTensor> = Vec::new();
        let mut quantized_params: u64 = 0;
        let mut total_quant_error: f64 = 0.0;
        let mut max_quant_error: f32 = 0.0;
        let mut n_quant_groups: u64 = 0;
        let mut spill: Option<TensorSpill> = None;
        let fp8_scale_for: HashMap<String, (usize, String)> = HashMap::new();
        let st_files: Vec<SafetensorsFile> = Vec::new();

        // 1D norm: should_quantize == false -> F16 fallback, raw F16 preserved
        {
            let name = "model.norm.weight";
            let shape = vec![4096usize];
            let n_elements = 4096;
            let m = meta("F16", shape.clone());
            let vals: Vec<f32> = (0..n_elements).map(|i| (i as f32) * 0.001).collect();
            let raw = f16_bytes_of(&vals);
            let mut state = MainQuantState {
                hfq_tensors: &mut hfq_tensors,
                quantized_params: &mut quantized_params,
                total_quant_error: &mut total_quant_error,
                max_quant_error: &mut max_quant_error,
                _n_quant_groups: &mut n_quant_groups,
                spill: &mut spill,
            };
            let ctx = PerTensorCtx {
                name,
                file_idx: 0,
                n_elements,
                arch_id: 6,
                is_vision: false,
            };
            handle_main_quant(
                &ctx,
                &m,
                &raw,
                &flags,
                &outer,
                &mut state,
                &fp8_scale_for,
                &st_files,
            );
        }
        assert_eq!(hfq_tensors.len(), 1);
        assert_eq!(hfq_tensors[0].name, "model.norm.weight");
        assert_eq!(hfq_tensors[0].quant_type, QuantType::F16);
        assert_eq!(hfq_tensors[0].group_size, 0);
        assert_eq!(hfq_tensors[0].shape, vec![4096]);
        assert_eq!(hfq_tensors[0].data.len(), 4096 * 2);
        assert_eq!(quantized_params, 4096);

        // bias-class small tensor (contains "bias", BF16 source) -> F16 fallback via conversion
        {
            let name = "model.layers.0.mamba.dt_bias";
            let shape = vec![32usize];
            let n_elements = 32;
            let m = meta("BF16", shape.clone());
            let vals: Vec<f32> = (0..n_elements).map(|i| (i as f32) * 0.1 + 0.5).collect();
            let raw = bf16_bytes_of(&vals);
            let mut state = MainQuantState {
                hfq_tensors: &mut hfq_tensors,
                quantized_params: &mut quantized_params,
                total_quant_error: &mut total_quant_error,
                max_quant_error: &mut max_quant_error,
                _n_quant_groups: &mut n_quant_groups,
                spill: &mut spill,
            };
            let ctx = PerTensorCtx {
                name,
                file_idx: 0,
                n_elements,
                arch_id: 6,
                is_vision: false,
            };
            handle_main_quant(
                &ctx,
                &m,
                &raw,
                &flags,
                &outer,
                &mut state,
                &fp8_scale_for,
                &st_files,
            );
        }
        assert_eq!(hfq_tensors.len(), 2);
        assert_eq!(hfq_tensors[1].quant_type, QuantType::F16);
        assert_eq!(hfq_tensors[1].group_size, 0);
        assert_eq!(hfq_tensors[1].shape, vec![32]);
        assert_eq!(hfq_tensors[1].data.len(), 32 * 2);
        // BF16 -> F16 numeric conversion check
        let expected: Vec<u8> = {
            let vals: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1 + 0.5).collect();
            vals.iter()
                .map(|&v| {
                    let bits = v.to_bits();
                    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                    let bf16_bits = (rounded >> 16) as u16;
                    let f = bf16_to_f32(bf16_bits);
                    f32_to_f16(f).to_le_bytes()
                })
                .flat_map(|b| b)
                .collect()
        };
        assert_eq!(hfq_tensors[1].data, expected);
        assert_eq!(quantized_params, 4096 + 32);

        // regular 2D weight: should_quantize==true && n>=32 -> quantized (MQ4G256)
        {
            let name = "model.layers.0.self_attn.q_proj.weight";
            let m_dim = 32usize;
            let k_dim = 256usize;
            let n_elements = m_dim * k_dim;
            let shape = vec![m_dim, k_dim];
            let m = meta("F16", shape.clone());
            let vals: Vec<f32> = (0..n_elements)
                .map(|i| ((i as f32) * 0.0007).sin())
                .collect();
            let raw = f16_bytes_of(&vals);
            let mut state = MainQuantState {
                hfq_tensors: &mut hfq_tensors,
                quantized_params: &mut quantized_params,
                total_quant_error: &mut total_quant_error,
                max_quant_error: &mut max_quant_error,
                _n_quant_groups: &mut n_quant_groups,
                spill: &mut spill,
            };
            let ctx = PerTensorCtx {
                name,
                file_idx: 0,
                n_elements,
                arch_id: 6,
                is_vision: false,
            };
            handle_main_quant(
                &ctx,
                &m,
                &raw,
                &flags,
                &outer,
                &mut state,
                &fp8_scale_for,
                &st_files,
            );
        }
        assert_eq!(hfq_tensors.len(), 3);
        assert_eq!(hfq_tensors[2].quant_type, QuantType::MQ4G256);
        assert_eq!(hfq_tensors[2].group_size, 256);
        assert_eq!(quantized_params, 4096 + 32 + (32 * 256) as u64);
    }

    #[test]
    fn f32_small_tensor_fallback_preserves_shape_and_bytes() {
        let flags = flags_for_mq4();
        let kmap: HashMap<String, QuantLevel> = HashMap::new();
        let outer = MainQuantOuter {
            kmap: &kmap,
            hessian_dir: &None,
        };
        let mut hfq_tensors: Vec<HfqTensor> = Vec::new();
        let mut quantized_params: u64 = 0;
        let mut total_quant_error: f64 = 0.0;
        let mut max_quant_error: f32 = 0.0;
        let mut n_quant_groups: u64 = 0;
        let mut spill: Option<TensorSpill> = None;
        let fp8_scale_for: HashMap<String, (usize, String)> = HashMap::new();
        let st_files: Vec<SafetensorsFile> = Vec::new();

        // n_elements < 32 forces fallback even though name looks quantizable
        let name = "model.layers.0.mamba.A_log";
        let shape = vec![16usize];
        let n_elements = 16;
        let m = meta("F32", shape.clone());
        let vals: Vec<f32> = (0..n_elements).map(|i| (i as f32) * 0.25).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let mut state = MainQuantState {
            hfq_tensors: &mut hfq_tensors,
            quantized_params: &mut quantized_params,
            total_quant_error: &mut total_quant_error,
            max_quant_error: &mut max_quant_error,
            _n_quant_groups: &mut n_quant_groups,
            spill: &mut spill,
        };
        let ctx = PerTensorCtx {
            name,
            file_idx: 0,
            n_elements,
            arch_id: 6,
            is_vision: false,
        };
        handle_main_quant(
            &ctx,
            &m,
            &raw,
            &flags,
            &outer,
            &mut state,
            &fp8_scale_for,
            &st_files,
        );
        assert_eq!(hfq_tensors.len(), 1);
        assert_eq!(hfq_tensors[0].quant_type, QuantType::F16);
        assert_eq!(hfq_tensors[0].group_size, 0);
        assert_eq!(hfq_tensors[0].shape, vec![16]);
        assert_eq!(hfq_tensors[0].data.len(), 16 * 2);
        let expected = f16_bytes_of(&vals);
        assert_eq!(hfq_tensors[0].data, expected);
    }

    /// `--format mq4-mq6exp` announces its dense body as MQ4G256 v1; pin that
    /// a plain 2-D weight really is written as qt=13, not MQ4G256V2.
    #[test]
    fn mq4_mq6exp_dense_weight_is_mq4g256_v1() {
        let mut flags = flags_for_mq4();
        flags.use_mq4g256 = false;
        flags.use_mq4_mq6exp = true;
        let kmap: HashMap<String, QuantLevel> = HashMap::new();
        let outer = MainQuantOuter {
            kmap: &kmap,
            hessian_dir: &None,
        };
        let mut hfq_tensors: Vec<HfqTensor> = Vec::new();
        let (mut qp, mut te, mut me, mut ng) = (0u64, 0f64, 0f32, 0u64);
        let mut spill: Option<TensorSpill> = None;
        let name = "model.layers.10.self_attn.q_proj.weight";
        let shape = vec![4usize, 256];
        let vals: Vec<f32> = (0..1024)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01)
            .collect();
        let raw = f16_bytes_of(&vals);
        let mut state = MainQuantState {
            hfq_tensors: &mut hfq_tensors,
            quantized_params: &mut qp,
            total_quant_error: &mut te,
            max_quant_error: &mut me,
            _n_quant_groups: &mut ng,
            spill: &mut spill,
        };
        let ctx = PerTensorCtx {
            name,
            file_idx: 0,
            n_elements: 1024,
            arch_id: 6,
            is_vision: false,
        };
        handle_main_quant(
            &ctx,
            &meta("F16", shape.clone()),
            &raw,
            &flags,
            &outer,
            &mut state,
            &HashMap::new(),
            &Vec::new(),
        );
        assert_eq!(hfq_tensors.len(), 1);
        assert_eq!(hfq_tensors[0].quant_type, QuantType::MQ4G256);
    }
}

/// Byte-identity guard for the routed-expert path on arch ids whose loaders
/// were never audited for qt47 (MQ6G256V2): `--format mq4v2-lloyd` + K-map
/// `Promote6` on a stacked-3D expert tensor MUST keep emitting the unpromoted
/// MQ4G256 (qt13) bytes the pre-`850cb35fc` handler produced. The expected
/// digests below were captured by running the REAL pre-change handler
/// (`fe77c0837`, signature without the `use_mq4v2_lloyd` argument) on the same
/// fixture, not by running this handler on itself.
#[cfg(test)]
mod unsupported_arch_lloyd_promote6_expert_tests {
    use super::*;
    use safetensors::tensor::{serialize_to_file, TensorView};
    use safetensors::Dtype;
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;

    const EXPERT_NAME: &str = "model.language_model.layers.3.mlp.experts.gate_up_proj";

    // Captured from the REAL fe77c0837 handler (synth fixture arch 10, and real
    // Qwen3.5-35B-A3B expert 0 gate/up on explicit arch 10). Runs + logs:
    // /home/kaden/qcal/release-0.4.1/backlog041/promote6/runs/qt13-unsupported-arch/
    const SYNTH_TENSORS_SHA256: &str =
        "edeee46a299760d12d7420de853ad76a276c0930fd1e70c5bbaa798129225918";
    const SYNTH_ARCH10_CONTAINER_SHA256: &str =
        "39cd6bfcc1d07d07a382e28de84f0c883495341addb5dd9d9b6ccec294e2e425";
    const REAL_TENSORS_SHA256: &str =
        "14c9266f8b2d3f71eceef49a9aa8d273746bfbf2a0bc9fc0fb087f8a0c9a9038";

    /// Audited loader families whose runtime accepts qt47 on every role.
    const QT47_ARCHS: [u32; 6] = [0, 1, 5, 6, 7, 8];
    /// Everything else: MiniMax 10, LFM2-MoE 11, Cohere2-MoE 12, Gemma4 13/22,
    /// Glimmer 14/23, plus ids nobody has audited.
    const UNAUDITED_ARCHS: [u32; 10] = [2, 3, 10, 11, 12, 13, 14, 22, 23, 99];

    #[derive(Clone, Copy)]
    enum Recipe {
        Mq4V2Lloyd,
        Mq4V2,
        Mq4V2DownQt53,
    }

    /// `developer_var` overrides would change the emitted bytes for reasons
    /// unrelated to the arch gate.
    fn assert_no_ambient_expert_overrides() {
        for var in [
            "HIPFIRE_MOE_EXPERTS_MQ6",
            "HIPFIRE_MOE_DOWN_MQ6",
            "HIPFIRE_MOE_EXPERTS_MQ5",
            "HIPFIRE_MOE_DOWN_MQ5",
            "HIPFIRE_AWQ_EXPERTS",
        ] {
            assert!(
                hipfire_config::developer_var(var).is_err(),
                "{var} is set; unset it, the expert recipe would not be the one under test"
            );
        }
    }

    /// Deterministic BF16 `[n_experts, m, k]` fixture, integer-derived so the
    /// bytes do not depend on libm.
    fn synth_bf16(n_experts: usize, m: usize, k: usize) -> Vec<u8> {
        (0..n_experts * m * k)
            .flat_map(|i| {
                let v = (((i * 37 + (i / 7) * 11) % 211) as f32 - 105.0) * 0.003;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    /// Runs the REAL `handle_moe_expert_3d` for one stacked expert tensor with
    /// K-map Promote6, exactly the flag set `run()` builds for `recipe`.
    fn run_handler(arch_id: u32, recipe: Recipe, shape: [usize; 3], bf16: &[u8]) -> Vec<HfqTensor> {
        run_handler_with(EXPERT_NAME, arch_id, recipe, shape, bf16, true)
    }

    /// Same, for any stacked expert tensor name; `promote6` marks it K-map
    /// Promote6 (false = uniform, empty K-map).
    fn run_handler_with(
        expert_name: &str,
        arch_id: u32,
        recipe: Recipe,
        shape: [usize; 3],
        bf16: &[u8],
        promote6: bool,
    ) -> Vec<HfqTensor> {
        assert_no_ambient_expert_overrides();
        let dir = tempfile::tempdir().unwrap();
        let st_path = dir.path().join("experts.safetensors");
        let view = TensorView::new(Dtype::BF16, shape.to_vec(), bf16).unwrap();
        serialize_to_file([(expert_name, view)], None, &st_path).unwrap();
        let st_files = vec![SafetensorsFile::open(&st_path).unwrap()];
        let (meta, raw_data) = st_files[0].tensor_data(expert_name).unwrap();
        let kmap: HashMap<String, QuantLevel> = if promote6 {
            HashMap::from([(expert_name.to_string(), QuantLevel::Promote6)])
        } else {
            HashMap::new()
        };
        let ctx = PerTensorCtx {
            name: expert_name,
            file_idx: 0,
            n_elements: shape.iter().product(),
            arch_id,
            is_vision: false,
        };
        let mut hfq_tensors: Vec<HfqTensor> = Vec::new();
        let mut quantized_params = 0u64;
        let mut spill: Option<TensorSpill> = None;
        let handled = handle_moe_expert_3d(
            &ctx,
            meta,
            raw_data,
            true,
            false,
            &kmap,
            &std::collections::HashSet::new(),
            &None,
            &None,
            false,
            0.0,
            &None,
            false,                                                   // use_gptq_e8
            false,                                                   // use_mq6g256
            false,                                                   // use_mq4g256
            matches!(recipe, Recipe::Mq4V2 | Recipe::Mq4V2DownQt53), // use_mq4v2
            matches!(recipe, Recipe::Mq4V2Lloyd),                    // use_mq4v2_lloyd
            false,                                                   // use_mq4_mq6exp
            false,                                                   // use_mq4_mq2lloydexp
            false,                                                   // use_mq4_mq2glexp
            false,                                                   // use_mq4_mq2lloyd_native
            false,                                                   // use_mq4_mq2lloyd_kmap
            false,                                                   // use_mq4_mq2lloyd_imatrix
            false,                                                   // use_mq4_mq3lloyd_kmap
            false,                                                   // use_mq4_mqlloyd_tiered
            false,                                                   // use_mq4_mqlloyd_antirez
            false,                                                   // use_mq4_mqlloyd_antirez_gptq
            false,                                                   // use_mq4_mq2lloyd_gptq_all
            false,                                                   // use_mq5g256
            false,                                                   // use_hfq6
            false,                                                   // use_hfq4g256
            false,                                                   // use_hfq_mixed
            false,                                                   // use_mfp4e8
            false,                                                   // use_mfp4e8soa
            false,                                                   // use_mq3g256
            false,                                                   // use_mq2g256_lloyd
            false,                                                   // use_mq3g256_lloyd
            false,                                                   // routed_gl
            matches!(recipe, Recipe::Mq4V2DownQt53),                 // moe_expert_down_sym
            &None,
            false,
            &None,
            reap_overlay::ReapArch::Qwen35,
            &st_files,
            &HashMap::new(),
            &mut hfq_tensors,
            &mut quantized_params,
            &mut spill,
        );
        assert!(handled, "handler must claim a stacked-3D expert tensor");
        hfq_tensors
    }

    fn hex(digest: impl AsRef<[u8]>) -> String {
        digest.as_ref().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// SHA-256 over every tensor's name, qt id, shape, group size and payload.
    fn tensors_sha256(tensors: &[HfqTensor]) -> String {
        let mut h = Sha256::new();
        for t in tensors {
            h.update((t.name.len() as u32).to_le_bytes());
            h.update(t.name.as_bytes());
            h.update([t.quant_type as u8]);
            for d in &t.shape {
                h.update(d.to_le_bytes());
            }
            h.update(t.group_size.to_le_bytes());
            h.update((t.data.len() as u64).to_le_bytes());
            h.update(&t.data);
        }
        hex(h.finalize())
    }

    /// The complete `.hfq` container bytes `write_hfq` produces for `tensors`.
    fn container_bytes(arch_id: u32, tensors: &[HfqTensor]) -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.hfq");
        write_hfq(&path, arch_id, "{}", tensors, None).unwrap();
        std::fs::read(path).unwrap()
    }

    fn assert_all_qt(tensors: &[HfqTensor], expected: QuantType, what: &str) {
        assert!(!tensors.is_empty(), "{what}: no tensors emitted");
        for t in tensors {
            assert_eq!(
                t.quant_type as u8, expected as u8,
                "{what}: {} is qt{}, expected qt{}",
                t.name, t.quant_type as u8, expected as u8
            );
        }
    }

    const SYNTH_SHAPE: [usize; 3] = [2, 8, 512];

    #[test]
    fn unaudited_arch_lloyd_promote6_stacked_experts_stay_qt13_with_baseline_bytes() {
        let bf16 = synth_bf16(SYNTH_SHAPE[0], SYNTH_SHAPE[1], SYNTH_SHAPE[2]);
        for arch in UNAUDITED_ARCHS {
            let tensors = run_handler(arch, Recipe::Mq4V2Lloyd, SYNTH_SHAPE, &bf16);
            let what = format!("arch {arch} Lloyd+Promote6");
            assert_eq!(
                tensors.len(),
                SYNTH_SHAPE[0],
                "{what}: one tensor per expert"
            );
            assert_all_qt(&tensors, QuantType::MQ4G256, &what);
            for (slot, t) in tensors.iter().enumerate() {
                assert_eq!(
                    t.name,
                    format!("model.language_model.layers.3.mlp.experts.{slot}.gate_up_proj.weight")
                );
                assert_eq!(t.shape, vec![SYNTH_SHAPE[1] as u32, SYNTH_SHAPE[2] as u32]);
                assert_eq!(t.group_size, 256);
                // MQ4G256 = 136 bytes per 256-weight group.
                assert_eq!(t.data.len(), SYNTH_SHAPE[1] * SYNTH_SHAPE[2] / 256 * 136);
            }
            assert_eq!(
                tensors_sha256(&tensors),
                SYNTH_TENSORS_SHA256,
                "{what}: tensor bytes drifted from the fe77c0837 baseline"
            );
        }
        let tensors = run_handler(10, Recipe::Mq4V2Lloyd, SYNTH_SHAPE, &bf16);
        let container = container_bytes(10, &tensors);
        assert_eq!(
            hex(Sha256::digest(&container)),
            SYNTH_ARCH10_CONTAINER_SHA256,
            "arch 10 container bytes drifted from the fe77c0837 baseline"
        );
    }

    /// Sensitivity control: the same recipe on an audited arch really does
    /// change to qt47, so the pin above cannot pass vacuously.
    #[test]
    fn audited_arch_lloyd_promote6_stacked_experts_emit_qt47() {
        let bf16 = synth_bf16(SYNTH_SHAPE[0], SYNTH_SHAPE[1], SYNTH_SHAPE[2]);
        for arch in QT47_ARCHS {
            let tensors = run_handler(arch, Recipe::Mq4V2Lloyd, SYNTH_SHAPE, &bf16);
            assert_all_qt(
                &tensors,
                QuantType::MQ6G256V2,
                &format!("arch {arch} Lloyd+Promote6"),
            );
            assert_ne!(tensors_sha256(&tensors), SYNTH_TENSORS_SHA256);
        }
    }

    /// Ordinary (non-Lloyd) MQ4-V2 Promote6 experts on unaudited arches keep
    /// the v1 MQ6G256 (qt15) promotion their loaders understand.
    #[test]
    fn unaudited_arch_ordinary_mq4v2_promote6_stacked_experts_stay_qt15() {
        let bf16 = synth_bf16(SYNTH_SHAPE[0], SYNTH_SHAPE[1], SYNTH_SHAPE[2]);
        for arch in UNAUDITED_ARCHS {
            let tensors = run_handler(arch, Recipe::Mq4V2, SYNTH_SHAPE, &bf16);
            assert_all_qt(
                &tensors,
                QuantType::MQ6G256,
                &format!("arch {arch} MQ4V2+Promote6"),
            );
        }
    }

    /// Real BF16 expert 0 gate/up (`[1, 1024, 2048]`) of Qwen3.5-35B-A3B on an
    /// explicit CPU-only arch-10 override. This is a guard proof for the arch
    /// gate, not a claim that MiniMax loads or runs these bytes.
    ///
    ///   cargo test --release -p hipfire-quantize --bin hipfire-quantize -- \
    ///     --ignored unaudited_arch_lloyd_promote6_real_expert0 --nocapture
    /// Override the checkpoint dir with MQ6_REAL_A3B_DIR.
    #[test]
    #[ignore = "real-checkpoint: needs /mnt/nas/kaden/models/Qwen3.5-35B-A3B (or MQ6_REAL_A3B_DIR)"]
    fn unaudited_arch_lloyd_promote6_real_expert0_gate_up_stays_qt13_with_baseline_bytes() {
        let tensors = run_handler(
            10,
            Recipe::Mq4V2Lloyd,
            [1, 1024, 2048],
            &real_expert0_gate_up(),
        );
        assert_eq!(tensors.len(), 1);
        assert_all_qt(&tensors, QuantType::MQ4G256, "real expert0 gate_up arch 10");
        assert_eq!(tensors[0].data.len(), 1024 * 2048 / 256 * 136);
        assert_eq!(tensors_sha256(&tensors), REAL_TENSORS_SHA256);
    }

    /// First expert (1024 x 2048 BF16, ~4 MiB) of the layer-0 fused gate/up
    /// tensor from shard 6; only that slice of the mmap is touched.
    fn real_expert0_gate_up() -> Vec<u8> {
        let dir = std::path::PathBuf::from(
            std::env::var("MQ6_REAL_A3B_DIR")
                .unwrap_or_else(|_| "/mnt/nas/kaden/models/Qwen3.5-35B-A3B".to_string()),
        );
        let path = dir.join("model.safetensors-00006-of-00014.safetensors");
        let file =
            SafetensorsFile::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let name = "model.language_model.layers.0.mlp.experts.gate_up_proj";
        let (meta, bytes) = file
            .tensor_data(name)
            .unwrap_or_else(|| panic!("{name} not in {}", path.display()));
        assert_eq!(meta.dtype, "BF16");
        assert_eq!(meta.shape[1..], [1024, 2048]);
        bytes[..1024 * 2048 * 2].to_vec()
    }

    const DOWN_NAME: &str = "model.language_model.layers.3.mlp.experts.down_proj";

    /// Independent expectation: symmetric qt53 of expert `expert`'s `[m, k]`
    /// slice straight from the encoder with the 43/1043 sign tables.
    fn expected_qt53(bf16: &[u8], expert: usize, m: usize, k: usize) -> Vec<u8> {
        let bytes = m * k * 2;
        let weights = to_f32(&bf16[expert * bytes..(expert + 1) * bytes], "BF16");
        quantize_mq4g128v2_symmetric(
            &weights,
            m,
            k,
            &gen_fwht_signs(43, 128),
            &gen_fwht_signs(1043, 128),
        )
        .unwrap()
    }

    #[test]
    fn symmetric_down_override_emits_qt53_for_stacked_down_only() {
        let [n, m, k] = SYNTH_SHAPE;
        let bf16 = synth_bf16(n, m, k);
        let tensors = run_handler_with(
            DOWN_NAME,
            6,
            Recipe::Mq4V2DownQt53,
            SYNTH_SHAPE,
            &bf16,
            false,
        );
        assert_all_qt(
            &tensors,
            QuantType::MQ4G128V2,
            "stacked down_proj with override",
        );
        assert_eq!(QuantType::MQ4G128V2 as u8, 53);
        assert_eq!(tensors.len(), n);
        for (slot, tensor) in tensors.iter().enumerate() {
            assert_eq!(
                tensor.name,
                format!("model.language_model.layers.3.mlp.experts.{slot}.down_proj.weight")
            );
            assert_eq!(tensor.shape, vec![m as u32, k as u32]);
            assert_eq!(tensor.group_size, 128);
            assert_eq!(tensor.data.len(), m * k.div_ceil(128) * 68);
            assert_eq!(
                tensor.data,
                expected_qt53(&bf16, slot, m, k),
                "expert {slot}"
            );
        }
        // Control: without the override the same stacked down is qt44.
        let control = run_handler_with(DOWN_NAME, 6, Recipe::Mq4V2, SYNTH_SHAPE, &bf16, false);
        assert_all_qt(
            &control,
            QuantType::MQ4G256V2,
            "stacked down_proj, no override",
        );
        assert_ne!(control[0].data, tensors[0].data);
        // gate_up is untouched: same qt44 bytes with and without the override.
        let gate_up_flagged = run_handler_with(
            EXPERT_NAME,
            6,
            Recipe::Mq4V2DownQt53,
            SYNTH_SHAPE,
            &bf16,
            false,
        );
        let gate_up_plain =
            run_handler_with(EXPERT_NAME, 6, Recipe::Mq4V2, SYNTH_SHAPE, &bf16, false);
        assert_all_qt(
            &gate_up_flagged,
            QuantType::MQ4G256V2,
            "stacked gate_up with override",
        );
        assert_eq!(
            tensors_sha256(&gate_up_flagged),
            tensors_sha256(&gate_up_plain)
        );
        assert_eq!(gate_up_flagged[0].group_size, 256);
    }

    #[test]
    fn symmetric_down_override_encodes_unaligned_k_without_falling_back() {
        // K=129 is not a multiple of 256 (the qt44 arm would drop to HFQ4G128)
        // nor of 128; the override still emits row-local padded qt53.
        let shape = [2usize, 3, 129];
        let bf16 = synth_bf16(shape[0], shape[1], shape[2]);
        let tensors = run_handler_with(DOWN_NAME, 6, Recipe::Mq4V2DownQt53, shape, &bf16, false);
        assert_all_qt(&tensors, QuantType::MQ4G128V2, "K=129 stacked down_proj");
        for (slot, tensor) in tensors.iter().enumerate() {
            assert_eq!(tensor.group_size, 128);
            assert_eq!(tensor.data.len(), 3 * 2 * 68);
            assert_eq!(tensor.data, expected_qt53(&bf16, slot, 3, 129));
        }
    }

    #[test]
    fn symmetric_down_override_is_thread_count_independent() {
        let bf16 = synth_bf16(SYNTH_SHAPE[0], SYNTH_SHAPE[1], SYNTH_SHAPE[2]);
        let mut digests = Vec::new();
        for threads in [1usize, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let tensors = pool.install(|| {
                run_handler_with(
                    DOWN_NAME,
                    6,
                    Recipe::Mq4V2DownQt53,
                    SYNTH_SHAPE,
                    &bf16,
                    false,
                )
            });
            digests.push(tensors_sha256(&tensors));
        }
        assert!(
            digests.windows(2).all(|pair| pair[0] == pair[1]),
            "{digests:?}"
        );
    }
}

#[cfg(test)]
mod moe_expert_down_override_tests {
    use super::*;
    use clap::{CommandFactory, FromArgMatches};

    #[test]
    fn two_d_role_predicate_selects_routed_expert_down_only() {
        let shape = [4usize, 8];
        for (name, expected) in [
            (
                "model.language_model.layers.0.mlp.experts.7.down_proj.weight",
                true,
            ),
            ("mtp.layers.0.mlp.experts.3.down_proj.weight", true),
            (
                "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
                false,
            ),
            (
                "model.language_model.layers.0.mlp.experts.7.gate_up_proj.weight",
                false,
            ),
            (
                "model.language_model.layers.0.mlp.experts.7.gate_proj.weight",
                false,
            ),
            ("model.language_model.layers.0.mlp.down_proj.weight", false),
            (
                "model.language_model.layers.0.mlp.experts.down_proj.weight",
                false,
            ),
            (
                "model.language_model.layers.0.mlp.experts.7.down_proj.bias",
                false,
            ),
        ] {
            assert_eq!(is_routed_expert_down_2d(name, &shape), expected, "{name}");
        }
        // 3-D (stacked) tensors are decided by handle_moe_expert_3d, not here.
        assert!(!is_routed_expert_down_2d(
            "model.language_model.layers.0.mlp.experts.7.down_proj.weight",
            &[2, 4, 8]
        ));
    }

    const GOOD: [&str; 7] = [
        "--format",
        "mq4",
        "--uniform",
        "--mq4v2-symmetric",
        "--no-q8-router",
        "--moe-expert-down",
        "mq4g128v2-symmetric",
    ];

    fn parse(extra: &[&str]) -> QuantizeArgs {
        let argv = ["hipfire-quantize", "--input", "i", "--output", "o"]
            .into_iter()
            .chain(extra.iter().copied());
        let matches = QuantizeArgs::command().try_get_matches_from(argv).unwrap();
        QuantizeArgs::from_arg_matches(&matches).unwrap()
    }

    fn check(extra: &[&str], env: &[(&str, &str)]) -> Result<(), String> {
        let args = parse(extra);
        let use_mq4v2 = matches!(args.format.as_str(), "mq4v2" | "mq4" | "mq4g256v2");
        check_moe_expert_down(&args, route_for(&args), use_mq4v2, &|var| {
            env.iter()
                .find(|(name, _)| *name == var)
                .map(|(_, value)| value.to_string())
        })
    }

    #[test]
    fn validation_accepts_exactly_the_uniform_symmetric_mq4_recipe() {
        check(&GOOD, &[]).unwrap();
        // Levers set to something other than "1" are inert.
        check(
            &GOOD,
            &[
                ("HIPFIRE_MOE_DOWN_MQ6", "0"),
                ("HIPFIRE_MOE_EXPERTS_MQ5", "0"),
            ],
        )
        .unwrap();
        // Absent flag: nothing is checked.
        let args = parse(&["--format", "mq6", "--awq"]);
        check_moe_expert_down(&args, route_for(&args), false, &|_| Some("1".to_string())).unwrap();
    }

    #[test]
    fn validation_refuses_every_unsupported_combination() {
        let without = |drop: &str| -> Vec<&str> {
            let mut v: Vec<&str> = GOOD.to_vec();
            let at = v.iter().position(|a| *a == drop).unwrap();
            v.remove(at);
            v
        };
        let with = |extra: &[&'static str]| -> Vec<&'static str> {
            let mut v: Vec<&'static str> = GOOD.to_vec();
            v.extend_from_slice(extra);
            v
        };
        let cases: Vec<(Vec<&str>, &str)> = vec![
            (without("--uniform"), "--uniform"),
            (without("--mq4v2-symmetric"), "--mq4v2-symmetric"),
            (
                vec![
                    "--format",
                    "mq6",
                    "--uniform",
                    "--mq4v2-symmetric",
                    "--moe-expert-down",
                    "mq4g128v2-symmetric",
                ],
                "--format mq4",
            ),
            (with(&["--reap-bake", "p"]), "REAP"),
            (with(&["--reap-overlay", "p"]), "safetensors quantize path"),
            (with(&["--awq"]), "AWQ"),
            (with(&["--awq-alpha", "0.5"]), "AWQ"),
            (with(&["--imatrix", "x"]), "--imatrix"),
            (with(&["--hessian-dir", "d"]), "--hessian-dir"),
        ];
        for (argv, needle) in &cases {
            let error = check(argv, &[]).unwrap_err();
            assert!(error.contains(needle), "{argv:?}: {error}");
        }
        for var in [
            "HIPFIRE_MOE_DOWN_MQ6",
            "HIPFIRE_MOE_EXPERTS_MQ6",
            "HIPFIRE_MOE_DOWN_MQ5",
            "HIPFIRE_MOE_EXPERTS_MQ5",
            "HIPFIRE_MOE_GRADED",
            "HIPFIRE_ROUTED_GL",
        ] {
            let error = check(&GOOD, &[(var, "1")]).unwrap_err();
            assert!(error.contains(var), "{var}: {error}");
        }
        let error = check(&GOOD, &[("HIPFIRE_MOE_TIER_MAP", "/tmp/map")]).unwrap_err();
        assert!(error.contains("HIPFIRE_MOE_TIER_MAP"), "{error}");
        // Any non-Main route (qwen4-flash-next, GGUF, ...) is refused.
        let args = parse(&GOOD);
        for route in [crate::cli::Route::Qwen4, crate::cli::Route::ReapOverlay] {
            let error = check_moe_expert_down(&args, route, true, &|_| None).unwrap_err();
            assert!(
                error.contains("safetensors quantize path"),
                "{route:?}: {error}"
            );
        }
    }
}

/// `hipfire_provenance` object for a redistributable artifact, or `None` when
/// neither `--source-url` nor `--license` was given (the default build stays
/// byte-identical). Carries no timestamp so a rebuild reproduces the bytes.
fn provenance(
    source: &str,
    format: &str,
    source_url: Option<&str>,
    license: Option<&str>,
) -> Option<serde_json::Value> {
    if source_url.is_none() && license.is_none() {
        return None;
    }
    let mut m = serde_json::Map::new();
    m.insert("source".into(), source.into());
    m.insert("format".into(), format.into());
    m.insert("tool".into(), "hipfire-quantize".into());
    m.insert("tool_version".into(), env!("CARGO_PKG_VERSION").into());
    if let Some(u) = source_url {
        m.insert("source_url".into(), u.into());
    }
    if let Some(l) = license {
        m.insert("license".into(), l.into());
    }
    Some(serde_json::Value::Object(m))
}

#[cfg(test)]
mod pipeline_tests {
    use super::{
        collect_vl_processor_fields, lfm2_dense_mq_name_matches, load_vl_processor_budget,
        moe_expert_3d_applies,
    };

    /// Regression pin for `d1d172e9c`, which extracted `handle_moe_expert_3d`
    /// and dropped its `shape.len() == 3` precondition at the call site. A 2-D
    /// expert tensor then reached code that indexes `shape[1..][1]` and
    /// panicked. Ornith 1.5's MTP module ships exactly such tensors.
    #[test]
    fn moe_expert_3d_rejects_two_dimensional_expert_tensors() {
        // The shape that actually panicked: an un-stacked per-expert 2-D
        // weight, [2 * moe_intermediate, hidden].
        assert!(
            !moe_expert_3d_applies(
                true,
                false,
                "mtp.layers.0.mlp.experts.0.gate_up_proj",
                &[1024, 2048],
            ),
            "a 2-D expert tensor must not enter the stacked-3D path"
        );
    }

    #[test]
    fn moe_expert_3d_accepts_the_stacked_layout() {
        // Ornith 1.5's body experts, which SHOULD take this path.
        assert!(moe_expert_3d_applies(
            true,
            false,
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            &[256, 1024, 2048],
        ));
        assert!(moe_expert_3d_applies(
            true,
            false,
            "model.language_model.layers.0.mlp.experts.down_proj",
            &[256, 2048, 512],
        ));
    }

    /// Gemma 4 reaches the same path via a `.experts.` prefix with no `mlp.`.
    #[test]
    fn moe_expert_3d_accepts_gemma4_prefix() {
        assert!(moe_expert_3d_applies(
            false,
            true,
            "model.language_model.layers.0.experts.gate_up_proj",
            &[128, 1024, 2048],
        ));
    }

    /// Non-MoE models must never enter it, whatever the tensor is called.
    #[test]
    fn moe_expert_3d_requires_a_moe_model() {
        assert!(!moe_expert_3d_applies(
            false,
            false,
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            &[256, 1024, 2048],
        ));
    }

    #[test]
    fn lfm2_processor_config_copies_mean_std_resample() {
        let pcv = serde_json::json!({
            "image_processor": {
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "resample": 3,
                "max_image_tokens": 256,
                "downsample_factor": 2,
            },
            "processor_class": "Lfm2VlProcessor"
        });
        let budget = collect_vl_processor_fields(&pcv);
        assert_eq!(budget["image_mean"], serde_json::json!([0.5, 0.5, 0.5]));
        assert_eq!(budget["image_std"], serde_json::json!([0.5, 0.5, 0.5]));
        assert_eq!(budget["resample"], serde_json::json!(3));
        assert_eq!(budget["max_image_tokens"], serde_json::json!(256));
    }

    #[test]
    fn qwen_top_level_processor_keys_still_collect() {
        let pcv = serde_json::json!({
            "min_pixels": 3136,
            "max_pixels": 12845056,
            "patch_size": 16,
            "merge_size": 2,
        });
        let budget = collect_vl_processor_fields(&pcv);
        assert_eq!(budget["min_pixels"], serde_json::json!(3136));
        assert_eq!(budget["merge_size"], serde_json::json!(2));
        assert!(!budget.contains_key("image_mean"));
    }

    #[test]
    fn preprocessor_only_qwen_fields_are_collected() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("preprocessor_config.json"),
            serde_json::json!({
                "min_pixels": 3136,
                "max_pixels": 12845056,
                "patch_size": 16,
                "merge_size": 2,
            })
            .to_string(),
        )
        .unwrap();
        let budget = load_vl_processor_budget(dir.path());
        assert_eq!(budget["min_pixels"], serde_json::json!(3136));
        assert_eq!(budget["max_pixels"], serde_json::json!(12845056));
        assert_eq!(budget["patch_size"], serde_json::json!(16));
        assert_eq!(budget["merge_size"], serde_json::json!(2));
        assert!(!budget.contains_key("image_mean"));
    }

    #[test]
    fn processor_only_lfm2_nested_fields_remain_collected() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("processor_config.json"),
            serde_json::json!({
                "image_processor": {
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "resample": 3,
                    "max_image_tokens": 256,
                    "downsample_factor": 2,
                },
                "processor_class": "Lfm2VlProcessor"
            })
            .to_string(),
        )
        .unwrap();
        let budget = load_vl_processor_budget(dir.path());
        assert_eq!(budget["image_mean"], serde_json::json!([0.5, 0.5, 0.5]));
        assert_eq!(budget["image_std"], serde_json::json!([0.5, 0.5, 0.5]));
        assert_eq!(budget["resample"], serde_json::json!(3));
        assert_eq!(budget["max_image_tokens"], serde_json::json!(256));
        assert_eq!(budget["downsample_factor"], serde_json::json!(2));
    }

    #[test]
    fn preprocessor_wins_but_processor_only_fields_are_retained() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("preprocessor_config.json"),
            serde_json::json!({
                "min_pixels": 1000,
                "max_pixels": 2000,
                "patch_size": 14,
                "merge_size": 2,
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("processor_config.json"),
            serde_json::json!({
                "min_pixels": 9999,
                "max_pixels": 8888,
                "image_processor": {
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "resample": 3,
                    "max_image_tokens": 256,
                },
            })
            .to_string(),
        )
        .unwrap();
        let budget = load_vl_processor_budget(dir.path());
        // preprocessor values win on shared keys
        assert_eq!(budget["min_pixels"], serde_json::json!(1000));
        assert_eq!(budget["max_pixels"], serde_json::json!(2000));
        assert_eq!(budget["patch_size"], serde_json::json!(14));
        assert_eq!(budget["merge_size"], serde_json::json!(2));
        // processor-only supported fields are retained
        assert_eq!(budget["image_mean"], serde_json::json!([0.5, 0.5, 0.5]));
        assert_eq!(budget["image_std"], serde_json::json!([0.5, 0.5, 0.5]));
        assert_eq!(budget["resample"], serde_json::json!(3));
        assert_eq!(budget["max_image_tokens"], serde_json::json!(256));
    }

    #[test]
    fn lfm2_embed_tokens_mq_route_is_v2_only() {
        let embed = "model.language_model.embed_tokens.weight";
        assert!(
            lfm2_dense_mq_name_matches(embed, true),
            "mq4v2 must claim embed_tokens"
        );
        assert!(
            !lfm2_dense_mq_name_matches(embed, false),
            "mq4-v1 / mq4c must not claim embed_tokens"
        );
        let proj = "model.language_model.layers.0.self_attn.q_proj.weight";
        assert!(lfm2_dense_mq_name_matches(proj, true));
        assert!(lfm2_dense_mq_name_matches(proj, false));
        let w1 = "model.language_model.layers.0.feed_forward.w1.weight";
        assert!(lfm2_dense_mq_name_matches(w1, false));
    }
}

#[cfg(test)]
/// Public pipeline round-trip for HFQ4-G128 with M>1, K=704.
/// Proves the row-stride contract: encoded byte length matches M*ceil(K/128)*72,
/// each row payload equals independent per-row packing (no cross-row groups),
/// and the final group's padded tail lanes are zero-filled and kernel-masked.
pub fn hfq4g128_2d_pipeline_roundtrip_m704() -> Vec<u8> {
    const M: usize = 4;
    const K: usize = 704;
    // Distinct per-row data: row 0..M each has unique bias so cross-row mixing would be detectable.
    let f32_data: Vec<f32> = (0..M * K)
        .map(|i| {
            let row = i / K;
            let col = i % K;
            // Row-dependent offset ensures each row's distribution differs.
            (row as f32 * 10.0) + ((col as f32 - 352.0) / 97.0)
        })
        .collect();
    let packed = quantize_hfq4g128_2d(&f32_data, M, K);
    let row_bytes = K.div_ceil(128) * 72;
    assert_eq!(row_bytes, 432, "row stride for K=704 must be 6*72=432");
    assert_eq!(
        packed.len(),
        M * row_bytes,
        "encoded byte length must match M*ceil(K/128)*72"
    );
    // Row payload boundaries: each row's slice equals independent per-row packing.
    for row in 0..M {
        let row_slice = &f32_data[row * K..(row + 1) * K];
        let expected = quantize_hfq4g128(row_slice);
        let got = &packed[row * row_bytes..(row + 1) * row_bytes];
        assert_eq!(
            got, expected,
            "row {row} payload must equal independent quantize_hfq4g128(row) - no cross-row groups"
        );
        // Final group tail lanes: last group has 64 valid + 64 padded values.
        // Padded nibbles must be zero (q=0) so the kernel's tail predicate is safe.
        let last_group_off = row * row_bytes + 5 * 72;
        // Header: 4B scale, 4B min, then 64B nibbles.
        let _scale = f32::from_le_bytes(
            packed[last_group_off..last_group_off + 4]
                .try_into()
                .unwrap(),
        );
        let _min = f32::from_le_bytes(
            packed[last_group_off + 4..last_group_off + 8]
                .try_into()
                .unwrap(),
        );
        // Nibbles: 64 bytes, each byte packs 2 nibbles. First 32 bytes = 64 valid values, second 32 = 64 padded.
        for byte_idx in 32..64 {
            let byte = packed[last_group_off + 8 + byte_idx];
            let lo = byte & 0x0F;
            let hi = (byte >> 4) & 0x0F;
            assert_eq!(
                lo, 0,
                "row {row} last group padded lo nibble must be 0 (byte {byte_idx})"
            );
            assert_eq!(
                hi, 0,
                "row {row} last group padded hi nibble must be 0 (byte {byte_idx})"
            );
        }
    }
    packed
}

#[cfg(test)]
mod hfq4g128_pipeline_roundtrip_tests {
    use super::hfq4g128_2d_pipeline_roundtrip_m704;

    #[test]
    fn pipeline_roundtrip_m704_proves_row_boundaries_and_tail_lanes() {
        let packed = hfq4g128_2d_pipeline_roundtrip_m704();
        // Also verify the public function's byte length contract directly.
        const M: usize = 4;
        const K: usize = 704;
        assert_eq!(packed.len(), M * K.div_ceil(128) * 72);
    }
}

#[cfg(test)]
mod route_sku_stamp_tests {
    use super::route_sku_for_recipe;

    #[test]
    fn stamps_mq4r_and_mq4rs_only_for_the_moe_no_q8_router_mq4_recipe() {
        // (is_moe_like, no_q8_router, mq4_format, mq4v2_symmetric, down_sym)
        assert_eq!(
            route_sku_for_recipe(true, true, true, false, false),
            Some("mq4r")
        );
        assert_eq!(
            route_sku_for_recipe(true, true, true, true, false),
            Some("mq4r")
        );
        assert_eq!(
            route_sku_for_recipe(true, true, true, false, true),
            Some("mq4r")
        );
        assert_eq!(
            route_sku_for_recipe(true, true, true, true, true),
            Some("mq4rs")
        );
        // Dense models, the Q8 fixed tier, and non-MQ4 formats are never stamped.
        assert_eq!(route_sku_for_recipe(false, true, true, true, true), None);
        assert_eq!(route_sku_for_recipe(true, false, true, true, true), None);
        assert_eq!(route_sku_for_recipe(true, true, false, true, true), None);
    }
}

/// Routed-expert AWQ exponent contract.
///
/// `handle_moe_expert_3d` keeps the caller's fixed `--awq-alpha` for routed
/// experts; the `--awq-a4-aware` search must not choose their exponent
/// (https://github.com/warpfront/hipfire/pull/1065). Under `--format mq4` /
/// `mq4v2` the AWQ arm writes qt44, and a `--mq4v2-symmetric --awq` MoE build
/// can reach the quantized-activation grouped prefill. The test pins the call
/// site through the real handler: the emitted weight bytes and the per-expert
/// sidecars are recomputed from the fixed-alpha formula, which fails as soon
/// as the search is wired back in for a fixture the two surrogates disagree on.
#[cfg(test)]
mod moe_expert_awq_alpha_tests {
    use super::*;
    use crate::calibration::{
        awq_pre_scale_weights, awq_scales_to_f16_bytes, compute_a4_aware_awq_scales,
        compute_awq_scales, AWQ_A4_AWARE, AWQ_A4_SHIPPED_ALPHAS, AWQ_ALPHA,
    };
    use crate::gguf_input::GgufFile;
    use crate::quant_fwht::quantize_mq4g256;

    const N_EXP: usize = 4;
    const M: usize = 64;
    const K: usize = 512;
    /// Stacked-expert parent, as the quantizer names it; the emitted per-expert
    /// tensors are `{EXPERTS_STEM}.{e}.down_proj.weight` plus its
    /// `awq_scale.weight` sidecar.
    const EXPERTS_STEM: &str = "model.language_model.layers.0.mlp.experts";
    /// Set in the re-executed child (see [`in_child_process`]).
    const CHILD_ENV: &str = "MOE_EXPERT_AWQ_ALPHA_TESTS_CHILD";

    /// Runs `body` in a fresh copy of this test binary, filtered to `test`.
    ///
    /// `AWQ_ALPHA` and `AWQ_A4_AWARE` are process-global `OnceLock`s: the
    /// handler reads them and a test cannot unset them. Arming them in the
    /// shared test process would turn AWQ (and the A4 search) on for every
    /// later test in this binary that reaches `handle_moe_expert_3d` or
    /// `handle_main_quant` with an imatrix, so whether those tests pass would
    /// depend on scheduling.
    fn in_child_process(test: &str, body: impl FnOnce()) {
        if std::env::var_os(CHILD_ENV).is_some() {
            body();
            return;
        }
        let module = module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, rest)| rest);
        let name = format!("{module}::{test}");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name.as_str(), "--exact", "--test-threads=1", "--nocapture"])
            .env(CHILD_ENV, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "child `{name}` failed:\n{stdout}\n{stderr}"
        );
        assert!(
            stdout.contains("test result: ok. 1 passed"),
            "child did not run `{name}`:\n{stdout}"
        );
    }

    /// Byte equality that reports where the encodings diverge instead of
    /// printing both payloads.
    fn assert_bytes_eq(got: &[u8], want: &[u8], what: &str) {
        if got != want {
            let first = got
                .iter()
                .zip(want)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(want.len()));
            panic!(
                "{what}: {} vs {} bytes, first difference at byte {first}",
                got.len(),
                want.len()
            );
        }
    }

    /// Deterministic expert weights: no libm, no RNG dependency.
    fn weights(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / 8388608.0 - 1.0) * 0.02
            })
            .collect()
    }

    /// Per-expert activation profiles spanning the dynamic ranges that move the
    /// A4 surrogate: flat, one hot channel, long-tailed, and two-level.
    fn profile(kind: usize) -> Vec<f32> {
        (0..K)
            .map(|j| {
                let j = j as f32;
                match kind {
                    0 => 1.0 + (j % 7.0) * 0.01,
                    1 => {
                        if j < 8.0 {
                            400.0
                        } else {
                            0.5 + (j % 11.0) * 0.02
                        }
                    }
                    2 => 0.05 * (1.0 + j).ln_1p() + 0.02,
                    _ => {
                        if (j as usize) % 64 < 32 {
                            30.0
                        } else {
                            0.2
                        }
                    }
                }
            })
            .collect()
    }

    /// Minimal GGUF v3 with no metadata (so the data section aligns to 32) and
    /// one 2-D F32 tensor of shape `[k, n]` — the layout
    /// `imatrix_in_sum2_for_parent` reads.
    fn write_imatrix_2d(dir: &Path, name: &str, k: usize, n: usize, data: &[f32]) -> PathBuf {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(k as u64).to_le_bytes());
        out.extend_from_slice(&(n as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        out.extend_from_slice(&0u64.to_le_bytes());
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for value in data {
            out.extend_from_slice(&value.to_le_bytes());
        }
        let path = dir.join("imatrix.gguf");
        std::fs::write(&path, out).unwrap();
        path
    }

    /// Minimal single-tensor F32 safetensors file. `handle_moe_expert_3d`
    /// only needs it for its post-batch `drop_tensor_pages` call; the weights
    /// themselves arrive as `raw_data`.
    fn write_safetensors(dir: &Path, name: &str, data: &[f32]) -> SafetensorsFile {
        let mut header = format!(
            r#"{{"{name}":{{"dtype":"F32","shape":[{N_EXP},{M},{K}],"data_offsets":[0,{}]}}}}"#,
            data.len() * 4
        );
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for value in data {
            out.extend_from_slice(&value.to_le_bytes());
        }
        let path = dir.join("model.safetensors");
        std::fs::write(&path, out).unwrap();
        SafetensorsFile::open(&path).unwrap()
    }

    /// One expert's activation row. GGUF lists `ne0` first and `ne0` is the
    /// fastest axis, so a `[K, N_EXP]` F32 tensor is expert-major:
    /// `table[expert * K + j]`.
    fn row(table: &[f32], expert: usize) -> Vec<f32> {
        table[expert * K..(expert + 1) * K].to_vec()
    }

    /// The stacked `down_proj` fixture: per-expert in_sum2 rows (`table`), the
    /// expert weights, and the imatrix GGUF + safetensors files on disk.
    struct Fixture {
        _dir: tempfile::TempDir,
        parent: String,
        table: Vec<f32>,
        experts: Vec<Vec<f32>>,
        raw: Vec<u8>,
        imatrix: PathBuf,
        st_files: [SafetensorsFile; 1],
    }

    fn fixture() -> Fixture {
        let parent = format!("{EXPERTS_STEM}.down_proj");
        let mut table = vec![0.0f32; K * N_EXP];
        for e in 0..N_EXP {
            table[e * K..(e + 1) * K].copy_from_slice(&profile(e));
        }
        let dir = tempfile::tempdir().unwrap();
        let imatrix = write_imatrix_2d(
            dir.path(),
            "blk.0.ffn_down_exps.weight.in_sum2",
            K,
            N_EXP,
            &table,
        );
        let experts: Vec<Vec<f32>> = (0..N_EXP)
            .map(|e| weights(0x9e37_79b9_7f4a_7c15 + e as u64, M * K))
            .collect();
        let raw: Vec<u8> = experts
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let st_files = [write_safetensors(dir.path(), &parent, &experts.concat())];
        Fixture {
            _dir: dir,
            parent,
            table,
            experts,
            raw,
            imatrix,
            st_files,
        }
    }

    /// The real handler on the fixture, with the imatrix loaded and every
    /// format, GPTQ and route selector off.
    fn run_handler(f: &Fixture) -> Vec<HfqTensor> {
        run_handler_with(f, false)
    }

    /// [`run_handler`] with `use_mq4v2` (set by `--format mq4` / `mq4v2`) under
    /// the caller's control.
    fn run_handler_with(f: &Fixture, use_mq4v2: bool) -> Vec<HfqTensor> {
        let gguf = GgufFile::open(&f.imatrix).unwrap();
        let mut hfq_tensors = Vec::new();
        let mut quantized_params = 0u64;
        let mut spill: Option<TensorSpill> = None;
        let meta = TensorMeta {
            dtype: "F32".to_string(),
            shape: vec![N_EXP, M, K],
            data_offsets: [0, f.raw.len()],
        };
        let ctx = PerTensorCtx {
            name: &f.parent,
            file_idx: 0,
            n_elements: N_EXP * M * K,
            arch_id: 6,
            is_vision: false,
        };
        let handled = handle_moe_expert_3d(
            &ctx,
            &meta,
            &f.raw,
            false,
            false,
            &HashMap::new(),
            &std::collections::HashSet::new(),
            &Some(gguf),
            &None,
            false,
            0.0,
            &None,
            // `use_gptq_e8` .. `moe_expert_down_sym`, 27 selectors: every
            // format, GPTQ and route flag off (bar `use_mq4v2`, the 4th), so
            // this is the plain record whose only live arm is per-expert AWQ
            // (which needs just an imatrix, the fixed alpha and `supports_g256`).
            false,
            false,
            false,
            use_mq4v2,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            &None,
            false,
            &None,
            reap_overlay::ReapArch::Qwen35,
            &f.st_files,
            &HashMap::new(),
            &mut hfq_tensors,
            &mut quantized_params,
            &mut spill,
        );
        assert!(handled, "the stacked-expert handler must claim this tensor");
        hfq_tensors
    }

    /// Without `--awq` (`AWQ_ALPHA` unset) an imatrix alone emits plain MQ4G256
    /// experts and no sidecars. Runs in this (shared) test process, so it also
    /// fails if a sibling test leaks the AWQ globals into it.
    #[test]
    fn routed_experts_without_the_awq_flag_get_no_awq() {
        assert!(
            AWQ_ALPHA.get().is_none() && AWQ_A4_AWARE.get().is_none(),
            "the AWQ globals are armed in the shared test process"
        );
        let f = fixture();
        let tensors = run_handler(&f);
        assert_eq!(tensors.len(), N_EXP, "one weight each, no sidecars");
        let signs1 = crate::quant_fwht::gen_fwht_signs(42, 256);
        let signs2 = crate::quant_fwht::gen_fwht_signs(1042, 256);
        for e in 0..N_EXP {
            let weight = tensors
                .iter()
                .find(|t| t.name == format!("{EXPERTS_STEM}.{e}.down_proj.weight"))
                .unwrap_or_else(|| panic!("expert {e} weight missing"));
            assert_eq!(weight.quant_type, QuantType::MQ4G256);
            assert_bytes_eq(
                &weight.data,
                &quantize_mq4g256(&f.experts[e], &signs1, &signs2),
                &format!("expert {e} weight bytes"),
            );
        }
    }

    #[test]
    fn routed_experts_keep_the_fixed_alpha_when_the_a4_search_is_armed() {
        in_child_process(
            "routed_experts_keep_the_fixed_alpha_when_the_a4_search_is_armed",
            routed_experts_keep_the_fixed_alpha_body,
        );
    }

    fn routed_experts_keep_the_fixed_alpha_body() {
        // Process-global and write-once; this runs in its own child process
        // (`in_child_process`), so arming them reaches no other test.
        let _ = AWQ_A4_AWARE.set(true);
        assert_eq!(AWQ_A4_AWARE.get().copied(), Some(true));
        // The handler reads the same global; whatever it resolves to is the
        // alpha the frozen artifact must reproduce.
        let fixed_alpha = *AWQ_ALPHA.get_or_init(|| 0.55);
        let f = fixture();
        let hfq_tensors = run_handler(&f);
        // `HIPFIRE_AWQ_EXPERTS=none` (env or config) is a documented opt-out of
        // `expert_awq_active`. Honor it rather than failing on a path the host
        // disarmed, but still pin what that configuration must emit.
        let expert_awq_disabled = hipfire_config::developer_var("HIPFIRE_AWQ_EXPERTS")
            .ok()
            .as_deref()
            == Some("none");
        if expert_awq_disabled {
            assert_eq!(
                hfq_tensors.len(),
                N_EXP,
                "HIPFIRE_AWQ_EXPERTS=none must emit weights without sidecars"
            );
            assert!(hfq_tensors
                .iter()
                .all(|t| t.quant_type == QuantType::MQ4G256));
            return;
        }
        assert_eq!(
            hfq_tensors.len(),
            2 * N_EXP,
            "one weight + one sidecar each"
        );

        let signs1 = crate::quant_fwht::gen_fwht_signs(42, 256);
        let signs2 = crate::quant_fwht::gen_fwht_signs(1042, 256);
        let mut a4_differs = 0usize;
        for e in 0..N_EXP {
            let in_sum2 = row(&f.table, e);
            let scales = compute_awq_scales(&in_sum2, fixed_alpha);

            let mut scaled = f.experts[e].clone();
            awq_pre_scale_weights(&mut scaled, M, K, &scales);
            let expected_weight = quantize_mq4g256(&scaled, &signs1, &signs2);
            let expected_sidecar = awq_scales_to_f16_bytes(&scales);

            let weight = hfq_tensors
                .iter()
                .find(|t| t.name == format!("{EXPERTS_STEM}.{e}.down_proj.weight"))
                .unwrap_or_else(|| panic!("expert {e} weight missing"));
            assert_eq!(weight.quant_type, QuantType::MQ4G256);
            assert_eq!(weight.group_size, 256);
            assert_bytes_eq(
                &weight.data,
                &expected_weight,
                &format!("expert {e} weight bytes"),
            );

            let sidecar = hfq_tensors
                .iter()
                .find(|t| t.name == format!("{EXPERTS_STEM}.{e}.down_proj.awq_scale.weight"))
                .unwrap_or_else(|| panic!("expert {e} sidecar missing"));
            assert_eq!(sidecar.quant_type, QuantType::F16);
            assert_eq!(sidecar.shape, vec![K as u32]);
            assert_bytes_eq(
                &sidecar.data,
                &expected_sidecar,
                &format!("expert {e} sidecar bytes"),
            );

            // The fixture must discriminate: at least one expert's qt44+A4
            // choice is not the fixed exponent, so re-wiring the search into
            // this arm changes bytes and fails the equality above.
            let a4 = compute_a4_aware_awq_scales(
                &f.parent,
                &in_sum2,
                &f.experts[e],
                M,
                K,
                &signs1,
                &signs2,
                &AWQ_A4_SHIPPED_ALPHAS,
            );
            if a4.alpha != fixed_alpha {
                a4_differs += 1;
                assert_ne!(
                    awq_scales_to_f16_bytes(&a4.scales),
                    expected_sidecar,
                    "expert {e}: A4 pick must encode differently"
                );
            }
        }
        assert!(
            a4_differs > 0,
            "fixture does not discriminate: the A4 search picked the fixed alpha for every expert"
        );
    }

    #[test]
    fn awq_routed_experts_honor_mq4v2() {
        in_child_process(
            "awq_routed_experts_honor_mq4v2",
            awq_routed_experts_honor_mq4v2_body,
        );
    }

    /// `--format mq4` / `mq4v2` writes plain routed experts as qt44. The AWQ arm
    /// must too; before the fix it fell through to the qt13 encoder whenever
    /// `awq_scales` was set.
    fn awq_routed_experts_honor_mq4v2_body() {
        let fixed_alpha = *AWQ_ALPHA.get_or_init(|| 0.55);
        let f = fixture();
        let hfq_tensors = run_handler_with(&f, true);
        if hipfire_config::developer_var("HIPFIRE_AWQ_EXPERTS")
            .ok()
            .as_deref()
            == Some("none")
        {
            assert!(hfq_tensors
                .iter()
                .all(|t| t.quant_type == QuantType::MQ4G256V2));
            return;
        }
        assert_eq!(
            hfq_tensors.len(),
            2 * N_EXP,
            "one weight + one sidecar each"
        );
        let signs1 = crate::quant_fwht::gen_fwht_signs(42, 256);
        let signs2 = crate::quant_fwht::gen_fwht_signs(1042, 256);
        for e in 0..N_EXP {
            let scales = compute_awq_scales(&row(&f.table, e), fixed_alpha);
            let mut scaled = f.experts[e].clone();
            awq_pre_scale_weights(&mut scaled, M, K, &scales);
            let weight = hfq_tensors
                .iter()
                .find(|t| t.name == format!("{EXPERTS_STEM}.{e}.down_proj.weight"))
                .unwrap_or_else(|| panic!("expert {e} weight missing"));
            assert_eq!(weight.quant_type, QuantType::MQ4G256V2, "expert {e} codec");
            assert_eq!(weight.group_size, 256);
            assert_bytes_eq(
                &weight.data,
                &quantize_mq4g256v2_selected(&scaled, M, K, &signs1, &signs2),
                &format!("expert {e} weight bytes"),
            );
            let sidecar = hfq_tensors
                .iter()
                .find(|t| t.name == format!("{EXPERTS_STEM}.{e}.down_proj.awq_scale.weight"))
                .unwrap_or_else(|| panic!("expert {e} sidecar missing"));
            assert_bytes_eq(
                &sidecar.data,
                &awq_scales_to_f16_bytes(&scales),
                &format!("expert {e} sidecar bytes"),
            );
        }
    }
}

/// `HIPFIRE_MOE_TIER_MAP` / `HIPFIRE_MOE_GRADED` with `--awq --imatrix`: a
/// routed expert's `awq_scale` sidecar tells the runtime to divide x by `s`, so
/// it must ship if and only if that expert's weights were pre-scaled by `s`.
/// Before the fix the tier-map and graded arms encoded un-scaled weights but
/// still emitted the sidecar (`awq_scales` was computed for every expert).
///
/// The tests run the REAL `handle_moe_expert_3d`. `AWQ_ALPHA` is a write-once
/// global, so each test re-executes itself in a child process that arms it,
/// keeping AWQ off for every other test in this binary.
#[cfg(test)]
mod moe_expert_awq_sidecar_tests {
    use super::*;
    use safetensors::tensor::{serialize_to_file, TensorView};
    use safetensors::Dtype;
    use std::collections::HashMap;

    const LAYER: usize = 3;
    const NAME: &str = "model.language_model.layers.3.mlp.experts.down_proj";
    const PARENT: &str = "model.language_model.layers.3.mlp.experts.";
    const N_EXP: usize = 4;
    const M: usize = 8;
    const K: usize = 256;
    const ALPHA: f32 = 0.5;
    const CHILD_ENV: &str = "HIPFIRE_TEST_MOE_AWQ_SIDECAR_CHILD";

    fn synth_bf16() -> Vec<u8> {
        (0..N_EXP * M * K)
            .flat_map(|i| {
                let v = (((i * 37 + (i / 7) * 11) % 211) as f32 - 105.0) * 0.003;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    /// Expert-major `[e * K + j]`, strongly non-uniform so `s` is far from 1.
    fn in_sum2() -> Vec<f32> {
        (0..N_EXP * K)
            .map(|i| 0.05 + ((i * 29 + (i / K) * 13) % 97) as f32 * 0.37)
            .collect()
    }

    /// Minimal GGUF v3 imatrix: one 2-D F32 `in_sum2` tensor, dims `[K, N_EXP]`.
    fn write_imatrix(dir: &Path) -> PathBuf {
        let name = format!("blk.{LAYER}.ffn_down_exps.weight.in_sum2");
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(K as u64).to_le_bytes());
        out.extend_from_slice(&(N_EXP as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        out.extend_from_slice(&0u64.to_le_bytes());
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for v in in_sum2() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let path = dir.join("imatrix.gguf");
        std::fs::write(&path, out).unwrap();
        path
    }

    /// Re-run `test` in a child process with `AWQ_ALPHA` armed; in the child,
    /// run `body`.
    fn in_awq_child(test: &str, body: impl FnOnce()) {
        if std::env::var_os(CHILD_ENV).is_some() {
            let _ = AWQ_ALPHA.set(ALPHA);
            assert_eq!(AWQ_ALPHA.get().copied(), Some(ALPHA));
            body();
            return;
        }
        let module = module_path!().split_once("::").map(|(_, m)| m).unwrap();
        let full = format!("{module}::{test}");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([full.as_str(), "--exact", "--nocapture", "--test-threads=1"])
            .env(CHILD_ENV, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "child `{full}` failed\n--- stdout\n{stdout}\n--- stderr\n{stderr}"
        );
    }

    fn run(tier_map: Option<HashMap<(usize, usize), QuantType>>, graded: bool) -> Vec<HfqTensor> {
        for var in [
            "HIPFIRE_AWQ_EXPERTS",
            "HIPFIRE_MOE_EXPERTS_MQ6",
            "HIPFIRE_MOE_DOWN_MQ6",
            "HIPFIRE_MOE_EXPERTS_MQ5",
            "HIPFIRE_MOE_DOWN_MQ5",
        ] {
            assert!(hipfire_config::developer_var(var).is_err(), "{var} is set");
        }
        let dir = tempfile::tempdir().unwrap();
        let st_path = dir.path().join("experts.safetensors");
        let bf16 = synth_bf16();
        let view = TensorView::new(Dtype::BF16, vec![N_EXP, M, K], &bf16).unwrap();
        serialize_to_file([(NAME, view)], None, &st_path).unwrap();
        let st_files = vec![SafetensorsFile::open(&st_path).unwrap()];
        let (meta, raw_data) = st_files[0].tensor_data(NAME).unwrap();
        let imx_path = write_imatrix(dir.path());
        let imatrix = Some(gguf_input::GgufFile::open(&imx_path).unwrap());
        let ctx = PerTensorCtx {
            name: NAME,
            file_idx: 0,
            n_elements: N_EXP * M * K,
            arch_id: 5,
            is_vision: false,
        };
        let mut hfq_tensors: Vec<HfqTensor> = Vec::new();
        let mut quantized_params = 0u64;
        let mut spill: Option<TensorSpill> = None;
        let handled = handle_moe_expert_3d(
            &ctx,
            meta,
            raw_data,
            true,
            false,
            &HashMap::new(),
            &std::collections::HashSet::new(),
            &imatrix,
            &tier_map,
            graded,
            0.25,
            &None,
            false, // use_gptq_e8
            false, // use_mq6g256
            false, // use_mq4g256
            true,  // use_mq4v2 (`--format mq4`)
            false, // use_mq4v2_lloyd
            false, // use_mq4_mq6exp
            false, // use_mq4_mq2lloydexp
            false, // use_mq4_mq2glexp
            false, // use_mq4_mq2lloyd_native
            false, // use_mq4_mq2lloyd_kmap
            false, // use_mq4_mq2lloyd_imatrix
            false, // use_mq4_mq3lloyd_kmap
            false, // use_mq4_mqlloyd_tiered
            false, // use_mq4_mqlloyd_antirez
            false, // use_mq4_mqlloyd_antirez_gptq
            false, // use_mq4_mq2lloyd_gptq_all
            false, // use_mq5g256
            false, // use_hfq6
            false, // use_hfq4g256
            false, // use_hfq_mixed
            false, // use_mfp4e8
            false, // use_mfp4e8soa
            false, // use_mq3g256
            false, // use_mq2g256_lloyd
            false, // use_mq3g256_lloyd
            false, // routed_gl
            false, // moe_expert_down_sym
            &Some(imx_path.clone()),
            false,
            &None,
            reap_overlay::ReapArch::Qwen35,
            &st_files,
            &HashMap::new(),
            &mut hfq_tensors,
            &mut quantized_params,
            &mut spill,
        );
        assert!(handled, "handler must claim the stacked expert tensor");
        hfq_tensors
    }

    fn encode(qt: QuantType, w: &[f32]) -> Vec<u8> {
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        match qt {
            QuantType::MQ4G256 => quantize_mq4g256(w, &s1, &s2),
            QuantType::MQ4G256V2 => quantize_mq4g256v2_selected(w, M, K, &s1, &s2),
            QuantType::MQ6G256 => quantize_mq6g256(w, &s1, &s2),
            QuantType::MQ3G256Lloyd => quantize_mq3g256_lloyd(w, &s1, &s2),
            QuantType::MQ2G256Lloyd => quantize_mq2g256_lloyd(w, &s1, &s2),
            other => panic!("fixture does not expect {other:?}"),
        }
    }

    /// Asserts, per expert: sidecar present => weights == encode(W·s) and the
    /// sidecar holds s; sidecar absent => weights == encode(W). Returns the
    /// emitted (qt, has_sidecar) per expert.
    fn check_sidecar_iff_prescaled(tensors: &[HfqTensor]) -> Vec<(QuantType, bool)> {
        let bf16 = synth_bf16();
        let imx = in_sum2();
        let by_name: HashMap<&str, &HfqTensor> =
            tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        assert_eq!(by_name.len(), tensors.len(), "duplicate tensor names");
        let n_sidecars = tensors
            .iter()
            .filter(|t| t.name.ends_with(".awq_scale.weight"))
            .count();
        let mut seen = Vec::new();
        for e in 0..N_EXP {
            let w = by_name[format!("{PARENT}{e}.down_proj.weight").as_str()];
            let side = by_name.get(format!("{PARENT}{e}.down_proj.awq_scale.weight").as_str());
            let raw = &bf16[e * M * K * 2..(e + 1) * M * K * 2];
            let unscaled: Vec<f32> = raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect();
            let s = compute_awq_scales(&imx[e * K..(e + 1) * K], ALPHA);
            let mut scaled = unscaled.clone();
            awq_pre_scale_weights(&mut scaled, M, K, &s);
            assert_ne!(
                encode(w.quant_type, &scaled),
                encode(w.quant_type, &unscaled)
            );
            match side {
                Some(sc) => {
                    assert_eq!(
                        sc.data,
                        awq_scales_to_f16_bytes(&s),
                        "expert {e} sidecar bytes"
                    );
                    assert!(
                        w.data == encode(w.quant_type, &scaled),
                        "expert {e} ({:?}) ships an awq_scale sidecar but its weights are not pre-scaled by it (stray sidecar)",
                        w.quant_type
                    );
                }
                None => assert!(
                    w.data == encode(w.quant_type, &unscaled),
                    "expert {e} ({:?}) has no sidecar but its weights are not the plain encode",
                    w.quant_type
                ),
            }
            seen.push((w.quant_type, side.is_some()));
        }
        assert_eq!(
            n_sidecars,
            seen.iter().filter(|(_, s)| *s).count(),
            "orphan sidecar"
        );
        assert_eq!(tensors.len(), N_EXP + n_sidecars);
        seen
    }

    /// Positive control: without tier map / graded, the AWQ arm runs, so every
    /// expert must carry a sidecar AND pre-scaled weights (proves the fixture
    /// really arms expert AWQ, so the tests below cannot pass vacuously). The
    /// fixture sets `use_mq4v2` (`--format mq4`), so the AWQ arm writes qt44.
    #[test]
    fn awq_arm_ships_sidecars_with_prescaled_weights() {
        in_awq_child("awq_arm_ships_sidecars_with_prescaled_weights", || {
            let seen = check_sidecar_iff_prescaled(&run(None, false));
            assert_eq!(seen, vec![(QuantType::MQ4G256V2, true); N_EXP]);
        });
    }

    #[test]
    fn tier_map_experts_ship_no_stray_awq_sidecar() {
        in_awq_child("tier_map_experts_ship_no_stray_awq_sidecar", || {
            let map = HashMap::from([
                ((LAYER, 0), QuantType::MQ4G256),
                ((LAYER, 1), QuantType::MQ3G256Lloyd),
                ((LAYER, 2), QuantType::MQ6G256),
                // expert 3 unmapped -> MQ4G256 fallback
            ]);
            let seen = check_sidecar_iff_prescaled(&run(Some(map), false));
            assert_eq!(
                seen,
                vec![
                    (QuantType::MQ4G256, false),
                    (QuantType::MQ3G256Lloyd, false),
                    (QuantType::MQ6G256, false),
                    (QuantType::MQ4G256, false),
                ]
            );
        });
    }

    /// No `.counts` in the fixture imatrix, so graded sends every expert to
    /// MQ2-Lloyd.
    #[test]
    fn graded_experts_ship_no_stray_awq_sidecar() {
        in_awq_child("graded_experts_ship_no_stray_awq_sidecar", || {
            let seen = check_sidecar_iff_prescaled(&run(None, true));
            assert_eq!(seen, vec![(QuantType::MQ2G256Lloyd, false); N_EXP]);
        });
    }
}
