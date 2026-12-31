// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

use std::path::PathBuf;

use clap::{Parser, ValueEnum};

/// Routed-expert `down_proj` codec override (`--moe-expert-down`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum MoeExpertDown {
    /// Symmetric MQ4G128V2 (qt53): row-local per-128 groups, 68 B each.
    #[value(name = "mq4g128v2-symmetric")]
    Mq4g128v2Symmetric,
}

/// Routed-expert grid of the Qwen4 producer (`--qwen4-expert-grid`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum Qwen4ExpertGrid {
    /// The production asymmetric per-128 encoder.
    Asymmetric,
    /// Symmetric RTN, `z = f16(-8 s)`.
    Symmetric,
    /// 6.125 bpw symmetric planar W6 (`W6G256` qt=62 gate/up + `W6G128` qt=63 down, `sc*(q-32)`).
    W6,
    /// 5.125 bpw symmetric planar W5 (`W5G256` qt=64 gate/up + `W5G128` qt=65 down, `sc*(q-16)`).
    W5,
    /// Per-layer hybrid: layers in `--qwen4-w6-layers` pack symmetric planar W6 (`W6G256`/`W6G128`),
    /// remaining trunk layers pack symmetric MQ4 (`MQ4G256V2`/`MQ4G128V2`, calibrated via `--qwen4-expert-codes`).
    HybridW6,
}

/// Candidate grid for the A4-aware AWQ alpha search (`--awq-a4-grid`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum AwqA4Grid {
    /// The grid every A4-aware recipe has used: 0.35/0.45/0.55/0.65/0.75.
    Shipped,
    /// Adds the low band 0.05/0.15/0.25 and drops 0.45/0.65.
    Wide,
}

impl AwqA4Grid {
    pub(crate) fn alphas(self) -> &'static [f32] {
        match self {
            AwqA4Grid::Shipped => &crate::calibration::AWQ_A4_SHIPPED_ALPHAS,
            AwqA4Grid::Wide => &crate::calibration::AWQ_A4_WIDE_ALPHAS,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "hipfire-quantize",
    version,
    about = "Quantize Hugging Face safetensors into Hipfire HFQ",
    after_help = "SUBCOMMANDS:\n  ple-hot-rank  Rank Qwen4 PLE rows over a corpus and write the <model>.plehot \
                  hot-row sidecar (run `hipfire-quantize ple-hot-rank --help`)\n  \
                  ple-hot-pack  Cut the <model>.plehotrows hot-row pack from a model and its \
                  .plehot sidecar (run `hipfire-quantize ple-hot-pack --help`)\n  \
                  trunk-overlay  Build the <model>.trunk-overlay QT44 overlay sidecar for a base \
                  model (run `hipfire-quantize trunk-overlay --help`)\n  \
                  hc8  Build the <model>.hc8 8-bit hyper-connection mixer sidecar for a Flash-Next \
                  base model (run `hipfire-quantize hc8 build --help`)",
    group = clap::ArgGroup::new("awq_a4_search")
        .args(["awq_a4_aware", "awq_a4_route_c2"])
        .multiple(false)
)]
pub(crate) struct QuantizeArgs {
    /// Hugging Face model directory or model ID. A GGUF weight file is
    /// refused (GGUF weight input was removed in 0.5.0; use llama.cpp for GGUF). For
    /// `--qwen4-flash-next`, use a local directory/file or the immutable
    /// remote form `hf://OWNER/REPO@40_HEX_REVISION`; floating refs such as
    /// `main`, tags, and short revisions are rejected. Not used by
    /// `--flux-pipe`, which names its own input.
    #[arg(
        long,
        value_name = "PATH_OR_MODEL_ID",
        required_unless_present = "flux_pipe"
    )]
    pub input: Option<String>,

    /// Produce the native Qwen4/Qwen3.8-Flash-Next streaming artifact.  This
    /// transactional text path includes typed PLE metadata, all PLE shards,
    /// and native MTP experts.  It reads no legacy recipe flags: imatrix, AWQ,
    /// symmetric-requant, tier and Hessian controls are refused, not ignored.
    /// Combine with `--vision-only` to produce only the vision companion;
    /// remote sources fetch only its shard headers and visual payload ranges.
    #[arg(long, conflicts_with = "flux_pipe")]
    pub qwen4_flash_next: bool,
    /// With `--qwen4-flash-next`: write the routed experts from the solved
    /// records in DIR (`hipfire-quantize qwen4-gptq3 solve --out DIR`) instead
    /// of encoding them from the BF16 source. A record is already the final
    /// code and scale of every weight; an expert without a record (a layer
    /// that was not solved, or the native MTP experts) is encoded by the
    /// symmetric RTN encoder and counted in the summary. The production
    /// layout (qt44 gate/up, qt53 down) is unchanged and the calibration
    /// provenance is recorded in the artifact metadata.
    #[arg(
        long,
        value_name = "DIR",
        requires = "qwen4_flash_next",
        conflicts_with = "vision_only"
    )]
    pub qwen4_expert_codes: Option<PathBuf>,
    /// With `--qwen4-flash-next --qwen4-expert-grid hybrid-w6`: comma-separated layer indices or
    /// inclusive ranges packed in 6.125 bpw W6 (e.g. `14,17,20-39`); all other trunk layers use MQ4.
    #[arg(
        long,
        value_name = "LIST",
        requires = "qwen4_flash_next",
        conflicts_with = "vision_only"
    )]
    pub qwen4_w6_layers: Option<String>,
    /// With `--qwen4-flash-next`: the grid of the routed experts. `asymmetric`
    /// (the default) is the unchanged production encoder. `symmetric` encodes
    /// every routed expert (trunk and native MTP) with the symmetric RTN encoder
    /// (`z = f16(-8 s)`, same qt44/qt53 layout) and stamps the calibration
    /// provenance `rtn-sym` in the artifact metadata. `--qwen4-expert-codes`
    /// implies `symmetric` and refuses `asymmetric`.
    #[arg(
        long,
        value_enum,
        value_name = "GRID",
        requires = "qwen4_flash_next",
        conflicts_with = "vision_only"
    )]
    pub qwen4_expert_grid: Option<Qwen4ExpertGrid>,
    /// With `--qwen4-flash-next`: optional separate grid for `down_proj` (defaults to
    /// `--qwen4-expert-grid`), enabling asymmetric `(gate_up, down)` expert pairs.
    /// Note: loading layers where `down` differs in width from `gate_up` requires the
    /// asymmetric expert runtime dispatch in PR #1456 (earlier runtimes refuse mixed-width
    /// layers at load time).
    #[arg(
        long,
        value_enum,
        value_name = "GRID",
        requires = "qwen4_flash_next",
        conflicts_with = "vision_only"
    )]
    pub qwen4_expert_down_grid: Option<Qwen4ExpertGrid>,
    /// Per-layer `(gate_up, down)` routed-expert grid map file for RCO-style mixed precision.
    /// Each non-empty non-`#` line has `<layer_or_range>: <gate_up_grid> <down_grid> [codes_dir]`
    /// where each grid is one of `mq4`, `w5`, `w6` (e.g. `0-15: mq4 w5`, `38: w5 w6`).
    /// Note: layers where `gate_up_grid != down_grid` require the asymmetric runtime dispatch
    /// in PR #1456 (earlier runtimes refuse mixed-width layers at load time).
    #[arg(
        long,
        value_name = "FILE",
        requires = "qwen4_flash_next",
        conflicts_with = "vision_only"
    )]
    pub qwen4_layer_map: Option<PathBuf>,
    /// Repeatable `<grid>=<dir>` code-directory bindings for `--qwen4-layer-map`, where `<grid>`
    /// is one of `mq4`, `w5`, `w6` (optionally suffixed `_gu` or `_down` to bind only
    /// `gate_up_proj` or `down_proj`).
    #[arg(
        long,
        value_name = "GRID=DIR",
        requires = "qwen4_flash_next",
        conflicts_with = "vision_only"
    )]
    pub qwen4_grid_codes: Vec<String>,
    /// Explicit non-production bounded fixture mode for exercising the full
    /// transactional writer with a compact local component. Production remains
    /// the default and keeps the pinned checkpoint admission counts.
    #[arg(long, value_name = "MODE", default_value = "production",
          value_parser = ["production", "compact-fixture"])]
    pub qwen4_component_mode: String,
    /// Select a dedicated recipe converter.  `stock-fp8` converts the stock
    /// Qwen3.8-Flash-Next FP8 checkpoint (a directory holding `fp8.sha256`)
    /// into an FP8-passthrough Qwen4 artifact plus `<output>.receipt.json`;
    /// it selects its own route, so `--qwen4-flash-next` is not given.
    /// `--qwen4-component-mode compact-fixture` is the only other flag read;
    /// legacy recipe flags, `--format` and the other routes are refused.
    /// `stock-fp8-mtp-sidecar` builds the `<model>.mtp` MTP head sidecar of
    /// such an artifact from the same checkpoint: `--input <dir> --base
    /// <model.hfq> [--base-sha256 HEX] [--output PATH]`; it reads no other flag.
    #[arg(long, value_name = "RECIPE", value_parser = ["stock-fp8", "stock-fp8-mtp-sidecar"],
          conflicts_with_all = ["qwen4_flash_next", "flux_pipe", "mq4v2_final_codes",
                                "mq3v2_final_codes", "mq2v2_final_codes", "reap_overlay"])]
    pub recipe: Option<String>,
    /// `--recipe stock-fp8-mtp-sidecar`: the stock-FP8 AR artifact the
    /// sidecar extends. `--format inkling2-dspark-bf16`: the Inkling-2 trunk
    /// HFQ (legacy or XTS) the DSpark sidecar pairs with.
    #[arg(long, value_name = "MODEL_HFQ")]
    pub base: Option<String>,
    /// `--recipe stock-fp8-mtp-sidecar` / `--format inkling2-dspark-bf16`:
    /// refuse a base whose whole-file SHA-256 is not this value (64 hex digits).
    #[arg(long = "base-sha256", value_name = "HEX")]
    pub base_sha256: Option<String>,
    /// Developer-only (build feature `qwen4-dev-profiles`): produce a COMPLETE
    /// tiny local Qwen4 checkpoint from a local safetensors directory whose
    /// config.json carries a `hipfire_profile` developer marker.
    /// `source-exact` stores every tensor as its BF16 source bytes; `packed`
    /// quantizes each role to the format its runtime consumer supports.  The
    /// pinned Flash-Next production profile and `hf://` inputs are refused.
    /// Exclusive with `--qwen4-flash-next` and `--qwen4-component-mode`.
    #[cfg(feature = "qwen4-dev-profiles")]
    #[arg(long, value_name = "ENCODING",
          conflicts_with_all = ["qwen4_flash_next", "qwen4_component_mode", "flux_pipe", "recipe"],
          value_parser = ["source-exact", "packed"])]
    pub qwen4_dev_tiny: Option<String>,

    /// Destination HFQ file.  With `--recipe stock-fp8-mtp-sidecar` it
    /// defaults to `<base file name>.mtp` beside the base; with `--format
    /// inkling2-dspark-bf16` to `<base stem>-dspark.<ext>` beside it.
    #[arg(
        long,
        value_name = "PATH",
        required_unless_present = "base",
        default_value = ""
    )]
    pub output: String,

    /// Quantization recipe or wire format.
    #[arg(long, default_value = "q8f16")]
    pub format: String,

    /// `--format nemochonk` only: carrier for the dense trunk tensors.
    #[arg(long, value_name = "TYPE", default_value = "q8f16",
          value_parser = ["q8f16", "bf16"])]
    pub trunk_quant: String,

    /// Rayon worker threads (defaults to 80% of available cores).
    #[arg(long, env = "HIPFIRE_QUANT_THREADS", value_name = "N")]
    pub threads: Option<usize>,

    /// `--format maple` only: carrier for `lm_head.weight`.
    ///
    /// Maple's head is dense over the full 151,936-row vocab and is read in its
    /// ENTIRETY every decoded token — 622 MB of BF16 at 205 GB/s, 90% of this
    /// box's achievable DRAM bandwidth and 36% of the decode token. It is the
    /// only bandwidth-bound part of the model, so this carrier is a decode-speed
    /// decision, not a fidelity one.
    ///
    /// Default is `q8` (331 MB). Measured on gfx1151 against a bf16 reference
    /// (2048 teacher-forced tokens): q8 and bf16 heads give the IDENTICAL mean
    /// KL of 0.0511, but q8 decodes 23% faster (144.6 vs 117.6 tok/s). A bf16
    /// head is therefore strictly dominated -- it costs throughput and buys
    /// exactly zero accuracy. mq4v2 (qt=44, 4.25 bpw, FWHT-rotated) is +10.4%
    /// decode over q8 but +51% mean KL and -2.7pp top-1, which is a poor trade
    /// on this stack.
    ///
    /// `mq4` (qt=30) is DEPRECATED and no longer selectable: mq4v2 (qt=44)
    /// beats it on every axis -- lower KL (0.0744 vs 0.0772), faster (165.8 vs
    /// 161.8 tok/s) and 15% smaller (4.25 vs 5.0 bpw). Existing .hfq files with
    /// a qt=30 head still LOAD; only producing new ones is removed.
    #[arg(long, value_name = "MODE", default_value = "q8",
          value_parser = ["bf16", "q8", "mq4v2", "q4k"])]
    pub head_quant: String,

    /// `--format maple` only: emit a HEAD-ONLY `.hfq` containing just
    /// `lm_head.weight` at `--head-quant`, instead of a full model.
    ///
    /// The result is a load-time overlay for a full build: same arch_id, same
    /// logical shape, differing only in the head's quant tier. Shipping heads
    /// this way avoids duplicating the identical 6.17 GB body per carrier —
    /// three head variants cost 7.30 GB rather than 19.63 GB, and switching
    /// heads is a 175 MB download instead of 6.5 GB.
    #[arg(long, default_value_t = false)]
    pub head_only: bool,

    /// Override the architecture ID stamped into the HFQ header.
    #[arg(long, value_name = "ID")]
    pub arch_id: Option<u32>,

    /// Allow an architecture override to move Qwen3 off its pillar IDs.
    #[arg(long)]
    pub force_arch_id: bool,

    /// Pack a FLUX.1 or FLUX.2 Klein diffusers pipe into per-component HFQ files instead of
    /// running the quantize pipeline (`--format` is ignored on this path).
    /// The pipe is a dir root holding `transformer/`, `vae/`, `scheduler/`, the
    /// text encoder dirs and `tokenizer*/`. The packs are the only form the
    /// daemon loads; see docs/QUANTIZE.md.
    #[arg(long, value_name = "PIPE_DIR")]
    pub flux_pipe: Option<String>,

    /// `--flux-pipe` only: one component to pack, or `all` (default) to write
    /// every component derived from `--output`: `<stem>-transformer.hfq`,
    /// `<stem>-t5.hfq`, `<stem>-clip.hfq`, `<stem>-vae.hfq` for FLUX.1;
    /// `<stem>-transformer.hfq`, `<stem>-qwen3.hfq`, `<stem>-vae.hfq` for
    /// FLUX.2 Klein. A single component writes exactly to `--output`.
    #[arg(long, value_name = "COMPONENT", default_value = "all")]
    pub flux_component: String,

    /// Upstream URL recorded in the output's `hipfire_provenance`.
    #[arg(long, value_name = "URL")]
    pub source_url: Option<String>,

    /// SPDX license recorded in the output's `hipfire_provenance`.
    #[arg(long, value_name = "SPDX")]
    pub license: Option<String>,

    /// Emit only tensors selected by a REAP plan.
    #[arg(long, value_name = "PLAN_DIR", conflicts_with = "reap_bake")]
    pub reap_overlay: Option<String>,

    /// Apply a REAP plan while baking a complete model.
    #[arg(long, value_name = "PLAN_DIR", conflicts_with = "reap_overlay")]
    pub reap_bake: Option<String>,

    /// Output path for a REAP overlay or baked model.
    #[arg(long, value_name = "PATH")]
    pub reap_out: Option<String>,

    /// Architecture family used to interpret a REAP plan.
    #[arg(long, value_name = "ARCH")]
    pub reap_arch: Option<String>,

    /// llama.cpp imatrix GGUF used for activation-aware quantization.
    #[arg(long, value_name = "PATH")]
    pub imatrix: Option<PathBuf>,

    /// Per-tensor Hessian directory used by GPTQ-E8 recipes.
    #[arg(long, value_name = "DIR")]
    pub hessian_dir: Option<PathBuf>,

    /// Fraction of hot layers assigned the higher-precision Lloyd tier.
    #[arg(long, env = "HIPFIRE_TIER_RATIO", default_value_t = 0.30)]
    pub tier_ratio: f64,

    /// Force router tensors to Q8.
    #[arg(long)]
    pub q8_router: bool,

    /// Disable the default Q8 protection for conv1d tensors.
    #[arg(long)]
    pub no_q8_conv1d: bool,

    /// Let the FIXED tier (attention / lm_head / embed / router) follow
    /// `--format` instead of being pinned to Q8F16. The fixed tier is ~66% of
    /// per-token decode bytes on a3b, so pinning it at Q8 (1.0625 B/w) rather
    /// than MQ4 (0.53125) doubles the dominant term — this is why `.mq2` reads
    /// 45% MORE bytes/token than `.mq4r` despite being 7 GB smaller on disk.
    /// Required to reproduce `.mq4r`.
    #[arg(long)]
    pub no_q8_router: bool,

    /// Disable K-map precision promotion.
    #[arg(long)]
    pub no_kmap: bool,

    /// Alias for --no-kmap for uniform quantization.
    #[arg(long)]
    pub uniform: bool,

    /// Enable AWQ pre-scaling with the default alpha.
    #[arg(long)]
    pub awq: bool,

    /// Enable AWQ pre-scaling with an explicit alpha.
    #[arg(long, value_name = "ALPHA")]
    pub awq_alpha: Option<f32>,
    /// Re-index llama.cpp's tiled V-head order in the imatrix's
    /// `linear_attn.out_proj` / `ssm_out` entries back to HF grouped order
    /// before AWQ. llama.cpp's HF→GGUF converter permutes that tensor's input
    /// axis (`tiled = v_slot * n_k_heads + k_head`) for `ggml_repeat`
    /// broadcast, so the imatrix records it tiled while HF columns are grouped
    /// (`grouped = k_head * n_v_per_k + v_slot`). Geometry is read from the
    /// model config (`linear_num_key_heads`, `linear_num_value_heads`,
    /// `linear_value_head_dim`); HF head `h` reads tiled head
    /// `(h % n_v_per_k) * n_k_heads + h / n_v_per_k`. Recommended for every
    /// llama.cpp-imatrix AWQ requant of a grouped-V-head model (Qwen3.5/3.6/
    /// 3.8 GatedDeltaNet); off by default to keep historical recipes
    /// byte-reproducible.
    #[arg(long, requires = "imatrix")]
    pub awq_fix_la_head_order: bool,

    /// Reproduce the historical A4-aware alpha search (four A4 candidates,
    /// asymmetric W surrogate, positive imatrix-RMS activation).
    #[arg(long, conflicts_with = "awq_alpha")]
    pub awq_a4_aware: bool,

    /// Candidate grid for the `--awq-a4-aware` / `--awq-a4-route-c2` alpha
    /// search. `shipped` (the default) is the grid every A4-aware recipe has
    /// used, so an existing recipe reproduces byte for byte; `wide` adds the
    /// low band 0.05/0.15/0.25 that a BF16-teacher MQ4G256 sweep measured
    /// best on KLD, and drops 0.45/0.65. Widening the default is a recipe
    /// bump, not a fix: the search minimizes W4A4 block-output error, not
    /// KLD, so the wider grid has to be opted into and measured.
    #[arg(long, value_enum, value_name = "GRID", requires = "awq_a4_search")]
    pub awq_a4_grid: Option<AwqA4Grid>,

    /// Search shared AWQ alpha with the gfx1201 fused c2 A4 recipe and
    /// symmetric qt44 W writer for every eligible layer. Without captured
    /// rows, retains the legacy imatrix RMS activation statistic.
    #[arg(long, requires = "mq4v2_symmetric", conflicts_with = "awq_a4_aware")]
    pub awq_a4_route_c2: bool,
    /// Optionally replace the imatrix RMS statistic with signed QAT producer
    /// rows on captured sites; uncaptured sites still use c2/symmetric objective.
    #[arg(long, value_name = "CAPTURE_DIR", requires_all = ["awq_a4_route_c2", "awq_a4_source_sha"])]
    pub awq_a4_signed_capture: Option<PathBuf>,

    /// SHA-256 of the BF16 parent recorded in the signed QAT capture manifest.
    #[arg(long, value_name = "SHA256", requires = "awq_a4_signed_capture")]
    pub awq_a4_source_sha: Option<String>,

    /// Encode MQ4V2 with a per-128 symmetric grid while retaining the existing
    /// affine header layout. The stored zero is `-8*d`, so code 8 maps to zero.
    #[arg(long)]
    pub mq4v2_symmetric: bool,

    /// Inkling-2-Mini (arch 24) only: keep the 24 router matrices `mlp.gate.weight` as F16
    /// from the source instead of the legacy qt44 encoding. Builds the `A_R` ablation control
    /// (the shipped RTN layout with only the routers replaced); every other tensor is
    /// unchanged. Already implied by `--tier xt --mq4v2-symmetric` (the XTS layout).
    #[arg(long)]
    pub inkling2_f16_router: bool,

    /// Raon-1-mini only: write attention-class projections with K % 256 == 0 (RDA q/k/v/g/o,
    /// MLA q_a/kv_a/kv_b/g/o) as MQ8G256 (qt14, FWHT256 sign seeds 42/1042) from the BF16
    /// source instead of Q8F16. Records recipe `raon-...-mq8g256-attn/v1`; default unchanged.
    #[arg(long)]
    pub raon_attn_mq8: bool,

    /// Encode MQ3V2 with a per-128 symmetric grid while retaining the existing
    /// affine header layout. The stored zero is `-4*d`, so code 4 maps to zero.
    #[arg(long)]
    pub mq3v2_symmetric: bool,

    /// Routed-expert down_proj codec override. `mq4g128v2-symmetric` encodes
    /// every routed-expert down_proj (stacked `experts.down_proj` slices and
    /// un-stacked `mlp.experts.N.down_proj`) as symmetric MQ4G128V2 (qt53,
    /// 68 B per 128 weights) while gate_up and everything else keep the
    /// recipe's codec. Requires uniform symmetric MQ4: `--format mq4
    /// --uniform --mq4v2-symmetric`.
    #[arg(long, value_enum, value_name = "VALUE")]
    pub moe_expert_down: Option<MoeExpertDown>,

    /// Replace selected MQ4V2-XT tensors in an existing HFQ with trained final
    /// codes. PATH is one frozen-record `.safetensors` file or a directory of
    /// them; each record carries metadata `name,M,K,qt,source_sha` and tensors
    /// `S_f16`, `d_z_f16`, `codes_u8`. `--input` must be the source HFQ named
    /// by `source_sha`; unselected tensor/index/metadata bytes are copied intact.
    #[arg(
        long,
        value_name = "PATH",
        conflicts_with_all = ["flux_pipe", "reap_overlay", "reap_bake"]
    )]
    pub mq4v2_final_codes: Option<PathBuf>,

    /// Replace only packed MQ3V2 code bytes in an existing HFQ using frozen-grid
    /// safetensors records. The source HFQ SHA, tensor shape, qt=49, and
    /// unchanged fp16 grid are checked before writing.
    #[arg(long, value_name = "DIR", conflicts_with_all = ["mq4v2_final_codes", "mq2v2_final_codes", "flux_pipe", "reap_overlay", "reap_bake"])]
    pub mq3v2_final_codes: Option<PathBuf>,

    /// Replace only packed MQ2V2 code bytes in an existing HFQ using frozen-grid
    /// safetensors records (qt=50).
    #[arg(long, value_name = "DIR", conflicts_with_all = ["mq4v2_final_codes", "mq3v2_final_codes", "flux_pipe", "reap_overlay", "reap_bake"])]
    pub mq2v2_final_codes: Option<PathBuf>,

    /// Raon-1-mini always-active FFN swap: build a variant of the shipped qt44 artifact
    /// `--input` whose shared-expert and dense layer-0 gate/up/down weights are stored as
    /// `q8f16` (qt3, group 32) or `bf16` (qt16, source-exact) instead of qt44 + AWQ sidecar,
    /// re-quantized from the checkpoint directory `--raon-source` without re-running
    /// calibration. Every other tensor is copied byte-for-byte. Writes `--output`.
    #[arg(
        long,
        value_name = "STORAGE",
        value_parser = ["q8f16", "bf16"],
        requires = "raon_source",
        conflicts_with_all = ["flux_pipe", "qwen4_flash_next", "recipe", "mq4v2_final_codes",
                              "mq3v2_final_codes", "mq2v2_final_codes", "reap_overlay",
                              "reap_bake", "raon_shared_ffn_verify"]
    )]
    pub raon_shared_ffn: Option<String>,

    /// Source checkpoint directory (the BF16/MXFP8 safetensors) for `--raon-shared-ffn`.
    #[arg(long, value_name = "DIR", requires = "raon_shared_ffn")]
    pub raon_source: Option<PathBuf>,

    /// Read-only proof that `--output` (an existing variant) is `--input` (the shipped
    /// artifact) with the always-active FFN swapped to STORAGE and nothing else changed.
    /// Prints a per-class table and exits non-zero on any violation; writes nothing.
    #[arg(
        long,
        value_name = "STORAGE",
        value_parser = ["q8f16", "bf16"],
        conflicts_with_all = ["flux_pipe", "qwen4_flash_next", "recipe", "mq4v2_final_codes",
                              "mq3v2_final_codes", "mq2v2_final_codes", "reap_overlay",
                              "reap_bake", "raon_shared_ffn"]
    )]
    pub raon_shared_ffn_verify: Option<String>,

    /// Scope of `--raon-shared-ffn` / `--raon-shared-ffn-verify`: `all` (default) swaps the
    /// shared experts and the dense layer-0 MLP, `shared` only the MoE layers' shared
    /// experts, `shared-gateup` only their gate/up weights, `dense` only the dense layer-0 MLP; the rest stay qt44. The artifact
    /// records `<storage>:<scope>` in `hipfire_raon.shared_ffn` for a partial scope.
    #[arg(long, value_name = "SCOPE", value_parser = ["all", "shared", "shared-gateup", "dense"])]
    pub raon_shared_ffn_scope: Option<String>,

    /// Enable K-map promotion for dense models.
    #[arg(long)]
    pub kmap_dense: bool,

    /// K-map policy: full, alternating/alt, typed, or typed-gemma4 (0-3).
    #[arg(long, default_value = "alternating", value_name = "MODE",
          value_parser = ["full", "alternating", "alt", "typed", "typed-gemma4", "0", "1", "2", "3"])]
    pub kmap_mode: String,

    /// Permit research-only MQ2-Lloyd output.
    #[arg(long)]
    pub allow_mq2_lloyd: bool,

    /// Permit research-only MQ3-Lloyd output.
    #[arg(long)]
    pub allow_mq3_lloyd: bool,

    /// Include vision tensors that are skipped by default.
    #[arg(long)]
    pub include_vision: bool,

    /// Quantization recipe for included vision tensors.
    #[arg(long, default_value = "", value_name = "FORMAT")]
    pub vision_quant: String,

    /// Ingest only tensors whose names start with this prefix.
    #[arg(long, value_name = "PREFIX")]
    pub include_prefix: Option<String>,

    /// Vision-tower-only sidecar shorthand: `--include-vision` plus
    /// `--include-prefix model.visual.` (an explicit `--include-prefix`
    /// still wins). With `--qwen4-flash-next`, emits the complete Flash Next
    /// visual tower and merger instead; requires production component mode.
    #[arg(long)]
    pub vision_only: bool,

    /// Product tier for Qwen3.8 ladder: xt keeps lm_head at base codec, base lifts lm_head, pro also lifts ssm_out (linear_attn.out_proj).
    /// embed_tokens and linear_attn.conv1d.weight remain Q8 at every rung; structural tensors remain F16.
    #[arg(long, value_name = "TIER")]
    pub tier: Option<String>,

    /// Per-class fixed-tier codec overrides, e.g. lm_head:mq6v2,ssm_out:mq5v2.
    /// Accepted classes: lm_head,embed,router,attn,ssm_out; accepted dtypes: q8,mq2v2,mq3v2,mq4v2,mq5v2,mq6v2.
    #[arg(long, value_name = "SPEC")]
    pub fixed_tier: Option<String>,
}

/// Refuse an `--arch-id` override that strips a qwen3* model (auto-detected
/// arch 5 or 6) off the pillar arches, unless `--force-arch-id` is given.
/// Keeps the froggeric chat-template pillar + qwen35-crate dispatch intact by
/// construction. No-op for non-qwen models or overrides that stay in {5,6}.
pub(crate) fn guard_qwen3_arch_override(auto_arch_id: u32, arch_id: u32, force_arch_id: bool) {
    let auto_is_qwen3 = matches!(auto_arch_id, 5 | 6);
    let override_off_pillar = !matches!(arch_id, 5 | 6);
    if auto_is_qwen3 && arch_id != auto_arch_id && override_off_pillar && !force_arch_id {
        eprintln!(
            "error: --arch-id {arch_id} moves an auto-detected qwen3* model (arch {auto_arch_id}) \
             OFF the pillar arches {{5,6}}; this would break the froggeric chat-template pillar \
             and the qwen35-crate dispatch. Pass --force-arch-id to override anyway."
        );
        std::process::exit(1);
    }
}

/// The mutually exclusive paths `run()` dispatches to. Each reads a different
/// subset of the CLI; a flag set for a path that never reads it is an error
/// rather than a silent no-op (see [`reject_unreachable`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Route {
    /// `--flux-pipe` component packing.
    Flux,
    /// `--qwen4-flash-next` streaming artifact.
    Qwen4,
    /// `--recipe stock-fp8` stock FP8 passthrough converter.
    Qwen4StockFp8,
    /// `--recipe stock-fp8-mtp-sidecar` MTP head sidecar of a stock FP8 artifact.
    Qwen4StockMtpSidecar,
    /// `--format inkling2-dspark-bf16` Inkling-2 DSpark draft sidecar of a trunk.
    Inkling2Dspark,
    /// `--qwen4-dev-tiny` complete developer tiny checkpoint (feature-gated).
    #[cfg(feature = "qwen4-dev-profiles")]
    Qwen4DevTiny,
    /// `--mq{4,3,2}v2-final-codes` import into an existing HFQ.
    FinalCodes,
    /// `--raon-shared-ffn` swap / `--raon-shared-ffn-verify` proof on a Raon artifact.
    RaonSharedFfn,
    /// `--format maple|ds4-dense-e8soa-overlay|ds4-dspark-e8soa|qwen3-dspark-q8`.
    EarlySpecial,
    /// Raon-1-mini (`model_type: raon1_mini`) symmetric qt44 control artifact.
    Raon,
    /// `--reap-overlay` selective re-quant.
    ReapOverlay,
    /// The safetensors quantize pipeline (including `--reap-bake`).
    Main,
}

use Route::*;

#[cfg(not(feature = "qwen4-dev-profiles"))]
const EVERY: &[Route] = &[
    Flux,
    Qwen4,
    Qwen4StockFp8,
    Qwen4StockMtpSidecar,
    Inkling2Dspark,
    FinalCodes,
    EarlySpecial,
    Raon,
    RaonSharedFfn,
    ReapOverlay,
    Main,
];
#[cfg(feature = "qwen4-dev-profiles")]
const EVERY: &[Route] = &[
    Flux,
    Qwen4,
    Qwen4StockFp8,
    Qwen4StockMtpSidecar,
    Inkling2Dspark,
    Qwen4DevTiny,
    FinalCodes,
    EarlySpecial,
    Raon,
    RaonSharedFfn,
    ReapOverlay,
    Main,
];

/// Clap argument id → the routes that read it. Every argument of
/// [`QuantizeArgs`] must appear (enforced by a test).
pub(crate) const FLAG_ROUTES: &[(&str, &[Route])] = &[
    #[cfg(not(feature = "qwen4-dev-profiles"))]
    (
        "input",
        &[
            Qwen4,
            Qwen4StockFp8,
            Qwen4StockMtpSidecar,
            Inkling2Dspark,
            FinalCodes,
            EarlySpecial,
            Raon,
            RaonSharedFfn,
            ReapOverlay,
            Main,
        ],
    ),
    #[cfg(feature = "qwen4-dev-profiles")]
    (
        "input",
        &[
            Qwen4,
            Qwen4StockFp8,
            Qwen4StockMtpSidecar,
            Inkling2Dspark,
            Qwen4DevTiny,
            FinalCodes,
            EarlySpecial,
            Raon,
            RaonSharedFfn,
            ReapOverlay,
            Main,
        ],
    ),
    ("output", EVERY),
    ("threads", EVERY),
    ("qwen4_flash_next", &[Qwen4]),
    ("qwen4_expert_codes", &[Qwen4]),
    ("qwen4_w6_layers", &[Qwen4]),
    ("qwen4_expert_grid", &[Qwen4]),
    ("qwen4_expert_down_grid", &[Qwen4]),
    ("qwen4_layer_map", &[Qwen4]),
    ("qwen4_grid_codes", &[Qwen4]),
    ("qwen4_component_mode", &[Qwen4, Qwen4StockFp8]),
    ("recipe", &[Qwen4StockFp8, Qwen4StockMtpSidecar]),
    ("base", &[Qwen4StockMtpSidecar, Inkling2Dspark]),
    ("base_sha256", &[Qwen4StockMtpSidecar, Inkling2Dspark]),
    #[cfg(feature = "qwen4-dev-profiles")]
    ("qwen4_dev_tiny", &[Qwen4DevTiny]),
    ("format", &[Inkling2Dspark, EarlySpecial, Raon, Main]),
    ("trunk_quant", &[EarlySpecial]),
    ("head_quant", &[EarlySpecial]),
    ("head_only", &[EarlySpecial]),
    ("arch_id", &[ReapOverlay, Main]),
    ("force_arch_id", &[ReapOverlay, Main]),
    ("flux_pipe", &[Flux]),
    ("flux_component", &[Flux]),
    ("source_url", &[ReapOverlay, Main]),
    ("license", &[ReapOverlay, Main]),
    ("reap_overlay", &[ReapOverlay]),
    ("reap_bake", &[Main]),
    ("reap_out", &[ReapOverlay, Main]),
    ("reap_arch", &[ReapOverlay, Main]),
    // The Qwen4 producers read none of the legacy recipe controls: their
    // quantization recipe is fixed by the artifact profile.  Do not list a
    // flag for a Qwen4 route until `crate::qwen4` actually reads it.
    ("imatrix", &[Main]),
    ("awq_alpha", &[Main]),
    ("mq4v2_symmetric", &[Raon, Main]),
    ("inkling2_f16_router", &[Main]),
    ("raon_attn_mq8", &[Raon]),
    ("hessian_dir", &[Main]),
    ("tier_ratio", &[Main]),
    ("q8_router", &[Main]),
    ("no_q8_conv1d", &[Main]),
    ("no_q8_router", &[Main]),
    ("no_kmap", &[Main]),
    ("uniform", &[Main]),
    ("awq", &[Main]),
    ("awq_fix_la_head_order", &[Main]),
    ("awq_a4_aware", &[Main]),
    ("awq_a4_grid", &[Main]),
    ("awq_a4_route_c2", &[Main]),
    ("awq_a4_signed_capture", &[Main]),
    ("awq_a4_source_sha", &[Main]),
    ("mq3v2_symmetric", &[Main]),
    ("moe_expert_down", &[Main]),
    ("mq4v2_final_codes", &[FinalCodes]),
    ("mq3v2_final_codes", &[FinalCodes]),
    ("mq2v2_final_codes", &[FinalCodes]),
    ("raon_shared_ffn", &[RaonSharedFfn]),
    ("raon_source", &[RaonSharedFfn]),
    ("raon_shared_ffn_verify", &[RaonSharedFfn]),
    ("raon_shared_ffn_scope", &[RaonSharedFfn]),
    ("kmap_dense", &[Main]),
    ("kmap_mode", &[Main]),
    ("allow_mq2_lloyd", &[Main]),
    ("allow_mq3_lloyd", &[Main]),
    ("include_vision", &[Main]),
    ("vision_quant", &[Main]),
    ("include_prefix", &[Main]),
    ("vision_only", &[Main, Qwen4]),
    ("tier", &[Raon, Main]),
    ("fixed_tier", &[Main]),
];

fn route_label(route: Route) -> &'static str {
    match route {
        Flux => "--flux-pipe",
        Qwen4 => "--qwen4-flash-next",
        Qwen4StockFp8 => "--recipe stock-fp8",
        Qwen4StockMtpSidecar => "--recipe stock-fp8-mtp-sidecar",
        Inkling2Dspark => "--format inkling2-dspark-bf16",
        #[cfg(feature = "qwen4-dev-profiles")]
        Qwen4DevTiny => "--qwen4-dev-tiny",
        FinalCodes => "--mq*v2-final-codes",
        EarlySpecial => "this --format",
        Raon => "the Raon-1-mini converter",
        RaonSharedFfn => "--raon-shared-ffn / --raon-shared-ffn-verify",
        ReapOverlay => "--reap-overlay",
        Main => "the safetensors quantize path",
    }
}

/// Err for the first flag given on the command line (clap defaults and
/// environment values do not count) that `route` never reads.
pub(crate) fn reject_unreachable(matches: &clap::ArgMatches, route: Route) -> Result<(), String> {
    if route == EarlySpecial {
        let format = matches
            .get_one::<String>("format")
            .map(String::as_str)
            .unwrap_or("q8f16");
        if format != "nemochonk"
            && matches.value_source("trunk_quant") == Some(clap::parser::ValueSource::CommandLine)
        {
            return Err(format!(
                "--trunk-quant has no effect with --format {format}; remove it"
            ));
        }
        if format == "nemochonk" {
            for (id, flag) in [("head_quant", "--head-quant"), ("head_only", "--head-only")] {
                if matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine) {
                    return Err(format!(
                        "{flag} has no effect with --format nemochonk; remove it"
                    ));
                }
            }
        }
    }
    for (id, routes) in FLAG_ROUTES {
        if routes.contains(&route) {
            continue;
        }
        if matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine) {
            return Err(format!(
                "--{} has no effect with {}; remove it",
                id.replace('_', "-"),
                route_label(route)
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod route_tests {
    use super::*;
    use clap::CommandFactory;

    fn matches(argv: &[&str]) -> clap::ArgMatches {
        QuantizeArgs::command()
            .try_get_matches_from(std::iter::once("hipfire-quantize").chain(argv.iter().copied()))
            .unwrap()
    }

    #[test]
    fn every_cli_flag_has_a_route() {
        for arg in QuantizeArgs::command().get_arguments() {
            let id = arg.get_id().as_str();
            if id == "help" || id == "version" {
                continue;
            }
            assert!(
                FLAG_ROUTES.iter().any(|(k, _)| *k == id),
                "--{id} has no FLAG_ROUTES entry; declare which routes read it"
            );
        }
        for (id, _) in FLAG_ROUTES {
            assert!(
                QuantizeArgs::command()
                    .get_arguments()
                    .any(|a| a.get_id() == *id),
                "FLAG_ROUTES names unknown argument {id}"
            );
        }
    }

    #[test]
    fn awq_a4_grid_needs_a_search_flag_and_maps_to_the_two_grids() {
        let parse = |argv: &[&str]| {
            QuantizeArgs::command().try_get_matches_from(
                std::iter::once("hipfire-quantize")
                    .chain(["--input", "i", "--output", "o"])
                    .chain(argv.iter().copied()),
            )
        };
        let wide = parse(&["--awq-a4-aware", "--awq-a4-grid", "wide"]).unwrap();
        assert_eq!(
            wide.get_one::<AwqA4Grid>("awq_a4_grid"),
            Some(&AwqA4Grid::Wide)
        );
        // No flag is the shipped grid, not "no search".
        let unset = parse(&["--awq-a4-aware"]).unwrap();
        assert_eq!(unset.get_one::<AwqA4Grid>("awq_a4_grid"), None);
        // A grid may only be selected for a search that is running, and an
        // unknown name never falls back silently to a default.
        assert!(parse(&["--awq-a4-grid", "wide"]).is_err());
        assert!(parse(&["--awq-a4-aware", "--awq-a4-grid", "Low"]).is_err());
        let c2 = parse(&[
            "--awq-a4-route-c2",
            "--mq4v2-symmetric",
            "--awq-a4-grid",
            "wide",
        ])
        .unwrap();
        assert_eq!(
            c2.get_one::<AwqA4Grid>("awq_a4_grid"),
            Some(&AwqA4Grid::Wide)
        );
        assert!(parse(&["--awq-a4-aware", "--awq-a4-grid", "shipped"]).is_ok());
        assert_eq!(
            AwqA4Grid::Shipped.alphas(),
            &crate::calibration::AWQ_A4_SHIPPED_ALPHAS[..]
        );
        assert_eq!(
            AwqA4Grid::Wide.alphas(),
            &crate::calibration::AWQ_A4_WIDE_ALPHAS[..]
        );
    }

    #[test]
    fn expert_codes_need_the_qwen4_producer_and_exclude_vision_only() {
        let parse = |argv: &[&str]| {
            QuantizeArgs::command().try_get_matches_from(
                std::iter::once("hipfire-quantize")
                    .chain(["--input", "i", "--output", "o"])
                    .chain(argv.iter().copied()),
            )
        };
        assert!(parse(&["--qwen4-expert-codes", "d"]).is_err());
        assert!(parse(&["--qwen4-flash-next", "--qwen4-expert-codes", "d"]).is_ok());
        assert!(parse(&[
            "--qwen4-flash-next",
            "--vision-only",
            "--qwen4-expert-codes",
            "d"
        ])
        .is_err());
    }

    #[test]
    fn expert_grid_needs_the_qwen4_producer_and_excludes_vision_only() {
        let parse = |argv: &[&str]| {
            QuantizeArgs::command().try_get_matches_from(
                std::iter::once("hipfire-quantize")
                    .chain(["--input", "i", "--output", "o"])
                    .chain(argv.iter().copied()),
            )
        };
        assert!(parse(&["--qwen4-expert-grid", "symmetric"]).is_err());
        assert!(parse(&["--qwen4-flash-next", "--qwen4-expert-grid", "symmetric"]).is_ok());
        assert!(parse(&["--qwen4-flash-next", "--qwen4-expert-grid", "asymmetric"]).is_ok());
        assert!(parse(&["--qwen4-flash-next", "--qwen4-expert-grid", "lloyd"]).is_err());
        assert!(parse(&[
            "--qwen4-flash-next",
            "--vision-only",
            "--qwen4-expert-grid",
            "symmetric"
        ])
        .is_err());
    }

    #[test]
    fn each_route_rejects_a_flag_it_never_reads() {
        let cases: &[(Route, &[&str], &str)] = &[
            (
                Flux,
                &["--flux-pipe", "p", "--output", "o", "--format", "mq4"],
                "--format",
            ),
            (
                Qwen4,
                &[
                    "--qwen4-flash-next",
                    "--input",
                    "i",
                    "--output",
                    "o",
                    "--tier",
                    "xt",
                ],
                "--tier",
            ),
            (
                FinalCodes,
                &[
                    "--mq4v2-final-codes",
                    "r",
                    "--input",
                    "i",
                    "--output",
                    "o",
                    "--awq",
                ],
                "--awq",
            ),
            (
                EarlySpecial,
                &[
                    "--format",
                    "maple",
                    "--input",
                    "i",
                    "--output",
                    "o",
                    "--mq4v2-symmetric",
                ],
                "--mq4v2-symmetric",
            ),
            (
                RaonSharedFfn,
                &[
                    "--raon-shared-ffn",
                    "q8f16",
                    "--raon-source",
                    "d",
                    "--input",
                    "i",
                    "--output",
                    "o",
                    "--format",
                    "mq4",
                ],
                "--format",
            ),
            (
                ReapOverlay,
                &[
                    "--reap-overlay",
                    "p",
                    "--input",
                    "i",
                    "--output",
                    "o",
                    "--format",
                    "mq4",
                ],
                "--format",
            ),
            (
                Main,
                &["--input", "i", "--output", "o", "--head-only"],
                "--head-only",
            ),
        ];
        for (route, argv, flag) in cases {
            let err = reject_unreachable(&matches(argv), *route).unwrap_err();
            assert!(
                err.starts_with(&format!("{flag} has no effect")),
                "{route:?}: {err}"
            );
        }
    }

    #[test]
    fn trunk_quant_format_guard() {
        let base = ["--input", "i", "--output", "o"];
        let mut valid = base.to_vec();
        valid.extend(["--format", "nemochonk", "--trunk-quant", "bf16"]);
        reject_unreachable(&matches(&valid), EarlySpecial).unwrap();

        for format in ["q8", "maple"] {
            let mut argv = base.to_vec();
            argv.extend(["--format", format, "--trunk-quant", "q8f16"]);
            let route = if format == "maple" {
                EarlySpecial
            } else {
                Main
            };
            let err = reject_unreachable(&matches(&argv), route).unwrap_err();
            assert!(err.starts_with("--trunk-quant has no effect"), "{err}");
        }

        assert!(QuantizeArgs::command()
            .try_get_matches_from([
                "hipfire-quantize",
                "--input",
                "i",
                "--output",
                "o",
                "--format",
                "nemochonk",
                "--trunk-quant",
                "q4",
            ])
            .is_err());

        for flag in ["--head-quant", "--head-only"] {
            let mut argv = base.to_vec();
            argv.extend(["--format", "nemochonk", flag]);
            if flag == "--head-quant" {
                argv.push("q8");
            }
            let err = reject_unreachable(&matches(&argv), EarlySpecial).unwrap_err();
            assert!(err.starts_with(&format!("{flag} has no effect")), "{err}");
        }

        for format in ["maple", "ds4-dense-e8soa-overlay"] {
            let mut argv = base.to_vec();
            argv.extend(["--format", format, "--head-quant", "q8", "--head-only"]);
            reject_unreachable(&matches(&argv), EarlySpecial).unwrap();
        }
    }

    #[test]
    fn moe_expert_down_parses_only_its_value_and_is_main_only() {
        let parse = |value: &str| {
            QuantizeArgs::command().try_get_matches_from([
                "hipfire-quantize",
                "--input",
                "i",
                "--output",
                "o",
                "--moe-expert-down",
                value,
            ])
        };
        let parsed = parse("mq4g128v2-symmetric").unwrap();
        assert_eq!(
            parsed.get_one::<MoeExpertDown>("moe_expert_down"),
            Some(&MoeExpertDown::Mq4g128v2Symmetric)
        );
        for bad in [
            "mq4g128v2",
            "mq4g128v2-asymmetric",
            "mq4v2-symmetric",
            "",
            "MQ4G128V2-SYMMETRIC",
        ] {
            assert!(parse(bad).is_err(), "{bad:?} must not parse");
        }
        assert!(QuantizeArgs::command()
            .try_get_matches_from([
                "hipfire-quantize",
                "--input",
                "i",
                "--output",
                "o",
                "--moe-expert-down"
            ])
            .is_err());
        let argv = [
            "--input",
            "i",
            "--output",
            "o",
            "--moe-expert-down",
            "mq4g128v2-symmetric",
        ];
        reject_unreachable(&matches(&argv), Main).unwrap();
        // Flux reads `--flux-pipe` instead of `--input` (and refuses `--input`
        // first), so give each route its own minimal source argument.
        for route in EVERY.iter().copied().filter(|route| *route != Main) {
            let source: &[&str] = if route == Flux {
                &["--flux-pipe", "p"]
            } else {
                &["--input", "i"]
            };
            let mut probe = source.to_vec();
            probe.extend(["--output", "o", "--moe-expert-down", "mq4g128v2-symmetric"]);
            let err = reject_unreachable(&matches(&probe), route).unwrap_err();
            assert!(
                err.starts_with("--moe-expert-down has no effect"),
                "{route:?}: {err}"
            );
        }
    }

    #[test]
    fn stock_fp8_recipe_selects_its_route_and_refuses_what_it_never_reads() {
        let base = ["--recipe", "stock-fp8", "--input", "i", "--output", "o"];
        reject_unreachable(&matches(&base), Qwen4StockFp8).unwrap();
        let mut fixture = base.to_vec();
        fixture.extend(["--qwen4-component-mode", "compact-fixture"]);
        reject_unreachable(&matches(&fixture), Qwen4StockFp8).unwrap();
        for (flag, value) in [
            ("--format", Some("mq4")),
            ("--imatrix", Some("x")),
            ("--awq-alpha", Some("0.5")),
            ("--tier", Some("xt")),
            ("--hessian-dir", Some("d")),
            ("--awq", None),
            ("--mq4v2-symmetric", None),
        ] {
            let mut argv = base.to_vec();
            argv.push(flag);
            argv.extend(value);
            let err = reject_unreachable(&matches(&argv), Qwen4StockFp8).unwrap_err();
            assert!(
                err.starts_with(&format!("{flag} has no effect")),
                "{flag}: {err}"
            );
        }
        // No other route reads --recipe.
        for route in [Qwen4, Main, EarlySpecial] {
            let err = reject_unreachable(&matches(&base), route).unwrap_err();
            assert!(
                err.starts_with("--recipe has no effect"),
                "{route:?}: {err}"
            );
        }
    }

    #[test]
    fn stock_fp8_recipe_is_exclusive_with_other_routes() {
        for extra in [
            &["--qwen4-flash-next"][..],
            &["--flux-pipe", "p"][..],
            &["--reap-overlay", "p"][..],
            &["--mq4v2-final-codes", "r"][..],
        ] {
            let mut argv = vec!["--recipe", "stock-fp8", "--input", "i", "--output", "o"];
            argv.extend_from_slice(extra);
            assert!(
                QuantizeArgs::command()
                    .try_get_matches_from(std::iter::once("hipfire-quantize").chain(argv))
                    .is_err(),
                "{extra:?}"
            );
        }
        assert!(QuantizeArgs::command()
            .try_get_matches_from([
                "hipfire-quantize",
                "--recipe",
                "other",
                "--input",
                "i",
                "--output",
                "o"
            ])
            .is_err());
    }

    #[test]
    fn stock_fp8_mtp_sidecar_route_reads_only_input_base_sha_and_output() {
        let base = [
            "--recipe",
            "stock-fp8-mtp-sidecar",
            "--input",
            "i",
            "--base",
            "b.hfq",
        ];
        // --output is optional on this route (defaults beside the base).
        reject_unreachable(&matches(&base), Qwen4StockMtpSidecar).unwrap();
        let mut full = base.to_vec();
        full.extend(["--base-sha256", "ab", "--output", "o"]);
        reject_unreachable(&matches(&full), Qwen4StockMtpSidecar).unwrap();
        for (flag, value) in [
            ("--qwen4-component-mode", Some("compact-fixture")),
            ("--format", Some("mq4")),
            ("--imatrix", Some("x")),
            ("--awq", None),
        ] {
            let mut argv = base.to_vec();
            argv.push(flag);
            argv.extend(value);
            let err = reject_unreachable(&matches(&argv), Qwen4StockMtpSidecar).unwrap_err();
            assert!(
                err.starts_with(&format!("{flag} has no effect")),
                "{flag}: {err}"
            );
        }
        // --base and --base-sha256 belong to this route alone.
        let argv = [
            "--recipe",
            "stock-fp8",
            "--input",
            "i",
            "--output",
            "o",
            "--base",
            "b",
        ];
        let err = reject_unreachable(&matches(&argv), Qwen4StockFp8).unwrap_err();
        assert!(err.starts_with("--base has no effect"), "{err}");
        let argv = [
            "--recipe",
            "stock-fp8",
            "--input",
            "i",
            "--output",
            "o",
            "--base-sha256",
            "ab",
        ];
        let err = reject_unreachable(&matches(&argv), Qwen4StockFp8).unwrap_err();
        assert!(err.starts_with("--base-sha256 has no effect"), "{err}");
        // Without --base, --output stays required.
        assert!(QuantizeArgs::command()
            .try_get_matches_from([
                "hipfire-quantize",
                "--recipe",
                "stock-fp8-mtp-sidecar",
                "--input",
                "i"
            ])
            .is_err());
    }

    #[test]
    fn inkling2_dspark_route_reads_only_format_input_base_sha_and_output() {
        let base = [
            "--format",
            "inkling2-dspark-bf16",
            "--input",
            "i",
            "--base",
            "b.hfq",
        ];
        let args =
            <QuantizeArgs as clap::FromArgMatches>::from_arg_matches(&matches(&base)).unwrap();
        assert_eq!(crate::pipeline::route_for(&args), Inkling2Dspark);
        reject_unreachable(&matches(&base), Inkling2Dspark).unwrap();
        let mut full = base.to_vec();
        full.extend(["--base-sha256", "ab", "--output", "o"]);
        reject_unreachable(&matches(&full), Inkling2Dspark).unwrap();
        for (flag, value) in [
            ("--awq", None),
            ("--imatrix", Some("x")),
            ("--recipe", Some("stock-fp8")),
        ] {
            let mut argv = base.to_vec();
            argv.push(flag);
            argv.extend(value);
            let err = reject_unreachable(&matches(&argv), Inkling2Dspark).unwrap_err();
            assert!(
                err.starts_with(&format!("{flag} has no effect")),
                "{flag}: {err}"
            );
        }
    }

    #[test]
    fn defaults_and_readable_flags_pass() {
        // `--format` has a default and `--kmap-mode` too: unset ⇒ not rejected.
        reject_unreachable(&matches(&["--flux-pipe", "p", "--output", "o"]), Flux).unwrap();
        reject_unreachable(
            &matches(&[
                "--input",
                "i",
                "--output",
                "o",
                "--format",
                "mq4",
                "--awq",
                "--imatrix",
                "x",
            ]),
            Main,
        )
        .unwrap();
    }

    #[test]
    fn qwen4_vision_only_uses_native_route_without_legacy_filters() {
        let argv = [
            "--qwen4-flash-next",
            "--vision-only",
            "--input",
            "i",
            "--output",
            "o",
        ];
        reject_unreachable(&matches(&argv), Qwen4).unwrap();
        let mut invalid = argv.to_vec();
        invalid.extend(["--include-prefix", "model.visual."]);
        assert!(reject_unreachable(&matches(&invalid), Qwen4)
            .unwrap_err()
            .starts_with("--include-prefix has no effect"));
        reject_unreachable(
            &matches(&["--vision-only", "--input", "i", "--output", "o"]),
            Main,
        )
        .unwrap();
    }

    #[test]
    fn qwen4_refuses_legacy_recipe_flags_it_never_reads() {
        for (flag, value) in [("--imatrix", "x"), ("--awq-alpha", "0.5")] {
            let argv = [
                "--qwen4-flash-next",
                "--input",
                "i",
                "--output",
                "o",
                flag,
                value,
            ];
            let err = reject_unreachable(&matches(&argv), Qwen4).unwrap_err();
            assert!(
                err.starts_with(&format!("{flag} has no effect")),
                "{flag}: {err}"
            );
        }
        for flag in ["--mq4v2-symmetric", "--awq", "--hessian-dir"] {
            let argv: &[&str] = if flag == "--hessian-dir" {
                &[
                    "--qwen4-flash-next",
                    "--input",
                    "i",
                    "--output",
                    "o",
                    flag,
                    "d",
                ]
            } else {
                &["--qwen4-flash-next", "--input", "i", "--output", "o", flag]
            };
            let err = reject_unreachable(&matches(argv), Qwen4).unwrap_err();
            assert!(
                err.starts_with(&format!("{flag} has no effect")),
                "{flag}: {err}"
            );
        }
        reject_unreachable(
            &matches(&[
                "--qwen4-flash-next",
                "--input",
                "i",
                "--output",
                "o",
                "--qwen4-component-mode",
                "compact-fixture",
            ]),
            Qwen4,
        )
        .unwrap();
    }

    #[cfg(feature = "qwen4-dev-profiles")]
    #[test]
    fn qwen4_dev_tiny_reads_only_its_encoding() {
        for encoding in ["source-exact", "packed"] {
            let argv = [
                "--qwen4-dev-tiny",
                encoding,
                "--input",
                "i",
                "--output",
                "o",
            ];
            reject_unreachable(&matches(&argv), Qwen4DevTiny).unwrap();
            let argv = [
                "--qwen4-dev-tiny",
                encoding,
                "--input",
                "i",
                "--output",
                "o",
                "--imatrix",
                "x",
            ];
            let err = reject_unreachable(&matches(&argv), Qwen4DevTiny).unwrap_err();
            assert!(err.starts_with("--imatrix has no effect"), "{err}");
        }
        // FN-only and recipe controls never ride along with the developer route.
        let argv = [
            "--qwen4-dev-tiny",
            "packed",
            "--input",
            "i",
            "--output",
            "o",
            "--tier",
            "xt",
        ];
        let err = reject_unreachable(&matches(&argv), Qwen4DevTiny).unwrap_err();
        assert!(err.starts_with("--tier has no effect"), "{err}");
        // The encoding is meaningless for the FN route.
        let argv = ["--qwen4-flash-next", "--input", "i", "--output", "o"];
        reject_unreachable(&matches(&argv), Qwen4).unwrap();
        let err = reject_unreachable(
            &matches(&[
                "--qwen4-dev-tiny",
                "packed",
                "--input",
                "i",
                "--output",
                "o",
            ]),
            Qwen4,
        )
        .unwrap_err();
        assert!(err.starts_with("--qwen4-dev-tiny has no effect"), "{err}");
    }

    #[cfg(feature = "qwen4-dev-profiles")]
    #[test]
    fn qwen4_dev_tiny_is_exclusive_with_fn_route_flags() {
        for extra in [
            &["--qwen4-flash-next"][..],
            &["--qwen4-component-mode", "compact-fixture"][..],
        ] {
            let mut argv = vec![
                "--qwen4-dev-tiny",
                "packed",
                "--input",
                "i",
                "--output",
                "o",
            ];
            argv.extend_from_slice(extra);
            assert!(
                QuantizeArgs::command()
                    .try_get_matches_from(std::iter::once("hipfire-quantize").chain(argv))
                    .is_err(),
                "{extra:?}"
            );
        }
    }
}
