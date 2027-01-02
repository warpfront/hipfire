# Configuration

**Owner:** daemon / user config keys (`docs/INDEX.md`).
**Machine sources:**

- Native schema + resolution: `crates/hipfire-config/src/lib.rs`
- Versioned CLI/daemon handoff: `hipfire_config::ProcessConfig`
- Compact runtime snapshots: `hipfire_runtime::config::RuntimeConfig` and
  `rdna_compute::feature_flags::FeatureFlags`

**Last checked:** 2026-10-23.

Persistent stores under `~/.hipfire/`:

1. **Global** — sparse typed `config.toml`; missing keys inherit schema defaults.
2. **Per-model overlay (primary)** — `models.toml`: aliases, local paths,
   registry identities, and sparse per-model overrides.
3. **Migration inputs** — `config.json`, `models.json`, and
   `per_model_config.json`. Migration writes TOML and preserves the JSON files
   for rollback.
4. **Tuning state** — `tuning.toml`: which preset owns which `config.toml`
   keys, and the single undo level (see [Tuning presets](#tuning-presets)).

Copyable sparse profiles for users, kernel developers, and retained-PM4 work
live in [`docs/configs/`](configs/README.md). They include direct mappings from
historical `HIPFIRE_*` inputs to their persistent TOML keys. Apply a whole
bundle with the dedicated profile command:

```bash
hipfire config profile set default
hipfire config profile set dev
hipfire config profile set quality   # opt-in: F32 GDN recurrent state (memory.state_quant = "fp32")
hipfire config profile set redline
hipfire config profile create lab
hipfire config profile              # interactive wizard
```

Selection **merges** the chosen built-in or custom profile into the global
`config.toml`: every key the profile sets is written (overwriting that key's old
value) and every other key (devices, ports, default model, kernel flags, ...) is
kept. The `default` profile pins only process-level policy with a single fixed
default (loop guard, prompt-cache size, `serve.*`); it never sets keys the
registry card or the GPU architecture resolves on its own (`memory.kv_cache`,
`memory.max_seq`, `speculation.*`, `reasoning.*`, `attention.flash`,
`prompt.*`, `generation.max_tokens`), so those stay at auto. The profile wizard
lists the changes and asks `y/n` before writing. A profile counts as applied
when all its keys are present with the same values. Custom snapshots live
under `~/.hipfire/profiles/<name>.toml`. Profile names are not schema fields and
are never written into `config.toml`. The Settings TUI and CLI share the
hipfire-config helpers. Profiles are global-only.
The built-in `quality` profile is the opt-in Flash-Next quality mode: it writes
only `memory.state_quant = "fp32"` (F32 GDN recurrent state; lower KLD, costs
decode/prefill speed and ~0.63 GiB/rank of lane reserve). It is never the
default; `HIPFIRE_STATE_QUANT` still overrides it, and `hipfire config set
state_quant auto` returns to the arch default.

Edit global settings interactively with `hipfire config`. Per-model overlays use
the typed commands: `hipfire config <tag> list|get|set|reset ...`. Global
non-interactive edits use `hipfire config list|get|set|reset ...`.

In the TUI Settings tab every non-deprecated key is editable inline: its editor
kind (cycle an enum, toggle a boolean, type a number or text) is derived from
the schema's value rule, so the TUI offers exactly what `hipfire config set`
accepts. `memory.kv_cache` offers `auto`, `q8`, `fwht4`, `fwht3`, `fwht2`, `fp8`,
`bf16`, `f16` and `f32`. `developer.qwen4_moe_sym_iu4` is written as a TOML boolean.
The tab reads the same layers as `hipfire config explain` (built-in defaults,
the model's registry card, `config.toml`, `models.toml`, the environment) and
shows, per row, the value predicted for the active model on your GPU and the
layer that set it. A value set by an environment variable is locked in the
TUI: unset the variable to change it.

### Reading settings: `list`, `explain`, `overrides`

`hipfire config list` groups every key by what it does for you, in the same six
groups the Settings tab uses (**Quality**, **Speed**, **Memory & context**,
**Speculation**, **Hardware & devices**, **Advanced**). Each row shows what the
key will do *now* on this GPU and who set it:

```text
Global configuration: /home/u/.hipfire/config.toml
GPU: gfx1201 (install.json)

Quality
  kernel.iu4_prefill                          true             default            serve restart
  reasoning.effort                            low              you                next message

Memory & context
  memory.kv_cache                             fp8 (auto)       default · gfx1201  next model load
```

- **Using now** is the *predicted* effective value: an `auto` (or an
  arch-gated default such as `fp8` KV on gfx1201) is resolved to the concrete
  value for the GPU in `~/.hipfire/install.json` and, in the model form, the
  model's registry card. ` (auto)` marks a value an arch rule or `auto` chose.
  serve decides at load; see its log. Without `gpu_arch` in `install.json` the
  header says `GPU: unknown (no gpu_arch in install.json)` and arch rules fall
  back to their arch-neutral answer.
- **From** names the layer that set the value: `default`, `default · gfx1201`
  (an arch rule), `registry`, `profile dev`, `you` (config.toml), `this model`
  (models.toml) or `env HIPFIRE_*`. **Applies** says when a change takes effect
  (`next message`, `new chat`, `next model load`, `serve restart`).
- A row ends with `(not used by this model)` / `(not used on this GPU)` when the
  key has no effect there.

Flags (all combine; they also apply to `--json`):

| Flag | Effect |
|---|---|
| `--group G` | one group: `quality`, `speed`, `memory` (`memory-context`), `speculation`, `hardware` (`hardware-devices`), `advanced`; case-insensitive; an unknown name errors with the valid list |
| `--changed` | only rows something other than the defaults or the model card set (`profile`, `preset`, `you`, `this model`, `env`) |
| `--search TEXT` | only rows matching `TEXT` across key, legacy key, help, env var, category, scope (the Settings tab search) |
| `--model M` | list for one model; same as `hipfire config M list` |
| `--json` | machine-readable output |

`hipfire config MODEL list [--group G] [--changed] [--search TEXT] [--json]`
shows the same rows for one model: registry card and `models.toml` values apply,
and "from" says `this model` for a per-model value.

`--json` keeps the earlier per-key fields (`legacy_key`, `value`, `default`,
`source`, `overridden`) and adds `group` (kebab-case group name), `effective`
(`{"value", "reason"}`), `origin` (`default`, `registry`, `profile`, `preset`,
`you`, `model`, `env`, `one-shot`), `from` (the label above) and `applies`; the
top level gains `gpu_arch`.

`hipfire config explain KEY [--model M]` (also `hipfire config MODEL explain KEY`)
adds four lines after `source:`: `effective:` (shown when the predicted value
differs from the resolved one or carries a reason, for example
`fp8 (auto: fp8 on exact gfx1201, one GPU, Qwen)`), `from:`, `group:` and
`applies:`. Its JSON adds `effective`, `origin`, `from`, `group` and `applies`.

`hipfire config explain [--model M] [-j]` with **no key** prints every effective
setting with the layer that set it, grouped like `list`, then an `environment`
audit and the hint `explain one key: hipfire config explain <key>`. The header
names `config.toml` once (and, with `--model`, the per-model catalog file
(`models.toml`, or a legacy `models.json` not yet migrated), resolved exactly as
`hipfire config M list` does). Sources: `default`, `default · <arch>`,
`registry <tag>`, `profile <name>`, `config.toml`, `<catalog file> [<model>]`,
`env HIPFIRE_X`, `cli`. `developer.*` keys appear only when set. The
`environment` section lists each `HIPFIRE_*` variable set in the current
process with one of: `applies <config key>` (schema alias or `developer.*`
mapping), `bootstrap` (read before config exists, e.g. `HIPFIRE_HOME`,
`HIPFIRE_DEVICES`), `runtime` (documented in [`env-vars.md`](env-vars.md) but not
a config key), `DEPRECATED since 0.4.0, removed in 0.5.0: <what to do instead>`, or
`UNKNOWN: not a hipfire variable (typo? did you mean HIPFIRE_Y)` (nearest known
name within edit distance 3). Values of names containing `KEY`, `TOKEN`,
`SECRET` or `PASS` print as `(set)`. `-j` prints an object with `settings`
(array of `{key, value, effective, source:{kind, label, env?, path?}}`) and
`env` (array of `{name, value, status, label}`).

`hipfire config overrides [--json]` lists every per-model value in
`~/.hipfire/models.toml` next to the all-models value it overrides:

```text
  qwen3:8b               memory.max_seq                   4096       (all models: 32768)
  qwen3:8b               reasoning.effort                 high       (all models: low)

2 overrides on 1 model.
```

With none, it prints `No per-model overrides (~/.hipfire/models.toml has none).`
JSON carries `count`, `models` and `overrides[]` (`model`, `key`, `value`,
`all_models`).

**Precedence (operator view):** one-shot CLI values **>** legacy-compatible
process env **>** per-model override **>** global TOML **>** registry card
(`recommended_settings`) **>** built-in defaults. `hipfire config explain`
prints the winning source and shadowed candidates. Direct daemon invocation
resolves the same local TOML plus compatibility environment before GPU startup.

TOML is the supported persistent surface. Environment variables named in the
schema are compatibility/one-shot overrides, not a second persistent config
system. The native CLI serializes a versioned, schema-validated
`ProcessConfig` to the daemon before the GPU is initialized. The daemon
revalidates it and lowers it directly into `RuntimeConfig` and `FeatureFlags`;
it does not materialize TOML values as process environment variables. Sparse
architecture-sensitive fields remain absent so existing compiled defaults are
unchanged.

Process and diagnostic keys are global-only. `hipfire config <model> set ...`
rejects them because the daemon snapshots these values once; claiming a
per-model override inside a long-lived serve process would be misleading.

The TUI Settings tab edits per-model values with the same functions
(`hipfire_config::set_model_override` / `remove_model_override`): `m` picks
what Settings edits (all models, or one model), and in a model's scope every
change writes that model's entry in `models.toml`, byte-identical to
`hipfire config <model> set KEY VALUE`. `Del` removes that model's value (the
row follows "all models" again, like `hipfire config <model> reset KEY`) and
`R` removes all of its values. Global-only keys read `all models only
(locked)` there. `o` lists every per-model value next to the all-models value
(the screen form of `hipfire config overrides`); the Models tab shows the
count as `N own values`.

This page is the normative **key/default/enum** table. Multi-GPU topology
lives in its linked owner rather than a duplicated matrix here.

---

## Process-wide hardware and kernel policy

Use the native config commands; the flat spelling shown in `hipfire config
list` remains accepted as a migration alias:

```bash
hipfire config set kernel.mmq auto
hipfire config set kernel.fp16 true
hipfire config set fusions.force_unfused false
hipfire config set diagnostic.gemm_dump false
```

`auto` means the existing architecture/model policy wins. These keys default
to `auto` and do not materialize an environment value until explicitly set:

| Family | Keys |
|---|---|
| RDNA4 MQ4V2 gate/up decode | `kernel.gfx12_mq4v2_gateup_k5120` (exact gfx1201, K=5120, 17408 rows per output; default off) |
| GEMV / quant | `kernel.gemv_dp4a`, `kernel.gemv_prefetch`, `kernel.gfx942_lds_gemv`, `kernel.hfq3_dp4a`, `kernel.hfq3_mmq`, `kernel.hfq4_mmq_rdna2`, `kernel.gcn5_wave64_hybrid`, `kernel.mmq`, `kernel.gfx942_gemv_v2` |
| MoE | `kernel.moe_grouped_i8` |
| Certified arch routes | `kernel.rdna3_hfq4_qkvza_k2048`, `kernel.rdna3_hfq4_residual_stage_x32`, `kernel.rdna3_hfq4_sigmoid_buffer`, `kernel.rdna3_rmsnorm_vecsum`, `kernel.gfx942_rmsnorm_split` |

Stable/default-on and safety controls:

| Key | Default | Purpose |
|---|---:|---|
| `hardware.allow_mixed_arch` | `false` | Permit heterogeneous multi-GPU topology. |
| `topology.ep` | `1` | Expert-parallel degree for models whose carrier declares expert parallelism (today: Qwen4 / Flash-Next on gfx1100 or gfx1201); opt-in, experimental. Env `HIPFIRE_TOPOLOGY_EP`. The schema validates an integer 1–8 and a load accepts the same range (an N that does not divide 512 gives uneven per-rank expert counts). Routed experts shard `e % N` across N visible cards of one exact arch (gfx1100 or gfx1201, no mixing) with peer access between every pair. The declaring carrier owns the kill switch (`HIPFIRE_QWEN4_EP=0` forces `1` for Qwen4). Admission rules and the support matrix live with the owner, [multi-gpu.md](multi-gpu.md#which-carriers-declare-which-axis); the config-exposed EP and NPU controls are listed in [Qwen4 expert-parallel and NPU controls](#qwen4-expert-parallel-and-npu-controls). A model whose carrier does not declare `ep` is refused at load admission, before the resident model is unloaded, with `<family>: this model family cannot be split across GPUs in expert-parallel mode (topology.ep = N). Set topology.ep = 1 to load it on one GPU`. |
| `topology.pp` | `1` | Pipeline-parallel degree: 1 (single device) or an integer 2–8; opt-in, experimental. Env `HIPFIRE_TOPOLOGY_PP`. An explicit load request with `pp` above 1 overrides it; otherwise this value applies. Only carriers that declare `pp` accept it above 1 (see [multi-gpu.md](multi-gpu.md#which-carriers-declare-which-axis)); any other model is refused with the uniform pipeline sentence. Details and the combination rules are in [Qwen4 expert-parallel and NPU controls](#qwen4-expert-parallel-and-npu-controls) and [multi-gpu.md](multi-gpu.md). |
| `hardware.tp_use_rccl` | `true` | RCCL tensor-parallel all-reduce. |
| `kernel.prefill_batched` | `true` | Batched prefill kernels. |
| `kernel.fp16` | `true` | Allow FP16 routes. |
| `kernel.hfq4g128_mmq` | `true` | Allow HFQ4G128 MMQ dispatch. |
| `kernel.rocblas_off` | `false` | Disable rocBLAS dispatch. |
| `fusions.force_unfused` | `false` | Force supported projection paths unfused. |
| `fusions.npu_trunk` | `"auto"` | Qwen4 trunk projection engine: `off\|auto\|on\|emulate` (case-insensitive). `auto` (default) resolves silently to `off` on every arch except gfx1151, with no NPU I/O or allocation. On gfx1151, it arms only for eligible single-device/no-EP loads: Flash-Next (K=2560, stock MQ6G256V2 inputs) or Qwen4-35B-A3B (K=2048, uniform `MQ6G256V2` or `Q8_0` source across every GDN and QSA input projection; mixed source dtypes are refused). For the 35B, MQ6G256V2 uses rotated F16 activations; Q8_0 uses unrotated F16 activations. Both stock sources have separate matching built-in measured calibrations (see the next row). Under `auto`, Q8_0 uses its matching built-in calibration when the configured file is absent; a present file takes precedence. Forced `on` and `emulate` can run either source without a matching record. Both geometries need the full 8192-row prefill scratch rung and enough free memory; the NPU firmware must be readable, and the calibration must match the device/build/model identity and select a nonempty family set. The built-in calibration is the normal path and applies on any Halo kernel/firmware/GPU PCI address, keyed by arch/build/model/epilogue/route; under `auto` each request picks its NPU family subset and pair plan from GPU/NPU rate scales learned live in this process, see [live rate scales](npu/npu-trunk.md#live-rate-scales-auto). Any refusal logs one `npu-trunk: off (reason)` line (prefixed `WARN` when a qualifying load fails to arm the NPU) and the load continues GPU-only. The armed trunk pins 792,780,800 B for 35B or 1,053,843,456 B for Flash-Next of userptr arenas against `RLIMIT_MEMLOCK`; grant a bounded limit of 1,318,060,032 B (`LimitMEMLOCK=1318060032`, `ulimit -l 1287168`), see [host memlock limit](npu/npu-trunk.md#host-memlock-limit). Once continuous-batching lanes are staged on a load whose lanes are pinned exact (Qwen4-35B-A3B on gfx1151, or any load with `serve.batch_exact` greedy or seeded), `auto` schedules every prefill GPU-only, so a prompt alone runs the same chunks as in a lane and gives the same output (logged once as `npu-trunk: lanes staged, prefill runs GPU-only chunks`); a long prompt alone then loses the pair speedup. `off` is the kill switch. `on` requires the NPU and `emulate` runs the bit-identical GPU emulation of the NPU numerics: both refuse an ineligible load or arch instead of falling back, and both tolerate a missing or mismatched calibration (logged as `calibration=none (forced)`; every family is used). Other lane loads (Flash-Next with `serve.batch_exact` off) keep the NPU schedule. Both forced modes keep their pairs when lanes are staged, and on an exact lane load the load log then warns that prompts longer than one chunk can differ between alone and in a lane. |
| `fusions.npu_trunk_calibration` | `""` | Empty resolves to `<hipfire home>/npu-trunk/calibration.json`; alias `npu_trunk_calibration`, env `HIPFIRE_QWEN4_NPU_TRUNK_CAL` (a non-empty path replaces the default). A calibration is `schema_version` 4 JSON that rejects unknown fields. A file at the path wins; only a **missing** file uses the compiled-in measured Halo calibration (Flash-Next stock or overlay; Qwen4-35B-A3B has separate stock records: MQ6G256V2 at `calibrations/halo-xdna2-35b-a3b-v1.json` with model-index SHA-256 `fb8599ef30f0614d002fe68e8dacc9085365743d309be2560c46defa1af56775`, and Q8_0 at `calibrations/halo-xdna2-35b-a3b-q8-v1.json` with model-index SHA-256 `424ffd24d19383fb8300c24dbdcbefb0acd783900e2e7d9d0d28061a80e98794`), so an unreadable or invalid file is an error and never falls back to the built-in. A calibration file is an optional strict override and passes a strict key check (arch, GPU PCI address, NPU firmware, build, kernel release, model-index hash, epilogue, trunk route); `auto` treats a mismatch as GPU-only and never recalibrates. Where available, the built-in calibration binds on the hard key fields only (arch, build, model-index hash, epilogue, trunk route) and applies on any Halo kernel, NPU firmware and GPU PCI address at margin 0.0; when those differ from the record the load logs one `npu-trunk: built-in Halo calibration (measured on kernel <k>, NPU firmware <fw>, GPU <bdf>) applies by arch/model/route; this host ...` line. Live rate scales correct its speed for the host (see [NPU trunk](npu/npu-trunk.md#live-rate-scales-auto)). Armed logs include `cal_source=file\|builtin`. No calibration/index I/O when effectively off. See [NPU trunk](npu/npu-trunk.md). |
| `fusions.qwen35_npu_trunk` | `"off"` | Experimental qwen3.8-27b dense NPU stage: `off\|auto\|on\|emulate` (gfx1151, Linux). `on` runs the AR prefill in bank pairs (8192 + 512..8192 rows) with every GDN/FA in-projection on the NPU (5.66 GB of resident W8 panels); `emulate` runs the same W8 x A8 math on the GPU (5.2 GB twin, slow, parity only); `auto` pairs only where the built-in measured Halo calibration (`qwen3.8-27b.mq4`, keyed on its trunk index digest) prices the pair below GPU-only: full 8192 + 8192 pairs at every prefix, no bank B under about 2.3K rows; another model, arch or NPU firmware logs one `qwen35-npu: off` line and stays GPU-only. The first NPU fault turns the route off for the process and reruns that pair's rows GPU-only. Shorter tails and the DFlash prompt seed stay GPU-only. Env `HIPFIRE_QWEN35_NPU_TRUNK`. |
| `memory.oom_guard` | `auto` | Memory preflight OOM guard — see [Memory](#memory). Gates the host available-memory headroom check (`MemAvailable` minus the CMA region) and, only when explicitly `off`, the load-time VRAM fit refusal of an explicit single-card Qwen VMM `max_seq`; the R9700 deployment-target VRAM-budget check always runs. Env: `HIPFIRE_OOM_GUARD`. |

The following default-off keys are experimental kernel-route overrides. They
are typed booleans, process-scoped, and visible in `hipfire config list` with
per-key help:

| Family | Keys |
|---|---|
| RDNA3 QKV/ZA | `kernel.rdna3_hfq4_qkv_wave64`, `kernel.rdna3_hfq4_qkvza_2wave`, `kernel.rdna3_hfq4_qkvza_wavepack4`, `kernel.rdna3_hfq4_qkvza_ldsx8`, `kernel.rdna3_hfq4_qkvza_reduce_chain`, `kernel.rdna3_hfq4_qkvza_hoist_x32` |
| RDNA3 residual / sigmoid / head | `kernel.rdna3_hfq4_residual_k2048`, `kernel.rdna3_hfq4_sigmoid_tight_grid`, `kernel.rdna3_hfq4_sigmoid_rows4`, `kernel.rdna3_hfq4_lm_head_k2048`, `kernel.rdna3_hfq4_moe_gate_up_k2048` |
| RMSNorm | `kernel.rmsnorm_mq_tight_lds`, `kernel.rdna3_rmsnorm_wavegrid`, `kernel.rdna3_rmsnorm_split`, `kernel.rdna3_rmsnorm_sign_lds`, `kernel.rdna3_rmsnorm_sign_const` |
| MoE | `kernel.moe_grouped_i8_k8`, `kernel.moe_grouped_i8_k4`, `kernel.moe_grouped_i8_k4_gfx12`, `kernel.moe_grouped_m2`, `kernel.moe_grouped_4w`, `kernel.moe_down_combine_vec4`, `kernel.moe_hfq6_i8`, `kernel.moe_hfq6_v2` |
| Other kernel routes | `kernel.fp8_wmma`, `kernel.dot2_gemv`, `kernel.wo_mmq`, `kernel.lm_head_overwrite`, `kernel.hfq4_mmq_gfx906_y64`, `kernel.gate_up_nosync`, `kernel.qkvza_split_tail`, `kernel.gfx942_gemv_v3`, `kernel.deterministic`, `kernel.q8_batched_legacy`, `kernel.rope_interleaved_legacy`, `kernel.rocblas_all_archs`, `kernel.lloyd_force_baseline` |

`kernel.mq4v2_gateup_k5120` (exact gfx1100, K=5120, 17408 rows per output) is default on since 0.4.1: that gate/up decode runs on a fixed-group-count kernel whose output is byte-identical to the generic one. Set `hipfire config set kernel.mq4v2_gateup_k5120 false` to restore the generic route; the one-shot compatibility override is `HIPFIRE_MQ4V2_GATEUP_K5120=0` / `1`. This process-wide setting is snapshotted at GPU initialization; restart an existing daemon after changing it. Other architectures, shapes, and quantization formats keep their existing routes. Compiler-less installations need a kernel pack containing `fused_gate_up_mq4g256v2_k5120_gfx1100` (the 0.4.1 gfx1100 pack carries it).

Architecture-gated default-on kernel routes (exact arch only; other arches keep their prior routes; all are process-wide and snapshotted at GPU initialization, so restart an existing daemon after changing them):

| Key | Default on | Opt out | Notes |
|---|---|---|---|
| `kernel.gfx1100_fa2_split_verify` | exact gfx1100 | `false` / `HIPFIRE_GFX1100_FA2_SPLIT_VERIFY=0`; parent `kernel.verify_attn=false` / `HIPFIRE_VERIFY_ATTN=0` | Uses FA2 split-KV S8 only inside the existing dense Qwen H24/KV4/HD256, Q8/Q8 VMM-KV, sequential B4..32 long-context verifier envelope; admission, capture and Redline guards are unchanged. Its split partial/merge reduction order is not byte-identical to the incumbent route; promotion is backed by logit KLD, a hard30 task tie and canonical-XTS DFlash A/B evidence. |
| `kernel.gemma4_ple_branch_batched_prefill` | `auto`: exact gfx1100, gfx1151 and gfx1201 | `false` / `HIPFIRE_GEMMA4_PLE_BRANCH_BATCHED_PREFILL=0` | Exact-arithmetic batched PLE branch projections; gfx1101, gfx1102, gfx1200 stay off. Separate from `kernel.gemma4_ple_batched_prefill` (default off). |
| `kernel.gfx11_q8_fa2_wide` | `auto`: exact gfx1100 and gfx1151 (not gfx1100-only) | `false` / `HIPFIRE_GFX11_Q8_FA2_WIDE=0` | Whole-chunk Q8/Q8 FA2 prefill; requires `kernel.gfx11_fa2_prefill`. gfx1151 enabled deliberately in commit `ae9c5cf9d12a5a63ae60630637d22d00a4fc964e` via the twin CU-mode dispatch (same arithmetic, byte-identical). |
| `kernel.pm_decode` | `auto`: exact gfx1201 | `false` / `HIPFIRE_PM_DECODE=0` | Loads the embedded, oracle-accepted PeaceMaker twins of the five W1 decode projection modules (`fused_qkvza_hfq4g256_mq4v2`, `fused_qkv_hfq4g256_mq4v2`, `fused_gate_up_hfq4g256_mq4v2`, `gemv_hfq4g256_multirow_default_mq4v2`, `gemv_hfq4g256_residual_mq4v2`) instead of compiling them with hipcc. Each image is pinned by bundle and ELF SHA-256 and refused on mismatch. Byte-identical outputs; the hipcc modules stay in the kernel pack for the opt-out; other arches never load the twins. |

See [`env-vars.md`](env-vars.md) for the full per-variable rows.

The experimental gfx1201 twin is independently controlled by `kernel.gfx12_mq4v2_gateup_k5120` (`HIPFIRE_GFX12_MQ4V2_GATEUP_K5120=1` / `0`). It does not change the gfx1100 default above. Restart the daemon after changing this process-scoped setting. Compiler-less installations need a pack containing `fused_gate_up_mq4g256v2_k5120_gfx1201`. The twin preserves DEV/RT weight loads, quantization, arithmetic and resident weight layout. Initial R9700 AR ABBA showed only +0.37%; this is not a statistically established E2E speedup.

Diagnostic booleans all default off: `diagnostic.prompt_token_heat`,
`diagnostic.prompt_heat_json`, `diagnostic.draft_gemm_dump`,
`diagnostic.draft_subphase`, `diagnostic.mmq_quantize_only`,
`diagnostic.blob_force`, `diagnostic.gemm_dump`, and
`diagnostic.qkv_bias`.

Process-wide scalar policy is typed as well:

| Key | Default | Values / purpose |
|---|---:|---|
| `hardware.devices` | `null` | Comma-separated device list in logical order: PCI-order index (`rocm-smi` order), `gfxNNNN` (first free card of that arch; repeat for more), `GPU-<uuid>`, or PCI address. Resolved from the KFD topology, reserved, installed as `ROCR_VISIBLE_DEVICES` UUIDs/ordinals plus HIP `0..N-1` before initialization, and checked against HIP after it. See [multi-gpu.md](multi-gpu.md#device-selection). |
| `hardware.uniform_vram_tolerance_gb` | `null` | Free-VRAM spread override; unset uses the compiled default. |
| `generation.loop_guard_threshold` | `0` | Repeated 4-gram count that forces EOS; zero disables. |
| `generation.loop_guard_window` | `256` | Token window inspected by the loop guard. |
| `generation.engine_loop` | `"auto"` | `auto`, `engine` or `legacy` (G12). The shared engine loop over the mesh executor serves these allowlisted routes: Qwen4 AR (text and, without a drafter, one-image Flash-Next turns) and Qwen4 MTP / DFlash2 on a Single load, Qwen3.5 text AR, DFlash and MTP on one device (arch 5 and arch 6), Qwen3.5-VL image turns on one device without a drafter (singleton, and with `serve.vmm_batch` on the N-request scheduler, where an image conversation parks in a lane with its 3D M-RoPE phases), Gemma 4 AR and EAGLE, Inkling-2-Mini AR and its DFlash 2 / DSpark speculation on one device, Raon-1-mini AR and DFlash2 on one device, LLaMA AR and spec (arch 0 and arch 1), Qwen2 AR and spec (arch 7), MiniMax-M2 AR and n-gram (arch 10), LFM2.5 dense and MoE text AR and n-gram and LFM2-VL image AR (arch 11), singleton LFM3 text AR (arch 26, text-only loads), dots-ocr (arch 8, text and image), Maple-Preview AR (arch 15), and Muse Glimmer AR and its inline DFlash (arch 14). DeepSeek V4 AR on one device uses the engine with the G9 forward. With `serve.vmm_batch`, Qwen4, Qwen3.5 (AR loads, and greedy DFlash and MTP window lanes on the engine lane store), Gemma 4, Inkling-2-Mini, LLaMA, Qwen2, MiniMax-M2, LFM2.5 text, dots-ocr, Maple-Preview, DeepSeek V4 and Muse Glimmer (AR loads) stage engine lanes and serve continuous batches on the N-request scheduler (a `topology.pp` load keeps the legacy loop). DeepSeek V4 lanes require gfx1151, F32 KV, no drafter and `serve.batch_exact = "off"`. Tool requests keep the singleton grammar. `auto` (default) decides at each load: Qwen4 Flash-Next, Qwen4-35B-A3B on a single gfx1151 (`serve.continuous_batch_size = 1`, AR without a drafter or DFlash2), Gemma 4, Maple-Preview, LFM2.5 text (dense and MoE, no vision tower) single-device Qwen3.5 text loads (AR and MTP; no vision tower) and single-device Muse Glimmer AR loads (no DFlash drafter) on gfx1151 run their allowlisted routes on the engine loop. DeepSeek V4 Flash MQ2R AR runs on the engine on a single gfx1151 with replicated F32 KV, six experts per token and no drafter. Qwen2 AR (arch 7, no speculator) and dots-ocr text AR (arch 8, no speculator) run on the engine loop; dots-ocr, LFM2-VL and Qwen3.5-VL image requests require explicit `engine` and keep the legacy loop under `auto`. Maple-Preview and LFM2.5 on another arch, LFM2-VL, LFM3, speculative Qwen2 or dots-ocr loads, other DeepSeek V4 loads and every other family (other Qwen4-35B-A3B loads, Qwen3.5 with a DFlash draft, on another arch, with a vision tower or on several devices, Raon, Inkling-2-Mini, LLaMA, Mistral, dense Qwen3, and Muse Glimmer with a DFlash drafter, on another arch or on several devices, included) keep their legacy loop; the speculative turns of a Muse Glimmer 1.5 DFlash-2 load run the engine spec loop under every value (HIPF-1623). `engine` runs every allowlisted route on the engine loop. `legacy` keeps every route on its legacy loop; it stays selectable for one release. Every `done` reports `loop`. The load ack's `engine` object tells which routes of the load run on the engine (`ar`, `verify`, with the reason when not), `session_reuse` and the staged `lanes`. On the engine loop, a request that leaves the route it asked for lists each step in `fallback` on its `commit_ready` and `done`, also on a cancel: `{"kind": "no_admission" \| "engine_to_legacy" \| "spec_to_ar" \| "lane_to_resident", "reason": ...}`. A request that took its route has no `fallback`. |
| `kernel.flash_partials_batch` | `null` | `null` or int 0–65536; prefill flash-attention scratch multiplier. |
| `kernel.lm_head_f16` | `"auto"` | `auto`, `native`, `f16`, `f32`, `fp32`, `legacy`, plus numeric compatibility aliases `1`/`0`. |
| `diagnostic.prompt_heat_limit` | `64` | Maximum token-heat rows. |

Developer-only scalar and variant controls live below `diagnostic.kernel` so
they remain visible and typed without becoming registry-authorized product
defaults:

| Key | Values when set |
|---|---|
| `diagnostic.kernel.gemv_rows` | `"1"`, `"2"`, `"4"`, `"8"` |
| `diagnostic.kernel.fp16_layer_min`, `diagnostic.kernel.fp16_layer_max` | non-negative layer index |
| `diagnostic.kernel.hfq3_mmq_layer_min`, `diagnostic.kernel.hfq3_mmq_layer_max` | non-negative layer index |
| `diagnostic.kernel.mmq_min_batch`, `diagnostic.kernel.rocblas_min_batch` | non-negative batch threshold |
| `diagnostic.kernel.lloyd_mb4`, `diagnostic.kernel.mq3_mb4` | `"1"`, `"2"`, `"4"` |
| `diagnostic.kernel.gate_up_variant` | `ldsx`, `k4`, `ldscoop`, `2tile` |
| `diagnostic.kernel.gfx11_weight_load_policy` | `buffer`, `global`, `flat-buffer` |
| `diagnostic.kernel.gfx12_weight_load_policy` | `rt`, `global`, `ht`, `nt-rt`, `nt-ht` |
| `diagnostic.kernel.gfx942_mfma_prefill` | `"1"`, `"2"`, `"3"`, `"4"` |
| `diagnostic.kernel.rdna2_variant` | integer 1–5 |
| `diagnostic.kernel.wo_wmma_variant` | `ksplit`, `ksplit_det`, `k2`, `k2x32`, `k4`, `wmma`, `wmma2` |
| `diagnostic.compiler.hipcc_extra_flags` | advanced local compiler-flag string |

Every field currently read by the centralized `RuntimeConfig` and
`FeatureFlags` snapshots has a schema mapping and crosses the CLI/daemon
boundary in the versioned `ProcessConfig`; no child-environment projection is
used.

### Experimental developer controls

The long tail of kernel experiments and diagnostics is available in one flat,
global-only TOML namespace instead of as hundreds of ambient process switches:

```toml
[developer]
gfx1151_gate_up_wave64 = true
moe_iu4_wide_tiles = false
replay_pm4_queues = 4
```

The CLI accepts the same keys (`hipfire config set
developer.gfx1151_gate_up_wave64 true`) and preserves the supplied scalar
spelling. A legacy `HIPFIRE_FOO=value` one-shot maps to
`developer.foo = "value"` during startup resolution. Developer values are
snapshotted before GPU initialization, sent in `ProcessConfig`, and read only
from that immutable snapshot. They are never registry-authorized or valid in a
per-model overlay. Prefer a typed schema key whenever one exists.

Direct production reads of `HIPFIRE_*` are restricted to bootstrap paths that
must be known before config discovery or process launch: home/model roots,
binary/registry locations, kernel cache, spill directory, and quant diagnostic
output. Examples and tests may still inject compatibility variables before
startup.

### Kept developer flags with typed keys (HIPF-430)

Developer flags kept on purpose by the HIPF-396 sweeps get a typed,
process-scoped key whose env spelling is the flag, and a `FeatureFlags` field
resolved once at GPU init; code reads the field, never the environment. The
field type follows the flag: a plain switch is a `bool` key and field, a
tri-state is an `auto`/`true`/`false` key and an `Option<bool>` field (`None` =
the load- or arch-conditional default), a value-carrying flag is a nullable
string key and an `Option<String>` field. A key added this way keeps the exact
legacy grammar of its environment variable (see
[`env-vars.md`](env-vars.md#manual--kept-developer-flags-kernel-side-hipf-430)),
while `config set` and TOML use the schema grammar. The env grammar lives only in
`promoted_flag_env_value` (`crates/hipfire-config/src/lib.rs`), which resolves
each raw value to `1`, `0` or `auto` (or the raw string for a value-carrying
key); the `FeatureFlags` reader tests only those resolved values. The
`[developer]` spelling it replaces is a removed key that fails the load and names
the replacement (see [Lifecycle status](#lifecycle-status)); the config test
`promoted_flags_retire_their_developer_spelling` fails for a key with an env arm
and no removed-key row. The TUI never arms a value-carrying key by accident:
Enter on an empty buffer of a nullable string key keeps it unset. Restart the
daemon after changing one.

| Key | Env | Default | Effect |
|---|---|---|---|
| `kernel.cb_verify_pm` | `HIPFIRE_CB_VERIFY_PM` | `true` | `false` runs the byte-identical hipcc `_k32` twins of the 64..=128-row wide-verify kernels instead of the PeaceMaker bundle. |
| `kernel.draft_collapse_off` | `HIPFIRE_DRAFT_COLLAPSE_OFF` | `false` | `true` disables the DFlash draft GEMM launch collapse (reference arm). |
| `kernel.hidden_scatter_fuse_off` | `HIPFIRE_HIDDEN_SCATTER_FUSE_OFF` | `false` | `true` restores the DFlash hidden-ring row-copy loops (reference arm). |
| `kernel.gate_up_bt` | `HIPFIRE_GATE_UP_BT` | `true` | `false` keeps the one-tile (bt1) gfx12 MQ V2 WMMA projection kernel at every batch; pinned by `docs/configs/batched-redline-pm4-product.toml`. |
| `kernel.a4_slab` | `HIPFIRE_A4_SLAB` | `true` | `false` keeps the token-order gfx1201 A4 activation layout instead of the B-1 slab layout (byte-identical values). |
| `kernel.qwen4_moe_ep_a8` | `HIPFIRE_QWEN4_MOE_EP_A8` | `"auto"` | Qwen4 A8 routed-MoE chain on exact gfx1201: `auto` inside EP prefill below the owner-routed floor only, `true` in every forward it serves, `false` never. The generic-route prefill of a non-Flash-Next geometry (Qwen4-35B-A3B) runs it on `auto` and `true`; `false` keeps its F32 expert route. |
| `kernel.qwen4_moe_iu4_layers` | `HIPFIRE_QWEN4_MOE_IU4_LAYERS` | `"auto"` | Qwen4-35B-A3B routed-expert prefill on exact gfx1201: which layers run the faster int4-activation (A4) numerics; every other layer runs int8-activation (A8). `auto` (default): every VRAM-resident layer A8, the best quality; a layer in 18-39 whose experts are host-mapped (spilled) keeps A4, since A8 has no host-mapped route (the load log counts them). `none`: no A4 layer at all. `all` puts every layer on A4 (fastest prefill, about 11-13% faster than all-A8, largest quality cost); `18-39` is the balanced int4 set and the previous default (about 6% faster prefill than all-A8 for +22% code / +33% WikiText-2 prompt KLD). Layers are comma-separated numbers and inclusive ranges below 64 (`0-4,10,18-39`); a malformed value is an error. Process-scoped (no per-model override). `developer.moe_sym_iu4` outranks it (`true`: every layer A4, `false`: the F32 expert route). Ignored on any other GPU; Flash-Next never reads it. |
| `attention.qwen4_qsa_wmma_gather` | `HIPFIRE_QWEN4_QSA_WMMA_GATHER` | `true` | `false` keeps Qwen4 QSA prefill attention on the hg4 kernel instead of the gathered F16 WMMA route. |
| `attention.qwen4_qsa_pooled_bf16` | `HIPFIRE_QWEN4_QSA_POOLED_BF16` | `true` | `false` drops the BF16 mirror of the pooled QSA index keys (exact gfx1151). |
| `diagnostic.dump_hidden` | `HIPFIRE_DUMP_HIDDEN` | `null` | A file prefix arms the hidden-state / router-logit dumps (the empty string too). |

The kept flags that already had a key are documented with them:
`kernel.fp16`, `kernel.rocblas_off`, `kernel.hfq4g128_mmq`, `kernel.iu4_prefill`,
`diagnostic.compiler.no_device_compiler` and `developer.qwen4_moe_sym_iu4`.

Stage 2 (arch-crate and runtime flags). Value-carrying and multi-valued flags
are nullable strings whose raw value the owning arch crate parses; readers
without a `Gpu` use `FeatureFlags::process()`:

| Key | Env | Default | Effect |
|---|---|---|---|
| `speculation.glimmer_spec_profit_guard` | `HIPFIRE_GLIMMER_SPEC_PROFIT_GUARD` | `true` | `false` keeps Glimmer greedy DFlash speculating when its windows lose to AR (pinned by `dense_rollback_gpu`). |
| `topology.ep_peer_allreduce` | `HIPFIRE_EP_PEER_ALLREDUCE` | `"auto"` | Qwen3.5 EP prefill reduce: `auto` canonical rooted peer, `true` legacy unrooted peer, `false` RCCL. |
| `topology.ep_peer_allreduce_decode` | `HIPFIRE_EP_PEER_ALLREDUCE_DECODE` | `"auto"` | EP decode all-reduce, same values as `topology.ep_peer_allreduce`. |
| `diagnostic.ep_dump_pos` | `HIPFIRE_EP_DUMP_POS` | `null` | Comma-separated positions for the DeepSeek V4 EP residual fingerprint dump; set also keeps the forward off the TP graph. |
| `topology.ep_unit_tail` | `HIPFIRE_EP_UNIT_TAIL` | `null` | Qwen4 EP D2 unit tail `T,F[,b=N]`; empty / `0` / `off` disables, unset is the shipped default. |
| `topology.qwen4_ep_tail_borrow` | `HIPFIRE_QWEN4_EP_TAIL_BORROW` | `null` | Qwen4 EP prefill tail borrow: `0` off, `1` 8192 rows, an integer that many rows. |
| `memory.qwen4_decode_share` | `HIPFIRE_QWEN4_DECODE_SHARE` | `null` | Qwen4 decode-share mode `auto`/`bind`/`bank`/`fixed`/`on`; anything else is off. |
| `topology.qwen4_ep_expert_hotset` | `HIPFIRE_QWEN4_EP_EXPERT_HOTSET` | `null` | Qwen4 EP per-expert plan sidecar path; empty or `0` keeps whole-layer placement. |
| `topology.qwen4_ep_draft_vocab_shard` | `HIPFIRE_QWEN4_EP_DRAFT_VOCAB_SHARD` | `null` | Qwen4 EP vocabulary-sharded MQ2 draft head: `1`/`true`/`on` requires it, other values off, unset follows the target exchange. |
| `speculation.mtp_ar_floor` | `HIPFIRE_MTP_AR_FLOOR` | `true` | `false` disables the Qwen4 MTP AR floor (forced-route tests and oracles). |
| `memory.qwen4_expert_stage` | `HIPFIRE_QWEN4_EXPERT_STAGE` | `null` | Qwen4 long-prefill expert staging: `1` on, `0` off, anything else the arch policy. |
| `speculation.qwen4_mtp_draft_rounds` | `HIPFIRE_QWEN4_MTP_DRAFT_ROUNDS` | `"auto"` | Qwen4 batched MTP head rounds: `auto` on for EP >= 2 or stock-FP8, `true` always, `false` never. |
| `speculation.qwen4_mtp_batched_fill` | `HIPFIRE_QWEN4_MTP_BATCHED_FILL` | `true` | `false` runs the serial Qwen4 MTP prompt fill (reference arm). |
| `kernel.qwen4_penalty_prepass` | `HIPFIRE_QWEN4_PENALTY_PREPASS` | `true` | `false` applies Qwen4 sampling penalties on the host instead of the GPU prepass. |
| `vision.vit_attn` | `HIPFIRE_VIT_ATTN` | `null` | Qwen3.5-VL tower attention `naive`/`qtiled`/`wmma`; anything else picks by arch. |
| `vision.vit_gemm` | `HIPFIRE_VIT_GEMM` | `null` | `mb8` forces the register-blocked Qwen3.5-VL tower GEMM. |
| `speculation.mtp_fill_fast` | `HIPFIRE_MTP_FILL_FAST` | `true` | `false` restores the Qwen3.5 MTP per-row prompt-fill concat loop. |
| `speculation.mtp_fill_pm_gemm` | `HIPFIRE_MTP_FILL_PM_GEMM` | `true` | `false` restores the incumbent Qwen3.5 MTP prompt-fill GEMM. |
| `speculation.dflash_prefill_device` | `HIPFIRE_DFLASH_PREFILL_DEVICE` | `true` | `false` restores the DFlash per-piece host capture at cold prefill. |
| `speculation.dflash_prefill_scatter_fast` | `HIPFIRE_DFLASH_PREFILL_SCATTER_FAST` | `true` | `false` restores the DFlash per-block prefill scatter. |
| `kernel.route_plan` | `HIPFIRE_ROUTE_PLAN` | `true` | `false` loads kernels lazily with nothing preloaded (route walks). |
| `kernel.t5_gpu` | `HIPFIRE_T5_GPU` | `true` | `false` runs the diffusion T5/CLIP conditioning on the host f32 reference. |
| `attention.raon_mirror_q8` | `HIPFIRE_RAON_MIRROR_Q8` | `null` | Raon MLA Q8 mirror: on / off / `force`; anything else fails the load. |
| `kernel.raon_prefill` | `HIPFIRE_RAON_PREFILL` | `null` | Raon prefill `batched` (default) or `serial`. |
| `speculation.raon_dflash_rollback` | `HIPFIRE_RAON_DFLASH_ROLLBACK` | `null` | Raon DFlash rollback `recurrence` (default) or `replay`. Non-wave32 archs fall back to `replay`. |
| `kernel.raon_railgun` | `HIPFIRE_RAON_RAILGUN` | `null` | Raon railgun decode `auto` / on / off. |
| `speculation.raon_verify_rowexact` | `HIPFIRE_RAON_VERIFY_ROWEXACT` | `null` | Raon row-exact verify blocks `auto` / on / off. |
| `kernel.raon_shared_ffn` | `HIPFIRE_RAON_SHARED_FFN` | `null` | Quantizer only: Raon always-active FFN storage `qt44` / `q8f16` / `bf16`. |

The kept runtime, prompt and CLI flags `HIPFIRE_DEFAULT_CHATML`,
`HIPFIRE_NORMALIZE_PROMPT`, `HIPFIRE_PREFILL_BATCHED`, `HIPFIRE_MTP_MODE`,
`HIPFIRE_TP_USE_RCCL`, `HIPFIRE_DFLASH_LOOKUP`, `HIPFIRE_SERVE_BATCH_SAMPLED`
and `HIPFIRE_SERVE_BATCH_SPEC` are env aliases of existing keys and are read
through the resolved config. `HIPFIRE_NO_REGISTRY_FETCH` stays a bootstrap
variable (above).

### Qwen4 expert-parallel and NPU controls

Typed schema keys (process-scoped, except `topology.ep_ar_wire`, which is per load):

| Key | Default | Values | Notes |
|---|---|---|---|
| `topology.ep` | `1` | integer 1–8 in the schema; a load accepts the same range | Env `HIPFIRE_TOPOLOGY_EP`. The declaring carrier's kill switch (`HIPFIRE_QWEN4_EP=0` for Qwen4) forces `1` and wins over any configured value, even an invalid one. A load needs pp = tp = 1, N visible devices that are all the same exact arch (gfx1100 or gfx1201; a mixed set is refused) and peer access between every pair of ranks, or it is refused naming the missing requirement. Under the developer-only `HIPFIRE_EMULATE_GPUS` the ranks alias physical devices instead (one visible device is enough). Only carriers that declare `ep` serve `topology.ep` above 1 ([declaring carriers](multi-gpu.md#which-carriers-declare-which-axis)): any other model is refused at load admission, before the resident model is unloaded, with `<family>: this model family cannot be split across GPUs in expert-parallel mode (topology.ep = N). Set topology.ep = 1 to load it on one GPU`. |
| `topology.pp` | `1` | integer 1–8 | Env `HIPFIRE_TOPOLOGY_PP`. Pipeline-parallel degree: the model's layers split into N contiguous stages across the first N visible devices (`hardware.devices` / `HIPFIRE_DEVICES`). An explicit load request with `pp` above 1 wins and the configured value is not read; a request of 1 or none uses `topology.pp`. An invalid configured value is refused naming `1..=8` only when it is the value in effect. PP does not combine with `tp` > 1 or with `topology.ep` > 1. |
| `topology.ep_ar_wire` | `"bf16"` | `bf16` or `f32` | No environment spelling; a per-load setting the CLI forwards in the load request (global or per-model `config.toml`, `hipfire config set topology.ep_ar_wire f32`). Only the Flash-Next two-card trunk shard reads it (`topology.ep = 2` over exactly two gfx1201 cards, `HIPFIRE_QWEN4_EP_TRUNK_SHARD` default on); every other load ignores it. It sets the wire format of the mixer (GDN `out_proj` / QSA `o_proj`) partials in the fused all-reduce: `bf16` (default) rounds each rank's f32 partial to bf16 before the fold; `f32` sends them unrounded and rounds `p0 + p1` once, which brings the KLD against the BF16 teacher below one card at about 2% decode cost on the story workload and about 2% prefill. The FFN partials always travel as bf16 (already bf16-exact). Numbers in [multi-gpu.md](multi-gpu.md#flash-next-ep-enabling-and-status). |
| `fusions.npu_trunk` | `"auto"` | `off` \| `auto` \| `on` \| `emulate` | gfx1151, single device only; see the stable-controls table above. |
| `fusions.npu_trunk_calibration` | `""` | path string | See the stable-controls table above. |
| `fusions.qwen35_npu_trunk` | `"off"` | `off` \| `auto` \| `on` \| `emulate` | Experimental qwen3.8-27b dense NPU stage; see the stable-controls table above. |
| `kernel.npu_spillover` | `false` | bool; env `HIPFIRE_NPU_SPILLOVER` | Opt-in, gfx1151-only XDNA NPU spillover sidecar. Needs a pulled, verified `.xdna.zip` sidecar declared by the registry entry: with the flag on and no declared sidecar the load stays GPU-only (one log line); a declared sidecar that is missing or fails verification fails the load with a `hipfire pull` hint. Never active on other architectures. |

With `topology.ep` > 1 the loader refuses DFlash (including a draft path), DSpark, n-gram drafting, adaptive KV, an EAGLE drafter, an experts-per-token override and a non-`single` compute placement. Native MTP attaches only on an explicit request (`--spec mtp` / `speculation.mtp = "on"`; `auto` stays AR). Lane entry points, state snapshots and `HIPFIRE_MTP_SAMPLED_MODE=naive` are unsupported under Qwen4 EP.

The expert-staging levers have no typed schema key. They are `[developer]` keys (a legacy `HIPFIRE_FOO=value` maps to `developer.foo`), read from the process snapshot at load; restart the daemon after changing them. For the two `ep_hot_*` levers only the exact value `0` turns the lever off.

| Developer key | Env | Default | Effect |
|---|---|---|---|
| `developer.fa_prefill_pm` | `HIPFIRE_FA_PREFILL_PM` | Q8_0 and native FP8: unset = on where qualified; explicit `true` / `1` or `false` / `0` wins | Codec-aware PeaceMaker full-causal prefill on exact gfx1201, H16/KV2/D256, 64..8192 query rows and context 1..262144. Q8_0 K/V and native FP8 E4M3 K/V use their own direct bodies after shared Q16 preconvert. FP8 token rows contain 512 codes and two f16 head scales (516 bytes); `FP8_KV_QUALIFIED` names exact gfx1201 for both PM routes. Unsupported codec/layout, replay recording and graph capture keep the incumbent route. Explicit `0` / `false` kills the route for that codec; this flag does not change auto KV selection. |
| `developer.fa_prefill_pm_qprep` | `HIPFIRE_FA_PREFILL_PM_QPREP` | Q8_0 and native FP8: unset = on where qualified; explicit `true` / `1` or `false` / `0` wins | Exact F5 Q-prep fold nested under both flags resolved for the actual cache codec. FP8 requires both flags enabled; disabling PM retains the incumbent regardless of this flag. Requires whole PM admission, 64 rotary dimensions, non-legacy half-split RoPE and a plain eager full-causal single-chunk layer. The codec must match both tier-plan entries: the Q8 or FP8 batched cache writer and corresponding masked attention. K then V are written with the matching production writer before `fa_prefill_pm_direct_codec`. FP8 has its own qualified rows; Q8 qualification never enables FP8. |
| `developer.moe_combine_v2` | `HIPFIRE_MOE_COMBINE_V2` | on where qualified (exact gfx1201 and gfx1151) | Admitted grouped BF16-input combine v2 (IU4 expert combine and the 35B WMMA chain combine at dim 2048, top-k 8, at least 512 rows); `false` / `0` restores the incumbent. Ordered top-k arithmetic is retained. |
| `developer.moe_router_fused_prefill` | `HIPFIRE_MOE_ROUTER_FUSED_PREFILL` | on where qualified (exact gfx1201) | Prefill-only exact softmax/top-8/renormalization fusion; all existing shape/execution prerequisites apply. `false` / `0` keeps separate operations. |
| `developer.moe_router_topk_multirow` | `HIPFIRE_MOE_ROUTER_TOPK_MULTIROW` | on where qualified (exact gfx1201) | Wave-per-row fused router (one wave32 per row, 8 rows per workgroup, any row count), byte-identical to the one-row fused router; requires fused-router admission. `false` / `0` restores the incumbent. |
| `developer.moe_shared_prepared_iu4` | `HIPFIRE_MOE_SHARED_PREPARED_IU4` | on where qualified (exact gfx1201) | Reuses one prepared shared-expert IU4 activation for selector and gate/up consumers; `false` / `0` keeps per-consumer preparation. |
| `developer.moe_shared_down_sigmoid_epi` | `HIPFIRE_MOE_SHARED_DOWN_SIGMOID_EPI` | on where qualified (exact gfx1201) | Shared-expert sigmoid-gate epilogue in the existing HIP `full_add_v3` entry, not a PeaceMaker route. Retains the admitted FMA/residual arithmetic. `false` / `0` restores the separate gated residual add. |
| `developer.qwen4_moe_wmma_chain` | `HIPFIRE_QWEN4_MOE_WMMA_CHAIN` | on where qualified (exact gfx1151 and gfx1100, Qwen4-35B-A3B grouped k8 prefill of 512+ rows) | The 35B routed experts run the F16 WMMA SwiGLU-epilogue chain of the sealed Flash-Next route (gate/up with BF16 SwiGLU rows, fused unscatter + FWHT128, BF16-row WMMA down, BF16-input combine) instead of F32 grouped rows + `moe_gate_up_unscatter_k8` + `silu_mul_f32` + `rotate_x_mq_128_v2`; `false` / `0` restores the F32 chain. |
| `developer.qwen4_dflash2_rank_head` | `HIPFIRE_QWEN4_DFLASH2_RANK_HEAD` | off (exact gfx1201, Qwen4-35B-A3B DFlash2) | The draft head of DFlash2 ranks each draft row's vocabulary with an MQ2 copy of the MQ6 `lm_head` (kernel `dflash2_rank_head`), takes the top 4096, rescores them exactly with the MQ6 head's dot product and merges them to the per-row top-K the candidate selector reads, instead of the dense MQ6 head over all 248,320 rows. The selector input equals the dense head's whenever the dense top-K lies inside the ranked 4096; a row whose leading K+1 values tie takes the dense head for that window. `true` / `1` turns it on. |
| `developer.gdn_qk_indexed` | `HIPFIRE_GDN_QK_INDEXED` | on where qualified (exact gfx1201) | Sequential Q8-state MoE prefill indexes key-head Q/K by value-head ratio instead of repeating Q/K; `false` / `0` restores repeat/copy. |
| `developer.gdn_moe_pre_fused` | `HIPFIRE_GDN_MOE_PRE_FUSED` | on where qualified (exact gfx1201) | Admitted MoE prefill uses the existing fused sigmoid/conv/norm/repeat preamble; `false` / `0` keeps separate launches. |
| `developer.gdn_moe_chunk_scan` | `HIPFIRE_GDN_MOE_CHUNK_SCAN` | on where qualified (exact gfx1201) | Admitted MoE prefill uses the existing GDN chunk scan with Q8 state and EF residual; `false` / `0` restores sequential processing. |
| `developer.qwen4_moe_sym_iu4` | `HIPFIRE_QWEN4_MOE_SYM_IU4` | unset = requested on gfx1100 / gfx1151 / gfx1201 | Grouped symmetric IU4 MoE prefill route for Qwen4. A typed boolean: `true` / `1` requests it, `false` / `0` keeps the whole incumbent route. `hipfire config set developer.qwen4_moe_sym_iu4 false`, a TOML boolean (or `"false"`, `0`) and `HIPFIRE_QWEN4_MOE_SYM_IU4=false` all disable it, exactly like `0`; any other spelling (`on`, `yes`, `2`, an empty value) is rejected with `invalid value for developer.qwen4_moe_sym_iu4: expected a boolean: true, false, 1 or 0`, never ignored. The request also needs the IU4 producers built with exactly the two-candidate activation search: on gfx1201 that is `kernel.g12_a4c2` (default `true`), on gfx1151 `kernel.gfx11_a4_candidates = "2"` (default), and any other `-DIU4_A4_CANDIDATES` value in `diagnostic.compiler.hipcc_extra_flags` withdraws it. Layers whose routed-expert headers fail the symmetry check (asymmetric artifacts) stay on the incumbent route. On gfx1100 the route is requested by default like the other two (the shipped NT1 gate/up and down module with the K3 down producer; **TODO-evidence: default-on decision record, see the CHANGELOG entry**): unset and `true` / `1` request it, `false` / `0` kills it everywhere, and the regular prefill and the S1 `AggregateSymIu4` window route (receipt `aggregate-sym-iu4`, resolved with a symmetric MQ4 artifact and exactly the two-candidate activation search `-DIU4_A4_CANDIDATES=2` in `diagnostic.compiler.hipcc_extra_flags`) read the same request, so they always agree; any other candidate value withdraws it, and a forced-but-unsupported `=1` prints one diagnostic and keeps the incumbent. On gfx1201, owner-routed prefill therefore has no single request key: it follows this developer lever plus those typed keys; on gfx1100 owner-routed prefill stays on the F16 WMMA grouped route (this lever gates only the single-device IU4 arm and the S1 aggregate window). |
| `developer.moe_sym_iu4` | `HIPFIRE_MOE_SYM_IU4` | unset = on by capability | Symmetric IU4 grouped routed-expert prefill route for qwen35 MoE artifacts whose loader-verified routed experts are symmetric qt44 gate/up + symmetric qt53 down (gfx1100, gfx1151 and gfx1201 PeaceMaker objects). A typed boolean like `developer.qwen4_moe_sym_iu4`; `false` / `0` is the kill switch and loads such an artifact with a WARNING onto its ~3.7x slower qt53 F32 prefill fallback. Without it, an arch lacking the objects (every arch but gfx1100, gfx1150, gfx1151 and gfx1201 today) or headers that fail verification refuse the load; an explicit `false` on gfx1150 keeps the fallback while the NT1 objects qualify. Independent of `developer.qwen4_moe_sym_iu4`; an explicit `HIPFIRE_IU4_PREFILL=0` also disables it. Numerics: BF16 slot boundaries, A4 activations (Qwen KLD vs the fallback: +0.0136 gfx1100, +0.0160 gfx1151, +0.0205 gfx1201; A3B mq4rs prefill vs `=0` at pp512 / pp16384: 3.25x / 2.03x on gfx1100, 3.37x / 2.80x on gfx1151). See `docs/env-vars.md`. |
| `developer.ep_hot_units` | `HIPFIRE_EP_HOT_UNITS` | unset: discover `<model>.ep.hot-units`; `0` off; absolute path explicit | Flash-Next EP2 hot-unit loan sidecar: a calibrated host-read count per expert unit (`scripts/ep_hot_units.py`) that lets each rank keep its hottest calibrated host-demand units VRAM-resident on top of the ordinary placement, funded from the reserve census. Default on for an exact gfx1201 two-rank load with a per-expert unit plan, the reserve census and the D2 tail on, when the sidecar is present; no sidecar changes nothing. A discovered sidecar that does not bind is skipped with one log line; an explicit path that does not bind is a load error; any other value is a load error. Read once per load. Full semantics in `docs/env-vars.md` (`HIPFIRE_EP_HOT_UNITS`). |
| `developer.ep_hot_loan_mib` | `HIPFIRE_EP_HOT_LOAN_MIB` | unset: the measured safe loan (768 MiB per rank); `0` off; positive integer MiB | Size of the hot-unit loan per rank, clamped to the measured safe loan with one log line; a non-integer value is a load error. Read once per load. Full semantics in `docs/env-vars.md` (`HIPFIRE_EP_HOT_LOAN_MIB`). |
| `developer.qwen4_expert_stage` | `HIPFIRE_QWEN4_EXPERT_STAGE` | on for gfx1201 and, for the borrowed-donor (packed) stage, on any discrete device whose measured host-to-device link is narrow (< 16 GB/s); off for unified memory and an unmeasured link; `1` / `0` force | Long-prefill host-expert staging: a long forward borrows the VRAM of the last two resident expert layers as DMA stages (no dedicated VRAM) and restores them before it returns, so decode residency is unchanged. The restore copies are pinned host RAM on top of the placement's pinned experts (2 x 1,275 MiB on the Flash-Next packed artifact), reported separately in the `qwen4 long-prefill expert staging` log line. With the variable unset the load measures the link once per device (64 MiB pinned `hipMemcpyAsync` H2D, one warm-up then the best of 5 event-timed copies, GB/s = 10^9 B/s); on gfx1100 this happens before the expert placement is sized, because the narrow-link default prefill chunk (`prefill.chunk_rows`) sizes it, and fast arches and an explicit `HIPFIRE_PREFILL_CHUNK_ROWS` never probe for the chunk. The stage charge the placement applies reads only the probe-free switch (explicit value, else gfx1201), so a measured link changes which expert layers stay resident only through that 8192-row chunk. Slab and tier layouts, whose stage buffers are dedicated VRAM, stage only under that probe-free switch (explicit `1`, or gfx1201) and otherwise keep the zero-copy mapped reads. A failed probe is "unmeasured" and never narrow. Unified-memory devices are never copy-probed. gfx1201 (an R9700 in a Gen5 x16 slot included) keeps its existing default whatever the probe returns. |
| `developer.qwen4_expert_stage_min_rows` | `HIPFIRE_QWEN4_EXPERT_STAGE_MIN_ROWS` | `min(2048, prefill chunk rows)`; a fixed `768` on a measured narrow discrete link off gfx1201; gfx1201 `2048` | Forwards with at least this many rows stage (integer ≥ 2, authoritative when set); smaller ones, decode and verify keep the mapped reads. The default is capped at the prefill chunk so a full chunk qualifies where the chunk is below 2048 (gfx1100 on a fast link: 1536); the narrow-link 768 is not lowered to the chunk, so a chunk admitted below 768 never stages. |
| `developer.qwen4_expert_cache_inflight` | `HIPFIRE_QWEN4_EXPERT_CACHE_INFLIGHT` | `64` | Integer `1..=4096`: target for paired gate/up + down fills in flight, shared by the per-layer pools of the shared runtime cache core (each pool may keep `ceil(cap / pools)` in flight, at least one). Pending slots cannot be evicted or published; completed bytes are published only after GPU retirement and paired completion. Invalid explicit cache settings fail even when the cache is off. |
| `developer.qwen4_decode_share` | `HIPFIRE_QWEN4_DECODE_SHARE` | `on` (unset or `auto`; `DECODE_SHARE_DEFAULT`) | Decode-share mode: `on` (default on admitted loads), `off` / `0` (and any unrecognised value), `bind`, `bank`, `fixed`. Lends the long-prefill scratch to a donor tail of the coldest resident experts' VRAM (mirrored in pinned host RAM, read through a BorrowPrefill expert view while borrowed, restored after the prompt) and, in `on`, charges only the dedicated forward in the expert-placement reserve so the hot budget grows by the difference. Scope: exact gfx1201, single device, ranked hot set, compact scratch plan; refused (silently unless set explicitly) with EP, a pp band, the NPU trunk, S1, DFlash, a CPU expert split, continuous batching or a chunk of 512 rows or fewer. An explicit `developer.qwen4_expert_hot_budget_mib` does not grow, so `on` becomes `off` for that load. `bind` (second expert view only), `bank` (owned test scratch) and `fixed` (real donor tail, plain budget) are A/B controls. Disable with `HIPFIRE_QWEN4_DECODE_SHARE=off`. Admission, the placement charge, the loan protocol and the log lines are in the `HIPFIRE_QWEN4_DECODE_SHARE` row of [env-vars.md](env-vars.md). |
| `developer.qwen4_decode_share_verify` | `HIPFIRE_QWEN4_DECODE_SHARE_VERIFY` | off | `1` verifies the donor tail against its host mirror right after materialization and, in `fixed` / `on`, after every donor restore (debug oracle; a mismatch fails the load or poisons the loan). |
| `developer.qwen4_decode_share_sync` | `HIPFIRE_QWEN4_DECODE_SHARE_SYNC` | off | `1` host-waits for the donor restore right after it is enqueued (A/B timing; puts the restore inside TTFT). `fixed` / `on` only. |
| `developer.qwen4_decode_share_log` | `HIPFIRE_QWEN4_DECODE_SHARE_LOG` | off | `1` logs one line per donor borrow epoch (tiles, class span, zeroed and restored MiB, host wait ms). `fixed` / `on` only. |
| `developer.qwen4_d2_default` | `HIPFIRE_QWEN4_D2_DEFAULT` | unset = measured selector | Typed boolean (`true` / `1`, `false` / `0`; any other spelling is rejected, never ignored). The per-load D2 measured default of an unset `memory.offload_exec` (see the "D2 measured default" bullet of the partial-offload section): unset runs the measured decode-cost comparison (the production CPU arm on the model's real host experts plus the copy-transport handoff, against PCIe from live link samples; D2 only when at least 15% faster), `true` turns the D2 CPU split on for every host-placed Flash-Next layer it can serve (hot-set tier layers, un-tiered host-mapped aggregate QT44/QT53 layers and host-mapped expert-slab layers whose present experts all have a CPU decoder) without the comparison (lab and receipt runs), `false` never arms it. An explicit `memory.offload_exec` always wins over both values, and `true` does not bypass unified memory or an unsupported layer. Decode and `<=4`-row verify only; prefill, placement and host allocations are unchanged. |
| `developer.qwen4_mtp_head_resident` | `HIPFIRE_QWEN4_MTP_HEAD_RESIDENT` | off | Typed boolean (`true` / `1`, `false` / `0`; any other spelling is rejected, never ignored), read once per single-card load. `true` keeps the native MTP head's routed experts (`mtp.layers.0.mlp.experts.gate_up_proj` / `down_proj`, 512 experts at 2.61 MB, 1,275 MiB, MQ4G256V2 / MQ4G128V2) VRAM-resident instead of host-mapped through the ordinary resident tensor path, charging the bytes against the expert hot set's budget as non-expert weight (512 fewer hot trunk experts). A load that cannot afford them, has no applied ranked hot set or no attached head refuses the knob with one `qwen4 MTP head resident: refused (...)` line and keeps the host-mapped head. A resident head never arms the head D2 split (`qwen4 MTP head D2: off (HIPFIRE_QWEN4_MTP_HEAD_RESIDENT ...)`); the head then runs the GPU kernel, so the contract against head-on-D2 is the D2 KLD contract below (CPU accumulation order differs), compared by target ids and tau, not byte identity. |
| `developer.qwen4_d2_window_rows` | `HIPFIRE_QWEN4_D2_WINDOW_ROWS` | unset = `8` on exact gfx1100 (aggregate/tier/whole-layer owners; slab recipes and EP keep `4`), `4` on every other arch; `4` is the kill on gfx1100 | Integer `4`..`8` (anything else refuses the load). Widens the D2 split's qualified whole-window verify from 4 rows to `N` without the lab-wide `HIPFIRE_QWEN4_WIDE_VERIFY_ROWS` override: executors built for `N` rows, the CPU arm serves windows up to `N` (no PCIe fallback), the native-MTP `auto` K cap follows (`min(GPU row-exact rows, N) - 1`, `N=8` is K7). Prefill, lanes, EP and the D1 splice are unchanged. See "D2 wide-window sweep" in the D2 status notes. |
| `developer.qwen4_slowlink_prefill` | `HIPFIRE_QWEN4_SLOWLINK_PREFILL` | unset = AUTO default selector: automatic candidate selection from 1,537 rows (first genuinely multi-chunk request, one row past the 1,536-row tile bound); `0` kill switch; `1` forces the shipping-path candidate | **S1 slow-link layer-major prefill; AUTO is the default selector.** A typed boolean (`true`/`1`, `false`/`0`; any other spelling is a load error). Unset runs the automatic candidate selector on a load and request that satisfy every check below; `1` forces the shipping-path candidate (a capacity shortfall fails the load with its exact byte deficit instead of falling back to the incumbent); `0` is the kill switch and forces the incumbent, and the automatic selector never probes the link on a killed load. Considered only on exact gfx1100 with a discrete device whose measured pinned host-to-device link is narrow (< 16 GB/s; the existing cached probe, never the card's own sysfs width), the qualified MQ4 packed Flash-Next recipe, a single-device whole-model auto-placed load and a long enough context, with a request of at least 1,537 rows (automatic and forced share that floor); a short context, a fast link, unified memory or an unmeasured link never selects it under either selector, and neither does expert parallelism, a pipeline band, a hot set, `whole-first`, an explicit `developer.qwen4_expert_vram_layers`, the CPU expert splice, an expert-keep artifact, a selected NPU trunk or externally captured prefill; each of these is the incumbent before any reserve or mutation. An explicit `developer.qwen4_expert_stage` = `0` is an opt-out of this route too. When selected, the load admits placement for it first: the purpose's mixer tile (768 rows for the product profile that every state, headroom, greedy and perf cell runs on; 512 rows for the primitive self-test profile that proves kernel correctness only), the prompt arena, a dedicated double-buffered expert ring plus one next-layer lookahead page store and the session boundary state are charged together against the actual post-initialization free device memory, and the placement keeps the largest trunk-layer resident count that fits (ten preferred, never a floor; zero is valid when the base budget fits and a host layer remains). Each host layer's routed experts then cross the link once per admitted window (layer by layer, the next layer's weights prefetched during the current layer's compute) instead of once per prefill chunk; route-dependent work is never run early. It is not bitwise the incumbent's 8,192-row manifest: the gate requires same-route determinism, exact greedy ids against the beta autoregressive route and the paired code24 decode KLD verdict. Receipts (`Qwen4Bundle::slowlink_receipt`) report the route actually run, its windows, bytes and spans. Measured base on the XTX at pp16384 is 1,738.9-1,750.2 tok/s (accepted release, ~1.87x beta); 2,000 tok/s is not a release block. The intended followup is the quality-gated PLACE + IU4 candidate (ordered resident-layer placement, `developer.qwen4_slowlink_resident_layers`, plus the gfx1100 explicit-opt-in IU4 window route `AggregateSymIu4`, above); QSA is excluded (fails 4K, repaired separately, never part of this stack) and no qualified performance beyond the measured base is claimed. The validation contract and its current evidence are in [`VALIDATION.md`](VALIDATION.md#s1-slow-link-layer-major-prefill-claim-scoped). |
| `developer.qwen4_sp` | `HIPFIRE_QWEN4_SP` | unset = on for exact gfx1100, off elsewhere; `0` kills | Typed boolean (`true` / `1`, `false` / `0`; any other spelling is rejected, never ignored), read once per Qwen4 load. Unset runs hybrid SP on exact gfx1100 (the default) and not on other architectures; `false` / `0` is the kill switch (touched-only SP then runs alone) and `true` / `1` asks for it on any arch (all but gfx1100 decline by name). SP, the short-prompt per-window mode of the S1 slow-link prefill (top-k\* experts stream, the rest run on the CPU, one canonical combine), when every load-time admission rule holds: an admitted S1 profile, exact gfx1100, the `Aggregate` window route (or `AggregateSymIu4`, whose SP windows run the F16 `Aggregate` route by a per-window override; see `docs/env-vars.md` `HIPFIRE_QWEN4_SP`), 512 experts, CPU quants for the host layers, a splice pool, the route-region fit (`sp_max_rows = min(5,376, fit)`, at least 2,048), the pinned-host fit and `serve.prefix_cache` off. A failed rule is a sticky named `sp: <reason>` decline that leaves S1 unchanged. Adds no VRAM: resident layers and the S1 census are identical with SP armed. When a rule declines the hybrid mode, touched-only SP (`developer.qwen4_sp_touched`, default on) runs instead and the load says why. Windows of 5..=`sp_max_rows` rows with no interior session cut, no one-row tile and capture `None`/`Bounded` take SP; every other window runs today's sweep. See [env-vars.md](env-vars.md). | With `developer.qwen4_sp_touched` also on, this hybrid mode wins and touched-only is its fallback.
| `developer.qwen4_sp_touched` | `HIPFIRE_QWEN4_SP_TOUCHED` | unset = on for exact gfx1100, off elsewhere; `0` kills | Typed boolean (`true` / `1`, `false` / `0`; any other spelling is rejected, never ignored), read once per Qwen4 load. Unset runs SP's touched-only mode on exact gfx1100 (the default, exact: byte-identical to the stream-all sweep) and not on other architectures; `false` / `0` is the kill switch and `true` / `1` asks for it on any arch (all but gfx1100 decline by name). The mode: the S1 slow-link prefill runs its own per-panel pipeline on the same short windows as `developer.qwen4_sp`, but streams only the experts each host layer routes to (one selective ring schedule, no CPU expert, no K2-ized F32-tail tile, no pinned owner, no new VRAM), byte-identical to the stream-all sweep. Admission needs an admitted S1 profile, exact gfx1100, the `Aggregate` or `AggregateSymIu4` window route, an S1 window of at least 2,048 rows and a ring with one page per 32 experts; a failed rule is a sticky named `sp: <reason>` decline that leaves S1 unchanged. With `developer.qwen4_sp` also on, the hybrid mode wins. Full semantics in `docs/env-vars.md` (`HIPFIRE_QWEN4_SP_TOUCHED`). |
| `developer.qwen4_expert_vram_layers` | `HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS` | unset (automatic placement) | `N` keeps the routed experts of trunk layers before `N` in VRAM and places layers at or past `N` in pinned host RAM. |
| `developer.qwen4_slowlink_resident_layers` | `HIPFIRE_QWEN4_SLOWLINK_RESIDENT_LAYERS` | unset or `front` = leading layers `0..N` | PLACE: which trunk layers an admitted S1 slow-link load keeps resident; the COUNT `N` stays the admission's decision. `front` (default, case-insensitive) is the incumbent placement; `spread` is the evenly-spaced set; otherwise a comma list of exactly `N` distinct layer indices. Any other value fails the S1 load naming the variable; MTP-layer experts stay host-mapped on this single-card path (an expert-parallel load keeps each rank's owned slice VRAM-resident). Full semantics in `docs/env-vars.md` (`HIPFIRE_QWEN4_SLOWLINK_RESIDENT_LAYERS`). |
| `developer.qwen4_expert_hotset` | `HIPFIRE_QWEN4_EXPERT_HOTSET` | unset: `<model>.expert-hotset` is used when it exists (gfx1201, and exact gfx1100 as part of the tier package `memory.qwen4_expert_hotset_gfx1100`) | Lever1 expert hotset, a decode-ranked per-expert VRAM placement (sidecar `kind` `hipfire.qwen4.expert_hotset`, version 1; format and binding in `docs/env-vars.md` and below). Unset applies the sidecar beside the model when one exists; `0` is the kill switch (whole-layer placement); an absolute path names the sidecar explicitly; a relative or empty value is a policy error. A sidecar that does not apply (missing, unreadable, bound to another base, wrong dimensions, another architecture, explicit `developer.qwen4_expert_vram_layers`) keeps whole-layer placement and never fails the load. The expert budget keeps a 512 MiB VRAM margin. |
| `developer.qwen4_expert_hotset_policy` | `HIPFIRE_QWEN4_EXPERT_HOTSET_POLICY` | unset: `ranked` | Developer-only, default-off placement policy for the Qwen4 expert hotset on exact gfx1201. `ranked` (the default, also when unset) is the current ranked per-expert hotset, unchanged. `whole-first` runs the same baseline whole layers as `developer.qwen4_expert_hotset` = `0` (same placement, materialization and route; no partial or tiered layers, no mixed experts, hot experts = 0), does not consult the sidecar even when `developer.qwen4_expert_hotset` names a path, and keeps the baseline long-prefill staging, charged to the same budget. Any other value is a load error naming the variable; where no hot set could apply (pipeline-parallel band, expert parallelism, explicit `developer.qwen4_expert_vram_layers`, unified memory) it is ignored with one log line, and gfx1100 ignores it silently. It preserves decode safety but may lose the ranked hotset's long-prefill gain, and decode and prefill may not both fit in the available memory; no new performance claim. Details in `docs/env-vars.md`. |
| `developer.qwen4_tier_counters` | `HIPFIRE_QWEN4_TIER_COUNTERS` | unset (off) | Developer-only diagnostic: `1` counts hot / CPU-cold / PCIe-cold distinct experts per D2 split layer call and prints one `[tier-counters]` aggregate per request (next cold prefill) and at unload (D2 armed only). |
| `developer.ep_peer_allreduce_decode` | `HIPFIRE_EP_PEER_ALLREDUCE_DECODE` | unset (canonical) | `1` selects the legacy unrooted peer all-reduce diagnostic, `0` selects RCCL. |

**S1 session-cache pressure host snapshots (opt-in with S1; no setting of its own).** When the S1 slow-link profile is attached to a load, the session cache is armed with a generic, bounded pressure-selected pinned-host snapshot policy; with no S1 profile nothing is armed and the non-S1 cache and admission behave byte for byte as before, with no extra allocation. The policy needs no new variable or config key and no architecture, card or format gate: its host budget is the cache's existing `memory.session_cache_bytes` (the gate fixture configures 2 GiB), and its device budget is the admitted profile's `device_snapshot_budget_bytes`, the admitted remaining free device memory after the non-expert and resident-layer bytes and the joint reserve (which already includes the safety margin). That budget is discretionary cache capacity above the full S1 peak plus safety, not extra reserve and not safety credit. Under device memory pressure a capture is placed in pinned host memory instead of being skipped: the part is copied directly into its final pinned allocation (never through a full device clone), the host tier is bounded by the host budget with normal eviction across pool, pending, resident, deferred and parked owners, restores copy straight back into the live context, and the existing device guard (and the 512 MiB floor for S1 device-policy allocations) still applies. Lineage, delta ranges and abort semantics are unchanged. Host ownership is reported beside the device-only fields in `SessionCacheUsage` (`host_budget_bytes`, `host_pool_bytes`, `host_pending_bytes`, `host_resident_bytes`, `host_deferred_release_bytes`, `host_parked_bytes`, `host_total_bytes()`, and the `host_captures_total`, `host_restores_total`, `host_evictions_total` and `host_skips_total` counters); the device fields and `device_total_bytes` stay device-only. The unchanged 512 MiB whole-product minimum-free gate and the 768-row product tile are not relaxed (the resident layer count is adaptive, ten preferred), and this storage tier does not by itself recover the active-compute headroom the historical hold missed. The envelope figure is a historical source-derived estimate with no GPU pass and no final base CI/serve PASS claimed: a source-derived host envelope estimate (S1 host census 52,930,156,544 B + the 2 GiB host pool + a 620,021,760 B pending ceiling + a 2 GiB driver allowance = 57,845,145,600 B against the 54 GiB declaration of 57,982,058,496 B, 136,912,896 B to spare) is an estimate, not a measurement, and no GPU pass is claimed.

**S1 bounded load-lifetime weight and F16-shadow arenas (S1 only; no setting of its own).** When, and only when, the S1 slow-link profile is selected on a load, the resident non-expert weights are carried in a small number of exact-size device roots, and the BF16 weights that already get an F16 shadow have their shadows laid out in a second family of roots, instead of one allocation per weight. The layout is one plan per load: members are placed by bytewise name order at 256 B alignment with deterministic next-fit, each root is bounded by the largest allocation the load would already have made for an eligible weight (never below 256 B), and the same plan is used by the admission census, by the fulfilment that uploads the weights and by the F16 shadow cache, so the bytes charged are the bytes allocated. Weight roots are allocated once at load, exactly the planned size, and live until the model is freed (a rollback or a failed construction releases them only after every view over them is gone). Shadow roots are allocated lazily, exactly the planned size, the first time a planned shadow is converted, and stay pointer-stable; a request that fits inside a member's reserved span never overruns it, and a shadow source that is not in the plan (for example a separately accounted native head) keeps the existing individual allocation. Allocation-granule padding is therefore charged once per root instead of once per weight, which lowers the device bytes the admission charges and so the pressure that reaches the host snapshot tier described above; the host-tier policy and session semantics themselves are unchanged by the arenas. There is no new variable or config key, no architecture, card, format or model-name gate (the plan is built from the weight roles, never from a quant number), and no change to the mixer tile (768 product, 512 primitive), the adaptive resident layer count (the largest that fits, ten preferred), the 1 GiB runtime reserve, the 512 MiB safety margin or the unchanged whole-product external + HIP 512 MiB minimum-free gate. Non-S1 loads, the fast, unified-memory and unmeasured-link paths and the incumbent route build no plan and keep every individual allocation and teardown path exactly as before. Source-derived fixture projection (a real-model CPU census, not a measurement and not a product constant): 1,096 core weights, 291 shadow owners, a largest eligible allocation of 675,430,400 B and a canonical plan of 9 weight roots plus 2 shadow roots (the 9+2 shape is a fixture the receipt tests build; no check selects on it), with a projected recovery of 1,010,670,848 B, which leaves a projected 48,509,588 B of slack at N = 10 / tile 768 after the 1 GiB runtime reserve and the 512 MiB safety margin, and 113,608,212 B at the primitive profile's tile 512 with its 217,821,184 B diagnostic. These are admission projections from source; **no GPU run has confirmed the recovery and none is claimed** (the recorded failed hold's receipts stay as they were). The gate's `load.placement` detail additively reports `arena_census`, and the run records `arena_census_end` once the lazy shadows exist. Per family it reports the member and root counts, alignment and root cap, the PLANNED payload, root-request and granule-rounded backing bytes with their alignment and granule padding, and the ACTUAL live roots, capacities and backing taken from the allocators' own capacities; `capacity_proof` is `exact` only when every root is live at exactly its requested capacity and the backing equals the plan's. A planned lazy root is never reported as actual (`planned_is_actual` is always false). A root whose capacity differs from its request, a census of the wrong length, capacities with no plan, a weight root that is not live after load, or an S1 profile without a plan fails the receipt (`load.placement`, or `load.arena_capacity` after the run); the non-gating residual diagnostic, the seven primitive checks and the strict product headroom are unchanged.

---

## Generation / sampling

| Key | Default | Validated range / enum | Notes |
|---|---|---|---|
| `temperature` | `0.30` | number 0.0–2.0 | Stored default only; see send path below. |
| `top_p` | `0.80` | number (0, 1] | Stored default only; see send path below. |
| `top_k` | `20` | int 1–100000 | Registry/TOML/request top-K cutoff; the built-in is omitted so daemon/model fallback remains authoritative. |
| `min_p` | `0.0` | number 0.0–1.0 | Relative-probability cutoff; zero disables it. |
| `presence_penalty` | `0.0` | number 0.0–2.0 | OpenAI-style flat penalty over the repeat window; zero disables it. |
| `repeat_penalty` | `1.05` | number 1.0–3.0 | Kept low; higher values harm some MQ4 greedy paths (source comment). Stored default only; see send path below. |
| `max_tokens` | `4096` | int 1–393216 | Per-turn generation cap for run / OpenAI fallback; 384 Ki tokens matches DeepSeek V4 Flash 0731's documented maximum output length. |
| `max_seq` | `32768` schema value; automatic on growing Qwen VMM KV | int 512–1048576 when set | Only an authored value (CLI, per-model or global TOML, one-shot env) is sent to the daemon; when omitted the daemon chooses per family. Automatic: min(checkpoint `config.text_config.max_position_embeddings`, card capacity after weights, admitted prefill scratch, and VRAM headroom). Explicit user values override either bound, including the trained window. |
| `thinking` | `"on"` | `on` \| `off` | Thinking **mode** (on/off). Independent of effort and of any hard think-token cap. When off wins, effort and cap controls are dropped with a warning. |
| `reasoning_effort` | `"auto"` | `auto` \| `none` \| `low` \| `medium` \| `high` \| `xhigh` \| `max` | **Semantic** effort only — prompt / framing strength. Field meaning never changes by family and is **never** reinterpreted as a token budget. `auto` means no preference: any resolved non-`auto` value from user config, per-model config, CLI, or an HTTP request wins; only when every layer is unset or `auto` does hipfire's default apply, which is `medium` on the effort-native Qwen3.8 and Ornith 1.5 contracts (the official Qwen3.8 template itself defaults to `xhigh`, so `medium` is a deliberate hipfire choice, not the template default). `reasoning_effort = "xhigh"` restores the previous behavior. Other contracts keep their own `auto` behavior. Unsupported or cross-family values are dropped with a warning (see below). |
| `thinking_budget` | `"med"` | `off` \| `low` \| `med` \| `high` \| `xhigh` \| `max` \| `uncapped` | Legacy **named cap preset** only on models that still honor that config route. Not an effort dial. On effort-native models the string is dropped with a warning (no implicit cap). `off` is not a token cap: on a contract that honors the named route it disables thinking like `thinking = "off"`. |
| `max_think_tokens` | *(absent)* | int 0–393216 when set | Explicit **integer** think-span cap (`reasoning.max_tokens`) on Qwen Jinja contracts. `0` or absence = uncapped. Positive N force-closes through the validated Qwen continuation path. DeepSeek, Gemma, Glimmer, and unsupported contracts drop this field with a warning rather than inventing model-specific closure behavior. Independent of mode and effort. |
| `max_total_think_tokens` | `0` | int 0–1000000 | Cross-reopen total `<think>` budget; `0` = off. |

### Reasoning contract (three independent axes)

Thinking controls are three orthogonal axes. A field's meaning never depends on
model family:

| Axis | Keys | Meaning |
|---|---|---|
| Mode | `thinking` / `reasoning.mode`; HTTP `chat_template_kwargs.enable_thinking`, `thinking.type` | Whether thinking is on or off for the turn |
| Effort | `reasoning_effort` / `reasoning.effort`; HTTP `reasoning.effort` / `reasoning_effort` | Semantic prompt strength only — **never** a budget |
| Cap | `max_think_tokens` / `reasoning.max_tokens`; legacy named `thinking_budget` / `reasoning.budget` | Hard think-token limit on contracts that support one; otherwise dropped+warned |

**Thinking budget map** (legacy named presets → integer, only when the loaded
model's contract still accepts the named-cap route):

| Preset | Tokens |
|---|---:|
| `off` | no cap; thinking disabled (same as `thinking = "off"`) |
| `low` | 512 |
| `med` | 2048 |
| `high` | 8192 |
| `xhigh` | 24576 |
| `max` | 32768 |
| `uncapped` | 0 (unlimited) |

**Rules:**

- Mode, effort, and cap are independent. Setting `reasoning_effort=low` does
  **not** invent a think-token cap; setting `thinking_budget=high` does **not**
  change effort.
- **Effort-native** models (Qwen3.8, Ornith 1.5, DeepSeek V4, Muse Glimmer) have **no**
  registry or built-in think-token cap by default. Qwen3.8 and Ornith 1.5 accept the
  explicit integer cap through the validated Qwen continuation path. DeepSeek V4 and Muse
  Glimmer expose effort but no parent-defined independent think-token cap, so
  integer and named cap fields are dropped with a visible warning.
- Registry cards may keep intentional `reasoning_effort` defaults. Omitting a
  budget field is the correct uncapped signal — do not pin effort-native tags
  to a hipfire named cap.
- Thinking disabled wins: effort and cap are dropped with a warning. On Qwen3.8 and Ornith 1.5 that includes the hipfire-resolved `medium` default.
- Qwen3.8 and Ornith 1.5 resolve effort through the existing CLI/config resolution layer: an explicit non-`auto` value from user config, per-model config, CLI, or HTTP wins; if every layer is unset or `auto`, the hipfire default is `medium`. The official Jinja templates are unchanged and still default to `xhigh` when no effort reaches them. This default never implies a think-token cap.
- Recognizable unsupported / cross-family values are normalized or dropped with
  `[WARN: INVALID CONFIG]` (server log + OpenAI response metadata under
  `hipfire.reasoning` / `hipfire.config_warnings`). Malformed types and
  out-of-range integers remain hard errors.
- Template probing checks the **loaded template**, not the model name: effort
  must change rendered prompt text. The registry Qwen3.8-27B MQ6 template
  supports `low`, `medium`, and `xhigh`. The ordinary loader prefers a
  configured/per-model template override; experimental multislot loads the
  embedded HFQ template directly. Both probe their effective template.
  Before 0.4.3, experimental multislot incorrectly reported `false` / `[]`
  without probing, causing valid effort settings to be dropped. Check `/health`:
  `reasoning_effort_native: false` means native effort was not established.
  An empty `reasoning_efforts` can also mean the baseline template render failed,
  or the tokenizer/template was missing, not that the model family lacks effort.
  `/health.reasoning_effort_probe_error` is `null` when the probe succeeds,
  including a template that simply ignores effort; otherwise it contains the
  failure reason. A load-time probe-error log also identifies the effective
  template source (including the path for a user override).
  For a genuinely non-effort-native Qwen template, use `thinking_budget` or
  `max_think_tokens` for a cap instead. Effort is never converted to a cap.
- `native` is **not** a `reasoning_effort` value or an alias for `auto`.
  Use a supported value from `/health.reasoning_efforts` (Qwen3.8:
  `low`, `medium`, `xhigh`). Unsupported strings can fall back to the
  configured/default effort; they do not enable missing template support.

**Family examples** (full HTTP surface: [`SERVE.md`](SERVE.md)):

| Family | Mode | Effort | Cap |
|---|---|---|---|
| **Qwen3.8** | `enable_thinking=false` → native empty closed think | `low` \| `medium` \| `xhigh`; when all layers are unset/`auto`, hipfire uses `medium` (official template default is `xhigh`; set `xhigh` explicitly to restore it); system-turn semantic prompt steering only — **not** a budget | Positive `max_think_tokens` force-closes; 0/absent uncapped. Named `thinking_budget` dropped+warned |
| **Ornith 1.5** | same Qwen on/off (`enable_thinking=false` → empty closed think) | Qwen3.8-compatible `low` \| `medium` \| `xhigh` semantic prompt steering (loader injects the same Qwen3.8 semantic block); when all layers are unset/`auto`, hipfire uses `medium` (medium unsteered; official default `xhigh`; the registry coding profile keeps `xhigh`); **not** a budget reinterpretation | Same Qwen integer continuation cap as Qwen3.8; 0/absent uncapped. Named `thinking_budget` dropped+warned |
| **Qwen3.6** (non-effort-native template) | same on/off | Effort **dropped+warned** — never converted to a cap. Set `thinking_budget` or `max_think_tokens` explicitly if you want a limit | Named preset or integer as requested |
| **DeepSeek V4** | `thinking.type` enabled/disabled (default on) | `low` \| `high` \| `max`; aliases `medium`/`xhigh`→`high`. | No parent-defined independent cap; integer/named cap fields dropped+warned |
| **Gemma4** | Boolean thinking; official default **off**; Plain/Gemma channel framing | No native effort — unsupported effort/cap dropped+warned | Unsupported; dropped+warned |
| **Muse Glimmer** | Always reasons (Onyx `to=self`); off dropped+warned | `low` \| `medium` \| `high` \| `xhigh` strength; no Qwen `<think>` framing | No parent-defined independent cap; integer/named cap fields dropped+warned |
| **Unsupported** | Controls dropped+warned | dropped+warned | dropped+warned |

**Effective sampling send order** (`request_f64` / `request_u64` / `run`): explicit CLI or HTTP request **>** per-model TOML overlay **>** registry `recommended_settings` **>** daemon/HFQ/arch fallback. This applies to `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, and `repeat_penalty`. Bare global sampling values are deliberately not transmitted on the current run/serve path; if one shadows a registry recommendation, the card value is recovered for that model. Registry entry `sampling` blocks are legacy metadata — the resolver reads `recommended_settings`; see [`MODELS.md`](MODELS.md).

`prompt.system` (legacy spelling `system_prompt`) is the corresponding request-scoped framing default. A client-supplied `system` or `developer` message wins; otherwise a per-model TOML value or registry-card `system_prompt` is inserted before the first user message.

---

## KV cache

| Key | Default | Validated values |
|---|---|---|
| `kv_cache` | `"auto"` | `auto`, `q8`, `fp8`, `bf16`, `fwht4`, `fwht3`, `fwht2`, `f32`/`f16` (DeepSeek V4 only); the `asymN`/`turboN`/`legacy-asym3` spellings were removed in 0.5.0 and are rejected (family-dependent support; see below) |
| `kv_k` | empty (unset) | Qwen-only: `q8`, `fwht2`–`fwht4` (`asymN`, `turbo`/`turboN` and `legacy-asymN` were removed in 0.5.0 and are rejected) |
| `kv_v` | empty (unset) | Qwen-only: `q8`, `lloyd2`–`lloyd4` |
| `kv_adaptive` | `"off"` | `off`, `conservative`, `balanced`, `aggressive`, or `advanced:k=<fwht4\|fwht3\|fwht2>,v=<lloyd4\|lloyd3\|lloyd2>` |
| `kv_backend` | schema `"vmm"`; automatic when not authored | `legacy` \| `vmm` |
| `state_quant` | `"auto"` | `auto`, `q8`/`int8`, `q8_ef` (Qwen3.8-Flash-Next only), `fp32`/`f32`, `q4`/`int4` (Qwen3.5 only). GDN/DeltaNet recurrent-state storage (`memory.state_quant`, env `HIPFIRE_STATE_QUANT`); `auto` = Flash-Next F32 on exact gfx1151, Q8 on every other arch, and never selects `q8_ef`; explicit values honored or refused, never rewritten; semantics in the Qwen4 paragraph below the Flash-Next table |

### Mode, K, and V

`memory.kv_cache` / `--kv-mode` is the whole-cache preset: quantized modes
seed a split *(K, V)* pair, while native `fp8`/`bf16` are one K+V layout
without an independent V axis. Typed `memory.kv_k` / `memory.kv_v` (CLI
`--kv-k` / `--kv-v`) are **Qwen-only** axis overrides, empty by default and
omitted from IPC when unset. They replace their respective axis of a split
pair; see the native override refusal below.

DeepSeek V4 `f16` on gfx1151, measured on a Ryzen AI Max+ PRO 495 (single
device, MQ2R 0731 artifact, DSpark sidecar): loads and generates coherent
text; decode is neutral (25.4 -> 25.8 tok/s short-context with DSpark,
drafter acceptance 24% -> 25%) while pp16384 pays for the storage convert
(163.5 -> 139.3 tok/s; single runs each, the f32 reference measured on the
same host and shape). Pick `f16` on gfx1151 for long-context capacity, not
throughput; the capacity delta itself is not yet measured on this host.

**Qwen K names** (shared table for `--kv-mode` preset K and `--kv-k`):

- `q8` → Q8 K
- `fwht2` \| `fwht3` \| `fwht4` → signed FWHT K at that bit width

**Removed in 0.5.0:** `asym2` \| `asym3` \| `asym4`, `turbo` \| `turbo2` \|
`turbo3` \| `turbo4` (aliases of `fwhtN` on Qwen) and `legacy-asym2` \|
`legacy-asym3` \| `legacy-asym4` (Givens asym K). They are rejected by
`memory.kv_cache` / `memory.kv_k` validation (config file, `config set`,
`--kv-mode`, `--kv-k`), the `HIPFIRE_KV_MODE` environment variable and the
daemon load request, with
`KV name '<name>' was removed in 0.5.0 (…); use fwht2|fwht3|fwht4 or q8`.

`fwht3` (and `fwht2`/`fwht4`) is an optional **headroom** mode on the
Qwen3.5-family sites of every arch: it shrinks K to trade quality for
context/VRAM. No default selects it (only the developer kill switch below).

Qwen3 dense (flat constructor) accepts only `q8` K; `fwhtN` is refused. The
llama-family **HFQ** and **Dir** loaders accept `q8`; any other name falls back
to `q8` with a warning (removed names say so).

**Qwen V names:** `q8`, `lloyd2`, `lloyd3`, `lloyd4`. Lloyd V **requires**
FWHT K. Lloyd V with `q8` K is rejected before teardown.

**Native pairs are indivisible.** An authored `--kv-mode fp8` or `bf16`
(or the same via config) cannot be combined with any authored K or V axis
override — even when the override would equal the native axis. Adaptive
plus a fixed K/V override is likewise refused. An `auto` selection that
landed on eligible gfx1201 native FP8 is **not** an authored `fp8` mode:
both axes together may replace that pair when the constructor supports
them; a single axis against native FP8 refuses and advises `--kv-mode q8`
or both axes (never FP8-K/Q8-V).

Unsupported K/V by topology, head dimension, or arch; and explicit native FP8/BF16 on unsupported arch/PP all fail
**before** destructive teardown with requested/effective values and
supported alternatives. No silent fallback on unsupported Qwen sites.

**Resolution of `auto` / unset (Qwen family):** native **fp8** (one K+V
layout) on exact **gfx1201** single GPU (`pp = tp = 1`) when the load is
native-eligible: attention geometry H24 / Hkv4 / D256 (dense 27B-class) or
H16 / Hkv2 / D256 (A3B MoE-class), no `kv_adaptive`, no
slots, no TP/PP split. Native `bf16` stays H24 dense-only: `auto` never
resolves an A3B load to `bf16`. Every other Qwen load resolves **q8/q8**:
gfx1100, gfx1151 and every other arch; gfx1201 with a different geometry,
with adaptive, on slots, or on PP / dense TP / MoE EP (those
policies have no native constructor); and Qwen3 dense (flat constructor).
gfx1200 / gfx11 / gfx94x never inherit fp8. Registry Qwen cards leave mode
as `auto` (a registry `default_kv_mode = "q8"` is not lowered into config).

**Non-Qwen families:** Maple keeps BF16/BF16 (registry and direct-path
auto; explicit `--kv-mode q8` still works). Gemma4 keeps its sliding tier
Q8 on every variant; its full-attention tier follows `kv_cache`: `auto`/`q8`
→ Q8 on every arch (no Gemma4 attend site admits native FP8),
`fp8`/`bf16` → load error, anything else → Q8 with a warning. Only Q8/Q8
loads take batched prefill and the session cache. llama HFQ,
MiniMax and LFM2-MoE resolve `auto` to q8. DeepSeek4 keeps its F32
compressor default (or explicit F16); V is not independently selectable
there. Other carriers keep their existing site policy (llama, MiniMax and
LFM2-MoE resolve `auto` to q8).

**Qwen3.8-Flash-Next / Qwen4 (arch 16)** has its own table: `kv_cache`
sets the storage of the QSA full-attention K/V arenas. The GatedDeltaNet
recurrent state is separate and follows `memory.state_quant` (below the
table): `auto` is F32 on exact gfx1151 and Qwen3.5's Q8 DeltaNet format on
every other arch; `q8` is the kill switch, `fp32` the explicit opt-in and
`q8_ef` the explicit-only error-feedback variant of `q8`.

| `kv_cache` | gfx1201 | gfx1151 (Halo), gfx1100 (7900 XTX) | other gfx11/gfx12 | gfx942 (MI300X) | other arches |
|---|---|---|---|---|---|
| `auto` / unset | `fp8` | `q8` (Q8_0 K/V, split-KV decode attention) | `bf16` | `bf16` (never `fp8`) | `bf16` |
| `bf16` | exact reference state (F32 K/V arenas, BF16-valued index keys) | exact F32 state (opt-in); F32 split-K decode attention on gfx1151 only | same as gfx1201 | same | same |
| `fp8` | E4M3 K/V with one f16 scale per head and token; indexer raw/pooled keys stored as BF16 (the same values) | refused | refused | explicit opt-in: the same row (E4M3 codes plus one f16 scale per head and token) in the gfx942 FNUZ-hardware format; indexer raw/pooled keys stay F32 | refused |
| `q8` | Q8_0 K/V: the dense q8 KV row (32-element blocks of one f16 scale and 32 int8 codes, encoded as `kv_cache_write_q8_0`); indexer keys stored as BF16 (the same values) | same (the `auto` default) | same (explicit opt-in) | refused | refused |
| anything else (`fwhtN`, `asymN`, `f16`, …) | refused | refused | refused | refused |

`auto` picks fp8 only on exact gfx1201 and only for a head geometry the
kernels implement (head_dim 256, even KV-head count; Flash-Next qualifies);
otherwise it stays `bf16`. On exact gfx1151 and exact gfx1100 `auto`/unset picks `q8` where the
model has head_dim 256 (Flash-Next qualifies) and falls back to the exact
`bf16` state where it does not; an explicit `kv_cache = "q8"` with another
geometry is refused rather than rewritten. `kv_cache = "bf16"` is the way back
to the exact F32 state on every arch, gfx1151 and gfx1100 included. On exact gfx942
`auto`/unset stays the exact `bf16` state; fp8 is served only by an explicit
`kv_cache = "fp8"` (same geometry requirement, refused rather than rewritten
when the model does not meet it). On every other arch `auto` never picks
`q8`; an explicit `q8` needs head_dim 256.
On gfx1151 and gfx1100 the decode attention follows the K/V format: split-KV
for q8 K/V (exact gfx1151 and exact gfx1100), split-K for the F32 state
(exact gfx1151 only). Both are KLD-gated, not bit-exact against the per-head
kernel.
The native MTP layer keeps the exact state. On Flash-Next, each trunk QSA
layer's context state is 4,736 bytes per token at `bf16`, 1,352 at gfx1201
fp8, 1,672 at gfx942 fp8 and 1,408 at q8 (12 layers at 262,144 tokens:
14,208, 4,056, 5,016 and 4,224 MiB). The gfx942 fp8 charge is the K and V
rows (2 × 516 = 1,032 B; a row is 2 KV heads × (256 E4M3 codes + one f16
scale)), the F32 raw index key (512 B) and the F32 pooled key (one 512 B row
per four tokens, 128 B); the index state is the same F32 state as `bf16`.
gfx942 uses legacy (fully allocated) context storage, so admission charges
the whole `max_seq`. The gfx942 FNUZ hardware encoder stores code bytes with
one f16 scale per head and token (the decoder doubles the scale for the FNUZ
bias). Stored bytes equal gfx1201's except that `0x80` is stored as `0x00`
(+0) for both input negative zero and negative underflow to zero. FNUZ has no
negative zero (`0x80` is its NaN), so a stored K/V row never contains `0x80`;
every other finite code is stored unchanged. Decoded values equal the gfx1201
fp8 row's up to the sign of zero; full byte identity is not claimed. The
Q8 GDN state is 3.88× smaller than F32. `memory.max_seq` goes up to the
native 262,144. Index keys hold the same values in every format, so
selection is unchanged; only the attention over the selected K/V rows sees
the quantization.

**GDN recurrent state: `memory.state_quant`.** Storage of the
GatedDeltaNet/DeltaNet recurrent state, separate from `kv_cache`. Values
`auto` (default), `q8`/`int8`, `q8_ef`, `fp32`/`f32`, `q4`/`int4`; legacy key
`state_quant`, env `HIPFIRE_STATE_QUANT`, CLI `hipfire config set state_quant
<value>`. `auto` is the per-model/arch default: on Qwen3.8-Flash-Next it is
**F32 on exact gfx1151 (Halo)** and Q8 on gfx1100, gfx1201 and every other
arch (each promoted independently); on the stock-FP8 profile (gfx942) F32 is
pinned and `q8` and `q8_ef` are refused; Qwen3.5 keeps Q8. `q4`/`int4` is
Qwen3.5-only and `q8_ef` is Qwen3.8-Flash-Next-only (Qwen3.5 refuses it). An
explicit value is honored or refused for the model/arch, never rewritten, and
there is no free-memory fallback from F32 to Q8. The Q8 and `q8_ef` formats
need 128×128 heads; Flash-Next qualifies.

**Kill switch:** `hipfire config set state_quant q8`, `state_quant = "q8"` in
the TOML, or `HIPFIRE_STATE_QUANT=q8` restores the Q8 recurrent state on
gfx1151.

**`q8_ef` (explicit opt-in).** `q8_ef` is plain Q8 recurrent state plus one
**live f16 error-feedback residual** per GDN layer per live owner (the request
state and each lane owner): the rounding error of each Q8 requantization is
kept in the residual and added back into the next step's state, so the
per-token requantization error is fed forward instead of dropped. It is never
selected by `auto`, by any default, or on any arch: it is used only when
`memory.state_quant = "q8_ef"`, `hipfire config set state_quant q8_ef` or
`HIPFIRE_STATE_QUANT=q8_ef` asks for it explicitly, and it is refused on the
stock-FP8 profile, on Qwen3.5 and without 128×128 heads. It is also refused on
every arch when the `HIPFIRE_QWEN4_GDN_Q8_INLINE=1` developer flag is set:
no GPU has run a `q8_ef` inline-WY chunk kernel, so none ships, and a `q8_ef`
chunked prefill always runs on its F32 reconstruction; unset one of them. Only
the live residual
carries EF: the capture ring, the transaction mirror and every session-cache,
prefix and disk snapshot hold **plain Q8** codes and scales, byte-identical in
layout to `q8`, so no snapshot or cache entry grows. The residual is zeroed,
in stream order, on initial reset, keep-0 rollback, partial rollback (the Q8
ring is replayed with the incumbent Q8 rollback kernel and the residual is then
zeroed), transaction restore, session/prefix/disk restore and lane reinit; an
uninterrupted AR step, a prefill launch and a full all-accept commit keep the
final residual. No historical residual is stored or restored.

**`q8_ef` numerics and scope.** A restored or rolled-back continuation
**intentionally differs** from the uninterrupted EF continuation, because the
residual restarts from zero after the restore or rollback. **MTP == AR is not
guaranteed** under `q8_ef`: native MTP resets the residual on rejection and
plain AR does not, so greedy IDs and live state may differ between routes, and
cold versus restored continuations may differ; those cross-route differences
are reported as diagnostics, while same-route, same-history determinism is
required. `q8_ef` is not bit-identical to `q8` or `fp32`. It uses its own
session-cache scope, `q8_ef-reset`; a `q8_ef` snapshot is never restored into a
`q8` or `fp32` scope and the reverse. The cost is **+54 MiB per live owner**
on Flash-Next (36 layers × 1,572,864 B, the storage size of the residual, not a
measured cost), independent of the capture-ring rows R and with no growth of
the ring, mirror or any cache entry; each reset also writes that plane once.
Admission charges the live plane once per owner.

**Sampled requests use AR on the Qwen4 35B-A3B profile unless the load's cell is
qualified for the row-exact verify, and under `q8_ef`.**
On the 35B-A3B profile temperature > 0 requests run AR instead of native MTP
unless the load is on a *qualified cell* (architecture × GDN state format that
passed the row-exact verify gates): the grouped multi-row verify logits differ
from one-row decode, and sampled native MTP on them failed the AR law on
measured hardware (gfx1201 and gfx1151). The qualified cells are gfx1201 and
gfx1151, each with the Q8 or F32 GDN state; every other 35B-A3B load logs `qwen4 native MTP
sampled: off for the 35B-A3B profile on this cell (sampled requests run AR;
greedy MTP stays on)`. On a qualified cell a sampled request verifies each window with the
routed MoE run exactly as AR decodes it, so the verify rows
equal AR's and the AR law holds; the load logs `qwen4 native MTP sampled: on
for the 35B-A3B profile (row-exact verify, up to N rows per window; ...)`, and a
sampled window never offers more than N rows. On gfx1201 that is one row at a
time (the rows cost more than the grouped ones); on gfx1151 it is the grouped
few-row MoE itself, whose gate/up stage is a seed-matched split launch that is
bitwise the single-row decode, so the window costs what a grouped window costs
and one recipe and one retained key set serve every request of the load. A
sampled request is priced with a per-arch window-cost
prior (the measured gfx1201 delta; the grouped table on gfx1151) and retires to plain sampled AR
when its own acceptance counts price native MTP below AR. The rule uses token
counts and those fixed priors only, never wall-clock time, so a seeded request
makes the same choices on every run: it retires when no draft depth's expected
tokens per AR token exceeds 1, or when an epoch's committed tokens fall below
its break-even by more than 1.28 standard deviations (checked at 3, 8, 16, 32,
... windows), stays on AR for a count of tokens set by the shortfall (2% scout
share), then re-enters with a fresh epoch. Every window, AR or native, samples
the exact target, so the output law is unchanged.

**Exactness cells apply only under the toolchain they were qualified on.** hipfire builds its
hipcc kernels with the machine's own ROCm toolchain (or loads the release kernel pack, built
with HIP 7.16 / clang 24), and another compiler schedules the same source differently: under
ROCm 7.2.0's compiler the row-exact verify gate failed every multi-row window on gfx1151 that
passes under HIP 7.16 (measured before the gate/up accumulation order was pinned in source;
gfx1151 has not been re-measured under ROCm 7.2.x since). A qualified 35B-A3B cell therefore
records the toolchains its gate receipts ran under (`MOE35B_QUALIFIED_CELLS` in
`crates/hipfire-arch-qwen4/src/gpu_forward.rs`, data in
`crates/hipfire-arch-qwen4/src/toolchain_receipts.rs`): the `hipcc --version` first line
(`HIP version: 7.16.26385-0000000`, ROCm 10.1.0, on both architectures; also HIP 7.17.26434,
ROCm 10.2.0, on both; on gfx1201 also ROCm 7.2.0, 7.2.1 and 7.2.2), the digest of the compile inputs
(the compiler build, the driver's job lines, the device-library bitcode and every header the
preprocessor opens: the version line does not pin the files behind the compiler), and the
`.text` digests of the exactness-critical gate/up objects (on gfx1201 also of the verify
window's few-row router and expert-deduplicating routed MoE modules, which run in the
qualified cell's verify windows). A load takes the cell only when
its hipcc objects come from such a compiler (the local `hipcc`, or the installed kernel pack
when no compiler resolves) with the arch's default compile recipe: default
`HIPFIRE_HIPCC_EXTRA_FLAGS`, no `HIPFIRE_SCHED_PROFILE`, no `HIPFIRE_GFX1151_CUMODE_MODULES`.
Otherwise the load logs one line, `qwen4 35B row-exact verify cell refused (device-code
toolchain): ...`, naming what differs (the compiler, the override, the compile environment's
digest or the object whose `.text` moved), sampled requests run AR, and greedy native MTP
verifies the grouped rows on every arch (not AR-identical on gfx1151 either). The JIT argv
puts the selected ROCm root's headers ahead of `/usr/include`, so distro HIP development
headers (`libamdhip64-dev`) can no longer shadow them; a machine whose other header or
device-library files still differ is refused until its own gates are run. PeaceMaker `.hxaco`
images are assembled by hipfire and carry no compiler identity. Qualifying another toolchain
or environment means running its own full gates (G1, greedy identity, the sampled law) and
adding a `QualifiedToolchain` entry to the cell with the digests
`cargo run --release -p rdna-compute --features lab --example exactness_identity -- <arch> <module>...`
prints on that machine.

**Greedy native MTP on the 35B-A3B profile is AR-identical on gfx1151 and not on
gfx1201.** On gfx1151 a greedy window verifies exactly as a sampled one does (the
grouped few-row MoE with the seed-matched split gate/up, at most N rows per
window), so its tokens equal `--spec off` greedy output and the KV and GDN state
a greedy MTP turn leaves are AR's. On gfx1201 greedy windows keep the grouped MoE
for their verify rows, so the tokens can differ from `--spec off` greedy output;
a session's KV and GDN state after a greedy MTP turn there carry those
grouped-verify bits, and a later sampled turn on that session is exact given that
state, not given the text AR would have produced.
Flash-Next keeps sampled native MTP on `q8` and `fp32`.
Under `q8_ef` (Flash-Next only), temperature > 0 requests also run AR until
the sampled-MTP law is verified on a GPU, and the load logs `qwen4 native MTP
sampled: off for GDN q8_ef (sampled requests use AR until the sampled-MTP law
is verified)`. The rejection-sampling law under the EF reset history has not
been verified on a GPU.

**`q8_ef` measurements.** Decode KLD against the BF16 reference on code24
(24 chunks × 512, paired per chunk, 95% bootstrap CI, graph off):

| Card | Default | `q8` | F32 | `q8_ef` | `q8_ef` − `q8` | `q8_ef` − F32 |
|---|---|---:|---:|---:|---|---|
| Strix Halo (gfx1151) | F32 | 0.078394 | 0.071546 | 0.071987 | −0.006406 (−0.008538 to −0.004098) | +0.000441 (−0.001301 to +0.002306) |
| R9700 (gfx1201) | `q8` | 0.082302 | 0.074518 | 0.073598 | −0.008704 (−0.011854 to −0.005680) | −0.000919 (−0.004398 to +0.002255) |

The R9700 arms ran with `HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS=14` (routed experts
of layers 0–14 in VRAM, the rest host-mapped). The GDN state oracle has 0 hard
mismatches for `q8`, F32 and `q8_ef` on both cards, and each native-MTP route
(AR, batched, incremental, adaptive, full-head) gives identical IDs and live
state in two fresh processes (on Strix Halo the adaptive route's wall-clock
chooser decided differently between two runs, which is not required to
repeat). On gfx1201 the walked route plans cover the default `q8` state only:
a `q8_ef` load has no closed route plan (`gdn = q8_ef is outside the walked
["q8"]`) and compiles its kernels on first use. Timing for `q8_ef` has **not
been measured**, so nothing here is a performance claim.

**Numerical change.** F32 state has no per-token requantization. The gfx1151
default output is therefore **not bit-identical** to the previous Q8 default;
explicit `q8` is the previous route. Switching the format between loads changes
the session-cache scope (`Q8` vs `F32` in the state-format part of the key), and
a snapshot of one format is never restored into the other (the fixed-part
lengths differ, and the restore refuses a length mismatch).

Measured on Strix Halo (Flash-Next GPTQ3), F32 − Q8 decode KLD against the
BF16 reference, paired per chunk: −0.006848 (95% CI −0.009145 to −0.004703) on
code24 (24 chunks) and −0.011792 (95% CI −0.014177 to −0.009682) on a
WikiText-2 10-chunk subset (first 10 of 24 chunks × 2048 tokens); these and the
decode cost (−1.46% without speculation, +1.65% with native MTP, one process
per arm) come from gate binaries built from beta `c80b9e3e7`, before the
K1-C1/Cn gfx1151 decode GEMV and the WY GDN fix `0d06c380b`. On the release
16K prefill lane (6 interleaved fresh processes × 3 requests, beta `0d06c380b`
plus this change) F32 measures 2,389.98 tok/s and Q8 2,394.77 tok/s (paired
Q8 − F32 mean +2.5 tok/s, +0.10%). Details are in the CHANGELOG.

**Memory owners (storage sizes of the format, not measured costs).** For
Flash-Next (36 GDN layers, 48 value heads, 128×128): 811,008 B (Q8) or
3,145,728 B (F32) per layer, 27.84375 or 108 MiB per recurrent set, so each
live set is **+80.15625 MiB** under F32. The transaction (snapshot) mirror is
one more set: live + mirror 55.6875 → 216 MiB. Native MTP replaces the live
set by a ring of 2R slots (R = the actual capture-ring rows, logged at load,
not inferred from K) plus one separately allocated mirror, so ring + mirror
grows by 160.3125·R + 80.15625 MiB (R = 4: 250.59375 → 972 MiB; R = 8: Q8 ring
445.5 → F32 1728 MiB; R = 32: 1782 → 6912 MiB). Every session-cache or prefix
entry holds one fixed set: +80.15625 MiB per entry whatever its row count.
Conv state and the QSA K/V arenas do not change with the format. Lanes
multiply these owners, pipeline-parallel bands charge their own GDN layers, and
expert-parallel ranks each replicate the recurrent state (it is never divided
by the rank count). Admission and the placement reserve charge the F32 bytes
(live + mirror and the full capture ring); hipfire never lowers context, cache
budget or lane count to make F32 fit, and where a limit is already derived from
free memory (the unified-memory context cap) the F32 bytes enter that
arithmetic.

**Capture-ring growth (a bound, not charged).** The native-MTP reserve charges
the ring at the R a singleton request uses, R = max(K + 1, the GPU's row-exact
verify rows: 8 on gfx1151), and that request creates the ring at R on first
use, so with the defaults (K = 7 on gfx1151) the ring never grows. Only
experimental multislot (`serve.multi_slot`) can hand the resident state a
smaller ring: a promoted MTP lane's state carries a `k + 1`-row ring (lane
k = min(K, 7)), and a later singleton request on that state grows it to R when
K ≠ 7. Growth builds the new ring before it frees the old one (whose first
slot is the live state), so for that moment the recurrent owners exceed the
reserve by ring(R_old) minus one live set: at most 1,642.8 MiB (F32) or
440.4 MiB (Q8) for an 8-row old ring (K = 8–10), and 1,423.9 or 381.9 MiB for
a 7-row one (K = 6). Admission does not charge this transient, and the 2 GiB
Qwen4 admission headroom is sized for the first long request's other lazy
allocations (about 1.9 GiB measured on Strix Halo), so it does not cover it
either. A growth allocation that fails fails that request; hipfire does not
lower the context or fall back to Q8.

**Precedence** (each key independently — mode, K, V, backend):

CLI flag **>** one-shot env **>** per-model TOML **>** global TOML **>**
registry preset / arch default.

Mode supplies the initial layout; axis overrides apply to split modes
regardless of which layer authored the mode. Effective resolution logs
`requested mode=…, effective K=…, effective V=…` for split layouts or
`requested mode=…, effective KV=fp8` (respectively `bf16`) for native.

`kv_adaptive` is opt-in and is a *changing tier* path (starts FWHT4/Q8,
downshifts toward FWHT/Lloyd floors), not a fixed static pair. With
adaptive on, `max_seq` is the context guaranteed at the floor tier. Daemon
param overrides `HIPFIRE_KV_ADAPTIVE` when set through the CLI load path.
Adaptive plus authored `--kv-k`/`--kv-v` is rejected.

### `kv_backend` (allocation backend)

Accepted values are **`legacy`** and **`vmm` only**. The former spelling
`contiguous` is **rejected** with an actionable migration message naming
`legacy` (e.g. use `--kv-backend legacy` or
`memory.kv_backend = "legacy"`). It is not a deprecated alias.

The schema default is `vmm`, but the CLI forwards a backend to the daemon only when one is authored (`--kv-backend`, per-model or global TOML); built-in and registry values are not sent. Omitted `memory.kv_backend` / `--kv-backend` is therefore **automatic**. Automatic
selects on-demand HIP VMM mapping on certified Qwen layout/device/topology
combinations (single-GPU and dense TP with per-rank VMM), covering static
modes, adaptive, and native `fp8`/`bf16`. Otherwise it falls back to
**legacy** once per load, logging the reason and the effective backend.
Absolute HFQ/safetensors paths and registry tags resolve identically for
the same source/mode/topology; registry cards set neither backend nor
`memory.max_seq`, but may still set `generation.max_tokens`. On
gfx1100/gfx1151 the certified Qwen3.5-family VMM KV pairs are Q8/Q8 and, on
exact gfx1100 TP1 only, FWHT2/3/4 K with Q8 or Lloyd2/3/4 V. Existing
pipeline-parallel VMM restrictions still apply. Unsupported combinations
retain the existing legacy fallback.
Automatic selection also proves the runtime can reserve address space before
any weight is uploaded: the daemon performs one real `hipMemAddressReserve`
of a single allocation granule per device (retired, never mapped) and, if the
call fails, resolves **legacy** with the driver's error in the logged reason
(on gfx1100 the Q8 FA2 split-KV verifier, which admits VMM caches only, stays
off instead of refusing the load). An explicit `--kv-backend vmm` is refused
at admission with the same reason and names `--kv-backend legacy` as the fix.
Exception: on gfx1151 Qwen3.5-family loads (arch 5/6): a nonempty `kv_k` override
selecting FWHT2/3/4 (including typed aliases) with an unset/`auto`/`q8` mode
is refused unless `--kv-backend legacy` is explicit. There is no certified
gfx1151 VMM FWHT path, so this refusal also applies when VMM runtime or
platform support is unavailable. `kv_mode = "fwht3"` without a K override
retains the ordinary automatic legacy fallback; gfx1100 TP/Givens fallback,
gfx1201 selection and defaults are unchanged.

Qwen4 (Flash-Next, arch 16) owns its own QSA context layout. Automatic
selects **vmm** exactly on gfx1151, gfx1201 or gfx942 with a certified platform (not Windows,
not WSL without its unsafe override) and a HIP VMM runtime; elsewhere it
selects legacy and logs the reason. Explicit `legacy` is always honoured, and
explicit `vmm` is refused only where that capability check fails. Under VMM,
the target and MTP QSA arenas (full K/V, raw and pooled index keys) and the
gathered-attention workspace reserve address space for `max_seq` and map
pages as forwards touch rows, before any capture or Redline record. Committed
context then tracks the tokens touched, not `max_seq`: the load logs
`qwen4 QSA context: … MiB virtual …, … MiB committed at load`, and each
growth logs `qwen4 QSA context mapped for N tokens`. Mapped pages stay owned
until unload, and VMM is not eviction.

On gfx1151 two exact QSA selection levers are on: each layer keeps a BF16 mirror of its pooled index
keys (`HIPFIRE_QWEN4_QSA_POOLED_BF16`, a kill switch in [env-vars](env-vars.md); 256 bytes per pooled block, i.e.
16 MiB per QSA layer at 256K, charged in admission and never snapshotted),
and long-context score/select calls use the sampled filter select. Selection,
attention and logits are byte-identical with the mirror off.

Qwen4 `max_seq` on a **unified-memory APU** (gfx1151): omission is
**automatic** under VMM (legacy storage refuses it and needs an explicit
value). The context is the model's `max_position_embeddings` (at most
262,144), capped by **card capacity**: after every load allocation the carrier
measures free device memory and finds the largest context whose remaining VMM
growth (target and MTP QSA pages, gathered workspace), native MTP request
buffers and a 2 GiB headroom fit. The load logs one `qwen4 memory admission`
line with those numbers, and the daemon logs `max_seq: N (bound=model|card;
model_ctx=…, card_cap=…)`. An explicit `max_seq` that cannot grow refuses at
load, naming the largest one that fits (with `memory.oom_guard` off it loads
and only warns). Before any allocation, a fully resident load that does not
fit free device memory refuses the same way. The session cache is not
charged: its snapshots yield to context growth (see
`memory.session_cache_bytes`). On a discrete GPU an omitted Qwen4 `max_seq`
stays 32768 and an explicit one is not checked at load.

**Capping `max_seq` for 8K-class work on a slow-link 7900 XTX.** On a 7900 XTX
(gfx1100, 24 GB, PCIe x4) running Flash-Next, a smaller `max_seq` frees KV and
gather-workspace memory that expert placement turns into resident expert
layers. A load capped at `max_seq` 8448 admits 10 resident expert layers
instead of 6 at 262,144, and measured +5.4 to +5.7% 8K prefill (1,035 / 1,002
tok/s against 982 / 948, same-index cells, n=2). A 33,792 cap admitted 9
resident layers but no clean 32K gain (+0.7% prefill, 1,720 against 1,708
tok/s, noise-level). Each resident-layer count is its own numerical identity:
greedy token IDs diverge between counts (first at token 53 at 32K, 6 against 9
layers), so this is a placement choice, not an exact equivalence. Cap
`max_seq` for 8K-class workloads; leave it at the default for long context.

**Free device memory on unified memory.** Every free-memory sizing site
(this admission, expert placement, the dense Qwen card bound below, VMM KV
provisioning, prefill rungs, the session cache) reads `Gpu::device_mem_info`
(or `Gpu::device_mem_info_for` for another device; both apply the same clamp).
A discrete GPU, or an APU whose device pool is its BIOS carve-out, gets
`hipMemGetInfo` unchanged. An APU that allocates from GTT (device pool larger
than `mem_info_vram_total`, e.g. Strix Halo with a 512 MiB carve-out and a
122 GiB `ttm.pages_limit`) gets `min(hipMemGetInfo free + pool credit,
device total - live GTT, MemAvailable - CMA + TTM page-pool estimate)`.
Two kernel behaviours exist for the hip figure. Kernels with the KFD patch
that bounds APU available memory by host available memory (Nov 2026,
backported to 6.18 stable; halo runs 7.4.0-cachyos) report
`min(KFD room, MemAvailable)`. KFD room is `pages_limit` minus live GTT, and
a freed BO leaves the live figure at once, so pages parked in TTM's pool are
already inside KFD room, while `MemAvailable` excludes them. Kernels before
that patch report KFD room alone. The pool credit restores the parked pages
that the `MemAvailable` term excludes. On halo that term binds (HIPF-2209
measured 37017 MB free with MemAvailable ~35 GiB and ~78 GiB parked), so the
guard there is effectively `MemAvailable - CMA + pool estimate`, and the host
side adds no second bound against an error of the pool estimate. The cap
(device total minus the live GTT the census read) keeps the credit from
counting parked pages twice on hosts where the KFD room term binds and on
pre-patch kernels. The credit fails closed (HIPF-2271): it is 0 unless the
backing is known GTT (a readable carve-out below the device total) and the
GTT census was fully read, and the pool estimate is 0 when the census is
unreadable. The pool estimate subtracts a 4 GiB allowance for untracked
kernel memory, measured once on a 5-card gfx1201 host (2.76 GiB). On halo
the allowance holds in every recorded sample: whenever the parked pool was
absorbed by a live load (2027-01-01 05:27:53Z to 05:41:31Z, arm 1 of the
HIPF-2226 replay resident) the raw untracked residual was at most 4 GiB, so
the kernel baseline is at most 4 GiB and a smaller baseline makes the
estimate conservative. An unrecorded spike above 4 GiB would over-credit by
the excess; that residual risk is accepted here (HIPF-2271 S2). `hipfire fit`
rebuilds the hip figure from amdgpu's counters, where `mem_info_gtt_used`
already excludes the parked pages, so it passes no pool credit.
The CMA region (the larger of `CmaFree` and the CMA pageblocks, `CmaTotal` or
the sum of `/proc/zoneinfo` `cma` lines; `MemAvailable` counts both free pages
and page cache in them, but they serve only movable allocations, never pinned
GTT or kernel memory) is subtracted, saturating at 0, even when `CmaTotal` is
0: kernels with Kexec HandOver (KHO) enabled by default release its scratch
memory (~13 GiB on a 128 GB Strix Halo) as CMA pageblocks outside any
registered CMA area. A missing `CmaFree`/`CmaTotal` counts as 0, unreadable
zoneinfo falls back to `CmaTotal`. Loading on a unified-memory GPU prints
`KHO scratch reserves N GiB unusable by the GPU; boot with kho=off to reclaim
it` once when the scratch is at least 1 GiB, and `hipfire diag` reports it
as a warning. The TTM pool addition is unchanged. Every host-RAM sizing site
(the OOM guard, host-mapped expert and offload placement, the PLE prewarm,
hot-row and load-fill budgets, the JIT worker count) reads the same
`MemAvailable - CMA` figure through `rdna_compute::uma_memory`
(`meminfo_available_bytes`, `mem_available_bytes`, `host_total_bytes` for
`MemTotal`). An unreadable `MemAvailable` fails the query (callers refuse
rather than size blind).

For single-card **dense** Qwen HFQ VMM loads, omission of `max_seq` first
preflights projected model fit before tearing down a resident model. After
weights actually load, the Qwen carrier measures free VRAM immediately before
KV construction. It subtracts only the minimum viable 512-row prefill scratch,
the existing 1 GiB transient headroom and VMM page rounding to derive card
capacity; the preflight weight projection never caps the effective context.
Only full-attention layers carry KV (16 of 64 for Qwen3.8-27B), so card capacity
divides that remaining memory by the selected K+V token stride. VMM reserves
virtual space to `max_seq` and maps physical pages on demand; without eviction,
`physical_cap == max_seq`.
The carrier's cap is provisional (it also charges the DFlash/MTP draft reserve):
it sizes the VMM reservation and the draft structures before the drafts, DeltaNet
state and scratch exist. So the automatic context is **re-measured after the
whole load** (KV prefix, DeltaNet state, scratch, DFlash/MTP/DSpark, eviction):
the loader finds the largest context whose remaining KV mapping plus the
per-request reserve fits the VRAM actually free. The reserve is the minimum
prefill reserve (the minimum PBS, its 1 GiB headroom and 128 MiB of page
rounding), plus the owners a request creates lazily after the load: the
DeltaNet checkpoint rings (one snapshot per ring, for the AR ring and, with a
DFlash/MTP speculator, its own ring; further checkpoints up to
`HIPFIRE_CACHE_CKPT_MAX`, default 8, are taken only while free VRAM still
covers the admitted context's KV growth plus the reserve, else the ring recycles
its oldest snapshot) and, with
native MTP, the per-request `MtpSpecState` (head KV, scratch, verify buffers,
trunk snapshot and PBS) and the prompt-fill transient. The loader logs one
`max_seq fit: measured after full load: free=… transient=… (prefill … +
checkpoints … + mtp …) kv_mapped_growth_per_token≈… drafts=… ; context
A -> B` line, and lowers the published context (and `card_cap`) to it; below 512
the load is refused. An explicit `max_seq` that does not fit is refused at load,
naming the largest fitting value; with `memory.oom_guard` off it loads and only
warns.
A user-terminated prompt (its render ends in a generation prompt) also snapshots the
DeltaNet state at the newest prefill chunk end at or before its
`<|im_start|>assistant\n` opener (the start of the chunk that holds it), in the same
ring and regardless of the `HIPFIRE_CACHE_CKPT_INTERVAL` stride, and the ring never
recycles the newest such snapshot. The chunk plan is not changed for it, so the
prefill's output is unchanged. Qwen3.5-style
templates drop the reasoning of every assistant turn before the latest user message,
so the next user turn's re-render diverges from the stored stream at that opener; the
turn resumes from that snapshot after any number of tool rounds instead of
cold-prefilling the whole conversation, replaying at most one outer prefill chunk.
Larger prefill PBS allocations are lazy: each request chooses, once per prompt,
the widest rung that fits currently free VRAM after mapped (not virtually
reserved) KV minus the KV the same prompt will still map (the AR, vision,
native-MTP and DFlash prompt paths deduct it; with no remaining growth the
choice is unchanged). A long prompt on a tight card therefore runs narrower
chunks instead of letting an early wide PBS take memory its own later KV needs.
When future KV growth needs the memory, widened PBS reuse is released between
requests, allowing later chunks to narrow rather than making growth OOM.
The loaded diagnostic reports `max_seq`, its `model`/`card`/`user` bound,
`model_ctx`, `card_cap` and KV mode. Qwen MoE uses the same automatic sizing on
unified-memory GPUs (gfx1151): its minimum prefill scratch, including the
shared-expert, expanded-expert and grouped-GEMM buffers, is charged through
`PrefillBatchScratch::projected_allocation_bytes`, so `qwen3.6-35b-a3b` and
`ornith-1.5-35b-a3b` load at their 262144-token trained window on Strix Halo.
On a discrete GPU Qwen MoE keeps its prior 32768 built-in default (with a loaded
diagnostic reason). Other carriers keep their existing context behavior until
their different cache ownership can use the same allocation accounting.

A legacy `config.json` that carries `max_seq: 32768` (the old TypeScript CLI's
built-in default) loads and migrates without it, with a warning, so the
migrated `config.toml` does not pin carriers that size their own context. A
`config.toml` written by an earlier migration keeps its explicit value; remove it
with `hipfire config reset memory.max_seq`.

**Explicit backend override precedence** (forced choices, not automatic
policy): CLI `--kv-backend` **>** per-model TOML `memory.kv_backend` **>**
global TOML `memory.kv_backend`. Explicit `legacy` always wins and never
emits a misleading VMM marker. Explicit `vmm` on an unsupported combination
fails with an actionable capability error **before** resident-model teardown
and never silently falls back (refusal may suggest `--kv-backend legacy`).

Unsupported automatic cases (for example MoE EP/PP, non-Qwen carriers without a
matching owner, uncertified device/OS, or missing HIP VMM symbols) keep
legacy service with a logged reason. Private speculative draft caches (DFlash/MTP) are owned
separately from the trunk KV backend and do not relabel it; their actual backend
is logged on its own.

On Windows (ROCm 7.2), VMM maps the full reservation upfront for correctness —
do not expect on-demand VRAM savings there. There is no env-based second default
for the backend (`memory.kv_backend` has no `HIPFIRE_*` compat binding).

One-shot aliases: `HIPFIRE_KV_MODE` for **mode** only; see also
[`env-vars.md`](env-vars.md).

---

## Attention

| Key | Default | Values |
|---|---|---|
| `flash_mode` | `"auto"` | `auto` \| `always` \| `never` |
| `yarn_factor` | `null` | `null` or number 1.0–64.0 |

Lowered directly into the daemon snapshot. `HIPFIRE_ATTN_FLASH` remains a
legacy one-shot alias. The Qwen3.5 MTP head inherits the trunk
`flash_mode` / `attention_flash_mode` (it does not pin a separate non-flash path).

`yarn_factor` (`attention.yarn_factor`, env `HIPFIRE_YARN_FACTOR`) overrides
the checkpoint's RoPE scaling at load. `null` uses the checkpoint's own
`rope_parameters` / `rope_scaling` (`rope_type: "yarn"` is honored; any
`rope_type` other than `default` or `yarn` fails the load); a value above 1
applies YaRN with that factor over the checkpoint's
`original_max_position_embeddings` (else `max_position_embeddings`), which
extends the admitted context to `factor x original`; `1` disables a
checkpoint's YaRN. An override ignores the checkpoint's declared
`attention_factor`, which was tuned for the declared factor. The effect equals
editing the model card's `rope_parameters`: for Qwen3.8-Flash-Next,
`yarn_factor = 4` admits `max_seq` up to 1,048,576 (the Qwen4 maximum
context), subject to what card memory can hold. Static YaRN also changes
outputs at short context, so set it only for long-context loads.
Implemented by the engine (`rdna_compute::rope`, `kernels/src/rope_yarn.h`);
the value reaches the engine through the versioned `ProcessConfig` into
`RuntimeConfig::yarn_factor`. It is currently wired for Qwen4 (Flash-Next)
and for the CLI's declared-context calculation. Other families ignore it.

---

## Speculative decode

Only **one** mechanism runs. Canonical selector:

| Key | Default | Values |
|---|---|---|
| `speculation` | `"auto"` | `off` \| `auto` \| `ngram` \| `dflash` \| `mtp` \| `dspark` |

- **`off`** — AR only.
- **`auto`** — cascade by availability / eligibility; legacy mode knobs filter each mechanism. Under auto, DSpark can win over in-trunk MTP when a DSpark sidecar is present (CLI comments). Native MTP in the cascade arms for a producer that declares a measured AR floor (today Qwen4) and for a dense Qwen3.5-class load that passes the context check (see `mtp_mode`); every other producer's head needs `--spec mtp` / `speculation.mtp = "on"`.
- **Forced mechanisms require their own prerequisites.** `--spec dflash` / `speculation.mode=dflash` forces `speculation.dflash=on` and refuses the load without a DFlash draft; it never aliases to native MTP. Use `--spec mtp` / `speculation.mode=mtp` or `speculation.mtp=on` to request native MTP explicitly, subject to the safety refusal in the `mtp_mode` row.
- **Gemma 4 n-gram (arch 13).** `--spec ngram` selects a greedy drafter without an EAGLE sidecar. Each prompt starts a fresh bigram cache, so drafts never use the output of earlier requests. Requests with penalties or logprobs use AR. In `serve.batch_exact = "off"`, two or more engine lanes share a verify forward if their blocks fit in 64 rows. Exact modes use the singleton verifier.
- **Inkling-2-Mini (arch 24).** `--spec mtp`, `speculation.mtp = on` and `--spec dspark` attach the bundled draft head (the registry `dspark` slot, `<stem>-dspark.hfq` beside the trunk) through the MTP stack: route `mtp`, mechanism `dspark`, K<=7. `auto` and `off` open no sidecar and stay AR, because the carrier declares no measured AR floor (`mtp_measured_ar_floor = false`, reported by the load summary and `hipfire fit`). The explicit route is exact for greedy requests and slower than AR (measured 70 vs 108 tok/s gfx1201, 46.5 vs 72.4 gfx1100, 31.8 vs 41.9 gfx1151); it withholds the retained PM4 default while the head is attached (logged).
- **Inkling-2-Mini n-gram copy lane (opt-in).** On the explicit route, `speculation.mtp_ngram_copy = on` lets a verbatim-copy hit take the window (up to 7 candidates verified with the seed through the exact batched verify window; greedy ids equal AR's). With no `<stem>-dspark` sidecar beside the trunk, `--spec mtp` runs the lane alone (copy-only, `mechanism=copy`; a miss is one tapped one-row step). `auto` arms it on no Inkling GPU yet. It gains only on text that repeats its context (code edits, quotes).
- **Inkling-2-Mini sampled speculation is law-equivalent, not seed-equivalent.** On the explicit paired-DSpark route (`--spec mtp` / `--spec dspark` with the `-dspark` sidecar) a greedy turn emits exactly AR's ids. A turn at temperature > 0 (top-k/top-p/min-p and repeat/presence/frequency penalties included) is verified by rejection sampling against the target's own policy row, so the emitted stream has AR's distribution, but a seeded request does not reproduce the draws the AR path makes for the same seed: it replays only against itself (same seed, same speculative route, same draft width). The draft width is fixed per request; changing it changes the RNG path. A greedy turn with penalties runs plain AR.
- **Inkling-2-Mini DFlash 2 draft (default on gfx1201, gfx1100 and gfx1151).** Route `dflash`, mechanism `dflash2`, K<=7: every window the n-gram copy lane does not take drafts a block with Inco's DFlash 2 draft and verifies it through the target's exact batched window (greedy exact, sampled by rejection against the draft's sparse top-16 law). The draft (`inkling2-mini-dflash2.hfq`) is bound to the trunk by its identity manifest (`inkling2-mini-dflash2.manifest.json` beside it; `HIPFIRE_INKLING_DFLASH2_MANIFEST` overrides), and the load refuses, before any allocation, a trunk, draft or manifest that do not match each other. `inkling2:mini-mq4-xts` declares both as sidecars (`hipfire pull` installs them) and lowers `speculation.dflash = auto`, which arms the route on exact gfx1201, gfx1100 and gfx1151, the GPUs where it was measured faster than owned plain decode on both KV codecs (64-prompt mix, ALL ratio F16 / Q8: gfx1201 1.21 / 1.23, gfx1100 1.24 / 1.22, gfx1151 1.36 / 1.40; greedy output identical to `--spec off`), with that GPU × codec's measured spec → AR retirement line (`HIPFIRE_SPEC_RETIRE` overrides) and, on gfx1201, the window tape below. Under `auto` a missing draft, another GPU, a missing manifest or a refused draft runs plain AR with one info line; `speculation.dflash = off` (or `--spec off`) opts out; `--spec mtp` / `--spec dspark` take the DSpark head instead. `--spec dflash` (`speculation.dflash = on`) arms the route on any GPU and fails the load instead of falling back; outside the registry it needs the draft path (`--model-draft`, or `developer.dflash_draft` / `HIPFIRE_DFLASH_DRAFT` on `serve`) and its manifest.
- **Inkling-2-Mini retained verify-window tape (exact gfx1201 only; `auto` on for DFlash 2).** `speculation.inkling_window_tape` (`[speculation] inkling_window_tape = auto|true|false` in the config file, or `hipfire config set speculation.inkling_window_tape <value>`; default `auto`) lets the speculation verify window of the load run its full eight-row, every-site windows through one retained PM4 submission instead of re-launching the window's ~1,260 kernels from the host: the first window of a position bucket runs on HIP, the next two are recorded as they run, and every later window of that bucket replays as one checked submission (a bucket change re-records). `auto` turns it on for the DFlash 2 route on gfx1201 (the measured configuration) and leaves the DSpark and copy-only routes eager; `true` opts every Inkling speculation route in; `false` keeps the eager window. Output is bit-identical to the eager window (the greedy ids, the sampled rows and the DSpark taps). The tape records the hipcc dense tile, never a PeaceMaker object. The arch and the frozen window body are admitted at load and the load's retained PM4 route at the first window; gfx1100 and gfx1151 (and any load the frozen body or the PM4 executor does not admit, such as a load running the HIP graph) refuse with a typed reason and keep the eager window, as does every window that is not eight full rows (the copy lane's narrow windows). The per-turn `[inkling2] turn decode route:` line reports `window_tape=on|off|pending|refused(..)` with `warm`, `record`, `hits`, `misses`, `failures`, the declines and their last reason.

Legacy one-shot alias: `HIPFIRE_SPECULATION`. CLI: `--spec`.

### Mechanism knobs

| Key | Default | Values / range | Notes |
|---|---|---|---|
| `dflash_mode` | `"off"` | `on` \| `off` \| `auto` | **Schema default off; one registry-scoped exception.** `auto` enables on dense Qwen3.5-class targets and skips known-loss A3B cases. The registry layer (below the global / per-model / one-shot config, above the schema default) lowers `speculation.dflash = "auto"` for the Qwen3.8-27B trunk tiers that declare a paired `dflash` draft (`qwen3.8:27b`, `qwen3.8:27b-mq4*`, `qwen3.8:27b-mq3*`, and `qwen3.8:27b-mq5*`, the last two of whose drafts `auto` pairs only on a device with at least their DFlash VRAM floor (18 and 28 GiB); not the `-draft-*` sidecar tags, not tiers without a `dflash` declaration such as `mq6*`) and, by explicit allow-list, for `raon-1-mini-preview` (its `raon-1-mini-preview-dflash2.mq4` DFlash2 draft; plain AR when the draft is not pulled, `speculation.dflash = off` opts out). See [Qwen3.8-27B paired DFlash default](#qwen38-27b-paired-dflash-default). **Non-WMMA GPUs (gfx1030 and other pre-RDNA3 arches):** a DFlash draft over an MQ V2 / MQ3 output layer (e.g. MQ4G256V2, qt=44) is refused at load admission (#771) because DFlash's batched lm_head admission for those formats is validated only on the gfx11/gfx12 WMMA set (a generic non-WMMA x-batch scalar kernel exists but is not validated for DFlash verify); the refusal names the GPU and the format and says to set `dflash_mode off` (or `--spec off`). Autoregressive decode and Q8/HFQ4/MQ4G256 output layers are unaffected. `on` requires a DFlash draft and fails the load without one, even when an MTP head is present. It never enables MTP; use `--spec mtp` / `speculation.mtp=on` instead. |
| `vision_mode` | `"auto"` | `auto` \| `resident` \| `on` \| `off` | **Default auto** (was `off` before 0.4.4). Tower sidecar gate and residency — see [Vision tower](#vision-tower). |
| `dflash_adaptive_b` | `false` | bool | **Opt-in.** Adaptive verify-block width: follows the trailing 8-cycle acceptance depth (τ̂+2), full below 2k context. Not output-identical (window boundaries move; per-position sampling stays target-lossless). Auto-suppressed on retained-PM4 verify loads. The width stays this controller's (and the lookup controller's): the greedy DFlash speculate-vs-AR floor (`HIPFIRE_SPEC_RETIRE` in [env-vars.md](env-vars.md)) only chooses between the window the speculator runs and an AR token, and its think-close re-arm reopens the adaptive window at the full block. |
| `inkling_window_tape` | `"auto"` | `auto` \| bool | **Exact gfx1201 only.** Inkling-2-Mini retained verify-window tape (`speculation.inkling_window_tape`; no environment spelling, a per-load setting the CLI forwards to the daemon). `auto` runs the DFlash 2 verify window's full eight-row windows through one retained PM4 submission on gfx1201 and keeps the DSpark / copy-lane windows eager; `true` opts every route in; `false` keeps the eager window. See the DFlash 2 note below. |
| `dflash_block` | `"auto"` | `"auto"` \| int 4–16 | DFlash2 proposal width L (`speculation.dflash_block`, env `HIPFIRE_DFLASH_BLOCK`). Chosen **per serving configuration, never per live batch**: every request of a load (singleton or batched VMM lane) runs the same L, so batched output stays byte-identical to the singleton and text never depends on server load. **Default `auto`** = 8 when `serve.vmm_batch` is on with `continuous_batch_size` ≥ 4 (a full C8 verify step stays at 64 rows instead of 128), else 16. A lone request on a batching serve runs slower at 8 than at 16. `16` (or `HIPFIRE_DFLASH_BLOCK=16`) restores the previous fixed width. Greedy text depends on L (different window boundaries). Legacy DFlash drafts always run their declared width. Retained-PM4 verify and dense TP2 need 16. The experimental multi-slot route admits only 16 (`auto` resolves to 16 there). |
| `dflash_lookup` | `"auto"` | `on` \| `off` \| `auto` (also `1` / `0`) | DFlash2 verbatim-copy lookup composed into the verify window of the dense Qwen3.5-class singleton chain and of the generic Qwen4 chain (`speculation.dflash_lookup`, env `HIPFIRE_DFLASH_LOOKUP`; env beats TOML beats default). A **Copy** window verifies lookup candidates in place of the learned candidates; a **Tail** window keeps the first K learned candidates and appends a lookup tail (K+L ≤ 15, ≤ 16 verify rows, never above the load's block width). The lookup is a request-local `MtpCopyContext` (triple 5/1/63, never indexes speculative tokens) and a window is taken only when the request's own measured acceptance per measured window price beats the incumbent window; a request with no lookup proposal runs the incumbent window byte-for-byte. **`auto` (default) and `on`/`1` arm it** only on a singleton DFlash2 selector-chain load (no retained-PM4 verify, no VMM/CB lane, no dense-TP mesh, no CACTUS) and log `[dflash] lookup: armed (…)` or `[dflash] lookup: off (<reason>)` at load; `off`/`0` disables it. R9700: copy-heavy decode +39.8%; non-copy requests take no lookup windows and run the incumbent window (CHANGELOG 0.4.3). Lookup rows are verified with point-mass draft probability (sampled windows accept with p(candidate)); not a new greedy-AR identity claim. **Generic Qwen4 DFlash2 chain (`--spec dflash`, arch 16):** a request-local copy matcher (`copy_lane::CopyLane`, triple 5/1/63, indexed from this request's prompt and emitted tokens only, never an earlier request's) takes the window when it proposes: the window verifies `[seed, copy candidates]` (at most the block width minus one, 7 candidates at block 8) in place of the neural draft, so the draft forward and the selector do not run. Greedy keeps the exact accept-prefix rule (text identical to the neural window); sampled verifies each candidate under the point-mass draft law δ(candidate), the rule the native Qwen4 MTP n-gram takeover uses. A window with no proposal is the neural window. There `auto` arms it on gfx1201 only (R9700 screen, A/B/B/A n=4 per arm: mean of 8 categories +16.6%, file edit +113%, no category slower; the copy window is taken only when the request's own measured acceptance beats the neural window; `qwen4/DF2-PROMPT-LOOKUP.md`), `on`/`1` arms every GPU, `off`/`0` disables it; the load log prints `qwen4 DFlash2 lookup: on (copy windows, take_cap=N)` or `off`, and `hipfire run --stats` adds `lookup_windows`/`lookup_drafts`/`lookup_accepted`. |
| `dflash_ngram_block` | `"auto"` | `true` \| `false` \| `"auto"` | Verify-path n-gram defense; auto size-gates. |
| `mtp_mode` | `"auto"` | `off` \| `on` \| `auto` | Built-in MTP when a head is present: the DeepSeek V4 trunk's MTP layer, or for Qwen a bundled `.mq4-mtp` trailer or a `.mtp` sidecar (the registry `mtp` slot; Qwen3.8-27B ships one — [MODELS.md](MODELS.md#dflash-draft-artifacts-registry)). **`auto` arms native MTP for a producer that declares a measured AR floor (a per-request AR-vs-draft pricing that retires drafting when it loses to AR; today only Qwen4, Flash-Next, arch 16) and for a dense Qwen3.5-class load (arch 5) that passes one load-time check.** The check (`dense_mtp_auto`, run by the loader on this card's own measured capacities and by `hipfire fit` on planned ones; it logs `mtp auto: attach\|decline reason=… cap_off=… cap_on=… authored=… margin_tokens=… basis=measured\|planned`) needs exact gfx1100 or gfx1201, a singleton single-GPU load, every weight resident on the card, a supported text route (VMM KV, no adaptive KV), a head that resolves and no other speculator (a paired DFlash draft keeps the slot, as ever); it then arms when the context the load admits **with** the head is at least 95 % of the one it admits without it, **or** at least 131,072 tokens, **or** an authored `memory.max_seq` is admitted unchanged by both. A load that fails the check is exactly the no-head load: the head is freed before the load completes, nothing else changes, and the decline is logged once. The check reads facts of the load, not a model name, weight format, card name, acceptance rate or timing; there is no per-request AR floor on this producer, so a format or prompt on which drafts are rarely accepted can decode slower than AR, default dense greedy text can differ from AR, and the head's remaining prompt fill after the first token (up to one outer prefill chunk, about 100 ms of a long prompt on gfx1201) is paid right after it. Qwen3.5 MoE (arch 6), DeepSeek V4 (its native MTP was audited and has no measured floor) and Gemma 4 declare no floor, so `auto` stays AR there even with a head present, loads no head and logs `MTP: off by default (no measured AR floor); opt in with --spec mtp`. `on` / `--spec mtp` is the explicit opt-in and still arms any present head on every producer, failing the load without one; `off` never arms. DSpark and DFlash selection is separate and unchanged. A producer that arms under `auto` still declines over a host-mapped routed-expert spill (Qwen4 attaches over a spill only on its admitted arch), on either `memory.offload_exec=pcie` or `cpu`, logging the count, seam and `opt in with --spec mtp`. `on` / `--spec mtp` opts in, except that uniform MQ6G256 V1 (qt15) Qwen35 MoE with FP16 WMMA enabled on gfx1200/gfx1201 is refused before serving/generation whenever a native MTP head would attach (now only an explicit `on`). The guard uses tensor metadata, not filenames. `--spec off` / `speculation.mtp=off` or an auto-declined spill stays AR; `HIPFIRE_FP16=0` permits explicit MTP. Mixed/graded MQ4+MQ6, MQ6V2, gfx1151 and dense models are outside this refusal. Other explicit attachment behavior is unchanged; this is admission protection, not a fix for the underlying WMMA defect. |
| `mtp_k` | `"auto"` | `"auto"` \| int 1–63 | MTP draft cap (`speculation.mtp_k`, env `HIPFIRE_MTP_K`). **Default `auto`** for native Qwen4 MTP (Flash-Next, arch 16) = `min(GPU row-exact verify rows, window of the CPU routed-expert mode that owns layers) − 1` (capability rule: the cap is derived from the GPU's row-exact verify rows, not an architecture list), bounded by executor capacity 63; else 3 for every other model. With no CPU-owned experts that is 7 on every GPU today (8 rows); a load whose routed experts run on the CPU (D1 splice, or any D2 tier split including the measured per-load default; 4-row window) resolves 3 after placement. **On current beta a host-offloaded Flash-Next load whose CPU beats the host link arms the D2 measured default, so its effective `auto` cap is 3, not 7** (diagnostic j1408, R9700 gfx1201: CPU 153.9 GB/s versus link 26.2 GB/s, D2 on 48/48 tier layers, native MTP K=3, receipt `/home/kaden/qcal/release-0.4.3/mtp-kcap/run-r9700-selector/`); 7 applies where D2 does not own experts (`memory.offload_exec=pcie`, `HIPFIRE_QWEN4_D2_DEFAULT=0`, a link the CPU does not beat, or a fully resident load). `hipfire config` cannot see placement, so it shows 7 for arch 16 and the load-time `auto` value can be lower. The adaptive chooser picks each window's depth up to the cap, starting a request with no measured history at `min(3, cap)` and growing to the cap on evidence. Before the AR floor retires a request whose priced native options are all deeper than 3, it first re-probes shallow (K ≤ 3) native depths with bounded windows (3 priced windows, 6 in all) and retires only if those also lose to AR; otherwise the request keeps its best measured shallow depth and climbs again only on 3 consecutive better-priced windows (no setting for this). An explicit 1–63 is accepted by the shared schema; native Qwen4 carries it separately from `auto`, while qualified-row and CPU-window hard caps still apply and other producers retain their own existing limits. The incumbent floor's runtime depth limit remains 10. The developer-only `HIPFIRE_QWEN4_MTP_DERIVED_K=1` policy (default off) may select beyond the incumbent/default K, bounded only by an explicit user K if any, the dynamic qualified bundle row limit minus the seed (including CPU ownership), executor 63 and remaining budget; see [`env-vars.md`](env-vars.md). `4` restores the previous gfx1151 cap. Evidence and limits: one R9700 (gfx1201) hold on the PCIe / no-D2 route (base `0a3b67cb1`, before the D2 default existed) measured code +10.17% and prose +0.30% decode tok/s over the previous K3 with AR-identical output (receipts under `/home/kaden/qcal/release-0.4.3/mtp-kcap/`, see the changelog). That gain is conditional on that route and is not a claim about the current default, whose D2 route runs K3. That hold exercised neither a CPU-owned (K3) load nor the shallow re-probe/hold states on hardware; both are covered by CPU tests only, and gfx1151 and gfx1100 were not measured. |
| `mtp_ngram` | `"auto"` | `on` \| `off` \| `auto` (also `1` / `0`) | **Default `auto` (0.4.1).** N-gram takeover windows inside native MTP (ngram-mod). `auto` arms native Qwen4 MTP (arch 16, Flash-Next) on gfx1151 and gfx1201 and leaves every other producer off; `on`/`1` arms every MTP producer that supports it; `off`/`0` is the opt-out (kill switch). Env `HIPFIRE_MTP_NGRAM` beats TOML beats default. Eligible requests are greedy and sampled, thinking on or off (Qwen4 and Qwen3.5/3.x; on Qwen4 35B-A3B sampled requests run AR, so only its greedy requests take windows). A sampled takeover verifies each candidate with the point-mass draft distribution δ(candidate) through the shared rejection verify: lossless in distribution, not bit-identical to MTP-only output. The pool is request-local (cleared and reseeded from the full prompt every request), so candidates never depend on earlier requests. Triple (`HIPFIRE_NGRAM_MOD_N_MATCH` / `_N_MIN` / `_N_MAX`, overridable per component): 5/3/3 on admitted Qwen4 targets with the copy lane off (5/1/63 with it on), 24/48/64 elsewhere; on Qwen4 `n_max` is capped at 63 (the 64-row verify). On Qwen4 a pool hit takes the window only when the MTP head's own first draft equals the first candidate and the takeover's measured yield (decayed emitted tokens per takeover window over its verify cost) is at least the native window's best expected rate; otherwise the window is native. The Qwen4 takeover uses the same batched verify executor as native MTP windows (interleaved one-row route under `HIPFIRE_MTP_INCREMENTAL=1`) and appends the consumed rows to the MTP head teacher-forced (token p, target hidden p - 1), matching the draft steps' pairing. Load marker: `qwen4 native MTP n-gram: on\|off (n_match=.. n_min=.. n_max=..)`; `HIPFIRE_MTP_TRACE=1` window events carry `source` / `verify_route`. The 5/3/3 pool described here is the copy lane's `off` state; `speculation.mtp_ngram_copy` / `HIPFIRE_MTP_NGRAM_COPY` (`on` arms the 5/1/63 copy lane; default `auto` arms it on gfx1151 / gfx1201) switches it. |
| `mtp_ngram_copy` | `"auto"` | `on` \| `off` \| `auto` (also `1` / `0`) | N-gram copy lane (verbatim-copy matcher, triple 5/1/63). Native Qwen4 MTP: adaptive take of up to the row-exact verify rows minus one, row-0 confirmation only until the copy source is established, kept on floor-retired requests; on/1 arms it wherever the native Qwen4 n-gram source is armed; off/0 keeps the 5/3/3 pool with row-0 confirmation on every takeover (kill switch). Inkling-2-Mini (arch 24), explicit route only (`--spec mtp` / `--spec dspark`; `auto` and `off` speculation never arm it): a copy hit takes the window (up to 8 rows) through the exact batched verify, point-mass proposal law on sampled requests (law-equivalent, not seed-equivalent), request-local index; `--spec mtp` without the `-dspark` sidecar runs the lane alone (copy-only, `mechanism=copy`); `--spec dspark` still needs the sidecar; on/1 arms it, off/0 leaves DSpark-only windows. auto (default) arms Qwen4 on gfx1151 and gfx1201 and Inkling on gfx1201, gfx1100 and gfx1151 (`INKLING2_COPY_AUTO_GPUS`, per-card paired kill gate: lower 95% bound ≥ 1.10 vs the card's AR default on copy prompts); every other GPU stays off. Env `HIPFIRE_MTP_NGRAM_COPY` beats TOML beats default. |
| `dspark_conf_threshold` | `null` | `null` or number 0.0–1.0 | `null` ⇒ per-arch carrier default (qwen3 0.1 / deepseek4 0.3 in comments). |
| `ngram_mode` | `"off"` | `off` \| `on` \| `auto` (also `1` / `0`) | Model-free; byte-identical to AR when used. |
| `ngram_k` | `12` | int 2–32 | |
| `ngram_min_count` | `2` | int 1–10 | |

**DFlash IU4 verify (opt-in).** A DFlash load verifies with the exact F16 arithmetic by default, at every proposal width and temperature, alone and in shared lanes: its sampled output follows the target distribution, and at `dflash_block` 8 greedy lanes give the AR tokens. Set `HIPFIRE_CB_VERIFY_IU4=1` in the serve's environment to verify on gfx1201 with 4-bit (A4) activations instead: the IU4 verify. **Numerics differ from the F16 verify** (quality is tied on task evals; F16 == IU4 is not promised; batched == singleton stays byte-identical within the configuration). Measured on Qwen3.8-27B with one R9700 (`serve.vmm_batch`, `dflash_block` 8, T0.8 top-p 0.95, 192 tokens, two runs): F16 is level with IU4 for a lone request, 4-8% behind at 4 clients (310-346 vs 338-360 tok/s) and 8-17% behind at 8 clients (243-256 vs 279-292; greedy 272 vs 308). `HIPFIRE_CB_VERIFY_FP8=1` cannot be combined with `=1` ([`env-vars.md`](env-vars.md)).

Legacy compatibility input still wins at the top of the startup ladder for
the corresponding knobs, but the engine receives only the resolved immutable
snapshot. Full aliases: [`env-vars.md`](env-vars.md).

### Qwen3.8-27B paired DFlash default

The built-in `speculation.dflash` default stays `off` and `speculation.mtp` stays `auto` (`auto` arms MTP for a producer with a declared measured AR floor, today Qwen4, and for a dense Qwen3.5-class load that passes the context check in `mtp_mode`; the registry layer never changes this). The registry config layer is the only place that changes this, and only for Qwen3.8-27B trunk tags (`qwen3.8:27b` and `qwen3.8:27b-*`, never a longer lookalike) and the explicit `raon-1-mini-preview` tag, whose registry entry declares a `dflash` sidecar; it writes `speculation.dflash = "auto"`. Explicit global, per-model and one-shot config rank above the registry layer.

- **Paired draft file present** (the registry-declared `dflash.file` next to the model, or a `developer.dflash_draft` / `HIPFIRE_DFLASH_DRAFT` / `run --model-draft` path): the load wires it and DFlash runs.
- **Paired draft file absent:** nothing fails and nothing is wired. The load keeps MTP `auto` (the registry `mtp` head); for a dense Qwen3.5-class load `auto` then arms the head only when the load-time context check passes (see [`mtp_mode`](#speculative-decode)), otherwise the load runs AR; `--spec mtp` / `speculation.mtp = "on"` always arms it.
- **Device below the tier's DFlash VRAM floor (#1151):** the client knows a DFlash VRAM floor (GiB) for some registry model files; it is built into the client, not a registry field. The MQ3V2 tiers (`qwen3.8:27b-mq3`, `-mq3-pro`, `-mq3-xt`, `-mq3-xts`) have 18: a 16 GB card loads them without the draft, and a 20 GB card pairs it. The MQ5V2 tiers (`qwen3.8:27b-mq5*`) have 28. With their draft, a 24 GB card runs out of memory at ~5k context. A 32 GB R9700 serves the 8-turn coding session to 15.1k context with a 23.8 GiB peak. The CLI sends the floor beside the registry draft, and the daemon checks it against the total VRAM of the device it loads on. Below the floor, `auto` skips the draft with one log line (`DFlash draft not paired: the device has 24.0 GiB of VRAM, below this model's 28 GiB DFlash floor …`), and the load continues as if the draft were absent. An explicit `dflash_mode on` still loads the draft and logs a warning. A developer-supplied draft (`developer.dflash_draft`, `HIPFIRE_DFLASH_DRAFT`, `--model-draft`) has no floor. `hipfire pull` fetches the draft whatever the VRAM, so a 24 GB card downloads a 1.43 GB draft it does not use.
- **Raon-1-mini-preview:** the same `auto` policy. With `raon-1-mini-preview-dflash2.mq4` pulled, the Raon carrier builds the DFlash2 speculator; without it the load logs `DFlash draft … not pulled` and runs plain AR (Raon has no MTP). Penalized requests (the registry's presence default included) run DFlash2 too: verify rows are penalized against AR's generated-only history. A `topology.pp` load under `auto` ignores the draft and runs plain AR.
- **Kill switch:** an explicit `dflash_mode off` wins over the registry layer: `hipfire config qwen3.8:27b set dflash_mode off` (per model), `hipfire config set dflash_mode off` (global), or `HIPFIRE_DFLASH_MODE=off`. The canonical key is `speculation.dflash = "off"`.
- **Unchanged:** every other model keeps the schema `off` (Qwen3.5/3.6, Flash-Next / `arch_id=16`, the `-draft-*` and sidecar tags, and 27B tiers with no `dflash` declaration such as `mq6*`). `dflash_block` stays `auto`: 16 on a singleton load, 8 on a `serve.vmm_batch` serve with `continuous_batch_size` ≥ 4, and the IU4 verify stays opt-in ([above](#mechanism-knobs)).
- **Output:** DFlash greedy decode is not promised byte-identical to AR (or to MTP): near an argmax tie the multi-row verify can pick the other token, and the text then diverges from that point. Batched output stays byte-identical to the singleton within a configuration.

Acceptance evidence for this default (fresh-process determinism, the batching C1 == C8 state oracle, MTP-vs-DFlash task-eval quality, the serve battery and chain text) is collected outside the repository; no pass is recorded here until a public, dated receipt exists.

---
## Vision tower

Flash Next (arch 16) currently uses a resident tower for a present sidecar under
`auto`, `on` or `resident`; `auto`/`resident` without a sidecar remain text-only,
and `on` requires a sidecar. Other Qwen VL carriers keep the streamed behavior
described below. See [Flash Next vision](qwen4-vision.md) for its resource
reservation and current validation scope.

| Key | Default | Values / range |
|---|---|---|
| `vision_mode` | `"auto"` | `auto` \| `resident` \| `on` \| `off` |

- **`off`** — never load a tower sidecar. The registry/sibling file is not wired, and even an explicit `run --vision` / `serve --vision` / `HIPFIRE_VISION_SIDECAR` path is skipped with one stderr line, and an image request is refused with an error that names this knob. The daemon enforces the same hard override for non-CLI clients, mirroring `dflash_mode=off`. Loads pay no tower VRAM. Use it to keep the tower's VRAM for KV on a tight card.
- **`auto`** (default since 0.4.4; it was `off`) — use the registry `vision` slot (or the `<trunk-stem>-vision.hfq` sibling beside the trunk) when present; silently text-only when absent (no download, no message). For the Qwen3.5/3.8-VL tower the tower is loaded on demand from host/disk and streamed per block through two small VRAM staging buffers during each image encode, with byte-identical math: no resident tower VRAM. Measured on `qwen3.8-27b.mq4-xts` + `qwen3.8-27b-vision.hfq` at idle (`max_seq` 32768): +127.6 MiB over `off` on an R9700 and +142.2 MiB on a 7900 XTX (2 x 45.0 MiB staging, 4.9 MiB small resident tensors, allocator overhead), against +958 MiB for `resident`. Every tower load (`auto`, `on`, `resident`) also leaves the activation scratch of the largest admitted image out of the automatic `max_seq` (327 MiB at the default 2 MP pixel budget; `vision_reserve=` in the `max_seq budget:` log line): on a 24 GB XTX the automatic `max_seq` is 223,323 for `off`, 210,453 for `auto` and 184,612 for `resident`. The container pages are pulled into the page cache in the background at load, so the first image reads RAM; the cost over `resident` at the HTTP level (1024x1024 image, median of fresh processes) is about +3-9 ms on an R9700, +16 ms on Strix Halo and +36 ms on a 7900 XTX behind a PCIe 4.0 x4 link (+68 ms there for the smaller 692x1024 `scene_1.jpg`, where the copy is no longer hidden under tower compute). When the page cache was dropped after the load the first image reads the tower from disk: +30-46 ms on the R9700 host, +250 ms on Strix Halo, +510 ms on the XTX host; the next image is back to the numbers above. `hipfire bench` pins `off` (it has no media input).
- **`resident`** — same sidecar discovery and silent text-only fallback as `auto`, but the whole tower is uploaded into VRAM at load (~0.94 GiB for the 27B tower). It gives the lowest first-image latency at the cost of that VRAM for the life of the load.
- **`on`** — like `auto` (streamed), but require the declared sidecar: the load fails closed with a pull hint when it cannot be resolved. A trunk with an embedded tower declares no sidecar and is unaffected by this key.
- **Scope** — only the Qwen3.5/3.8-VL tower streams. EmbeddingGemma 2, qwen35-embed, LFM2-VL and dots towers load as before for every non-`off` mode (`resident` behaves like `auto` there).
- **EmbeddingGemma 2 (arch 18, `hipfire embed`)** reads the same ladder against its own discovery: the quantizer's `<trunk>.vl` pack beside the checkpoint, which carries **every** bundled tower group (`vision_tower.*`, `audio_tower.*`, `embed_vision.*`, `embed_audio.*`) — one pack, one decision. Under `auto` (the default), `resident` or `on` the pack is loaded and image/audio/video input is served on the embed verb; under `off` the load is text-only and any input carrying media is refused per modality, naming the knob. The `serve.multi_slot` slot route applies the same ladder (its engine is told the resolved tower path, never left to rediscover one).

```bash
hipfire config set vision_mode off                # never load the tower (pre-0.4.4 behaviour)
hipfire config qwen3.8:27b set vision_mode off    # per-model overlay
HIPFIRE_VISION_MODE=off hipfire run qwen3.8:27b   # one-shot
```

Loading detail: [`MODELS.md`](MODELS.md). Env inventory: [`env-vars.md`](env-vars.md).

---

## MMQ screening

| Key | Default | Values / range |
|---|---|---|
| `mmq_screen` | `"auto"` | `off` \| `on` \| `auto` |
| `mmq_screen_threshold` | `0.10` | number (0, 1] |

MMQ policy is configured with `kernel.mmq = "auto" | true | false` and the
experimental weight-only route with `kernel.wo_mmq`. Screening only matters
when MMQ is on. Daemon arch-gates the sweep (RDNA3/3.5 family in source
comments). Legacy `HIPFIRE_MMQ` / `HIPFIRE_WO_MMQ` values remain one-shot
compatibility overrides.

---

## Prompt processing

| Key | Default | Values |
|---|---|---|
| `prompt_normalize` | `true` | bool |

Collapse `\n{3,}` → `\n\n` at engine entry. Legacy alias:
`HIPFIRE_NORMALIZE_PROMPT` (`0`/`false`/`off`/`no` disable).

---

## Server / serve admission

| Key | Default | Range |
|---|---|---|
| `host` | `"127.0.0.1"` | non-empty hostname/IP, no whitespace, ≤255 (`0.0.0.0` = all interfaces) |
| `port` | `11435` | int 1–65535 |
| `idle_timeout` | `300` | int 0–86400 seconds (`0` = never unload) |
| `default_model` | `"qwen3.5:9b"` | non-empty tag/path string |
| `serve.local` | `false` | Force the current command to use a locally spawned daemon. |
| `max_request_bytes` | `67108864` (64 MiB) | int 4096–4GiB |
| `serve_max_queue` | `64` | int 0–100000 (`0` = uncapped depth) |
| `serve_queue_timeout_ms` | `600000` (10 min) | int 0–3600000 (`0` = no wait timeout). Serve runs one generation at a time by default, so this must cover a full generation. |
| `serve.allow_request_pull` | `false` | bool. Let a chat request that names a registry model not on disk download it; off → 404 "run `hipfire pull`". Env: `HIPFIRE_SERVE_ALLOW_REQUEST_PULL`. |
| `serve.allow_request_paths` | `false` | bool. Let a chat request load any readable file it names; off → only installed models (models directory, catalog paths, the pre-warm model). Env: `HIPFIRE_SERVE_ALLOW_REQUEST_PATHS`. |
| `serve.max_queue_bytes` | `268435456` | int 1–1TiB. Multi-slot route: total request bytes allowed to wait in the admission queue |
| `serve.max_batch_tokens` | `4096` | int 1–1048576 (global trunk-row budget). The daemon clamps unsigned `serve_vmm_batch.max_batch_tokens` load values to this range. |
| `serve.target_itl_ms` | `220` | int 0–10000 — experimental. The engine budgets prompt rows beside AR decode lanes from measured time and queue pressure. `0` or an exact batch mode disables adaptation. Qwen3.5 keeps its requantization schedule. Raon keeps its session steps. The engine never splits paired NPU work. Shorter chunks can increase first-token latency. The target is not a deadline. Env: `HIPFIRE_SERVE_TARGET_ITL_MS`. |
| `serve.prefill_min_tokens` | `1` | int 1–1048576 (prefill quantum) |
| `serve.lane_prefill_step_ms` | `350` | int 0–60000 (`0` = off; non-zero values below 50 are refused by the CLI and raised to 50 by the daemon). Qwen4-35B-A3B lanes on Strix Halo (gfx1151, `serve.vmm_batch`): while other lanes decode, a long prompt's prefill tile runs a few trunk layers per lane step, sized so a step lasts about this long, and the decoding lanes advance between slices instead of waiting seconds for the whole tile. The prompt's chunk grid and every token are unchanged. Other models and GPUs keep whole tiles. Process-wide, sent with `serve_vmm_batch`. |
| `serve.prefix_cache` | `false` | bool — experimental; off by default. When on, live sessions' published prefixes are soft-protected across the paged idle reclaim (unreferenced cache is evicted first; close/TTL releases). |
| `serve.prefix_cache_max_bytes` | `0` | int 0–1TiB (0 = no retained cache). Bounds retained page bytes and the checkpoint pool. |
| `serve.structured_jump_forward` | `false` | bool — experimental |
| `serve.stream_stall_timeout_ms` | `30000` | int 0–3600000. Multi-slot route: a streaming client that leaves its response channel full (or a final frame unflushed) this long is aborted and its queue permit released |
| `experimental_budget_alert` | `false` | bool |
| `serve.multi_slot` | `false` | Experimental opt-in: serve concurrent requests on the multi-slot engine instead of one at a time. Per-site KV policy: `memory.kv_cache = "auto"` or unset stays `q8` on every GPU. Explicit modes admit `q8`, rotated `fwht2`/`fwht3`/`fwht4` (`asymN`/`turboN` aliases; bare `turbo` = `fwht3`), legacy `legacy-asym2`/`legacy-asym3`/`legacy-asym4`, native `bf16`/`f16`, and `fp8` only on exact gfx1201 (refused elsewhere). `--kv-k`/`--kv-v` splits are not supported by slots. Concurrent requests can produce different greedy text than serial requests at ≥4 slots; output is deterministic for a fixed batch composition. 2 slots matched serial in earlier testing; on 35B-A3B MoE checkpoints, 2 slots also diverged from serial on 1–4 of 4 prompts. A pre-warm that fails (for example, slot-engine allocations that do not fit beside another process on the card) exits serve with the load error rather than serving lazily ([`SERVE.md`](SERVE.md) § Lifecycle). |
| `serve.multi_slot_slots` | `4` | int 1–64 concurrent slots. |
| `serve.multi_slot_ctx` | `8192` | int 512–1048576 per-slot context capacity (tokens). |
| `serve.multi_slot_prefill_chunk` | `1024` | int 1–1048576. Prefill tokens taken from one slot per multi-slot step; batch scratch is sized `n_slots ×` this. Env: `HIPFIRE_SERVE_MULTI_SLOT_PREFILL_CHUNK`. |
| `serve.swap_host_bytes` | `17179869184` (16 GiB) | int 0–1TiB. Multi-slot route: host-RAM ceiling for parked swap snapshots. `0` disables the host tier so snapshots spill to disk. This key does not govern host-pinned weight admission. |
| `serve.swap_disk_bytes` | `8589934592` (8 GiB) | int 0–1TiB. Multi-slot route: disk ceiling for parked swap snapshots. `0` disables disk spill. A snapshot larger than the ceiling is refused without touching the cached snapshots; otherwise the least-recently-used snapshot is evicted and its session re-prefills on the next turn. |
| `serve.swap_dir` | `""` | Path or empty. Multi-slot route: swap spill directory; empty uses `$XDG_RUNTIME_DIR/hipfire/swap/<pid>`, falling back to `$TMPDIR/hipfire-swap-<pid>`. Created `0700`, must be owned by this user, is locked to one daemon, and may not be a symlink; an existing owned directory has group/other access removed. Stale `*.snap`/`*.snap.tmp` files are removed at start; other files are left untouched. |
| `serve.multi_slot_session_ttl_secs` | `3600` | int 0–86400. Multi-slot route: close a parked (swapped or cold) session after this many seconds idle; `0` disables the idle sweep (the hard cap still applies). The engine wakes at most every 30 s while idle when this is non-zero. |
| `serve.multi_slot_max_sessions` | `0` | int 0–4096. Multi-slot route: hard cap on session-table entries; `0` = auto `max(64, 16 × serve.multi_slot_slots)`. Only parked sessions are closed to enforce it. |
| `serve.paged_idle_reclaim_ms` | `0` | int 0–3600000 (ms). Multi-slot paged route: stay idle this long before the idle reclaim parks resident sessions `Cold` and drains unpinned prefix-cache state; `0` (default) keeps the immediate reclaim. A command in the window resets the timer; real page/slot pressure evicts idle sessions first. No effect on the fixed-slab route. Opt-in: in-place extension is session-exact, not cold-exact (see below). |

Multi-slot parked sessions are swept after `serve.multi_slot_session_ttl_secs`
idle and capped at `serve.multi_slot_max_sessions` non-resident entries
(oldest first). Closing one only forces a cold re-prefill on its next turn;
resident sessions are never swept.

Paged idle reclaim can be delayed by `serve.paged_idle_reclaim_ms` (default `0`
= immediate), so consecutive agent turns keep their KV resident instead
of re-prefilling after every tool call. It is opt-in: a turn inside the
window extends the resident session in place, so it continues from
decode-written (session-exact) KV and DeltaNet state rather than a cold
re-prefill of the same tokens, and that changes agent output. On
`benchmarks/sessions/tool_chain_agent.json` (ornith-1.5-35b-a3b.mq4, gfx1100)
the cold re-prefill starts the first tool-result turn with `Let` (p 0.98)
while the in-place turn starts with `<invoke` (p 0.97) and stops calling
tools.

The cause is not the paged KV layout and not a kernel fault. It is a decode
attention kernel selection that differs between the routes. Paged decode sets
`ctx_override = Some(decode_ctx_bucket(batch, 8192))`; 8192 is above the
2048-token flash crossover, so it runs `attention_flash_q8_0_tile_batched_paged`.
The slab route leaves `ctx_override = None` (the context, 526, is at or below
2048) and runs `attention_q8_0_kv_batched_paged`. A 2x2 crossover experiment
isolates this (all four arms are byte-identical on turn 1, `md5=9fb501aa98`,
`ctx=525`, `gen=79`):

- slab with `HIPFIRE_SLOTS_ATTN_CROSSOVER=0` (flash decode) is byte-identical to
  paged with a 30 s grace on turns 1, 2 and 3.
- paged with a 30 s grace and `HIPFIRE_SLOTS_ATTN_CROSSOVER=8192` (scalar
  decode) is byte-identical to slab on turns 1 and 2; its turn-2 first-token
  logprobs match slab to four decimals (`Let` -0.6707, `<tool_call>` -1.12,
  `I` -2.18).

An isolated kernel oracle (n_heads 16, n_kv_heads 2, head_dim 256, seq_len
526/550/604, max_ctx_len 604 and 8192, `0x7f` NaN poison past `seq_len` and in
unused block-table pages) shows both kernels agree with an independent CPU f64
reference: flash `max_abs` 2.1e-6..3.1e-6 (`rel_l2` ~4e-7), scalar `max_abs`
~2.0e-5 (`rel_l2` ~2e-6), flash against scalar `max_abs` ~2.0e-5, `paged`
against `vmm_paged` bit-exact, `max_ctx_len` 604 against 8192 bit-exact, no
NaN. The turn-2 flip is therefore f32 reduction-order drift between the two
decode kernels, accumulated across 79 decode steps on top of the in-place
(`ctx=1273`) versus cold (`ctx=1270`) prompt boundary. The default keeps the
immediate reclaim and its cold re-prefill. The engine wakes at the earlier of
that deadline and the TTL sweep, and a command arriving in the window
restarts it. Pressure does not wait for the deadline: slot and page admission
evict LRU idle sessions, and a step-time page shortfall evicts unprotected
cache leaves, then parks idle sessions, then evicts protected leaves before
the request is refused.

Serve HTTP surface: [`SERVE.md`](SERVE.md). The corresponding `HIPFIRE_MODEL`,
`HIPFIRE_IDLE_TIMEOUT`, `HIPFIRE_MAX_REQUEST_BYTES`,
`HIPFIRE_SERVE_MAX_QUEUE`, `HIPFIRE_SERVE_QUEUE_TIMEOUT_MS`,
`HIPFIRE_SERVE_MULTI_SLOT*`, and `HIPFIRE_SWAP_*` names are legacy one-shot
aliases.

---

## Memory

### `memory.oom_guard`

| Key | Default | Values |
|---|---|---|
| `memory.oom_guard` | `auto` | `auto` \| `true`/`on`/`1` \| `false`/`off`/`0` |

Compat env: `HIPFIRE_OOM_GUARD`. Used by `kv_slots::preflight_alloc`, the
`SlotPool` arena check, and the CLI bench-sweep headroom path.

Three checks exist; only two are gated:

- **Host available-memory headroom** (`MemAvailable` minus the CMA region) — gated
  by `memory.oom_guard`. Default
  `auto` turns it **on** for unified-memory APU arches (`gfx1035` / `gfx1036` /
  `gfx1103` / `gfx1150`–`gfx1152`: GPU allocations come from system RAM, so an
  overshoot is a desktop-killing OOM), **off** for discrete GPUs (overshoot is
  a failed `hipMalloc`), and for GPU-less processes by host swap state (no
  swap → on). Explicit `true`/`false` force either way; `auto` logs its
  decision once. The CMA region (larger of `CmaFree` and the CMA pageblocks,
  `CmaTotal` or `/proc/zoneinfo` `cma`) is subtracted because only movable
  allocations can use it, not pinned GTT or kernel memory. In a unified-memory
  process the room it checks is `MemAvailable - CMA` plus TTM's page-pool
  estimate (freed GTT pages the next GTT allocation takes first; this
  addition is unchanged).
- **R9700 deployment-target VRAM budget** (32 GiB class ceiling in
  `preflight_alloc`) — **always runs**, on every arch, whether the host
  headroom guard is active or not. A configuration that does not fit the
  deployment target is refused regardless of this box's RAM.
- **VRAM fit of an explicit single-card Qwen VMM `max_seq`** — after the whole
  load (weights, drafts, scratch) the loader measures the largest context that
  fits free VRAM with the per-request reserve (see the dense Qwen automatic
  context above); an explicit `max_seq` above
  it is refused at load naming that value. Gated only by an explicit `off`
  (`false`/`0`), which prints the same message as a warning
  (`memory.oom_guard off: loading anyway`) and keeps the requested context;
  `auto` and `on` both refuse.

`scripts/run-bounded.sh` (`HIPFIRE_MEM_CAP`) remains the hard cgroup backstop.

#### Windows host memory and `hipfire diag`

- **Host memory.** `hipfire diag --json` carries an additive `host_memory`
  object (`null` when the platform has no host-memory source). On Linux it
  is parsed from `/proc/meminfo`. On Windows it comes from
  `GlobalMemoryStatusEx`: `available_physical_bytes` is *physical* RAM
  (`ullAvailPhys`), whereas the commit figures (`commit_limit_bytes` /
  `commit_available_bytes`, from `ullTotalPageFile` / `ullAvailPageFile`)
  count RAM plus pagefile. `swap_total_bytes` on Windows is the **pagefile
  approximation** `commit limit − total physical`, saturating at 0; it is not a
  direct pagefile-size query. The bench-sweep headroom check compares the
  model against available *physical* memory on every platform.
- **GPU memory budget.** On Windows only, `hipfire diag` adds a
  `gpu_memory_budget` JSON key and a text section *GPU memory budget (DXGI,
  this process)*: per hardware adapter, identity (vendor/device id, LUID, AMD
  vs non-AMD), dedicated/shared sizes, and for the local and non-local
  segments the `Budget`, `CurrentUsage`, `AvailableForReservation` and
  `CurrentReservation` from `IDXGIAdapter3::QueryVideoMemoryInfo` (node 0).
  A failed query is reported as `error`, not as an empty list. Software
  adapters (`DXGI_ADAPTER_FLAG_SOFTWARE`) are skipped.
- **Not an admission budget.** These numbers are what the *calling process*
  (the CLI) sees on node 0, at one instant. They are diagnostics. Admission of
  a load must query DXGI from inside the engine process itself.
- **GPU-less `auto` on Windows.** With no GPU arch known, `auto` decides by
  host swap state. On Windows that state is the pagefile approximation above:
  approximation `> 0` counts as swap and **disables** the guard; `0` or an
  unavailable query **enables** it. The arch overrides apply unchanged
  (unified APU → on, discrete → off).

### Spill warning

On Linux with amdgpu, `hipfire serve`, `hipfire run` and `hipfire bench`
(standard path) watch for VRAM spilling into system RAM (GTT), which keeps
the model running but 2-3x slower with no error. The card is the one the
bench's `power_device` report names (`hardware.devices`, else
`ROCR_VISIBLE_DEVICES`, else the first ROCr agent of the daemon's arch). A
baseline of `mem_info_gtt_used` is taken right after the model loads; after
each finished request (each generation for `run`/`bench`) the monitor warns
once on stderr when GTT grew by at least 256 MiB over it while
`mem_info_vram_used` is within 512 MiB of `mem_info_vram_total`:

```
WARNING: GPU memory is spilling to system RAM: GTT +N MiB since load while VRAM is full (U/T MiB). Decode/prefill can be 2-3x slower. Lower memory.max_seq, use a smaller KV mode (kv_cache), a smaller tier, or turn speculation off.
```

It repeats only after GTT grows another 256 MiB. `hipfire bench --json` adds a
per-run `spill` array of objects (`baseline_gtt`, `gtt`, `vram_used`,
`vram_total` in bytes, and `spilled`) when the card is known. Unreadable
counters (no amdgpu, no permission) disable the monitor silently; it is a
no-op off Linux.

### Token embedding in host RAM (`memory.embed_host`)

| Key | Default | Values |
|---|---|---|
| `memory.embed_host` | `true` | bool; env `HIPFIRE_EMBED_HOST` (`0` turns it off) |

On a discrete GPU a Qwen3.5/3.6/3.8 load (dense and MoE, `HfqSource`) keeps
its token embedding table in pinned host RAM instead of VRAM. On the default
`qwen3.8:27b` that is the 1,288 MiB Q8_0 table (248,320 x 5,120). On `gfx1201`
a single-card Qwen4 load (no EP, no PP band) also honors `memory.embed_host`,
freeing 0.50 GiB on Qwen4 35B and 0.63 GiB on Flash-Next; if the daemon's HIP
runtime loaded without `HSA_USERPTR_FOR_PAGED_MEM=0` (e.g. after switching from
another model) or the pinned table does not fit in host RAM/GTT, single-card
Qwen4 falls back to the device copy with a log line instead of failing the load.
Every reader is a row gather, so a token reads one row (5,440 B on 27B) over PCIe through the
pinned allocation's device alias and the output is byte-identical; an
8,192-token prefill reads about 42.5 MiB. The table stays in VRAM on a
unified-memory GPU (`hipDeviceAttributeIntegrated`, e.g. Strix Halo: its VRAM
is already system RAM), when `lm_head` is tied to it (the output GEMV would
stream the whole table per token), for a widen-to-f32 table, for a dense
tensor-parallel load and in `hipfire-weight-host` (the shared seal holds
device-resident owners only). The load logs `token_embd: N GiB in pinned host
memory (memory.embed_host)` (Qwen3.x) or `qwen4: embedding table host-mapped
(memory.embed_host: ...)` (single-card Qwen4).

The capacity projection (`hipfire fit`, the load's pre-load context check) and
the `HIPFIRE_EMU` budget charge the table to host, not VRAM: `fit` prints it as
`token embedding N GiB in pinned host RAM` beside the VRAM terms and reports
`host_pinned` in the JSON projection; the emulator charges the pinned
allocation to its host-pinned (GTT) class. Process-scoped: restart the daemon
after changing it.

### Partial GPU offload (`memory.gpu_layer_budget` / `memory.moe_expert_budget` / `memory.offload_exec`)

| Key | Default | Values |
|---|---|---|
| `memory.gpu_layer_budget` | unset/null (fully resident on every model) | int 0–65536 \| `auto`/`-1` |
| `memory.moe_expert_budget` | unset/null (fully resident on every model) | int 0–65536 \| `auto`/`-1` |
| `memory.offload_exec` | unset (`pcie`, except the measured Flash-Next D2 default below) | `pcie` \| `cpu` \| `passback` |
| `memory.offload_passback_share` | `auto` | `auto` \| number in `(0, 0.5]` \| `0` |

Compat env: `HIPFIRE_GPU_LAYER_BUDGET`, `HIPFIRE_MOE_EXPERT_BUDGET`, `HIPFIRE_OFFLOAD_EXEC`, `HIPFIRE_OFFLOAD_PASSBACK_SHARE`. All four are `ModelLoad`-scoped (`hipfire config set memory.*`, per-model overlay, or env); there is no `--offload` CLI flag.

- **Counting.** Both budgets count layers kept **on** the GPU, not offloaded — `3` on a 64-layer model spills 61. `gpu_layer_budget` spills whole-layer prefixes (`[0 .. n-N)`); `moe_expert_budget` spills only routed experts. On an expert-only spill, attention, router and shared expert stay resident; embedding, `lm_head` and KV stay resident in either case.
- **Explicit auto-fit.** `auto`/`-1` opts into fit-based placement: the smallest spill that loads, **routed experts first**, whole layers only when the expert tier cannot free enough; a model that already fits stays fully resident. Unset/null budgets leave weights device-resident on every model, including Qwen MoE; there is no implicit spill. Manual `N` budgets are hard pins and are never silently widened — a pinned placement that does not fit refuses the load naming the knob.
- **Scope.** Explicit auto-fit runs only on spillable single-GPU text-trunk loads (`pp == 1`, no paged experts, no REAP keep-map); unset stays resident everywhere. Offload is implemented for Qwen3.5 dense/MoE (arch 5/6) and LFM2.5 dense/MoE (arch 11) — any other arch, `tp > 1`, `pp > 1`, EP, a VL tower, paged experts or a REAP keep-map with a configured spill fails the load closed.
- **LFM2.5 (arch 11) specifics.** The `moe_expert_budget` tier is the one that matters here: LFM2.5-24B-A2B is ~98% routed experts by bytes (11.6 GiB of its 12.7 GiB), so the whole-layer tier alone frees almost nothing and `auto` correctly takes the expert tier first. `memory.offload_exec=cpu`/`passback` is refused for arch 11 — its projections launch through the llama-crate GEMV helpers rather than `hipfire-dispatch`'s `execute_steps`, so the CPU-exec seam could not honour the request; only `pcie` runs. Routed experts are packed into one blob per projection per layer on **both** tiers: one `hip_malloc` per expert would waste ~90 MiB per MoE layer to allocation granularity (the placement census reads stored bytes, so the over-count made the search over-place and OOM mid-load), and per-expert host tensors would pay the 1 MiB host tail pad 128 times per layer. A spilled load keeps `embed_tokens` resident, and a `qt` 44/16/1 embedding is expanded to an F32 gather table plus a second copy for the tied `lm_head` — ~1.1 GiB of resident globals on the 24B, not the ~130 MiB its stored size suggests.
- **Execution.** `memory.offload_exec` decides **who multiplies**, never what spills. `pcie` (default; unset/empty/unknown fall back to it) runs the GPU kernels against host-mapped weights over the link. `cpu` executes those GEMVs on the host, and on a `moe_expert_budget` spill recomputes each selected routed expert's whole FFN on the CPU for AR single-token decode and any `<=4`-row batched forward (narrow speculative verify and accepted-prefix rollback included; wider prefill keeps the GPU grouped PCIe read). `passback` runs both engines at once on a spilled dense step, split by output rows per `memory.offload_passback_share`; routed experts on a `moe_expert_budget` spill take the same CPU splice as `cpu`. `cpu` and `passback` disable hipGraph capture for the model's lifetime and are refused together with a retained-replay (Redline) backend.
- **Flash-Next (qwen4) CPU splice (D1, whole layer, no hotset).** `memory.offload_exec=cpu` (env `HIPFIRE_OFFLOAD_EXEC`) also applies to Flash-Next host-placed routed experts (placed by `HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS` / its auto residency, not by the `memory.*` budgets above). It is opt-in and the `pcie` default is unchanged. When armed, AR single-token decode and any `<=4`-row batched forward (speculative verify included) recompute each selected host-placed routed expert's FFN on the CPU; wider prefill and wider verify keep the GPU path over PCIe. Arming is decided once at load and is fixed for the loaded model, so session snapshots never mix PCIe and CPU execution modes within that load. An armed load runs eager HIP only: `auto` retained replay (Redline) is disabled, and `replay.backend=shadow`, active stream capture, the graph flag and replay recording are refused at attachment. Speculation is width-capped to the 4-row splice: native MTP proposal capacity and `k` and the n-gram/copy lane cap at 3 drafts, MTP lanes refuse draft `k>3` at admission, any direct non-prefill verify or replay above 4 rows is refused before state mutation, and a terminal repair wider than 4 rows declines repair and falls back to reset. The splice emulates the BF16 storage boundaries of the GPU path, but its dot accumulation order is its own, so output is still not bit-identical to resident or PCIe execution. Expert parallelism (EP), the expert slab, the expert tier, AWQ experts and unsupported host dtypes are excluded and stay on PCIe. This whole-layer behavior is what a load **without** an applied expert hotset gets, and it is unchanged; it is architecture-generic (no arch gate). A load **with** an applied hotset is never routed through it, and takes the D2 mode in the next bullet (on whatever arch the loader applied the hotset) or stays on PCIe. `memory.offload_exec=pcie` is the kill-switch. Existing native-MTP admission over host-mapped experts (the `mtp_mode` row) is unchanged. A load that arms the splice prints `qwen4 routed experts: CPU splice armed (offload_exec=cpu) …`.
- **Flash-Next (qwen4) CPU split (D2; `memory.offload_exec=cpu`, or the measured per-load default when it is unset — see the next bullet; architecture-generic).** Hot-set-cold experts on the CPU, hot-set-hot experts on the GPU, for `<=4` rows; the same executor also serves un-tiered host-mapped aggregate layers (every host expert cold). It has no CPU-side arch gate: it arms on every layer of a tier plan the loader admitted. The loader's hotset rule is unchanged: the default `<model>.expert-hotset` sibling sidecar applies on exact gfx1201 only, and an explicit absolute `HIPFIRE_QWEN4_EXPERT_HOTSET` sidecar path applies on any architecture (gfx1100 included, which never applies the sibling sidecar implicitly), subject to the usual hotset skips (unified memory, EP, non-aggregate layouts, an explicit `HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS`) and the tier plan's per-arch format check. The routed-expert CPU splice must not be disabled and `passback` must not be selected. Anything else keeps the D1 or `pcie` behavior above. No variable other than the typed `developer.qwen4_d2_default` selects it. The fixed hotset (its tier digest) and this execution mode are part of the loaded model's cache/session identity (`cpu-tier-split-v1/<tier digest>/<armed-layer bitmap>`, and `cpu-whole-split-v1/<bitmap>` for un-tiered layers; a load with no CPU arithmetic armed keeps the empty, unchanged identity), so a D2 session never reuses state built under another hotset or mode. It is **eager-only**: it refuses graph capture, specialized (verify/replay) capture, retained replay, shadow validation and AQL/PM4 routing. Expert parallelism (EP), pipeline parallelism (PP), AWQ experts, stock FP8 and non-uniform expert layouts are unsupported (a host-mapped expert-slab layer arms only when every present expert's format has a CPU decoder; see the measured-default bullet): a layer on such a route has no masked route or cold-slot installation, does not arm, and the load logs one `[moe-cpu-split] qwen4: not armed on <arch>: <reason>` line per reason (a forced `HIPFIRE_QWEN4_EXPERT_STAGE_MIN_ROWS` of at most 4 rows is refused the same way, because a staged expert table has no masked route). The decode route is the same fixed top-10 QT44/QT53 indexed route on every arch (the symmetric IU4 arm needs at least 512 routing rows, so it never sees a `<=4`-row window). Every call inside a prefill tile (`prefill_scope`, including a prompt of at most 4 rows and bench prefill), any window wider than 4 rows and any 1–4-row tail of a long prefill keep the GPU route (the prefill seal binds an executor-less view of the layer's weights, `Qwen4MoeLayerRuntime::routed_view`).
- **Flash-Next (qwen4) D2 measured default (unset `memory.offload_exec`).** With `memory.offload_exec` unset, a Flash-Next load that places routed experts in host memory decides **once per load** whether to run the D2 CPU split, by predicting the per-layer decode cost of each route from live measurements of **this model on this host**. For one full-cold decode row of one host layer (`top_k` distinct cold experts of the layer's real resident codecs, `B` bytes in all): `PCIe = B / measured link rate + launch floor` and `D2 = the production CPU arm + CURRENT_COPY_TRANSPORT_HANDOFF_NS`, and D2 turns on only when `D2 <= 85% of PCIe` (at least 15% faster; exact equality selects it). **The comparison reads a robust statistic of the CPU arm and is optimistic for PCIe:** the decision's D2 is the **median** of the CPU arm samples (the upper median, `sorted[len / 2]`, so an even or half-slow set is never read as fast) plus the handoff, and its PCIe is the **fastest** of the 5 link samples plus the **minimum** of the 5 launch-floor samples. D2 is chosen when that D2 clears 85% of that best case, **however wide the sample spread** (an arm disturbed 3× on a 7900 XTX, 0.39 ms × 3 + 0.806 ms against 26 MB at 7 GB/s, is still a clear win). A single slow sample can no longer decide the load: an earlier rule read the *slowest* of the 5 samples and refused D2 on one 7,316 µs outlier among ~410 µs samples (worst-case D2 8,122 µs against PCIe 3,691 µs, a load that decoded at ~5 tok/s; the median D2 was 1,216 µs). **Re-probe:** a CPU arm pass whose slowest sample is more than 200% of its median (`CPU_OUTLIER_PERCENT`, strict) is measured **once more** and the two passes are pooled (10 samples; the upper median is the 6th smallest). A pass that is not dispersed is never re-probed and the re-probe never repeats. **The margin is unchanged (85%):** a genuinely slow CPU (every sample slow, or a majority: three or more of 5, five or more of 10 pooled) moves the median and ends on PCIe, and an inconclusive run ends on PCIe. Link samples keep the optimistic fastest sample (a disturbed sample can only be slow; an implausibly fast one keeps PCIe: a lost D2 win, never a wrong D2). There is no spread threshold: the slowest sample, the single-slowest D2 it would have been, medians and spreads (max/min and max/median) are logged for information only. **CPU arm:** `moe_cpu_host_slot_outputs`, the very call the D2 join makes (gate/up GEMV, BF16 boundaries, SwiGLU, down FWHT and GEMV, all on the splice's pinned physical-core pool), over the **actual resident expert spans** of the host layers (hot-set tier owners or the host-mapped aggregate allocations, the same borrowed views the layer build uses), a non-zero deterministic activation row, one decode row. One untimed warm batch (thread pool, scratch) is followed by 5 timed batches of `top_k` experts; every batch takes *different* cold experts, round-robin across the host layers (`(1 + 5) × top_k` = 60 experts, about 150 MB for Flash-Next, beyond a typical last-level cache, so one sample is not served from the previous sample's cache lines). A model whose host layers have fewer cold experts than that fails closed. This is a few milliseconds of CPU and reads no dense 192 MiB weight. The arm takes each expert's actual CPU codec and span lengths as input, and every timed batch carries its own byte count (`DecodeMeasurement::batch_bytes`): `B` is the median batch's bytes and the CPU samples are scaled to it, so layers whose experts have different codecs and byte counts compare as time per byte through the same interface. A host-mapped expert-slab arena (the mq2 split) holds a codec per expert (MQ4, W3, E8P) and the GPU decode reads each routed slot in place in that slot's own codec, so every slab slot carries its own GPU read bytes, resolved from the slot's plan format (E8P gate/up + down 1,305,600 B, MQ4 2,611,200 B at the mq2 shape) and never from its CPU span lengths, the arena size or one constant; a one-codec owner (hot-set tier, un-tiered aggregate) reads the CPU payload bytes. A slab layer whose arena is device-resident or whose present experts include a format with no CPU decoder is not D2 eligible and stays on PCIe. **Link:** 5 live zero-copy reads (a GPU kernel reading 32 MiB of host-mapped memory over the link, timed launch to synchronize) and 5 launch + synchronize timings of a one-element read (the floor); a link sample includes one launch, so PCIe is counted slightly conservatively. **`CURRENT_COPY_TRANSPORT_HANDOFF_NS` = 806,100 ns**: the cost of D2's current copy transport around the CPU arm per layer, one named constant derived from the j1779 timeline (`xtx-decode50/PLAN.md` §0; 43 host layers, 16 measured tokens): readiness wait (stream-sync API wall) 497.7 µs + post-CPU return (cold H2D API entry to copy start) 225.9 µs + result copy 18.2 µs + copy end to next kernel 56.9 µs + join residual 7.4 µs. It is deliberately conservative: the readiness term is the whole stream-sync wait, which also contains GPU prerequisites a PCIe route waits for too. A mapped-result or CPU-wait transport that is measured cheaper lowers this constant (and nothing else in the rule). **Failure fails closed to PCIe:** a zero or non-positive sample, byte count or floor, a failed link probe, a span that does not resolve, too few cold experts and a unified-memory device (never probed) all stay on the link. **PLE prewarm:** the probe does not wait for or pause the PLE sidecar page-cache prewarm (no reusable pause guard exists on this base, and waiting for a full warm would add load latency); a prewarm running during the probe slows or scatters the CPU samples, a minority of which is absorbed by the median (and the dispersed-pass re-probe) and a sustained slowdown resolves to PCIe (a lost D2 win on a contended load, never a wrong D2). There is no arch or card-name rule: a link the GPU reads at 4–7 GB/s (a 7900 XTX over PCIe 4.0 x4) loses to a 0.4–0.6 ms CPU arm plus the handoff, a link at 26–55 GB/s (an R9700 in a Gen5 x16 slot, healthy or contended: CPU 119.6 / link 54.8 and 47.7 / 55.4 GB/s) does not, even against a CPU that streams dense data faster than the link. The load prints one `qwen4 D2 default (N host split layers): ON|off (live samples (…): D2 … us (median CPU arm of N samples[; first pass was dispersed, re-probed once and pooled]) vs best-case PCIe … us per full-cold decode layer (…x; D2 needs <= 85%) [single slowest sample would give D2 … us; median PCIe … us]: CPU arm median … us / slowest … us [spread x… max/min, x… max/median, … GB/s median over … MB of experts] + … us copy-transport handoff; link fastest … / median … GB/s [spread x…] + launch floor … us min / … us median; real-arm probe … ms)` line (the probe wall covers source resolution, warm-up, both sample sets and the one-time compile of the read kernel); a successful measurement is reused by a later load of the same shape in the same process, a failed one is measured again. **What it arms:** the layers the split can serve that place experts in host memory — hot-set tier layers (as above) and, with no hot set at all, **un-tiered aggregate layers whose two expert allocations are host-mapped QT44/QT53** (the shipped placement). The QT44/QT53 pair is a real backend limit, not a CPU decoder limit: the D2 GPU masked route exists only for the QT44/QT53 grouped route (`cpu_split_decode_conflict`) and the executor requires dim % 256 == 0, intermediate % 128 == 0, top-10 and 4 rows. For an un-tiered layer every host-placed expert is cold: the CPU computes each selected expert and the GPU keeps the router, shared expert and canonical combine, through the same D2 executor and join (not the D1 splice's arithmetic). Its identity is `cpu-whole-split-v1/<layer bitmap>` (no tier digest or sidecar: nothing to freeze), the arm line reads `[moe-cpu-split] qwen4: N whole-layer host aggregate layers armed …`. A host-mapped expert-slab layer (the mq2 split's MQ4/W3/E8P mix) is the third span owner: the CPU multiplies each present expert straight out of the owning arena's pinned host bytes in that expert's own codec (checked per-expert `(gate_up, down)` slices, nothing copied; the slab K1 planner and kernels skip the masked `-1` ids), its identity is `cpu-slab-split-v1/<layer bitmap>` and the load log names the CPU kernel of every format it decodes. A layer the split cannot serve (EP, AWQ, FP8, non-QT44/QT53, a forced `HIPFIRE_QWEN4_EXPERT_STAGE_MIN_ROWS` of at most 4 rows, an expert-slab layer with a device-resident arena or a format with no CPU decoder) is refused or skipped as before. **Scope:** the default requests **only** the D2 split (decode and `<=4`-row verify); it never selects D1, never sets `memory.offload_exec`, `cpu_exec_enabled()` or `passback`, never latches process state (each load decides for itself), never changes expert placement (the owners are views over the loader's existing pinned host bytes, so no expert is copied or allocated twice), and every call the split may not serve keeps the GPU route: any call inside a prefill tile (the forward's `prefill_scope`, set for ordinary prefill including a prompt of at most 4 rows and bench prefill; verify runs with it off), any window wider than 4 rows, and any 1–4-row tail of a long prefill whose routing window is the canonical chunk. The D2 executor gate sees only the row count, so the qwen4 prefill seal binds those calls to an executor-less view of the layer's weights (`Qwen4MoeLayerRuntime::routed_view`, decided by `d2_executor_admitted` from the phase and `cpu_split::cpu_splice_window`). **Override:** an explicit `memory.offload_exec` (`HIPFIRE_OFFLOAD_EXEC`, any value) always wins, both ways — `pcie` or `passback` turns the default off, `cpu` keeps its existing D1/D2 behavior unchanged (D1 on un-tiered layers). The typed developer key `developer.qwen4_d2_default` (`HIPFIRE_QWEN4_D2_DEFAULT`) takes `false` = never and `true` = force on (skipping only the cost comparison; lab and receipt runs). The unset `memory.offload_exec` is not carried in the process config, so an explicit `pcie` is distinguishable from the default. **Hardware receipts (7900 XTX, gfx1100, PCIe 4.0 x4, in a Strix Halo host; candidate `7ce8af5bc` on beta `61788435d`; taken with the first, dense-rate selector, which this cost comparison replaces and which selected D2 on that card for the same reason: a 4.2 GB/s link).** H1 `/home/kaden/qcal/release-0.4.3/d2-default-gates/hold-results/d2-mq4-7ce8af5bc-h1` (j1769; mq4-xts split base, q4 PLE, QSA Q8 / GDN Q8, two interleaved ABBA pairs, one sample per cell): decode tg64 **5.906×** (30.043 against 5.087 tok/s), pp512 **0.9992×**, pp8192 **1.0018×**; D2 armed 43 layers (44 under MTP) with the first selector's lines CPU 107.5 / 109.7 / 113.5 GB/s against 4.2 GB/s over the link; two candidate processes give identical greedy IDs on 8 prompts × 64 tokens (exact). H2 `/home/kaden/qcal/release-0.4.3/d2-default-gates/hold-results/d2-kld-7ce8af5bc-h2` (j1770): paired decode KLD (D2 minus PCIe), code24 seq 0:10, n = 10, mean **+0.000554**, paired t 95% CI [−0.002191, +0.003299], bootstrap [−0.001667, +0.002874] (PASS: lower bound ≤ 0). The selector assumes no generic host bandwidth; the figures are this host's own, and another host or link is decided by its own measurement at load, not by these receipts. Opt-outs: `memory.offload_exec=pcie` or `HIPFIRE_QWEN4_D2_DEFAULT=0`. Three limits are accepted (the "Accepted limits" bullet below).
  - **Calibration record (D2 default).** The `hipfire calibrate` record ([Calibration](#calibration-machine-written)) supplies **no** figure of the D2 decision and never replaces a live one. Its engine rates are dense, alone-and-best-of figures with no sample spread: they cannot say what the production arm costs on this model's experts or how noisy this host is right now, so a stored CPU or link rate alone can never enable D2. The first eligible, not-yet-measured shape (device, resident codecs, expert shape) in a process takes live real-arm and link samples whatever the record says; later loads of the same shape in that process reuse that successful measurement from the in-process cache (the load log says so), and a failed or invalid measurement is never cached, so the next load measures again (the pinned H2D and zero-copy figures the record stores still feed the other host-link policies, not this one). `hipfire calibrate` therefore no longer measures or writes `pool = "splice"` engine entries; an entry an earlier version wrote stays readable in the record and is ignored by the selector. `hipfire calibrate --show` prints one `D2 default    decided at model load …` line per fresh device (JSON `d2_default.status` = `load`; `off` on a unified-memory device, which never probes), produced by the selector's own `d2_default::decide` with no model arm, so it can say the decision is made at load and never claims an `ON` it cannot make.
  - **Measured probe overhead:** R9700 hold `j1417`, three fresh default loads: 88.3 / 92.2 / 85.4 ms wall, including CPU-arm setup and live link probes; calibration records do not skip this work. All three chose PCIe despite CPU-arm sample spreads of 1.28× / 2.32× / 2.59×. Matched tg64 AR means were 48.98 / 48.92 / 48.96 tok/s versus D2-off 48.92 (pooled +0.07%, within-process spread about 0.20%); all 28 requests had identical 64-token IDs. Receipt: `release-0.4.3/d2-selector-evidence/run-r9700-gate/GATE-RESULT.json` (one 419.9 s exclusive hold, max-seq 8192). No new XTX GPU result is claimed.
  - **Speculative width and eager scope (default only).** Unlike D1 and the explicit `cpu` D2, the measured default is not load-wide host arithmetic (`Qwen4GpuForward::has_cpu_deferred_experts` is false for it), so that predicate imposes nothing on it, and it asks for eager HIP only on the calls that execute the split (`call_executes_host_arith`: a whole `<=4`-row non-prefill window). A verify of at most 4 rows runs the split, row-exact with the D2 AR decode; a wider verify and every prefill call keep the unarmed GPU route over PCIe and its graph/replay rules, so those rows carry the PCIe arithmetic rather than the D2 decode's. **The native MTP `auto` draft cap does follow an armed default**, because it is read independently of `has_cpu_deferred_experts`: load resolves it after placement as `min(GPU row-exact verify rows, CPU-owned expert window) − 1` (`mtp_k_default`, `Qwen4Bundle::native_mtp_cpu_window_rows`, which reads D1 and any armed D2 tier split, the measured per-load default included). An armed D2 load therefore has a 4-row window and `auto` = 3, so it never drafts past the rows that run CPU arithmetic, while a load where D2 is not armed (`memory.offload_exec=pcie`, `HIPFIRE_QWEN4_D2_DEFAULT=0`, a link the selector keeps on PCIe, a fully resident load) resolves 7 (8 GPU rows). An explicit `mtp_k` is not rewritten by the `auto` resolution (its separate limits are in the `mtp_k` row of [Mechanism knobs](#mechanism-knobs)). Before commit `1638dd485` the `auto` cap was 7 only on gfx1151 and 3 elsewhere, and this paragraph said the default capped no speculative width; that is no longer the behavior. Retained decode replay (Redline) is off on an armed load because its decode runs host arithmetic. No automatic-MTP timing is claimed for the selector change (the `j1417` comparison above ran with speculation off).
  - **Accepted limits (default).** (1) A native-MTP verify of more than 4 rows takes the PCIe route, so its arithmetic is the PCIe arithmetic, not the D2 decode's. The `auto` cap no longer produces such windows on an armed load (cap 3 verifies at most 4 rows); only an explicit `mtp_k` above 3 or a longer n-gram take can. On an R9700, where the pessimistic selector keeps the load on PCIe, D2 is not armed and `auto` resolves 7. (2) D2 arithmetic is placement-dependent, and this still holds whenever D2 is ON under the current selector: native MTP's head reserve shifts one resident layer, changing which experts run on the CPU, so a native-MTP load and an AR load can have different cold sets and the MTP output can differ from the D2 AR output. No automatic AR = MTP identity is claimed for the default; compare AR and MTP only at an equal, pinned placement (identical armed `partition_digest`, see the pinned retest prerequisite below). HISTORICAL (the H1 numbers only, taken with the first dense-rate selector on the XTX; not current-selector receipts): 44 armed layers and 56.1 GiB pinned host under MTP, 43 and 54.9 GiB for AR, so native MTP differed from the D2 AR decode on 2 of 8 prompts (fiction_lighthouse at token 39, rust_csv at token 26) and the H1 hold's MTP-equals-AR, equal-placement and equal-stage-state gates were FAIL for that reason; D2 AR itself differed from the PCIe beta on 4 of 8 prompts (tokens 14, 39, 26, 42), since the arithmetic differs by design. Those H1 receipts used the old selector and the old `auto` cap (3 on gfx1100, before `1638dd485`) and are not receipts for the current selector or cap. (3) The lab KLD loaders use their own context placement (37 host layers in H2), identically on both arms, not the product serve placement.
- **D2 partition, transport and join.** The router and the original ids/weights are never rewritten. Per layer and row, ownership is a fixed function of the hotset: each routed slot whose expert is hot stays on the GPU grouped route, each cold slot is computed on the CPU, and a slot with an invalid id belongs to neither arm (the existing router-fault handling still sees it). The partition is therefore deterministic for a given route. Per layer the engine downloads the rotated F32 activation `[rows, 2560]` plus the original I32 ids and F32 weights (top-10) — 10,320 B/row-layer, no residual — and uploads a separate masked-ids tensor (40 B/row, cold slots set to `-1`) so the GPU kernels skip them, then, after the GPU down projection on the same stream, uploads each cold slot's raw F32 expert output (10,240 B per cold slot). Decode total is 10,360 + 10,240 × cold_slots B/layer, i.e. 10,360 B (all hot) to 112,760 B (all 10 cold). The original canonical BF16 combine then runs once over the merged slots, shared by both arms. The original GPU kernels may write masked slots as zero, so the cold upload must (and, by same-stream order, does) land after them. The CPU arm is a synchronous scoped splice pool: it runs inside the join while the GPU tail executes, and no CPU job outlives the join. The `<=4`-row cap matches D1 and uses the same arithmetic for verify, copy and replay; the native MTP `auto` draft cap follows that window on every armed CPU mode, the measured default included (`min(GPU row-exact rows, 4) − 1` = 3 on an armed D2 load, see the speculative-width bullet above), while an explicit `mtp_k` is not rewritten by `auto` and is admitted per its existing caps. The CPU arm keeps its own dot-accumulation order, so output is not claimed bit-identical to resident or PCIe execution.
  - **D2 transport default and kill switch (`HIPFIRE_QWEN4_D2_RETURN`, `HIPFIRE_QWEN4_D2_JOIN`).** The cold-result return (`copy` | `mapped`) and the join (`host` | `cpwait`) are chosen per load. On exact **gfx1100 (7900 XTX)** an unset return requests `mapped` and an unset join requests `cpwait`: the CPU writes the cold slots into one mapped coherent allocation that the unchanged canonical combine reads directly, and the combine is enqueued behind a command-processor wait that the CPU releases (byte-exact: same CPU arm bytes, same combine; 7900 XTX Flash-Next 32K, ABBAAB n=3/arm, 33.3 -> 34.6 tok/s, +3.9%, ids identical; 131K and 250K confirmation pending). Per-layer capability routing still decides: only all-cold (whole-layer host) layers qualify; a mixed hot/cold or tier layer keeps `copy` / `host` and the refusal is logged at load. Every other arch keeps `copy` / `host`. An explicit value always wins, and `HIPFIRE_QWEN4_D2_RETURN=copy HIPFIRE_QWEN4_D2_JOIN=host` restores the previous transport exactly on any arch (the kill switch); `HIPFIRE_QWEN4_D2_RETURN=copy` alone also keeps the join `host` because the CP-wait join needs the mapped return. `HIPFIRE_QWEN4_D2_READY` is unchanged (default `sync`). The load summary reports the effective per-layer modes and `transport request: default (gfx1100)` when the arch default applied. The measured D2 default selector's handoff price is still the copy-transport constant, so the decision to arm D2 is the same on every transport.
- **D2 status and lab gate.** Prior tiered D2 (hot-set placement) quality and native product gates PASS, per `offload-r9700-arm/RESULT.md` lines 52–70 (final section; supersedes the earlier pending and invalid status). Paired per-chunk decode KLD delta (D2 minus PCIe): R9700 WT2 (32 chunks) +0.002442, bootstrap 95% CI [+0.000217, +0.004942] (upper ≤ +0.010, PASS); R9700 code24 (24 chunks) +0.001178, CI [-0.001942, +0.004334] (includes zero, PASS); XTX code24 seq0:10 (n=10) -0.001441, bootstrap CI [-0.005204, +0.001578] (includes zero, PASS), per `ssh://hipx/home/kaden/pm-wave/offload-prefill/d2quality-xtx/runs/FINAL-xtx-d2q-INDEX.md`. R9700 product AR=MTP 8/8 per route: `offload-r9700-arm/runs/final-20261017T090726Z-f91114cb1c20-r9700/final-verdict.md`. These are tiered results. The whole-layer (un-tiered) D2 measured default has its own XTX receipts, H1 (ABBA timing, IDs, determinism) and H2 (paired KLD), in the measured-default bullet above; its speed-up is measured on that card and PCIe 4.0 x4 link only. The correctness/timing probe is the lab-only `qwen4_cpu_split_parity` example of `hipfire-arch-qwen4` (feature `lab`, no new variable). Whole-layer mode: `HIPFIRE_QWEN4_D2_DEFAULT=1` (typed `developer.qwen4_d2_default`) with `HIPFIRE_OFFLOAD_EXEC` unset (an explicit value is refused) and no `--hot-budget-mib`/`--hotset`: `HIPFIRE_QWEN4_D2_DEFAULT=1 cargo run --release -p hipfire-arch-qwen4 --features lab --example qwen4_cpu_split_parity -- MODEL.mq4 TEXT.txt --untiered` [same options, no `--hot-budget-mib`/`--hotset`]. Tiered mode: `HIPFIRE_OFFLOAD_EXEC=cpu cargo run --release -p hipfire-arch-qwen4 --features lab --example qwen4_cpu_split_parity -- MODEL.mq4 TEXT.txt --hot-budget-mib N [--hotset /abs/SIDECAR] [--layers 4|0,1,2|all] [--offset 0] [--prompt-rows 32] [--steps 16] [--rows 1..4] [--greedy] [--timing-rounds 2] [--warmup-steps 2] [--no-endpoints] [--no-timing] [--json OUT.json]`. `--hot-budget-mib` fills the device hot set from the sidecar's ranking (every other trunk expert stays in the pinned host tier); the sidecar is the explicit `--hotset` path or `HIPFIRE_QWEN4_EXPERT_HOTSET` on any arch, and gfx1201 also takes the default sibling sidecar. `--layers` selects the first N armed layers, a list, or all; `--rows` feeds 1–4 teacher-forced tokens per narrow forward (`--greedy` is rows 1 only); `--prompt-rows` (≥ 5) is prefilled on the wide route first. It compares same-input captures per layer call (D2 joined target against the all-CPU and all-GPU targets, bitwise hot/cold-slot and all-hot/all-cold endpoint gates, an overlapped-vs-serial timing run), exits 0 only if every gate passes, 1 on a gate failure and 2 on an error; max-abs/max-rel figures are measurements, not gates.
  - **Row-count audit (source baseline `70fd77671`).** The CPU-first regression oracles pass before any arithmetic change: `d2_window_rows_are_byte_identical_to_one_row_ar_for_every_position`, `canonical_join_multirow_windows_match_one_row_ar_for_sampled_masks`, `canonical_join_two_row_window_is_byte_identical_for_all_1024_masks` (`crates/hipfire-dispatch/src/cpu_exec.rs`) and `gemv_shared_window_rows_match_one_row_at_every_position` (`crates/hipfire-cpu/src/gemv.rs`). They cover widths 2–4 at every position, changing cold sets, repeated experts, invalid slots and scratch reuse; no CPU row-count defect was reproduced.
  - Width one selects indexed decode and widths 2–4 select the grouped protocol (`crates/hipfire-arch-qwen4/src/program.rs:903–917`), but different protocol names do not establish different arithmetic. Indexed and grouped gate/up retain the same four accumulation chains and reduction (`kernels/src/qwen4_gemv_mq4g256v2_moe_gate_up_k8_indexed_batched.hip:275–305`; `kernels/src/gemm_mq4g256v2_moe_grouped_top10_o4_r8_x4.gfx1151.hip:193–271`). Few-row grouped down re-enters the indexed down (`crates/hipfire-dispatch/src/pipeline/qt44_qt53_prefill.rs:1660–1667,1744–1745`), and both protocols use `moe_down_combine_top10_batched` (`pipeline/mod.rs:4949–4961`; `qt44_qt53_prefill.rs:1871–1872,1904–1913`). Masking preserves original flat slots, and only routed stages see masked IDs (`cpu_split.rs:494–524`; `pipeline/moe_program.rs:474–504`); the join uses the original route. This is source evidence, not a hardware bitwise claim.
  - Verify and accepted-prefix replay retain the existing row-exact policy: verify uses `prefill=false` (`crates/hipfire-arch-qwen4/src/bundle.rs:1419–1432`), and partial acceptance either retains captured rows or calls `spec_forward_rows` on the prefix (`mtp_spec.rs:5711–5730`, generic commit `:752–761`). No arithmetic rewrite or speculative-width reduction is justified by the CPU oracle and source audit.
  - **Pinned retest prerequisite.** The original R9700 AR/MTP receipt used **6850 versus 6479 hot experts**, so it did not hold the numerical partition constant. A sidecar fixes ranking, not count (`crates/hipfire-arch-qwen4/src/expert_hotset.rs:10–12`); the loader's available budget subtracts the MTP head reserve (`crates/hipfire-loader/src/carriers.rs:1918–1934`; `expert_residency.rs:326–331`). Set the same explicit `HIPFIRE_QWEN4_EXPERT_HOT_BUDGET_MIB` on both loads, with the same model, sidecar, PLE and other settings; an unavailable pin fails instead of shrinking. Require identical armed `partition_digest` values **before** comparing IDs. A differing digest is an invalid identity comparison, not evidence of a verify arithmetic bug.
  - The numerical identity already includes the frozen partition: `Qwen4GpuForward::host_exec_identity` passes `lease.logical_digest()` (`gpu_forward.rs:5839–5861`), whose plan hash covers each expert's tier (`expert_tier_plan.rs:201`); `digest_covers_placement_format_source_artifact_and_window` (`:783–796`) proves that changing a placement bit changes it. `gpu_forward/cpu_splice.rs:499–502,1040–1068` includes that digest, armed-layer bitmap and sidecar hash in the D2 identity and checks distinct digests cannot collide at the identity-construction layer. The armed log now exposes the same plan hash as `partition_digest=<64 lowercase hex>`.
  - **GPU acceptance (HISTORICAL tiered-D2 gate; not a current instruction).** While D2 was the tiered, opt-in route, D2 was kept default off and this gate applied: the product eight-prompt, 128-greedy-token AR/MTP comparison on R9700 (`gfx1201`), then XTX (`gfx1100`, explicit sidecar), with identical pinned partition digests; require the IDs, tau receipts and a read of the generated text. Sampled generation is not an acceptance gate. Cross-route byte equality of every wide-verify row/state is not a prerequisite where arithmetic legitimately differs. The historical wide-verify failure is classified as a shared-base GDN rounding-route difference, not a proven D2 race; retain native capture-free bitwise bug checks.
  - **Armed KLD gate (tiered and whole-layer gates PASS).** Keep the existing WT2/code24 `qwen4_kld s11ref --decode` S11 fixtures unchanged. The tiered gate used the lab-only `--hotset /abs/SIDECAR --hot-budget-mib N` admission levers on both `HIPFIRE_OFFLOAD_EXEC=cpu` (D2 on) and `HIPFIRE_OFFLOAD_EXEC=pcie` (D2 off), with the same model, sidecar and budget. It required actual armed D2 on the CPU arm and equal frozen-plan digests across the CPU/PCIe pair; an environment-only attempt that never arms D2, or OOMs, is not quality evidence. It computed paired per-CHUNK/sequence KLD deltas (D2 on minus off) and a two-sided 95% CI `[lo, hi]` separately for WT2 and code24: pass if `lo <= 0`; only a significant positive regression (`lo > 0`) must satisfy the upper-bound budget `hi <= +0.010`. Results are in 1140; the tiered proof does NOT carry over to the whole-layer route. **Whole-layer (current) gate (run as H2):** `qwen4_kld s11ref --decode --untiered d2|pcie` (no `--hot-budget-mib`/`--hotset`): `d2` needs `HIPFIRE_QWEN4_D2_DEFAULT=1` with `HIPFIRE_OFFLOAD_EXEC` unset; `pcie` needs `HIPFIRE_OFFLOAD_EXEC=pcie` with the force unset. Both arms use the same model and the same placement env: `HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS` unset (or `auto`) resolves the product loader's automatic placement through the one shared `expert_residency::incumbent_auto_resident_layers` (the lab loaders `qwen4_kld`, `qwen4_cpu_split_parity` and `qwen4_greedy_ids` place exactly what the product loader would for the same inputs), and a fixed `N` is only an optional diagnostic override; the receipt records which one produced the placement as `placement_source` (`env-fixed`, `product-resolver` or `product-resolver-resident`). Both arms must show the same resolved placement digest. The d2 arm must arm every host-placed trunk layer as a whole-layer owner (`cpu-whole-split-v1/<bitmap>`); the pcie arm must arm nothing. Each run writes `OUTPUT.d2.json`. Apply the same paired per-CHUNK CI rule to the paired code24 decode runs (n=10). H2 on the XTX (code24 seq 0:10, n = 10, both arms on the same 37-host-layer lab placement, QSA Q8 / GDN Q8): paired mean +0.000554, t 95% CI [−0.002191, +0.003299], bootstrap [−0.001667, +0.002874], PASS (receipt `/home/kaden/qcal/release-0.4.3/d2-default-gates/hold-results/d2-kld-7ce8af5bc-h2`). The lab loader sizes its own context and places its own layers (37 host layers, against 43 in the product serve load of H1), so this measures D2 against PCIe at that placement.
  - **KV/GDN pins and runtime proof.** Hold the KV and recurrent-state formats identical between the baseline and D2 arms, including benchmarks. For both manual lab loaders (`qwen4_kld` and `qwen4_cpu_split_parity`), set `HIPFIRE_KV_MODE=fp8 HIPFIRE_STATE_QUANT=q8` on R9700 (`gfx1201`), and `HIPFIRE_KV_MODE=q8 HIPFIRE_STATE_QUANT=q8` on XTX (`gfx1100`), in every process. For product daemon loads, send explicit JSON `load_params` fields `"kv_mode":"fp8","state_quant":"q8"` on R9700 or `"kv_mode":"q8","state_quant":"q8"` on XTX. The wire key is `kv_mode`, not `kv_cache`; the settings key is `memory.kv_cache`. The daemon does not read `HIPFIRE_STATE_QUANT`, so manual-loader environment pins are not a substitute for its wire fields.
  - Retain actual resolved `kv_mode`, `qsa_state` and `gdn_state` proof for every baseline/D2 load, alongside the partition digest: each manual tool must emit `[qwen4_kld] resolved kv_mode=… qsa_state=… gdn_state=…` or `[qwen4_cpu_split_parity] resolved kv_mode=… qsa_state=… gdn_state=…` from the final allocated state/getters (or resolved constructor inputs only where no fallback can change them). Requested environment values alone do not prove the actual formats. For daemon loads, retain the actual `qwen4 state: QSA fp8|q8 K/V (<backend> context storage), GDN q8 recurrent` load line. The separate F32 MTP head is not the trunk QSA/GDN format.
  - **Historical-source boundary.** Formats inferred from old source's `auto` resolution are source-derived, not runtime-observed, and old runs cannot be retroactively labelled explicitly pinned. The old `4363` XTX F32-source binaries cannot certify current beta's Q8-default math: freeze the new source and rerun the matched Q8 baseline/D2 gate, rather than forcing old `bf16` to evade the beta-default gate. R9700 FP8 math is unchanged, but record the admission-census delta with the new source identity and frozen partition instead of treating admission as unchanged. These requirements establish no GPU quality pass.
  - **Timing repeat receipts.** `qwen4_cpu_split_parity` must report per-run output hashes for fresh same-route Timing-versus-Timing repeats at the same pinned partition, not merely compare overlapped Timing against serial execution. The old Timing hashes were not retained, so same-route determinism remains unresolved until new repeat receipts pass; component parity or cross-route arithmetic comparisons cannot substitute for that gate. Record the pinned digest with each repeat and retain truthful failures rather than claiming a pass from missing hashes.
  - **Full-versus-Timing source finding; reference-only repair.** The Full probe replayed the unmasked routed tail before `SharedDown` (`moe_program.rs:1433–1438,1471–1473`) with the original fused-shared descriptor still live. Decode (`pipeline/mod.rs:4494–4522`, `mq_rotate_x_128_v2.hip:106–112`) and grouped prefill (`qt44_qt53_prefill.rs:1575–1608`, `moe_gate_up_unscatter_silu_top10.hip:94–105`) can therefore apply sigmoid to the BF16 shared scalar again; `qwen4_gemv_bf16_xf32.hip:477–494` consumes that scalar directly. The reference replay uses copied parameters with `skip_shared=true` and no shared prelude, preserving original routed ids and arithmetic. Production Timing has no extra replay; same-stream FIFO and pinned-buffer lifetime (`cpu_split.rs:659–665`, `ffi.rs:3353–3402`) do not support a transfer-race diagnosis. This repair adds no barrier or production performance change and is not a corrected GPU pass; same-route Timing determinism still needs new repeat receipts.
  - **D2 wide-window sweep (`HIPFIRE_QWEN4_D2_WINDOW_ROWS=N`, default off).** CPU-side contract (no device): the CPU arm's grouped multi-row arithmetic is byte-identical to `N` one-row CPU calls per slot for every `N` up to 8 (`gemv_shared_window_rows_match_one_row_at_every_position` widths 2..=8, `d2_window_rows_are_byte_identical_to_one_row_ar_for_every_position` widths 2..8 and 64, `canonical_join_multirow_windows_5_to_8_match_one_row_ar_for_sampled_masks` at 1024 masks, `logical_window_1_to_64_matches_one_row_ar`). Card qualification is still owed per arch: `qwen4_cpu_split_parity --rows 5..8` (SAME-INPUT gates on the real forward, executor built for `N` rows), `qwen4_wide_verify --rows 2-8 --accepts all` (bitwise n-row verify against `n` AR steps and state digests, fatal for `n <= 8`), then K = 3..7 end to end (`HIPFIRE_MTP_K`) for tau and ms per window against the K = 3 default. The window is whole-window only (`rows == route_rows`, non-prefill); the GPU masked tail at 5..8 rows is the few-row indexed route, the CPU arm is not bit-identical to the GPU kernel (the accepted D2 KLD contract above), and a window the sealed split refuses fails the call loudly, never a silent PCIe fallback.
- **Load lines.** A spill prints `partial offload: {host} of {n} layers host-placed[, routed experts host on {k} layers], device weights {X} MiB of {Y} MiB available` plus the pinned-host report and the `kv reserved:` accounting line; a fit prints `partial offload: model fits - every layer resident`. A `cpu` load adds the `cpu exec: {covered}/{spilled} spilled layers fully covered …; uncovered quants: …` coverage line.
- **Spec.** Native MTP is opt-in on a host-mapped expert spill except on exact gfx1100 and gfx1201, where `auto` keeps the head — see the `mtp_mode` row. Full write-up: [`env-vars.md`](env-vars.md) offload rows and [`plans/partial-gpu-offload-design.md`](plans/partial-gpu-offload-design.md).
- **Narrow verify routing.** Resident MoE `SpeculativeVerify` batches retain beta's legacy grouped route. Narrow Path1 applies only to host-mapped routed projections; the coalesced gfx1201 host-weight narrow kernel remains available.
- **CPU execution route.** On a CPU-spilled Qwen3.5-family model, single-token decode (MTP forced advances and terminal flushes included) runs the same step program as a resident model; its GEMV steps take the CPU splice. Where the fused gated-norm MQ rotation admits the shape (A3B), the DeltaNet output projection's CPU step reads the GPU-rotated activation instead of rotating on the CPU, so `cpu` output can differ from earlier builds in the last bits. This execution routing does not change the MTP `auto` admission policy above.
**`passback` output is not reproducible run to run, by design.** `cpu` and `pcie` run a layer's GEMV on different engines, so their arithmetic need not agree, and `passback`'s row split is scheduled per process from the seeding probe and the online arm timings — two identical greedy runs mix the engines differently. Within a mode at a fixed split the output is deterministic, and `memory.offload_passback_share = 0` is byte-identical to `memory.offload_exec = cpu`. Pin the share before diffing `passback` output against a reference. Design: [`plans/partial-gpu-offload-design.md`](plans/partial-gpu-offload-design.md#622-pass-back-scheduled-co-inference-of-the-spilled-layers-memoryoffload_execpassback).

### Dynamic routed-expert cache (`memory.moe_expert_cache` / `memory.moe_expert_cache_tail_bytes`)

| Key | Default | Values |
|---|---|---|
| `memory.moe_expert_cache` | `off` | `off` \| `auto` \| `on` (experimental) |
| `memory.moe_expert_cache_tail_bytes` | unset/null | integer bytes `0`–`70368744177664`, no unit suffix (experimental) |

Compat env: `HIPFIRE_MOE_EXPERT_CACHE`, `HIPFIRE_MOE_EXPERT_CACHE_TAIL_BYTES`. Both are `ModelLoad`-scoped.

- **Scope.** Only the Qwen4 / Flash-Next load route reads the keys, on a single exact-gfx1201 GPU with a bound ranked expert hotset and uniform QT44/QT53 experts. No other architecture reads them.
- **`on`.** Enables the exact expert LRU: a fixed VRAM core plus the cold resident tail as evictable slots. Routing and expert bytes are unchanged; misses read canonical mapped host weights while bounded asynchronous fills prepare later tokens. Native MTP is admitted: each verify or repair window (up to 64 rows) is one eager cache window on the sealed QT44/QT53 grouped route, never recorded, replayed or graph-captured. Requires DFlash, n-gram and DSpark speculation off, decode-share off and PCIe expert execution; refuses (as a named load error) CPU/D2, EP/PP/TP, continuous batching, NPU, S1, expert-keep and an explicit `HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS` pin. Rejects `HIPFIRE_RAILGUN_CHECK=always` (including resolved `developer.railgun_check`) before weight fulfillment: physical donor-slot payloads change, while that check requires a fixed `Weights` digest baseline. Cache-off keeps the existing check behavior; `sample(N)` has no such conflict, which does not itself qualify that combination. Missing or ineligible hotsets fail the opted-in load. Dirty prefill tiles of two or more rows below the effective expert-staging threshold read the published cache tables under the cache's reader lease (the experts the cache holds now from VRAM, the rest from mapped host memory; eager, no route observed, residency and LRU unchanged); a dirty one-row tile uses the separate immutable core/host tables; neither restores the donor tail. Other prefill tiles keep the original resident view and restore donor bytes when required. No default-on or performance claim.
- **`auto`.** Currently the same as `off`: no Qwen4 route has passed its measured qualification, so `auto` resolves to static placement and logs one line naming why. It is never an error.
- **Tail cap.** `memory.moe_expert_cache_tail_bytes` caps the evictable donor bytes, rounded **down** to whole expert spans (only mixed-residency layers donate). Unset sizes the cap at 50% of the ranked device expert owner's bytes (also rounded down); `0` is a valid static-only plan (cache requested and admitted, no evictable slots, nothing attached, no cache resource charged); a cap above the eligible donor bytes takes every eligible expert. Setting a cap while the cache is `off` is a configuration error. It never reinterprets `memory.moe_expert_budget`, which still counts layers. Only donor bytes add an immutable host mirror.
- **Admission.** The exact plan, mutable tables, route readback and a 32 MiB device queue headroom plus 128 MiB host metadata headroom are charged before materialization (the headrooms are reserves, not measured usage). The runtime expert catalog of the admitted plan is built before materialization; a catalog error refuses the load and its canonical identity digest is recorded on the plan.

### Prompt / assistant-turn cache

| Key | Default | Values |
|---|---|---|
| `memory.prompt_cache_capacity` | `2048` | int 0–1048576; maximum cached assistant-turn tokenizations (`0` keeps none). Env: `HIPFIRE_PROMPT_CACHE_CAP`. |
| `memory.prompt_cache_unbounded` | `false` | Remove the capacity bound. Env: `HIPFIRE_PROMPT_CACHE_UNBOUNDED`. |
| `memory.session_cache_bytes` | `8589934592` | int 0–1 TiB; byte budget (a ceiling, not a reservation) of the Qwen4, Gemma 4 and Raon-1-mini-preview engine-owned session cache (`0` = off, cold prefill every turn). Qwen4 keeps live continuations and session-exact snapshots, including boundaries descended from a tail/resident restore; these are not a cold-prefill identity guarantee. On non-slow-link loads, Qwen4 stores standalone (unchained) snapshots on a progressive checkpoint cadence (every `chunk` up to `8 * chunk`, `2 * chunk` up to `16 * chunk`, `4 * chunk` up to `32 * chunk`, `8 * chunk` above) so deep checkpoints never pin dead ancestor states (standalone snapshots use roughly 2x the disk-tier space of chained deltas, e.g., ~9.6 GB vs ~4.7 GB in long-context runs); slow-link S1 loads keep chained snapshots. Gemma 4 resumes a follow-up turn from the previous prompt rounded down to the prefill width, byte-identical to a cold prefill. Raon-1-mini-preview does the same on its prefill chunk grid (RDA/conv state whole, MLA latent rows as parent-linked deltas, snapshots at every multiple of the stride, 2048 tokens rounded up to the chunk width, and at the prompt rounded down to the chunk width; decoded rows are never reused), so a follow-up turn and separate requests sharing a prefix (system prompt, tool schemas) restore instead of re-prefilling, byte-identical to a cold prefill; the resident follow-up snapshot (RDA/conv state, about 50 MiB) is held outside the budget. Qwen4 can park one longer live conversation across an early-diverging short request: LCP at most 1024 tokens and total prompt + maximum output + write lookahead at most 8192 rows. It copies fixed state and only overwritten row prefixes, not the full context; the next strict main-history extension restores those bytes and continues live when it matches further than the side history. A longer request, unavailable write bound, or insufficient guarded memory uses ordinary cache/reset behavior. Parking and snapshots yield to context growth. Free device memory keeps headroom for that growth and the allocation in flight: on a unified-memory APU `clamp(MemTotal / 16, 2 GiB, 8 GiB)`, on a discrete GPU 256 MiB; disk staging applies it too. Env: `HIPFIRE_SESSION_CACHE_BYTES` ([`env-vars.md`](env-vars.md)). |
| `memory.session_cache_host_bytes` | `17179869184` | int 0–1 TiB; upper limit on pinned host-RAM spillover (16 GiB default) for single-card Qwen4 session-cache snapshots. Re-checked before each new host snapshot on both discrete and unified-memory GPUs as `min(configured, (MemAvailable + owned) / 2, MemAvailable + owned - clamp(MemTotal / 16, 2 GiB, 8 GiB))`, evicting unpinned LRU host snapshots when free RAM drops (fails closed when `MemAvailable` is unreadable). While VRAM fits the device budget (`memory.session_cache_bytes`) and safety headroom, snapshots stay in VRAM; when VRAM hits the memory guard or device budget, pool and resident captures spill into pinned host RAM up to the dynamic cap instead of skipping. Ignored on slow-link S1 loads (which keep their profile budget). `0` = off (device-only). Env: `HIPFIRE_SESSION_CACHE_HOST_BYTES` ([`env-vars.md`](env-vars.md)). |
| `memory.session_cache_disk_bytes` | `0` | int 0–64 TiB; byte budget of the session cache's disk tier (one budget for the whole `memory.session_cache_dir`, every model and build). Snapshots evicted from memory, and every snapshot at model unload, are written there and restored on demand, surviving daemon restarts of the same build; LRU over leaves, other builds' files evicted first. With Qwen4 standalone snapshots on non-slow-link loads, disk-tier files are roughly 2x larger than chained deltas (e.g., ~9.6 GB vs ~4.7 GB on a long-context run). `0` = off. Env: `HIPFIRE_SESSION_CACHE_DISK_BYTES` ([`env-vars.md`](env-vars.md)). |
| `memory.session_cache_dir` | `""` | Directory of the session cache's disk tier; empty = `$HIPFIRE_HOME/session-cache`. One process uses it at a time (a second one runs without the disk tier). Env: `HIPFIRE_SESSION_CACHE_DIR`. |
| `memory.ple_hot_store_bytes` | `0` | `auto` or int 0–1 TiB; prewarm budget of the Qwen4 PLE hot-row store. The most frequently used rows of the per-layer-embedding table, ranked by the `<model>.plehot` sidecar (`hipfire-quantize ple-hot-rank`), are copied verbatim from the model file into the `<model>.plehotrows` hot-row pack (`hipfire-quantize ple-hot-pack`), grouped by rank. Rows the pack holds are read from it through the page cache and decoded by the same row decoder, so output is byte-identical to the model-file path. After load the first N bytes of the pack are read into the page cache (hottest tier first, then tier 0 once more so its pages are promoted to the active list) while no request is in flight (paused for each whole request, resumed 5 s after the last): `auto` = `MemAvailable` minus the CMA region minus 4 GiB at ready, an explicit N is that many bytes, both capped at the pack. The pack is clean page cache: the kernel drops it under memory pressure instead of swapping. Off by default (`0`); unified-memory GPUs only. Env: `HIPFIRE_PLE_HOT_STORE_BYTES`, paths `HIPFIRE_PLE_HOT_RANK_FILE` / `HIPFIRE_PLE_HOT_PACK_FILE` ([`env-vars.md`](env-vars.md)). |
| `memory.ple_format` | `auto` | `auto` \| `q4` \| `q8`; which PLE row table a Flash-Next (Qwen4) load reads. `q8` = the exact Q8F16 rows (the `<model>.ple-q8` sidecar of a split base, which is the stock MQ4 XTS layout, or the rows embedded in a grandfathered monolithic MQ4 XTS install); `q4` = the 4-bit Lloyd-Max rows `<model>.ple-q4`, decode equal to the tested q4 table, a load never derives it: a missing file is refused naming both searched locations (the model path as given, then its canonical symlink target), `hipfire pull <tag> --ple q4` and `hipfire ple derive --format q4 <model>` (derives it from the local Q8 rows, about 1 minute, progress on stderr). `auto` = q4 on gfx1151 (unified-memory Strix Halo), q8 elsewhere; `auto` never derives or downloads and falls back to the other available format with a note. An explicit `q8` on a split base needs `<model>.ple-q8` (`hipfire pull <tag> --ple q8`; `serve` downloads it on demand for registry models). See [Qwen4 PLE row tables](#qwen4-ple-row-tables). Env: `HIPFIRE_PLE_FORMAT` ([`env-vars.md`](env-vars.md)). |
| `memory.ple_prewarm_bytes` | `auto` | `auto` or int 0–1 TiB; page-cache prewarm of the q4 PLE table, paused for the whole of every request (resumes 5 s after the last one) `<model>.ple-q4` after the model is ready (a rank-ordered table: hottest tier first, then tier 0 again, the hot-row store's prewarm; a row-ordered one: sequentially). `auto` is derived from the host RAM left once the model is loaded: the base budget is `MemAvailable` − CMA region − 8 GiB, sampled once after the pinned experts and the rest of the model are loaded (so the weights are already subtracted and the reserve is never charged twice). On a unified-memory GPU and on a discrete GPU whose experts are all resident in VRAM, `auto` = min(15 GiB, that budget) (the hottest rows, where the value per GB of warm rows is highest). Only on a discrete GPU with host-placed experts (pinned or host-mapped expert tensors) is `auto` uncapped, so a host with more free RAM keeps more of the table warm, hottest rows first. Every `auto` budget is capped at the table's data bytes; an unreadable `MemAvailable` resolves `auto` to 0 (off). `0` = off (kill switch); an explicit N is that many bytes, is never capped at 15 GiB or otherwise rewritten, and overrides the RAM derivation (the table still caps it). The pages are clean, reclaimable page cache: dropped, never swapped, under memory pressure, and not charged in admission. See [Qwen4 PLE row tables](#qwen4-ple-row-tables). Env: `HIPFIRE_PLE_PREWARM_BYTES` ([`env-vars.md`](env-vars.md)). |
| `memory.ple_load_fill_bytes` | `auto` | `auto` or int 0–1 TiB; bytes of a rank-ordered q4 PLE table `<model>.ple-q4` read into the page cache **while the model loads**, hottest rows first, at most 0.2 GB/s so the weight upload keeps the drive. The upload streams the model file through the same cache and evicts the oldest pages first, so the fill re-reads evicted pages of its prefix (found with `mincore`), hottest first, until ready. Ready never waits for it; the resident prefix serves the first request, and the prewarm after ready (`memory.ple_prewarm_bytes`) continues at its end. `auto` = 14 GiB on every GPU (the smallest prefix whose modelled prose and agentic 8K prefill is within 1% of the 15 GiB prewarm's); any value is capped at the table, at an explicit `memory.ple_prewarm_bytes`, and at the host RAM available at load start (`MemAvailable` minus the CMA region, plus TTM's page pool) minus the weights the load puts in host RAM minus 8 GiB. `0` = off. Clean, reclaimable page cache, not charged in admission. Env: `HIPFIRE_PLE_LOAD_FILL_BYTES` ([`env-vars.md`](env-vars.md)). |
| `memory.state_quant` | `auto` | `auto` \| `q8` \| `int8` \| `q8_ef` \| `fp32` \| `f32` \| `q4` \| `int4`. GDN/DeltaNet recurrent-state storage; `auto` per-model/arch default (Qwen3.8-Flash-Next: F32 on exact gfx1151, Q8 elsewhere; Qwen3.5: Q8) and never `q8_ef`. Explicit values honored or refused, never rewritten; q4/int4 Qwen3.5-only; `q8_ef` (explicit opt-in) Qwen3.8-Flash-Next-only: Q8 plus a live f16 error-feedback residual zeroed on rollback/restore, own `q8_ef-reset` cache scope, restored/rolled-back continuation differs from uninterrupted EF, MTP == AR not guaranteed, sampled requests use AR until the sampled-MTP law is verified, refused with `HIPFIRE_QWEN4_GDN_Q8_INLINE=1`. Kill switch: `hipfire config set state_quant q8` or `HIPFIRE_STATE_QUANT=q8`. Env: `HIPFIRE_STATE_QUANT` ([`env-vars.md`](env-vars.md)). See [KV cache](#kv-cache) for the Qwen4 format, numerical and memory-owner semantics. |

Qwen AR, MTP and DFlash multi-turn reuse store each completed assistant turn as the
**verbatim generated token span** (whole envelope: full body tokens, plus
producer reasoning text when the turn thought). A `length` terminal with a complete
call-less body (open-think length included) is stored the same way, under the same
content/tool fingerprint and producer reasoning; the template's per-turn `im_end`
framing is kept and no synthetic think close is inserted. Truncated or malformed
tool output, suppressed hidden completed calls (they cannot be described in the
echo key), stop-sequence, abort and fail-closed terminals are never stored. On the next turn, Jinja history
replay splices that span through the model's trained template framing so the
LCP prefix matches the prior bake. Unedited rich `reasoning_content` history
hits; edited or mismatched history falls back to a plain retokenized render
(cold or checkpoint path) instead of replaying stale tokens.

Tool argument replay restores original producer argument ordering, not lexical sorting, on the last
echoed Qwen4 or dense Qwen assistant tool turn in the active committed conversation. Typed
values and byte-identical echoes are unchanged. A repaired render is accepted
only if it strictly extends every committed token; otherwise the original safe
miss remains. This does not enable retired-MTP continuation or cross-session reuse.

Multi-turn DFlash and the prefix cache: when a DFlash turn ends on EOS (or the
think cap) mid-window, **RepairForTerminal** restores the pre-window recurrent
state and replays only the consumed prefix so the prompt/prefix cache stays
warm. The next turn prefills only the new suffix instead of a full cold
prefill (the previous fail-closed path reset and invalidated the cache).

### Qwen4 PLE row tables

The Flash-Next (Qwen4) per-layer-embedding (PLE) n-gram table is 128 shard
tensors of `[2,500,012, 160]` Q8F16 rows (54.4 GB). A load can read it from
two interchangeable row files, chosen by `memory.ple_format`:

- **`<model>.ple-q8`** — the exact Q8F16 rows.
- **`<model>.ple-q4`** — 4-bit Lloyd-Max rows (28.8 GB) derived from the Q8
  rows. Each 32-weight block is an f16 scale plus 16 bytes of 4-bit labels;
  the decoded row equals the tested q4 table bit for bit.

`memory.ple_format` (env `HIPFIRE_PLE_FORMAT`):

- `auto` (default) — q4 on gfx1151 (the unified-memory Strix Halo), q8
  elsewhere. `auto` never derives and never downloads at load: when the
  preferred file is absent it uses the other available format and prints a
  note on stderr naming how to get the preferred one. The on-demand download
  of a missing sidecar resolves `auto` with the arch of the card the load
  targets (`hardware.devices`, else `ROCR_VISIBLE_DEVICES`, else ROCr agent
  order; the first detected GPU when the CLI cannot tell), while
  `hipfire pull --ple auto` fetches the union of every detected GPU arch's
  default, so a gfx1100 + gfx1151 host gets both q4 and q8 (q4 only when a
  verified grandfathered monolithic already embeds the q8 rows).
- `q4` — always 4-bit rows. A load never derives `<model>.ple-q4`: when it is
  missing the load is refused with both searched locations and the remedies
  `hipfire pull <tag> --ple q4` or `hipfire ple derive --format q4 <model>`
  (derives it from the local Q8 rows, about 1 minute, progress on stderr).
- `q8` — always exact rows (the kill switch for the q4 default on gfx1151). A split base needs `<model>.ple-q8`
  (`hipfire pull <tag> --ple q8`; `hipfire serve` downloads it on demand for
  registry models); a missing file is refused with that hint, never
  substituted.

**Sidecar lookup.** For every `<model>.ple-*` file the loader probes the model
path exactly as you selected it first, then the canonical target when that path
is a symlink (`<target>.ple-*`). A models directory that symlinks to an artifact
stored elsewhere therefore finds the sidecars published beside the link, or
beside the real file. A missing file is refused naming both locations searched.

The previous stock `qwen3.8:flash-next-mq4-xts` artifact, a monolithic file
(a grandfathered install; the stock MQ4 tags now name the split base
`qwen3.8-flash-next-base.mq4-xts`), keeps its PLE rows embedded: with `q8` (or
`auto` off gfx1151) the embedded Q8 rows are read exactly as before; `q4` adds
`<model>.ple-q4` next to it, which `hipfire pull` links from the shared q4 file.

**Split layout.** `hipfire ple split <model>` rewrites a monolithic model as
`<model-stem>-base.<ext>` (everything except the 128 PLE shards, about
70.9 GB, with a `hipfire_ple_rows` marker in its metadata) plus
`<model-stem>-base.<ext>.ple-q8` (the exact Q8 rows), e.g.
`qwen3.8-flash-next.mq4-xts` becomes `qwen3.8-flash-next-base.mq4-xts` and
`qwen3.8-flash-next-base.mq4-xts.ple-q8`. A sidecar is bound to its base
file: its header records the sha256 of the base's file header and tensor
index (the bytes before the data section) and the base's file size, and a
load refuses a sidecar whose binding does not match the base it sits next
to (delete it and re-derive, or re-pull). A `.ple-q4` derived from a base
is bound to that base the same way. A split base cannot load without the
sidecar for the selected format.

**MQ3 XTS split tier (`qwen3.8:flash-next-mq3-xts`).** This tier is a split
base (`qwen3.8-flash-next-base.mq3-xts`) that carries no PLE rows. Its row
tables come from sidecars chosen by the same `--ple q4|q8|auto` pick as every
split entry, with no tier-specific default. A plain `hipfire pull` (`--ple
auto`) follows `memory.ple_format`, whose own `auto` is q4 on gfx1151 and q8
elsewhere, so on other architectures a plain pull selects q8. To get the q4
rows on any architecture, pull them explicitly:
`hipfire pull qwen3.8:flash-next-mq3-xts --ple q4`. The exact Q8 rows are an
explicit opt-in the same way: `--ple q8` fetches `.ple-q8` and nothing else.

At load, `memory.ple_format = q8` (or `HIPFIRE_PLE_FORMAT=q8`) requires the
`.ple-q8` sidecar and refuses to load without it; it is never substituted
with q4. `auto` takes the architecture's preferred format if that file is
present and the other one if it is absent (it never downloads), so after a
q8-only pull `auto` loads the q8 rows.

To go back to q4 once a `.ple-q8` file is on disk, set
`memory.ple_format = q4` or `HIPFIRE_PLE_FORMAT=q4`, with the `.ple-q4`
sidecar present. Pulling with `--ple q4` does not remove the q8 sidecar and
does not change which format a later load selects, so with both files present
`auto` still follows the architecture's preference (q8 off gfx1151), not the
pull. Shared row files: the split bases of the Flash-Next family share one
published pair of row files in `hipfire-models/qwen3.8-flash-next`,
`qwen3.8-flash-next.ple-q4` (29,120,146,432 B) and
`qwen3.8-flash-next.ple-q8` (54,400,269,312 B). A split registry entry names
its row files in the `ple` map (`"ple": {"q4": {...}, "q8": {...}}`, keyed by
format token; this replaces the fixed `ple_q4` / `ple_q8` fields, and an
unknown key such as a future `q2` parses and is ignored by a client that
cannot load it) and may name these shared file names. The CLI then downloads
each shared file once and gives
every base a hardlink alias at that base's `<base>.ple-q4` / `<base>.ple-q8`
path, which is what the loader reads. A split base binds a sidecar by the base
marker's row geometry and the SHA-256 of the q8 source rows, not by the base's
file size and header/index hash, so a base with the same marker geometry and
q8 source rows can use the same shared file; a mismatch is refused. This
applies to split bases only: a monolithic model (a grandfathered MQ4 XTS install
included) keeps the file-size plus header/index binding described above and gets
no shared-file slot; the shared q4 that `hipfire pull` links beside such an
install as `<monolithic file>.ple-q4` binds the monolith natively. The MQ3 XTS
base file itself is not
published yet, pending its release gates. With the q4 rows the MQ3 XTS download
is about 88.37 GB (base plus `.ple-q4`), with the q8 rows about 113.65 GB; the
q4 rows are about 25.28 GB smaller on disk and in the download. The PLE rows are
read from the external file, not held in VRAM, so this is not a VRAM reduction.
No GPU gate result is claimed here.

Qwen4-35B-A3B has its own PLE geometry (128 shards of 1,250,028 rows x 128
values: 136-byte Q8 rows, 72-byte Q4LM rows) and `memory.ple_format = auto` is
always its embedded q8 rows, on every architecture; a `<model>.ple-q4` beside
the file is not picked by `auto`. The q4 rows are an explicit opt-in: create
them with `hipfire ple derive --format q4 <model>` and set
`memory.ple_format = q4`. q4 is opt-in and not recommended by default. It
halves the row table (11.52 GB instead of 21.76 GB) and leaves decode and
2048-token prefill speed unchanged, but costs quality on the MQ6 LAB file
(prompt KLD against the BF16 reference). On the discrete-GPU measurement it is
0.0524 on code24 (+9.8%) and 0.0875 on WT2 (+3.7%), over the 0.0870 WT2 cap, so
it is not recommended there, and its only saving on a discrete GPU is disk
(process RSS and the host page cache are the same for q8 and q4). On the
unified-memory measurement it is +2.4%
on code24 and +5.4% on WT2, inside the caps, and saves about 10 GB of unified
memory. The hot store, the prewarm and rank-order tables stay Flash-Next-only
(`memory.ple_hot_store_bytes` must stay 0 for the 35B).

`memory.ple_hot_store_bytes` (above) also applies to the sidecars: the
hot-row pack is cut from, and verified against, the rows file in use.
With the q4 sidecar and no hot-row pack attached, the sidecar's data is
read into the page cache after the model is ready, while no request runs
(a rank-ordered table hottest tier first); `memory.ple_prewarm_bytes` (env
`HIPFIRE_PLE_PREWARM_BYTES`) sets the budget: `auto` (default) is derived from
`MemAvailable` minus the CMA region minus 8 GiB, sampled once after the model
(pinned experts included) is loaded, capped at the sidecar's data bytes. On a
unified-memory GPU and on a discrete GPU with every expert resident in VRAM it
is additionally capped at 15 GiB (the smaller of the two); only a discrete GPU
with host-placed experts takes the uncapped figure. An unreadable
`MemAvailable` gives 0 (off). `0` = off, an integer = that many bytes (an
explicit override of the RAM derivation, never capped at 15 GiB, still capped
at the table). A rank-ordered table's
hottest prefix is already read during the load, throttled, by
`memory.ple_load_fill_bytes` (env `HIPFIRE_PLE_LOAD_FILL_BYTES`, `auto` =
14 GiB, `0` = off), so the first request after ready finds those rows
warm; the prewarm continues after it. The pages are ordinary clean page
cache, dropped (never swapped) under memory pressure and not charged in
admission.

**Prewarm yields to whole requests.** Every Qwen4 request, on any route
(ordinary and speculative generate, `serve`, `bench`, and every
continuous-batch lane), holds the PLE row store busy from admission to its
terminal event and releases it on every exit, cancellation and error
included. At each chunk boundary, both prewarm workers pause while any
request is in flight, host-expert compute gaps between PLE fetches included.
An already-started buffered read (at most 8 MiB) may drain; there is no
explicit request wait or I/O cancellation. The prewarm resumes 5 s after the
last request ended, from where it stopped. There is no setting for this.

**`auto` format policy is unchanged.** `memory.ple_format = auto` stays q4 on
gfx1151 and q8 elsewhere, and a split base already uses the `.ple-q4` sidecar
when it is the only one present (a load never derives it automatically). The
q8 default on other architectures, and the q8 monolith, are kept on purpose:
q4 is lossy, and the current q4 evidence is a gfx1151 WT2 point estimate (KLD
0.104865 q4 vs 0.103252 q8), not a paired confidence interval on the XTX
(`gfx1100`, code24). Moving that default would ship an unqualified
quantization change, and the xtx-rootcause findings show no PLE-format
performance bottleneck that would justify it.

### Qwen4 trunk overlay sidecar

`<model>.trunk-overlay` (for the stock XTS split base,
`qwen3.8-flash-next-base.mq4-xts.trunk-overlay`, ~305 MB) holds pre-encoded QT44
tensors that replace the base's MQ6 `linear_attn.in_proj_{z,a,b}` matrices at
load and arm the trunk A4 route default its manifest names
(`gfx1151-zab-v1`: the GDN Z, alpha and beta projections on exact gfx1151). It
is an HFQM container whose metadata records the base it was built for, and a
load binds it before using it: same architecture id, same base file size, same
sha256 over the base's header and tensor index (the bytes before the data
section), and every listed tensor present in the base with the recorded
quant type, size and shape. Each payload's sha256 is verified when it is read
for upload. A sidecar that fails any check, names an unknown default, is not
for a Flash-Next profile, or sits next to a base that already carries a trunk
default marker is refused with one `REFUSED` line on stderr and the base
weights run; an absent sidecar logs nothing. Like the PLE sidecars, it is looked
up next to the model file `hipfire serve`/`run` resolve (symlinks followed), so
a symlinked model needs its sidecar beside the link target.

Env `HIPFIRE_QWEN4_TRUNK_OVERLAY` selects the policy: `auto` (default; also
unset) applies the sidecar only on the architecture of its default (gfx1151),
`0` never applies it (kill switch: stock base weights, one log line), `1`
applies it on any architecture (the A4 route still arms by default only on
its exact architecture; elsewhere set `HIPFIRE_QWEN4_TRUNK_IU4`). Any other
value fails the load. `HIPFIRE_QWEN4_TRUNK_IU4=0` keeps the overlay weights
and disables the A4 route. `hipfire-quantize trunk-overlay` builds the file
from a directory of QT44 payloads (`--base`, `--qt44-payload-dir`, `--suffix`
(repeatable), `--trunk-iu4-default`, `--output`).

A sidecar may instead carry Q8F16 (QT3, `--format qt3`: the engine's `Q8_0`
rows, 34 bytes per 32 weights, no FWHT rotation, `K % 32 == 0`) payloads that
replace MQ6 trunk tensors. The loader admits exactly the 241 MQ6 trunk tensors
of the shipped mq4-xts (`lm_head.weight`; per QSA layer the `self_attn`
q/k/v/o and indexer `index_qk` projections; per GDN layer
`linear_attn.in_proj_{qkv,z,a,b}` and `out_proj`) and refuses the whole sidecar,
naming the first offending tensor, for anything else: the MTP head, routed
experts, and every tensor the artifact keeps source-exact (router, shared
expert, hyper-connection, conv, norms, PLE, embedding), because a Q8F16 copy
of those would lower accuracy. A replaced tensor is an owned allocation, so the
overlay adds `payload - replaced` resident bytes on top of what placement
budgeted (`net_extra_bytes`: +173.6 MB for the 60 QSA tensors, +938.8 MB, 0.874
GiB, for all 241, per replicated card). The marker `gfx1201-q8f16-v1` selects no
IU4 route and applies under `auto` on exact gfx1201 only (`1` applies it
elsewhere; the C8 lane stages stay per lane wherever the arch has no row-twin
proof for their Q8_0 route). A pipeline-parallel load refuses any overlay.
`scripts/archive/q8_overlay_writer.py encode --tier attn|gdn_in|gdn_out|head|full`
writes the payloads from BF16 safetensors.

### Qwen4 expert hotset sidecar

`<model>.expert-hotset` (JSON, `kind` `hipfire.qwen4.expert_hotset`, version
1) is the decode-ranked per-expert VRAM placement of a Qwen4 aggregate-MQ4
base. On an exact gfx1201 discrete card it replaces whole-layer expert
placement by keeping the highest-ranked experts of every trunk layer in VRAM
and the rest in pinned host RAM. It is bound to its base by two required
fields, `base_size` (`u64`, the base file's length in bytes) and
`base_index_sha256` (lowercase hex sha256 of the base's HFQ header and
index); there is no whole-artifact hash. Like the trunk overlay it is looked
up next to the model file `hipfire serve`/`run` resolve.

Env `HIPFIRE_QWEN4_EXPERT_HOTSET` (`developer.qwen4_expert_hotset`) selects
the policy: unset (default) applies `<model>.expert-hotset` when it exists
(exact gfx1201 only), `0` never applies it (kill switch: whole-layer
placement), an absolute path names the sidecar explicitly and applies on any
architecture, and a relative or empty value is a policy error.
A sidecar that does not apply (absent, unreadable or malformed, bound to a
different base, dimensions that do not match the model, the unset default on
an architecture other than gfx1201,
unified memory, expert parallelism, or an explicit
`HIPFIRE_QWEN4_EXPERT_VRAM_LAYERS`) keeps whole-layer placement and never
fails the load. The expert byte budget is derived at load, never read from the
file: free VRAM less the non-expert weights, the `auto` reserve, the frozen
expert tables and a 512 MiB margin.

---

## Shared-weight host (developer, Linux, default off)

Two hipfire processes — typically two different builds with different
kernels — can decode at the same time on one card from **one** imported copy
of a model's weights. A separate process, `hipfire-weight-host`, loads the
weights once with the ordinary loader, turns every final weight owner into a
read-only, exportable VMM allocation, and leases the allocation file
descriptors to tenant daemons over a private Unix socket. Each tenant maps
them read-only and keeps its own KV, DeltaNet state, scratch, graphs and
kernels. Implementation: `crates/hipfire-daemon/src/bin/hipfire-weight-host.rs`
(host) and `weight_host_tenant.rs` (tenant); the validation route is in
[`VALIDATION.md`](VALIDATION.md) ("Shared-weight host import").

There are no TOML keys. The switches are bootstrap environment variables,
read before the process config exists because they select the GPU claim:

| Variable | Values | Effect |
|---|---|---|
| `HIPFIRE_WEIGHT_HOST` | unset / `0` / `1` | `1` opts a daemon in: weights are imported, never loaded privately. Unset or `0` (the kill switch, which wins over any socket setting) is the incumbent private load and exclusive claim, unchanged. Any other value refuses to start. `0` also refuses to start `hipfire-weight-host`. |
| `HIPFIRE_WEIGHT_HOST_SOCKET` | absolute path | Required with `HIPFIRE_WEIGHT_HOST=1`: the host's socket. |
| `HIPFIRE_FABRIC_ADMISSION` | `<state json>#<entry id>` | Admission token exported by a developer GPU-admission wrapper (not shipped in this repository) for a correct-class job. Required by the host and every tenant; same-user trust for development, not security isolation. |

**Envelope (v1).** Linux, exact `gfx1201`, one visible card, a dense Qwen3.5
HFQ (arch 5), `tp = pp = 1`, text only. The load must send
`mtp_mode`, `dflash_mode` and `dspark_mode` as `"off"` (the CLI's
`speculation` selector `off` does) and no draft, drafter, prefill drafter,
head overlay or vision tower; the experimental slot engine is refused.
Anything else is refused before the prior model is torn down — there is no
private-load fallback while opted in. Retained replay is not part of v1: use
`HIPFIRE_REPLAY_BACKEND=hip` (with `HIPFIRE_GRAPH=0` or `1`).

**Running it.** Host and tenants each run as their own admitted job on the
same card, with the admission wrapper declaring each job's peak memory: the
host about the weight set plus the largest owner during conversion (≈17 GB for
the 27B), each tenant only its private state. Without such a wrapper there is
no way to obtain the admission token, so the shared claim is refused.

```
mkdir -m 0700 /path/wh
# host, under the admission wrapper (exports HIPFIRE_FABRIC_ADMISSION):
hipfire-weight-host --model /models/qwen3.8-27b.mq4-xts --socket /path/wh/host.sock
# each tenant, under the same wrapper, with its own build and HIPFIRE_KERNEL_CACHE:
HIPFIRE_WEIGHT_HOST=1 HIPFIRE_WEIGHT_HOST_SOCKET=/path/wh/host.sock \
  <driver of target/release/daemon>
```

`hipfire-weight-host` flags: `--model`, `--socket` (its directory must exist,
belong to you and be mode 0700), `--drain-timeout-secs` (default 600),
`--handshake-timeout-ms` (default 10000). It hashes the read-only source once
and writes `<socket>.source-cert` (mode 0444) beside the socket; tenants only
`fstat` the model file against it. It prints `WEIGHT_HOST_READY epoch=…
layout_sha256=… unique_bytes=…` when the socket is published, one
`WEIGHT_HOST_LEASE` line per lease transition, and `WEIGHT_HOST_CLOSED` after a
clean drain. A tenant prints `WEIGHT_HOST_IMPORT epoch=… layout_sha256=…
imported_bytes=… ack=ok` and, on every Qwen3.5 load, `QWEN35_LOAD_PHASES
route=<private|import> weights_ms=… kv_ms=… dn_ms=… scratch_ms=…`.

**Admission and locking.** Host and tenants take a *shared* `flock` on the
machine-wide `/run/lock/hipfire/gpu-<id>.lock` (the file exclusive daemons
lock), never write it, and write no `~/.hipfire/daemon-*.pid`. A shared claim
is accepted only when `HIPFIRE_FABRIC_ADMISSION` names a running correct-class
entry, the process is in that job's session, and the admission wrapper holds
that card's lock shared. The host also checks each tenant's token (by `SO_PEERCRED`
pid) and that it is for the same card. A tenant whose card, source digest,
loader ABI or layout recipe differs is rejected before any descriptor is sent.

**Identity.** The loader ABI digest is generated by
`crates/hipfire-arch-qwen35/build.rs` from the full source of the loader
closure (`hfq.rs`, `model_load.rs`, `weight_backend.rs`, `llama.rs`,
`weight_host.rs`, Qwen3.5 `config.rs`/`load.rs`/`weights.rs`/`shared_weights.rs`),
the `DType` enum and top-level constants of `rdna-compute/src/dispatch.rs`,
the `rustc -vV` output, target, opt-level and enabled features. Forward and
JIT kernel sources are not inputs, so two builds that differ only in kernels
share a generation; a change to any input refuses import until the host is
rebuilt from the same loader.

**Allocation layout.** One physical allocation per unique final owner (1,347
for the 27B). Each is `round_up(logical + 64 KiB, minimum granularity)` bytes,
with the bytes past the logical end zeroed before the allocation is sealed
read-only. The 64 KiB tail exists because forward GEMV/attention kernels read
a few bytes past a tensor (a phantom group header or a vector tail load, see
`HOST_TAIL_PAD_BYTES` in `rdna-compute/src/dispatch.rs`): a private
`hipMalloc` absorbs that in allocator slack, an exact-fit VMM mapping faults.
64 KiB is far beyond one group header and costs about 88 MB for the 27B.
Granularity is the runtime *minimum* (4 KiB on gfx1201, exercised by G0)
rather than the recommended 2 MiB: for 1,347 owners the per-owner rounding to
2 MiB adds 2.32 GB (2.89 GB with a 1 MiB tail) against 0.69 MB of rounding at
4 KiB (S3 owner census: 15,008,626,688 logical bytes, 15,097,597,952 physical).
Small-page mappings may cost TLB reach in weight-streaming decode; the G3
timing diagnostic compares import against private decode before that is
claimed either way.

**Lifecycle.** The host leases a generation identified by a random 128-bit
epoch. A tenant acknowledges an import only after mapping it, and sends
`Release` only after its unload freed the imported owners, dropped graphs and
reported clean VMM teardown; otherwise the lease closes unacknowledged and the
host keeps it charged until that tenant's process (pid and start time) is
gone. On SIGTERM/SIGINT/SIGHUP the host stops admission (unlinks the socket),
half-closes every lease, waits until every lease is released or its process
has exited, frees the generation and exits 0; past `--drain-timeout-secs` it
exits 3 and the generation stays occupied by the listed tenants (their own
mappings keep it alive). A tenant whose host went away unloads the imported
model before its next command and fails requests until reloaded against a live
host; there is no transparent rebind.

---

## Chat template overrides

| Key | Default | Validation |
|---|---|---|
| `chat_template` | `""` | empty or existing file path (`~/` expanded); existence + `isFile` only — no readability/access check |
| `default_chatml` | `true` | bool |

Lowered directly into the startup/load policy. `HIPFIRE_CHAT_TEMPLATE_FILE`
and `HIPFIRE_DEFAULT_CHATML` remain legacy one-shot aliases.

### Opt-in community Qwen template

The official Qwen chat template stays the default. The community
[froggeric Qwen chat template](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates)
(v22.5, Apache-2.0) can be used as an opt-in override. Download its `.jinja`
file, then pick one of:

- `hipfire config set prompt.chat_template <path>`
- `HIPFIRE_CHAT_TEMPLATE_FILE=<path>` in the environment
- `~/.hipfire/templates/<model-basename>.j2` for a single model (used when no
  configured path is set)

It changes the prompt, not the engine: default reasoning effort is medium,
reasoning history is preserved by default, `<|think_on|>` / `<|think_off|>`
toggle thinking per message, and the tool prompt carries extra guidance.

Overriding the template changes prompt tokens. That can move speculative-decode
acceptance and task scores, so re-measure before comparing against numbers taken
with the official template.

---

## Additional schema keys

Remaining typed keys that are not covered by a section above. Defaults and
ranges are the schema's; every key also appears in the generated
[lifecycle table](#lifecycle-status) with its legacy spelling and env alias.

| Key | Default | Values / notes |
|---|---|---|
| `memory.gpu_layer_budget` | `null` | `null`, `-1` (`auto`) or int 0–65536. Resident-layer budget for partial GPU offload: `N` keeps the **last N layers on the GPU** and spills the rest to system RAM (3 on a 64-layer model spills 61); unset keeps every layer on the GPU; `-1` defers placement to the engine, which currently keeps every layer on the GPU. Env `HIPFIRE_GPU_LAYER_BUDGET`. |
| `memory.offload_exec` | unset (`"pcie"`, except the measured Flash-Next D2 default) | `pcie` \| `cpu` \| `passback`. Which engine executes the ops that read a spilled layer's weights: GPU kernels over the link (`pcie`) or the CPU. Never changes placement; the KV cache stays in VRAM. On Qwen3.5-family spills `cpu` runs the spilled GEMVs and routed-expert FFNs on the host; on Flash-Next (qwen4) it applies only to host-placed routed experts, for decode and `<=4`-row verify (wide prefill stays PCIe), not bit-identical. Unset keeps `pcie` except for the per-load Flash-Next D2 default (hot-set tier layers with host experts, CPU engine measured strictly faster than the host link; see the D2 measured default bullet above); an explicit value, `pcie` included, always wins. Env `HIPFIRE_OFFLOAD_EXEC`. |
| `model.deepseek4_experts_per_token` | `null` | `null` or int 1–6; DeepSeek V4 routed experts per token (`null` keeps the checkpoint default). |
| `hardware.deepseek4_compute_placement` | `"single"` | `single` or `dense-expert-split(dense=<selector>,experts=<selector>)` with two distinct device selectors. |
| `serve.vmm_batch` | `false` | bool; route eligible concurrent requests through the VMM continuous-batching executor (per-request VMM KV, one resident target). Off keeps the VMM singleton route. Env `HIPFIRE_SERVE_VMM_BATCH`. |
| `serve.continuous_batch_size` | `1` | int 1–256; number of eligible concurrent batch lanes (`1` = sequential), subject to memory admission. The runtime batch width is dynamic: it follows the lanes in flight and is not fixed at this value, and the 128-row/63-token chunk sizes are not lane limits. Env `HIPFIRE_CONTINUOUS_BATCH_SIZE`; the `serve --continuous-batch-size` flag takes the same range. Flash-Next (qwen4 fn-lanes) stores hold at most 64 lanes: `--continuous-batch-size 65..256` is accepted by the schema but the load logs `[daemon] qwen4 lanes refused: lanes=N outside the lane store capacity 1..=64 — fallback to sequential`. On gfx942 the stock-FP8 artifact serves 32 and 64 lanes (lane store ~259 MiB per lane at `max_seq` 16384, ~16.6 GB at 64 [MEAS, 2,069 MiB for 8]); the load line reads `qwen4 fn-lanes staged: topology=single lanes=64 row_budget=...`; a store larger than free device memory is refused with `lane store needs <N> MiB, <M> MiB free`. |
| `serve.batch_spec` | `true` | bool; cross-request speculative verify rows on the VMM batch route (`false` disables batched speculation only). |
| `serve.batch_nonexact` | `false` | bool; permit explicitly labeled non-bit-exact batched arithmetic on the VMM batch route. |
| `serve.batch_exact` | `off` | `off` \| `greedy` \| `seeded`. Legacy Qwen3.5 VMM ignores this setting: only its exact route reports both exactness flags true. `off` permits drift. `greedy` preserves singleton tokens for `temperature <= 0`. `seeded` also preserves them for sampled requests with a client `seed`. Unseeded samples have no deterministic reference. Qwen4 sends explicitly seeded samples to the singleton route in `seeded` mode. This costs concurrency. The earlier gfx1201 EP2 lane path matched only 6 of 8 sampled replies at C8, even with host draws. Both exact modes keep Flash-Next prompts of 9..=64 tokens out of the joint EP wave. At `off`, Gemma 4 can share EAGLE verification and AR decode. AR uses separate steps if prefill has one row, capacity is outside 2..=64 lanes, or attention exceeds LDS. A pair shares only in slots 0 and 1. The load ack reports `continuous_batch_exact` for all deterministic classes the lanes admit and `continuous_batch_exact_greedy` for greedy alone. Flash-Next reports both `false` at `off` because lane prefill can drift. Maple-Preview decodes greedy, so both exact modes treat every Maple row as exact: on gfx1151 with a Q8_0 LM head the load stages at most 8 lanes (also when more are requested), and each lane step shares one row-exact forward; on any other arch or head an exact mode stages no lanes and requests run sequentially. Qwen4-35B-A3B on one R9700 (gfx1201) with lanes staged (`serve.vmm_batch = true`, `serve.continuous_batch_size >= 2`): greedy lanes always give the AR singleton's tokens, also at `off` (the ack reports `continuous_batch_exact_greedy: true`), and with MTP on the lanes draft only while at most 2 requests decode together (AR rows from 3). The setting then decides only a lone greedy MTP request: at `greedy` or `seeded` it verifies on the same exact rows as the lanes, so it gives one text alone, in lanes, with AR and with MTP (lone MTP speed: math -14.6%, code -11.2%, prose -2.8%, json +8.0%); at `off` it keeps the faster grouped verify, and its text alone can differ from the AR text it gets in shared lanes. Qwen4-35B-A3B on Strix Halo (gfx1151) with lanes staged: greedy lanes likewise always give the AR singleton's tokens, also at `off` (ack `continuous_batch_exact_greedy: true`); a lone greedy MTP request there already gives the AR text, so the setting changes neither its text nor its speed. CLI: `--batch-exact` on `serve` / `run`. Override: `HIPFIRE_QWEN4_LANE_ROW_EXACT` (`1`/`on`/`true` = `seeded`, `0`/`false` = `off`). |
| `serve.batch_sampled` | `true` | Applies only with `serve.vmm_batch`. `false` keeps sampled requests on the singleton route. `true` admits them only in a compatible mode. Flash-Next requires neutral penalties and excludes explicit seeds when `serve.batch_exact = seeded`. AR lanes use the singleton AR sampler. MTP lanes verify sampled windows naively. With `HIPFIRE_QWEN4_EP_SAMPLED_WIDE_VERIFY=1` (default off), unseeded EP MTP requests can use wide verification. Their output can vary with batch composition. |
| `serve.ui` | `false` | bool; serve the embedded chat UI at `/ui` on the serve listener. |
| `serve.retry_enabled` | `false` | bool; server-owned single retry on typed transient daemon failures. |
| `serve.retry_backoff_ms` | `50` | int 0–60000; backoff before that retry. |
| `image.decode` | `"cpu"` | `cpu` \| `vcn` \| `auto` (VCN when probed, else CPU); VL image JPEG decode path. |
| `prefill.chunk_rows` | `512` | int 2–1048576; widened ordinary-prefill chunk ceiling in rows. The registered `512` is a schema fallback only: it is not exported to the process config, so it is not a global runtime default, and an unset value resolves per model. Architecture default 8192 on exact gfx1100/gfx1151/gfx1201, 512 elsewhere (the Qwen35 dense 27B widened route); per-device VRAM admission may pick a smaller rung. **Qwen3.5-class resident MoE (A3B/A10B/A17B):** the widened route used to admit only the dense 27B shape, so MoE kept the incumbent per-arch chunk (512 on exact gfx1100, 384 or 512 under the full FP8 path on exact gfx1201, 256 elsewhere). Those are the dense MQ4V2 gate-up sweet spots measured on those cards and 512 matches the dense 512-row commit seam; they are not a measured MoE optimum. Unset, a resident MoE now defaults to one 4096-row chunk (never an intermediate 1024/2048 rung) only when the model is fully resident on one device, every layer passes batched-prefill producer admission, the routed and shared experts are uniform MQ4G256 or MQ4G256V2, the DeltaNet state is Q8 with its EF owners, and the device has the WMMA grouped producer, and only when the projected full prefill scratch (grouped MoE scratch plus the DeltaNet `dn_z_fold_batch`/`dn_normed_batch` buffers the legacy projection omits, the projection prelude, and the existing 1 GiB transient/driver headroom over requested tensor payload) fits the actual free VRAM; otherwise the incumbent chunk applies. This is a default-admission change onto the existing explicit `HIPFIRE_PREFILL_MAX_BATCH=4096` path (the j1405 reference set both `HIPFIRE_PREFILL_MAX_BATCH=4096` and `HIPFIRE_PREFILL_CHUNK_ROWS=4096`; `prefill.chunk_rows` alone never raised the legacy MoE ceiling); no MoE kernel or commit code changed, and the receipt's generic `commit_stride=512` does not prove the MoE kernels commit per 512 rows (the dense 512-row commit is unchanged). Explicit values keep precedence: `HIPFIRE_PREFILL_MAX_BATCH` wins and leaves the incumbent; a `prefill.chunk_rows` below 4096 opts the MoE out; 4096 or more requests the single 4096 rung. The log line `prefill_chunk: requested=R admitted=A commit_stride=S` records the decision. 8192 was measured and rejected as the MoE default: it lost four same-hold comparisons to 4096 (-0.03% to -1.80%, 3 samples per shape) and raised peak VRAM by about 2.1 GiB. Offloaded, TP, EP, dense and Qwen4 loads are unaffected. Qwen4 rounds it down to 256 rows. Qwen4 sizes the auto expert placement reserve (and so how many expert layers stay in VRAM) from this same chunk: the explicit value, else 8192 on exact gfx1151, 4096 on exact gfx1201, and 1536 elsewhere. Exact gfx1100 on a measured narrow discrete host link (< 16 GB/s, probed once at load before placement is sized; see `developer.qwen4_expert_stage`) defaults to 8192 rows, so its placement is sized for the 8192-row reserve and cedes resident expert layers for the wider chunk, unless a smaller admission rung (4096, then 2048 rows; for the Qwen4-35B-A3B, which has no sealed slow-link route, also 1536 and 1024 rows) keeps every expert layer resident: an unset load then takes the largest such rung as its chunk (logged as `qwen4 residency-first placement`) and does not select the slow-link prefill; when no rung keeps every layer the Qwen4-35B-A3B takes the rung that keeps the most, because an expert layer left in host RAM is read in place at about 0.2-0.4 ms per prompt row, which costs more than any chunk shrink; gfx1100 on a fast, unmeasured or unified-memory link keeps 1536, and no other arch probes. An explicit value is authoritative for placement and never probes: `HIPFIRE_PREFILL_CHUNK_ROWS=1536` opts out of the narrow-link default, and `=8192` charges the 8192-row reserve on any link (one gfx1100 XTX hold, single run, measured pp8192 931.7 vs 90.1 tok/s = 10.3x, but tg64 5.09 vs 5.71 tok/s = -11% and pp512 62.0 vs 72.2 tok/s = -14% against the 1536-row placement, with 5 instead of 10 resident layers). Env `HIPFIRE_PREFILL_CHUNK_ROWS`. |
| `attention.ck_runtime_lib` | `null` | `null` or path; optional exact-architecture CK runtime sidecar (load or capability failure keeps native attention). |
| `attention.ck_workspace_bytes` | `0` | int 0–17179869184; preallocated bytes for the optional CK staged attention path. |
| `experimental.graph.forward` | `"auto"` | `auto` \| bool; hipGraph forward capture (`auto` follows architecture policy). Env `HIPFIRE_GRAPH`. |
| `experimental.graph.ar` | `true` | bool; allow autoregressive forward graph capture when otherwise eligible. **Windows gfx1100 default is off (opt-in)**: AR graph replay silently produced wrong output there (token soup, #655), so an unset value resolves to `false` on Windows exact gfx1100 only; Linux gfx1100 and every other architecture keep `true`. An explicit `true`/`false` (config, `hipfire config set`, or env `HIPFIRE_AR_GRAPH`) always wins. Env `HIPFIRE_AR_GRAPH`. |
| `kernel.calib_force_bf16` | `false` | bool; keep native-BF16 calibration teachers in BF16 (calibration only). |
| `kernel.gemma4_q8_fused_prefill` | `false` | bool; fuse eligible Gemma 4 Q8 prefill projections on gfx1100. |
| `kernel.gemma4_ple_batched_prefill` | `false` | bool; batch the Gemma 4 E-series PLE model projection on gfx1100. |
| `kernel.gemma4_batched_embedding_prefill` | `"auto"` | `auto` \| bool; `auto` enables validated gfx1100/gfx1151/gfx1201. |
| `kernel.gemma4_ple_activation_fused_prefill` | `"auto"` | `auto` \| bool; `auto` enables validated gfx1100/gfx1151/gfx1201. |
| `memory.unsafe_wsl_vmm_kv` | `false` | bool. UNSAFE until certified: allow the VMM KV backend under WSL/ROCDXG, where WDDM VA growth may alias earlier KV pages. Off: automatic KV selects legacy and an explicit `kv_backend = "vmm"` is refused. |
| `replay.unsafe_wsl_redline` | `false` | bool. UNSAFE until certified: allow Redline PM4/retained replay under WSL/ROCDXG. Off: the retained default falls back to the HIP graph and an explicit `replay.backend = "redline"`/`"shadow"` is refused. |

On exact gfx1100 the widened ordinary prefill splits a chunk that is shorter
than the admitted `prefill.chunk_rows` ceiling but longer than 4096 rows at
the 4096 rung (a 5,909-token prompt runs 4096 + 1813 instead of one
5909-row chunk); full-ceiling chunks are unchanged.

The Qwen dense uniform `MQ4G256V2` Exact route also admits exact gfx1100
with Q8 VMM KV. On gfx1100 each target lane executes the complete singleton
layer program; target projections are not merged across requests. This first
route supports AR lanes only: cross-request DFlash/MTP verification is not
installed, while the existing singleton speculative path remains available.
gfx1201 retains its batched projection and speculative-lane routes.
Q8 recurrent state requires the default-on error feedback; with it disabled,
gfx1100 Exact serve staging keeps the existing singleton route because the
legacy stochastic state's singleton hipGraph is not byte-stable.

### Architecture-gated default-on kernel routes

All are process booleans that default to `true` and take effect only on the
architecture named (other architectures keep their prior route); opt out with
`false` or the `HIPFIRE_*` spelling set to `0` (see the lifecycle table for the
exact name). They are snapshotted at GPU initialization, so restart an existing
daemon after changing them.

| Scope | Keys |
|---|---|
| Exact gfx1201 | `kernel.gfx12_mq4v2_fp8_gateup`, `kernel.gfx12_mq4v2_fp8_resid`, `kernel.gfx12_mq4v2_fp8_qkvza`, `kernel.gfx12_mq4v2_fp8_qkv` (the four family flags), `kernel.gfx12_mq4v2_fp8_v2` (staged-tile v2; the four family flags remain prerequisites), `kernel.g12_a4c2`, `kernel.gfx12_fa2_prefill`, `kernel.attn_qresident` (exact H24/KV4/D256 native-fp8-KV shapes), `kernel.gfx12_fa_prep_fused`, `kernel.gfx12_fa_prep_fp8q` |
| Exact gfx1100 / gfx1151 / gfx1201 | `kernel.iu4_prefill`, `kernel.verify_attn` |
| Exact gfx1100 / gfx1151 | `kernel.gfx11_fa2_prefill` |
| Exact gfx1100 | `kernel.gfx11_iu4_shape` |

`kernel.gfx11_a4_candidates` (default `"2"`; `"1"`, `"2"`, `"4"` or `"8"`) sets
the number of activation-quantization candidates searched inside the fused
gfx1100/gfx1151/gfx1150 IU4 producers; `"8"` restores the full-grid search.

`kernel.gfx11_iu4_gridspec` (default `true`; opt out with `false` or
`HIPFIRE_GFX11_IU4_GRIDSPEC=0`) splits partial-N gfx11 IU4 GEMMs so full
interior tiles use the unchecked specialization and only the final tile uses
guarded loads and stores.

### Opt-in gfx11 8-bit activation prefill

`kernel.gfx11_a8_prefill` (default `false` on every architecture; opt in with
`true` or `HIPFIRE_GFX11_A8_PREFILL=1`, exact gfx1100/gfx1151 only) moves the
MQ4V2 prefill projections from IU4 W4A4 to W4A8: the fused producers emit int8
per-128 activations and an iu8-WMMA GEMM consumes them. It applies to
symmetric MQ4V2, eager prefill (no Redline recording or graph capture) with
batch >= 64 and K % 256 == 0, and takes precedence over IU4 there; everything
else stays on IU4. On Strix Halo (gfx1151, qwen3.8-27b) 8-bit activation
prefill gives about 43% lower KLD (WT2 0.0394 against 0.0695), and prompts
process about 1.5–1.6× slower (pp8192 604 against 974 tok/s, pp32000 521
against 777 tok/s). Enable it with `hipfire config set kernel.gfx11_a8_prefill true`
or `HIPFIRE_GFX11_A8_PREFILL=1`; with the key off, prefill is unchanged.

### Retained replay

Policy and certification: [`REDLINE.md`](REDLINE.md). `replay.backend`
(default `"auto"`; `auto` \| `hip` \| `redline` \| `shadow` \| `off`, env
`HIPFIRE_REPLAY_BACKEND`) selects the launch backend; the runtime default is
distinct from certification or admission. `replay.transport` (default `"auto"`;
`auto` \| `aql` \| `pm4` \| `pm4_ib` \| `ib`, env `HIPFIRE_REPLAY_TRANSPORT`)
selects the retained transport. `replay.pm4_gfx11_vmem_acquire` (default
`"auto"`, which selects gfx1151) and `replay.gfx1201_pm4_pacing` (default
`"auto"` = a 64-dword NOP after every dispatch; `off`/`0`; `nop:N`) are process
keys. The remaining retained-replay controls are developer diagnostics:

| Key | Default | Values |
|---|---|---|
| `diagnostic.replay.route_proof_log` | `false` | bool; one post-generate retained-route proof marker per request |
| `diagnostic.replay.manual_capture` | `false` | bool; arm recording manually instead of the model lifecycle |
| `diagnostic.replay.pool_debug` | `false` | bool; report the pool backing the retained indirect buffer |
| `diagnostic.replay.dispatch_profile` | `false` | bool; per-dispatch GPU clock write (changes the tape identity) |
| `diagnostic.replay.pm4_min_parallel_width` | `2` | int 2–1024 |
| `diagnostic.replay.pm4_min_parallel_workgroups` | `0` | int ≥ 0 |
| `diagnostic.replay.pm4_max_parallel_phases` | `null` | `null` (unlimited) or int ≥ 0 |
| `diagnostic.replay.pm4_native_phases` | `false` | bool |
| `diagnostic.replay.pm4_queues` | `"1"` | `"1"`, `"2"`, `"4"`, `"auto"` |
| `diagnostic.replay.pm4_register_policy` | `"static"` | `legacy` \| `static` \| `stateful` |
| `diagnostic.replay.pm4_kernarg_pool` | `"vram"` | `vram` \| `host` |
| `diagnostic.replay.pm4_wait_policy` | `"resource"` | `allowlist` \| `resource-audit` \| `resource` |
| `diagnostic.replay.pm4_acquire_policy` | `"required-only"` | `conservative`, `entry-only`, `required-only`, `without-repeat-interleave`, `without-fused-silu-rotate`, `without-mq-rotate`, `without-rope` |
| `diagnostic.replay.pm4_dynamic_grid` | `false` | bool |
| `diagnostic.replay.gfx1151_initiator` | `"legacy"` | `legacy` \| `order` \| `radv` |
| `diagnostic.replay.gfx1151_interleave` | `"inherit"` | `inherit`, `off`, `64`, `128`, `256`, `512` |
| `diagnostic.replay.gfx1151_resource_limits` | `"legacy"` | `legacy` \| `simd-always` \| `radv` |
| `diagnostic.replay.gfx1151_entry_acquire` | `"system"` | `system` \| `agent` \| `vmem` \| `none` |
| `diagnostic.compiler.no_device_compiler` | `false` | bool; treat the device compiler as absent so precompiled code objects are used verbatim |

---

## Decide calibration

Per-model temperatures for `POST /v1/systemone` answers (spec
`docs/specs/2026-09-28-jev-decide-design.md` §13). An answer's
probabilities are `softmax(label logits / T)`, with one `T` per question
type.

| Key | Default | Range | Scope |
|---|---|---|---|
| `decide.calibration.choice` | `1.0` | 0.05–20 | request (per-model overlay) |
| `decide.calibration.score` | `1.0` | 0.05–20 | request (per-model overlay) |
| `decide.calibration.noul` | `1.0` | 0.05–20 | request (per-model overlay) |

`1.0` is the raw readout. T > 1 makes answers less confident and T < 1 more
confident; the chosen option never changes. Set them per model, from a fit
(`scripts/jev_eval/calibrate.py fit`). This is the actual shipped fit for
`qwen3.5-4b.mq4` (`bench/jev/qwen3.5-4b/calibration.json`; all three question
types cleared the ship rule, spec §13.4):

```toml
[models."qwen3.5-4b.mq4".overrides.decide.calibration]
choice = 1.653
score = 1.48
noul = 1.363
```

or `hipfire config qwen3.5-4b.mq4 set decide.calibration.choice 1.653`. Serve
resolves them on every decide, so a change applies without a reload. They
are not in the Jev response body; a non-identity calibration shows in the
`x-hipfire-timing` header. A hipfire binary built before these keys existed
refuses a `models.toml` that contains them.

---

## Tuning presets

`hipfire config tuning` trades speed for answer quality in one step, per GPU.
A preset is a bundle of **global** `config.toml` writes (never `models.toml`);
nothing is written until you confirm.

```bash
hipfire config tuning                       # open the Settings TUI on the preset chooser
hipfire config tuning status [--json]       # which preset is applied, which keys it owns
hipfire config tuning show quality-first    # preview: lines, measured trade-offs, net change
hipfire config tuning show quality-first --arch gfx1201 --json
hipfire config tuning set quality-first     # preview, then [y/N]
hipfire config tuning set quality-first --skip flash-next-ple --yes
hipfire config tuning undo [--yes]          # single level
```

Presets: `balanced`, `quality-first` (alias `quality`), `low-power`. Line ids,
for `--skip`: `prompt-processing`, `flash-next-experts`, `flash-next-ple`,
`shorter-thinking`. `set` and `undo` print the preview and ask `[y/N]` on a
terminal. Without a terminal they need `--yes`; otherwise they print `error:
refusing to change config without confirmation; pass --yes`, exit 2 and write
nothing. `--arch` only previews another GPU's plan; `set --arch X` is refused
unless X is this machine's GPU (`install.json`). `--json` carries `lines[]`
(`id`, `keys`, `from`, `to`, `ticked`, `requirement`, `evidence`) and
`net_diff`.

| Line | gfx1151 (Strix Halo) | gfx1201 (R9700 / RX 9070) | gfx1100 (RX 7900) |
|---|---|---|---|
| **Quality-first** · Prompt processing (dense MQ4V2) | `kernel.gfx11_a8_prefill = true` (the opt-in W4A8 route; IU4 W4A4 stays the default) | `kernel.iu4_prefill = false` (native fp8) | `kernel.iu4_prefill = false` (A8 is not offered: no gfx1100 quality run) |
| **Quality-first** · Flash-Next experts | `developer.qwen4_moe_sym_iu4 = false` | `developer.qwen4_moe_sym_iu4 = false` | nothing |
| **Quality-first** · Flash-Next word table | `memory.ple_format = "q8"`, ticked only when every installed Flash-Next split base has its `.ple-q8` (or the shared `qwen3.8-flash-next.ple-q8`); a monolithic embeds the q8 rows | nothing (auto is already q8) | nothing |
| **Low-power** · Shorter thinking | `reasoning.effort = "low"` | same | same |
| **Low-power** · Prompt processing | nothing (IU4 W4A4, the fastest prompt math, is already the default) | nothing | nothing |
| **Balanced** | writes nothing; gives back the keys the applied preset still owns | same | same |

Any other GPU gets only arch-neutral lines and the note "no measured quality
switches for <arch> yet". The Prompt processing line is read from the same
choices as the Settings virtual row (`hipfire_config::effective::
quality_choices_for`). `kernel.gfx11_a8_prefill` is detected by schema
(`hipfire_config::field("kernel.gfx11_a8_prefill")`), never by version: were its
default ever turned on, Quality-first would write nothing for prompts on
gfx1151 and Low-power would write it `false`. Without the key, Quality-first
writes `kernel.iu4_prefill = false` instead. The
sym IU4 key is a typed boolean and is written as a TOML boolean. "Shorter
thinking" relies on a chat request without `reasoning_effort` forwarding the
global `reasoning.effort` to an effort-native model (pinned by a `hipfire-cli`
test).

Every line shows its measured trade-off from `hipfire_config::evidence` (for
example "43% closer (WT2 KLD 0.0695 -> 0.0394), prompts 1.6× slower, typing
unchanged"); an unmeasured number is said to be unmeasured. Not changed by any
preset: KV cache (fp8 vs exact within noise on Flash-Next), speculation
(designed lossless), and context, devices, offload and model choices.

**In the TUI.** `p` on the Settings tab (or bare `hipfire config tuning`,
which launches `hipfire-tui --tuning`) opens the chooser: Balanced,
Quality-first and Low-power with a one-line description each and `●` on the
applied one. `Enter` opens the preview, which lists every line with `[x]` /
`[ ]`, its `from → to` change and the measured numbers from
`hipfire_config::evidence` ("not measured on this GPU" when absent). `Space`
ticks or unticks a line; a line whose requirement is unmet (a missing
`.ple-q8`) cannot be ticked and `Space` says why and what fixes it. The Checks
section flags an environment variable that overrides a written key, a
`models.toml` value that shadows it, and a running serve that still has the old
values. `y` writes exactly the ticked net diff and records ownership in
`tuning.toml`; `Y` does the same and then restarts serve (the Dashboard `R`
path, no second prompt). `config.toml` is byte-identical until `y`. Balanced
lists the keys it gives back. `u` (Settings or the chooser) shows the keys
undo restores and `y` applies it. At 160×48 and up the three presets are cards
over one full-width preview table (`←/→` switch preset). The Settings header
reads `Tuning: <preset>` (`Quality-first (edited)` after a hand edit).

**State.** `~/.hipfire/tuning.toml` (a control-plane file beside `config.toml`,
never inside it) records what the applied preset wrote, so the Settings "From"
column can say `preset` and switching is exact:

```toml
schema_version = 1

[applied]                       # what is in effect now
preset = "quality-first"
arch = "gfx1201"
applied_at = 1760630000

[applied.set]                   # keys this preset owns, exact values
"kernel.iu4_prefill" = false
"developer.qwen4_moe_sym_iu4" = false

[applied.base]                  # what to give back when the preset leaves
"kernel.iu4_prefill" = { unset = true }

[undo]                          # restores the state before the last action
previous_preset = "balanced"
[undo.prior]                    # per touched key: value before the action
"kernel.iu4_prefill" = { unset = true }
[undo.after]                    # per touched key: value the action left
"kernel.iu4_prefill" = { value = false }
```

Applying a preset first gives back the keys the old preset still owns (a key
you edited since is kept and reported), then merges the ticked lines;
re-applying the same preset is a no-op that keeps your undo. `undo` restores
each touched key that still has the value the action left, or removes it, and
hands ownership back to the previous preset. `status` reads `Balanced`,
`<Preset>`, `<Preset> (edited)` (an owned key changed or went away) or `Custom`
(no preset owns anything, but a key a preset manages was set by hand to a value
no preset writes, such as `reasoning.effort = "high"`; a hand-set value a
preset would also write, such as `"low"`, still reads `Balanced`). The
write order is `tuning.toml` to a temp file, then `config.toml`, then the
rename, so an interrupted run never leaves ownership claiming keys that were
not written. The preview warns when an environment variable overrides a key the
preset writes, or a `models.toml` entry sets it for one model.

---

## Per-model overlay

```bash
hipfire config qwen3.5:9b set dflash_mode off
hipfire config qwen3.5:9b          # list resolved model policy
```

Only explicitly set keys are stored; others inherit global. Primary path:
`~/.hipfire/models.toml`. Legacy `models.json` and `per_model_config.json` are
migration inputs and are not native write targets.

---

## Legacy-compatible one-shot env overrides (examples)

Full inventory: [`env-vars.md`](env-vars.md). Prefer `hipfire config set` for
persistent policy. Parent-process values still take precedence for one-shot
bisects and compatibility:

```bash
HIPFIRE_KV_MODE=q8
HIPFIRE_ATTN_FLASH=never
HIPFIRE_NORMALIZE_PROMPT=0
HIPFIRE_SPECULATION=off
HIPFIRE_DFLASH_DRAFT=/path/to/draft.hfq
HIPFIRE_LOCAL=1
HIPFIRE_MODEL=qwen3.5:9b
```

---

## Typed daemon snapshots

The CLI resolves TOML, registry, one-shot flags, and compatibility input into a
versioned `ProcessConfig` before the GPU is initialized. The daemon revalidates
that envelope and lowers stable runtime values through
`RuntimeConfig::from_process_config`; `FeatureFlags` performs the corresponding
kernel-policy lowering. Direct daemon invocation resolves local TOML plus the
compatibility environment into the same `ProcessConfig` first. Neither path
uses ambient variables in engine hot paths.

| Field | TOML key | Legacy env | Default behavior |
|---|---|---|---|
| `normalize_prompt` | `prompt.normalize` | `HIPFIRE_NORMALIZE_PROMPT` | true unless `0`/`false`/`off`/`no` |
| `prompt_token_heat` | `diagnostic.prompt_token_heat` | `HIPFIRE_PROMPT_TOKEN_HEAT` | off unless `1` |
| `prompt_heat_json` | `diagnostic.prompt_heat_json` | `HIPFIRE_PROMPT_HEAT_JSON` | off unless `1` |
| `prompt_heat_limit` | `diagnostic.prompt_heat_limit` | `HIPFIRE_PROMPT_HEAT_LIMIT` | 64 |
| `dflash_mode` | `speculation.dflash` | `HIPFIRE_DFLASH_MODE` | `"off"` |
| `vision_mode` | `vision.mode` | `HIPFIRE_VISION_MODE` | `"auto"` |
| `draft_gemm_dump` | `diagnostic.draft_gemm_dump` | `HIPFIRE_DRAFT_GEMM_DUMP` | off unless `1` |
| `draft_subphase` | `diagnostic.draft_subphase` | `HIPFIRE_DRAFT_SUBPHASE` | off unless `1` |
| `prefill_batched` | `kernel.prefill_batched` | `HIPFIRE_PREFILL_BATCHED` | true unless `0` |
| `flash_partials_batch` | `kernel.flash_partials_batch` | `HIPFIRE_FLASH_PARTIALS_BATCH` | unset |
| `tp_use_rccl` | `hardware.tp_use_rccl` | `HIPFIRE_TP_USE_RCCL` | unset → RCCL default on; `0`/`false` opt out |
| `ngram_loop_threshold` | `generation.loop_guard_threshold` | `HIPFIRE_NGRAM_LOOP_THRESHOLD` | **0 (off)** |
| `ngram_window` | `generation.loop_guard_window` | `HIPFIRE_NGRAM_WINDOW` | 256 |
| `engine_loop` | `generation.engine_loop` | `HIPFIRE_ENGINE_LOOP` | `auto` (engine for Qwen4 Flash-Next and Gemma 4 on every arch; Maple-Preview, LFM2.5 text and single-device Muse Glimmer AR without a DFlash drafter on gfx1151 only; the gfx1151 DeepSeek V4 Flash MQ2R AR route above, Qwen2 AR without a speculator, and dots-ocr text AR without a speculator; dots-ocr, LFM2-VL and Qwen3.5-VL image requests require explicit `engine`; the speculative turns of a Muse Glimmer 1.5 DFlash-2 load run the engine spec loop under every value); `engine` opts every allowlisted route in; `legacy` opts out |
| `ngram_draft` | `speculation.ngram` | `HIPFIRE_NGRAM_DRAFT` | off |
| `ngram_k` | `speculation.ngram_k` | `HIPFIRE_NGRAM_DRAFT_K` | 12 |
| `ngram_min_count` | `speculation.ngram_min_count` | `HIPFIRE_NGRAM_MIN_COUNT` | 2 |
| `prompt_cache_capacity` | `memory.prompt_cache_capacity` | `HIPFIRE_PROMPT_CACHE_CAP` | 2048 |
| `prompt_cache_unbounded` | `memory.prompt_cache_unbounded` | `HIPFIRE_PROMPT_CACHE_UNBOUNDED` | false |
| `session_cache_bytes` | `memory.session_cache_bytes` | `HIPFIRE_SESSION_CACHE_BYTES` | 8589934592 (8 GiB; `0` off) |
| `session_cache_host_bytes` | `memory.session_cache_host_bytes` | `HIPFIRE_SESSION_CACHE_HOST_BYTES` | 17179869184 (16 GiB; `0` off) |
| `ple_hot_store_bytes` | `memory.ple_hot_store_bytes` | `HIPFIRE_PLE_HOT_STORE_BYTES` | 0 (off; `auto` = prewarm `MemAvailable` − CMA region − 4 GiB of the hot-row pack) |
| `ple_format` | `memory.ple_format` | `HIPFIRE_PLE_FORMAT` | `auto` (q4 on gfx1151, q8 elsewhere; see [Qwen4 PLE row tables](#qwen4-ple-row-tables)) |
| `ple_prewarm_bytes` | `memory.ple_prewarm_bytes` | `HIPFIRE_PLE_PREWARM_BYTES` | `auto` (prewarm `MemAvailable` − CMA region − 8 GiB of the q4 PLE table, sampled after the model is loaded and capped at the table; also capped at 15 GiB on unified memory and on a discrete GPU with every expert in VRAM, uncapped only with host-placed experts on a discrete GPU; unknown → 0; an explicit N is never capped at 15 GiB; `0` off) |
| `ple_load_fill_bytes` | `memory.ple_load_fill_bytes` | `HIPFIRE_PLE_LOAD_FILL_BYTES` | `auto` (read the hottest 14 GiB of a rank-ordered q4 PLE table during load at ≤ 0.2 GB/s; `0` off) |
| `session_cache_disk_bytes` | `memory.session_cache_disk_bytes` | `HIPFIRE_SESSION_CACHE_DISK_BYTES` | 0 (off) |
| `session_cache_dir` | `memory.session_cache_dir` | `HIPFIRE_SESSION_CACHE_DIR` | `$HIPFIRE_HOME/session-cache` |
| `state_quant` | `memory.state_quant` | `HIPFIRE_STATE_QUANT` | `"auto"` (Flash-Next: F32 on exact gfx1151, Q8 elsewhere; Qwen3.5: Q8; `q8_ef` only when explicit) |
| `devices` | `hardware.devices` | `HIPFIRE_DEVICES` (alias `HIPFIRE_DEVICE`) | unset |
| `allow_mixed_arch` | `hardware.allow_mixed_arch` | `HIPFIRE_ALLOW_MIXED_ARCH` | false unless `1` |
| `uniform_vram_tolerance_gb` | `hardware.uniform_vram_tolerance_gb` | `HIPFIRE_UNIFORM_VRAM_TOLERANCE_GB` | unset |
| `mtp_mode` | `speculation.mtp` | `HIPFIRE_MTP_MODE` | `"auto"` (arms a producer that declares a measured AR floor: Qwen4 today; and dense Qwen3.5-class loads (arch 5) on exact gfx1100 / gfx1201 that pass the load-time context check, see `mtp_mode`; Qwen3.5 MoE / DeepSeek V4 / Gemma 4 / Inkling-2 stay AR; `on` / `--spec mtp` always arms, on Inkling-2 the paired DSpark head; `off` never) |
| `mtp_k` | `speculation.mtp_k` | `HIPFIRE_MTP_K` | `"auto"` (native Qwen4 MTP: `min(GPU row-exact verify rows, CPU-owned-expert window) − 1`, bounded by executor 63 = 7 with no CPU-owned experts, 3 on a CPU-placed load today, resolved at load after placement; `hipfire config` shows 7; other models 3; explicit 1–63 accepted, producer/qualified-row/CPU limits remain; `4` restores the previous gfx1151 cap) |
| `mtp_ngram` | `speculation.mtp_ngram` | `HIPFIRE_MTP_NGRAM` | `"auto"` (on for Qwen4 native MTP on gfx1151 / gfx1201; `off`/`0` opts out) |
| `mtp_ngram_copy` | `speculation.mtp_ngram_copy` | `HIPFIRE_MTP_NGRAM_COPY` | `"auto"` (on for native Qwen4 MTP on gfx1151 / gfx1201, off elsewhere including every Inkling-2 GPU until its kill gate clears; `off`/`0` is the kill switch) |
| `dflash_lookup` | `speculation.dflash_lookup` | `HIPFIRE_DFLASH_LOOKUP` | `"auto"` (on for the dense Qwen3.5-class chain, on for the generic Qwen4 chain on gfx1201 only; `off`/`0` disables the DFlash2 verbatim-copy lookup) |

`kernel.lm_head_f16` maps the live Qwen3.5/3.6 loader compatibility control
`HIPFIRE_LM_HEAD_F16`; the duplicate unused `RuntimeConfig` member was removed.
The similarly unused `RuntimeConfig::dflash_draft` member was removed rather
than promoted. Draft selection remains part of the typed speculation/load
policy and filename/registry discovery.

Redline eligibility helpers `mq4r_redline_default` and `retained_redline_default` (same file) are **narrow runtime-default predicates** for replay backend selection: exact GPU arch `gfx1100`/`gfx1151`/`gfx1201` + the MQ4R SKU (HFQ metadata key `hipfire_route_sku`, else the registry card `quant`; never the file extension) + pp=tp=1 (model-family agnostic, no `arch_id` gate; `gfx1200` and all other arches remain opt-in), plus the A3B symmetric MQ4R SKU (`qwen3_5_moe`, MQ4RS) plain-AR on exact `gfx1100` or `gfx1201` (not `gfx1151`) with pp=tp=1 and no drafter, Qwen3.5 dense (`qwen3_5`) and Qwen4 (Flash-Next, `qwen4`; MTP-off loads) plain-AR decode on exact `gfx1201` with pp=tp=1 and no drafter, Qwen4 plain-AR decode on the RDNA3.5 APUs (exact `gfx1150`/`gfx1151`/`gfx1152`, `QWEN4_RETAINED_ARCHES`) with pp=tp=1 and no drafter (a measured win on `gfx1151` only; `gfx1150` and `gfx1152` have no hardware run; never on `gfx1100`, the MQ4R SKU included), and Qwen3.5 dense plain-AR on exact `gfx1100` with pp=tp=1, no drafter and a qualified decode weight format (`gfx1100_dense_weights_qualified`: MQ3G256V2 either zero mode, symmetric MQ4G256V2; read from the tensor index and the symmetric marker by `route_sku::identify_path`, never the file name). A Qwen3.5-family process with a CPU-executed partial-offload spill (`memory.offload_exec=cpu` plus a manual layer/routed-expert budget or explicit `auto`/`-1` that resolves to a spill) gets no retained default, and an explicit non-`hip` backend there is refused at load. Unset/null budgets never request a spill. They are not general config keys and not Redline certification/registry admission. `replay.backend = "hip"`, the built-in `hip` config profile or another explicit backend selection disables the automatic default. Policy: [`REDLINE.md`](REDLINE.md).

---

## Calibration (machine-written)

`config.toml` can carry one more top-level table, `[calibration]`, that `hipfire calibrate` writes and nothing else does. It records what this host measured (PCIe link, CPU memory read rate, per-GPU offload engine rates) together with the hardware it was measured on, so the engine can skip the equivalent load-time probe. It is **not** a settable key namespace: it has no schema keys, `hipfire config set calibration.*` is rejected as an unknown key, and `hipfire config list|explain` do not show it. The loader skips it like `schema_version`, and every writer of `config.toml` (`hipfire config set` / `reset`, the Settings TUI, profile selection, tuning presets) preserves it untouched. Per-model overlays and profiles never carry it. See [`hipfire calibrate`](CLI.md#hipfire-calibrate) for the command.

This is the record `hipfire calibrate` wrote on hipx (7900 XTX on a PCIe 4.0 x4 link, Strix Halo host; hold j1760). Seven of the nine engine entries are left out here:

```toml
[calibration]
duration_s = 6.4798244480000005
hipfire_version = "0.4.3 (8cef2bdd47d5; feat/calibrate-043)"
measured_at = "2026-10-18T00:37:16Z"
probe_version = 1

[calibration.cpu_read]
bytes = 4294967296
gbps = 120.02258219024576
reps = 3
threads = 16

[[calibration.devices]]
arch = "gfx1100"
pci_bdf = "0000:67:00.0"
pinned_h2d_gbps = 7.115572651289664
unified = false
vram_bytes = 25753026560
zero_copy_gbps = 7.167447390604741

[[calibration.devices.engine]]
cpu_gbps = 102.85508765691702
format = "mq4g256v2"
gpu_gbps = 4.248585554299781
k = 5120
m = 74018
pool = "global"
reps = 5

[[calibration.devices.engine]]
cpu_gbps = 121.58500365366845
format = "q8_0"
gpu_gbps = 6.571798732768647
k = 5120
m = 37009
pool = "global"
reps = 5

[calibration.devices.link]
bottleneck_bdf = "0000:65:00.0"
current_gts = 16.0
gts = 16.0
width = 4

[calibration.host]
cpu_model = "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S"
isa = ["sse4.2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512vnni", "avx512bf16", "avxvnni"]
logical_cpus = 32
physical_cores = 16
ram_total_bytes = 131217301504

[[calibration.unmeasured]]
arch = "gfx1151"
pci_bdf = "0000:c0:00.0"
reason = "not visible to HIP in this run, or it failed to open"
```

Fields marked **fingerprint** decide whether the record still describes this host. The other fields are information only.

| Field | Meaning |
|---|---|
| `probe_version` | **Fingerprint.** Version of the probe semantics (currently `1`). Any other version makes the whole record stale. |
| `measured_at` | RFC 3339 UTC time of the run. |
| `hipfire_version` | Version of the `hipfire` binary that wrote the record. |
| `duration_s` | Wall time of the whole `hipfire calibrate` run, in seconds. |
| `host.cpu_model` | **Fingerprint.** CPU model: the `model name` line of `/proc/cpuinfo`, else the CPUID brand string. |
| `host.logical_cpus` | **Fingerprint.** Logical CPU count (`processor` lines of `/proc/cpuinfo`). |
| `host.physical_cores` | Physical core count, when cpuinfo reports core ids. |
| `host.isa` | x86 ISA features detected at run time. Empty on other architectures. |
| `host.ram_total_bytes` | **Fingerprint.** `MemTotal` in bytes. A drift of up to 1 GiB counts as the same host. |
| `cpu_read.gbps` | CPU read bandwidth in GB/s (10^9 bytes/s): a parallel streaming sum over `bytes` on the splice pool, one pinned worker per physical core, median of `reps` timed passes. |
| `cpu_read.threads`, `bytes`, `reps` | Workers, buffer bytes (a quarter of `MemAvailable`, at most 4 GiB, at least 256 MiB) and timed passes. |
| `devices[].pci_bdf` | PCI address of the GPU (lowercase `0000:67:00.0`). It is the key that matches an entry to a device. |
| `devices[].arch` | **Fingerprint.** GPU architecture (`gfx…`). |
| `devices[].vram_bytes` | **Fingerprint.** Total VRAM in bytes: sysfs `mem_info_vram_total` when readable, else the HIP total. Compared exactly. |
| `devices[].unified` | `true` for a unified-memory GPU (APU). No link probe runs on one. |
| `devices[].link.gts` | **Fingerprint.** Lowest `max_link_speed` (GT/s) over every PCI device on the sysfs path from the root port to the GPU. It is the capability, so power management cannot flap it. |
| `devices[].link.width` | **Fingerprint.** Lowest `current_link_width` over that path. A card behind an internal switch reports x16 at its own function, while the slot link above it may be x4. |
| `devices[].link.current_gts` | Lowest `current_link_speed` over the path. Power management lowers it at idle (an R9700 reads 2.5 GT/s idle on a 32 GT/s link), so it is information only. |
| `devices[].link.bottleneck_bdf` | The downstream device of the narrowest link. |
| `devices[].pinned_h2d_gbps` | Pinned host-to-device copy rate in GB/s: the qwen4 host-link probe itself. It is the figure the host-link selectors read. |
| `devices[].zero_copy_gbps` | Rate at which a GPU kernel reads host-mapped memory over the link, in GB/s. Information only. |
| `devices[].engine[]` | One two-engine probe per CPU-decodable dense format (`pool = "global"`): the `offload_split` probe of the `hipfire offload-bench` matrix with the CPU arm on the rayon global pool (`k` 5120, `m` = rows of a 192 MiB weight). Each entry holds `format`, `k`, `m`, `pool`, `reps`, and the median `cpu_gbps` / `gpu_gbps` (CPU GEMV against GPU GEMV over the same host-mapped bytes). They feed the dense pass-back split only. An earlier version also wrote `pool = "splice"` entries for the D2 default; they stay readable in the record and are ignored (the D2 default no longer reads any engine rate, see below). |
| `unmeasured[]` | GPUs the kernel listed that this run could not measure: not visible to HIP (for example under `HIPFIRE_DEVICES`), or they failed to open. `pci_bdf`, `arch` and `reason` are recorded. |

**Staleness.** The engine uses a record only while it still describes the host. Otherwise it measures at load exactly as it does without a record. A record is stale when any of these differ from the live host, checked in this order:

- `probe_version`;
- the CPU model or the logical CPU count;
- total RAM, by more than 1 GiB;
- for the device being loaded: `arch`, total VRAM, `link.gts` (to 0.01 GT/s) or `link.width`.

A device with no entry is also measured at load. That covers a GPU added later and one listed under `unmeasured`. `hipfire calibrate --show` prints the reason for each stale or missing entry. `hipfire calibrate --check` exits 1 until the record is fresh for every detected GPU; a GPU listed as unmeasured with the same address and architecture counts as covered, because a re-run could not measure it either. A model load never rewrites the record; only `hipfire calibrate` does.

**Selectors that read it.** At a qwen4 (Flash-Next) model load on a discrete GPU, the host-link class takes a fresh `devices[].pinned_h2d_gbps` in place of its load-time copy probe. The load log names the source: `[calibrated <measured_at>]`, `[measured; calibration stale: <reason>]` or `[measured; <reason>]`. The link class drives the same decisions as a measured one:

- the G2 long-prefill expert-staging default on a narrow discrete link (below 16 GB/s);
- the 8192-row prefill chunk default that gfx1100 takes on a narrow discrete link, which also sizes the expert placement reserve;
- the 768-row stage minimum on a narrow link.

A calibrated load still runs the probe's copy sequence once, with a 4 KiB copy and no timing. The HIP runtime keeps about 146 MiB of VRAM for its first pinned copy on a new stream, and the expert placement reads free VRAM right after the link is resolved. So a calibrated load and a probed load see the same free VRAM and place the same expert layers.

The developer overrides `HIPFIRE_QWEN4_EXPERT_STAGE`, `HIPFIRE_PREFILL_CHUNK_ROWS` and `HIPFIRE_QWEN4_EXPERT_STAGE_MIN_ROWS` still win over a calibrated link, exactly as over a measured one. A unified-memory GPU is classified from the live device and never reads the record. `hipfire calibrate --show` lists these routes and the reason for each.

**D2 default (Flash-Next, unset `memory.offload_exec`).** The record supplies nothing to the D2 measured default ([Partial GPU offload](#partial-gpu-offload-memorygpu_layer_budget--memorymoe_expert_budget--memoryoffload_exec), the "D2 measured default" and "Calibration record" bullets): the decision needs this model's real CPU expert arm and live link samples, which a stored dense, best-of rate cannot provide. The first eligible, not-yet-measured shape (device, resident codecs, expert shape) in a process therefore gets live evidence (a few milliseconds of CPU and 5 short link reads; the cost is logged) with no calibration record involved; later loads of the same shape in that process reuse the successful in-process measurement, and a failed or invalid one is not cached. No stored CPU or link figure can enable D2. `hipfire calibrate` therefore does not write `splice`-pool entries any more, and `hipfire calibrate --show` prints, per fresh device, `D2 default    decided at model load …` (JSON `d2_default.status` = `load`), or `off (unified memory: no link to beat)` on a unified-memory GPU. An explicit `memory.offload_exec`, `developer.qwen4_d2_default`, a load with no host split layers and a unified-memory GPU decide before any probe.

**Removing it.** `hipfire calibrate --clear` deletes the `[calibration]` table and leaves every other key alone. The engine then measures at load again.

---

## Lifecycle status

Every schema key carries one lifecycle status. The table is generated from
`crates/hipfire-config/src/lib.rs` by `scripts/check-lifecycle.py --write`, and
`scripts/no-gpu-ci.sh` fails when it drifts. The status is `experimental` or
`stable` from the schema's `experimental` flag. Every key and env var deprecated
since 0.4.0 was removed in 0.5.0, so no key carries the `deprecated` status in
this release. Env statuses live in [`env-vars.md`](env-vars.md#lifecycle-status).

Removed keys. A key that shipped in a release and was later removed from the
schema stays in `RETIRED_CONFIG_KEYS` (`crates/hipfire-config/src/lib.rs`). A
`config.toml` or custom profile that still sets it fails the load, and
`hipfire config set` refuses it, with
`configuration key '<key>' was removed in <version> (<reason>); replacement: <replacement>`.
A lingering key is a user-facing error, never a silent ignore. A key that never
shipped in a release (for example one that only existed on an experiment
branch) or a misspelled key is unknown and fails the load with
`unknown configuration key '<key>'`.

| Removed key | Legacy key | Shipped | Removed in | Replacement |
| --- | --- | --- | --- | --- |
| `kernel.gfx11_lean_pbs` | `gfx11_lean_pbs` | 0.4.0 | 0.5.0 | none; the admitted fused gfx1100 and gfx1151 route takes the 64-row lean scratch |
| `developer.a3b_lane_head` | `a3b_lane_head` | 0.4.5 | 0.5.0 | none; A3B lanes batch the LM head wherever the lane route admits it |
| `developer.a3b_lane_proj` | `a3b_lane_proj` | 0.4.5 | 0.5.0 | none; A3B lanes batch their projections wherever the lane route admits it |
| `developer.a3b_lane_wo` | `a3b_lane_wo` | 0.4.5 | 0.5.0 | none; A3B lanes batch wo wherever the lane route admits it |
| `developer.a3b_vmm_batch` | `a3b_vmm_batch` | 0.4.5 | 0.5.0 | none; the A3B VMM batch route runs wherever it is admitted |
| `developer.a4_rms_fdiv` | `a4_rms_fdiv` | 0.4.0 | 0.5.0 | none; gfx1201 A4 RMSNorm producers always use the reciprocal-plane divide |
| `developer.cb_dflash_draft_batch` | `cb_dflash_draft_batch` | 0.4.2 | 0.5.0 | none; CB lanes always batch the DFlash draft where admitted |
| `developer.cb_dn_save_free` | `cb_dn_save_free` | 0.4.2 | 0.5.0 | none; the DeltaNet SAVE copy is skipped wherever save-free admission holds |
| `developer.cb_draft_rows64` | `cb_draft_rows64` | 0.4.2 | 0.5.0 | none; CB drafts use the 64-row route where admitted |
| `developer.cb_lane_fa_batch` | `cb_lane_fa_batch` | 0.4.2 | 0.5.0 | none; CB lanes batch full attention where admitted |
| `developer.cb_lane_gdn_batch` | `cb_lane_gdn_batch` | 0.4.2 | 0.5.0 | none; CB lanes batch the GDN recurrence where admitted |
| `developer.cb_lane_gdn_varrows` | `cb_lane_gdn_varrows` | 0.4.2 | 0.5.0 | none; batched CB GDN lanes accept variable row counts |
| `developer.cb_sampled_draft_batch` | `cb_sampled_draft_batch` | 0.4.2 | 0.5.0 | none; sampled CB drafts are batched where admitted |
| `developer.cb_sampled_target_batch` | `cb_sampled_target_batch` | 0.4.2 | 0.5.0 | none; sampled CB targets are batched where admitted |
| `developer.cb_seg_twins` | `cb_seg_twins` | 0.4.2 | 0.5.0 | none; CB prefill uses the segment twins where admitted |
| `developer.cb_tape_copy_batch` | `cb_tape_copy_batch` | 0.4.2 | 0.5.0 | none; CB tape copies are one batched launch |
| `developer.cb_upload_coalesce` | `cb_upload_coalesce` | 0.4.2 | 0.5.0 | none; CB lane positions are uploaded in one copy |
| `developer.dflash_ordered_draft` | `dflash_ordered_draft` | 0.4.2 | 0.5.0 | none; DFlash drafts are always ordered |
| `developer.dflash_selector_lanes` | `dflash_selector_lanes` | 0.4.2 | 0.5.0 | none; the DFlash selector runs on lanes where admitted |
| `developer.dflash_sparse_target` | `dflash_sparse_target` | 0.4.2 | 0.5.0 | none; DFlash keeps sparse target probabilities (dense only for CACTUS) |
| `developer.dn_snapshot_bulk_off` | `dn_snapshot_bulk_off` | 0.3.1 | 0.5.0 | none; the bulk snapshot runs on gfx1100, gfx1151 and gfx1201 |
| `developer.dn_snapshot_flip` | `dn_snapshot_flip` | 0.4.0 | 0.5.0 | none; DFlash replay tapes always carry the snapshot-source tables |
| `developer.draft_noise_embed_batch` | `draft_noise_embed_batch` | 0.4.2 | 0.5.0 | none; draft noise embeds are batched |
| `developer.gdn_zba_fold` | `gdn_zba_fold` | 0.4.5 | 0.5.0 | none; gfx1201 always folds the GDN input projections |
| `developer.gfx11_lean_pbs` |  | 0.4.0 | 0.5.0 | none; the admitted fused gfx1100 and gfx1151 route takes the 64-row lean scratch |
| `developer.qwen_kv_default_q8` | `qwen_kv_default_q8` | 0.4.0 | 0.5.0 | none; Qwen loads default to q8 KV |
| `developer.spec_lookup_tail` | `spec_lookup_tail` | 0.4.3 | 0.5.0 | none; an armed lookup always offers Tail windows |
| `kernel.mw16` | `mw16` | 0.3.1 | 0.4.1 | none; the default GEMM path applies |
| `kernel.moe_paro_i8` | `moe_paro_i8` | 0.3.1 | 0.5.0 | none; ParoQuant models are no longer supported, use an MQ4 or HFQ4 model |
| `kernel.moe_paro_i8_k8` | `moe_paro_i8_k8` | 0.3.1 | 0.5.0 | none; ParoQuant models are no longer supported, use an MQ4 or HFQ4 model |
| `speculation.prefill.mode` | `prefill_compression` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.threshold` | `prefill_threshold` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.keep_ratio` | `prefill_keep_ratio` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.alpha` | `prefill_alpha` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.min_keep` | `prefill_min_keep` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.sink` | `prefill_sink` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.recent` | `prefill_recent` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.block` | `prefill_block` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.drafter` | `prefill_drafter` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.drafter_device` | `prefill_drafter_device` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.profile` | `prefill_profile` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.sparse_threshold` | `prefill_sparse_threshold` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `speculation.prefill.drafter_kv` | `prefill_drafter_kv` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `diagnostic.pflash.score_layer` | `pflash_score_layer` | 0.1.20 | 0.5.0 | none; prefix caching (the existing prompt-prefix cache) replaces it |
| `memory.cask.sidecar` | `cask_sidecar` | 0.1.7 | 0.5.0 | none; full KV (use a larger `memory.max_seq` or KV quantization) |
| `memory.cask.enabled` | `cask` | 0.1.7 | 0.5.0 | none; full KV (use a larger `memory.max_seq` or KV quantization) |
| `memory.cask.budget` | `cask_budget` | 0.1.7 | 0.5.0 | none; full KV (use a larger `memory.max_seq` or KV quantization) |
| `memory.cask.beta` | `cask_beta` | 0.1.7 | 0.5.0 | none; full KV (use a larger `memory.max_seq` or KV quantization) |
| `memory.cask.handoff_tokens` | `cask_handoff_tokens` | 0.1.7 | 0.5.0 | none; full KV (use a larger `memory.max_seq` or KV quantization) |
| `memory.cask.core_fraction` | `cask_core_frac` | 0.1.7 | 0.5.0 | none; full KV (use a larger `memory.max_seq` or KV quantization) |
| `memory.cask.fold` | `cask_fold_m` | 0.1.7 | 0.5.0 | none; full KV (use a larger `memory.max_seq` or KV quantization) |
| `memory.cask.auto_attach` | `cask_auto_attach` | 0.1.7 | 0.5.0 | none; full KV (use a larger `memory.max_seq` or KV quantization) |
| `diagnostic.replay.gfx1151_cu_count` | `gfx1151_redline_cu_count` | 0.4.0 | 0.5.0 | none; the full CU set is always used (`HIPFIRE_GFX1151_REDLINE_CU_COUNT` is no longer read) |
| `fusions.policy` | `fusion_policy` | 0.3.1 | 0.5.0 | none; nothing ever read it, and per-kernel fusion selection is unchanged |
| `speculation.ddtree_budget` | `ddtree_budget` | 0.3.1 | 0.5.0 | none; DDTree tree verify was removed (research-only, slower than the linear chain), speculation is chain-only (`HIPFIRE_DDTREE_BUDGET` is no longer read) |
| `speculation.ddtree_topk` | `ddtree_topk` | 0.3.1 | 0.5.0 | none; DDTree tree verify was removed (`HIPFIRE_DDTREE_TOPK` is no longer read) |
| `speculation.dflash_tree` | `dflash_tree` | 0.3.1 | 0.5.0 | none; DDTree tree verify was removed (`HIPFIRE_DFLASH_TREE` is no longer read) |
| `speculation.ddtree_tree_la` | `ddtree_tree_la` | 0.3.1 | 0.5.0 | none; DDTree tree verify was removed (`HIPFIRE_DDTREE_TREE_LA` is no longer read) |
| `diagnostic.kernel.ddtree_logw_cutoff` | `ddtree_logw_cutoff` | 0.3.1 | 0.5.0 | none; DDTree tree verify was removed (`HIPFIRE_DDTREE_LOGW_CUTOFF` is no longer read) |
| `speculation.dflash_q8_lmhead_wmma` | `dflash_q8_lmhead_wmma` | 0.3.1 | 0.5.0 | none; WMMA runs wherever the arch has it |
| `speculation.mtp_sampled` | `mtp_sampled` | 0.4.1 | 0.5.0 | none; sampled native MTP is on wherever the GDN state format admits it, except on the Qwen4 35B-A3B profile off a cell qualified for the row-exact verify (sampled requests run AR) |
| `prompt.jinja_chat` | `jinja_chat` | 0.3.1 | 0.5.0 | none; chat prompts render through the model template when one is present |
| `speculation.draft_f16` | `draft_f16` | 0.3.1 | 0.5.0 | none; F16 draft weights always stay F16 |
| `experimental.graph.moe` | `graph_moe` | 0.3.1 | 0.5.0 | `experimental.graph.forward = false` disables forward graph capture for every model |
| `kernel.lm_head_wmma` | `lm_head_wmma` | 0.3.1 | 0.5.0 | none; WMMA runs wherever the arch has it (`kernel.fp16 = false` still forces the scalar head) |
| `kernel.moe_grouped_gemm` | `moe_grouped_gemm` | 0.3.1 | 0.5.0 | none; grouped-GEMM MoE prefill runs wherever the arch has WMMA |
| `kernel.deepseek4_q8_wmma` | `deepseek4_q8_wmma` | 0.3.1 | 0.5.0 | none; WMMA runs wherever the arch has it |
| `kernel.deepseek4_q8_4w` | `deepseek4_q8_4w` | 0.3.1 | 0.5.0 | none; the tile is chosen by shape |
| `speculation.dflash_fast_sample` | `dflash_fast_sample` | 0.3.1 | 0.5.0 | none; sampled DFlash verification always samples on the GPU |
| `fusions.qkv_bias` | `fuse_qkv_bias` | 0.3.1 | 0.5.0 | none; supported QKV bias additions are always folded |
| `diagnostic.replay.pm4_gcr_trim` | `replay_pm4_gcr_trim` | 0.3.1 | 0.5.0 | none; supported retained PM4 routes always trim redundant GCR operations |
| `developer.ep_unit_tail_fill_overlap` | `ep_unit_tail_fill_overlap` | 0.4.5 | 0.5.0 | none; the tail's fill issue always overlaps the next forward |
| `developer.ep_unit_tail_peer` | `ep_unit_tail_peer` | 0.4.5 | 0.5.0 | none; the peer board is used whenever the D2 tail runs on a mesh of two or more ranks |
| `developer.ep_unit_tail_peer_reserve` | `ep_unit_tail_peer_reserve` | 0.4.5 | 0.5.0 | none; the peer quarantine reserve is always on |
| `developer.ep_unit_tail_pins` | `ep_unit_tail_pins` | 0.4.5 | 0.5.0 | none; the tail always keeps pinned owners where they are admitted |
| `developer.ep_unit_tail_prefill` | `ep_unit_tail_prefill` | 0.4.5 | 0.5.0 | none; the tail's full-table prefill always follows its publications |
| `developer.ep_tail_log_direct` | `ep_tail_log_direct` | 0.4.5 | 0.5.0 | none; the few-row MoE call always logs its slot under the tail |
| `developer.mtp_verify_decouple` | `mtp_verify_decouple` | 0.3.1 | 0.5.0 | none; the decoupled verify applies on gfx11 (RDNA3) for n <= 32 (unchanged default); no override |
| `developer.ep_unit_pinned_owners` | `ep_unit_pinned_owners` | 0.4.5 | 0.5.0 | none; pinned owners are always on where balanced ownership is admitted |
| `developer.ep_mtp_experts_resident` | `ep_mtp_experts_resident` | 0.4.5 | 0.5.0 | none; an EP load of two or more ranks keeps the native MTP head's owned routed-expert slice VRAM-resident whenever the head is attached |
| `developer.ep_mtp_lane_copy` | `ep_mtp_lane_copy` | 0.4.5 | 0.5.0 | none; the copy lane follows the singleton policy, and speculation.mtp_ngram_copy = off still disables it |
| `developer.ep_mtp_reserve_share` | `ep_mtp_reserve_share` | 0.4.5 | 0.5.0 | none; native-MTP lanes always share the decoupled reserve on an EP load |
| `developer.qwen4_draft_sharded_moe` | `qwen4_draft_sharded_moe` | 0.4.5 | 0.5.0 | none; on a two-rank EP load, a batched draft pass of two to eight ops, each owned by one rank, runs the head MoE once over all the round's rows on both ranks |
| `developer.qwen4_ep_draft_split` | `qwen4_ep_draft_split` | 0.4.5 | 0.5.0 | none; an EP root gives head lanes owner ranks whenever every rank's MTP head can run lane-local |
| `developer.ep_expert_stage` | `ep_expert_stage` | 0.4.2 | 0.5.0 | none; the EP expert stage is on wherever owner-routed prefill is admitted on gfx1201; `HIPFIRE_QWEN4_EXPERT_STAGE=0` forces expert staging off |
| `developer.ep_hc8_plan_charge` | `ep_hc8_plan_charge` | 0.4.5 | 0.5.0 | none; the plan always charges an applied hc8 sidecar at its E4M3 size |
| `developer.ep_reserve_census` | `ep_reserve_census` | 0.4.5 | 0.5.0 | none; the EP reserve census is always on for two or more EP ranks |
| `developer.qwen4_compact_scratch` | `qwen4_compact_scratch` | 0.4.2 | 0.5.0 | none; the compact scratch plan is always used where its gate admits it |
| `developer.moe_cpu_experts` | `moe_cpu_experts` | 0.4.2 | 0.5.0 | set `memory.offload_exec` to `pcie` to turn host expert execution off |
| `developer.qwen4_decode_share_shadows` | `qwen4_decode_share_shadows` | 0.4.4 | 0.5.0 | none; shadows always borrow the donor tail on admitted gfx1201 decode-share loads |
| `developer.qwen4_capture_ring_compact` | `qwen4_capture_ring_compact` | 0.4.5 | 0.5.0 | none; the capture ring always uses the compact rows + 1 slot layout |
| `developer.bf16w_tiled_rows` | `bf16w_tiled_rows` | 0.4.5 | 0.5.0 | none; the tiled BF16 rows route is gated by arch and row count alone (no kill switch) |
| `developer.lane_reset_batch` | `lane_reset_batch` | 0.4.5 | 0.5.0 | none; supported lane resets always batch their zero-fills (on the steady copy stream when one exists) |
| `developer.tp_full_graph` | `tp_full_graph` | 0.4.2 | 0.5.0 | none; the per-arch topology default applies (TP2 whole-token graph on exact gfx1100 or gfx1201 pairs, TP4 on four gfx1201 ranks unless `HIPFIRE_TP_PEER_PUSH=0`); `HIPFIRE_TP_PEER_ALTERNATING=0` also disables the TP2 whole-token graph |
| `developer.ep_balanced_owners` | `ep_balanced_owners` | 0.4.2 | 0.5.0 | none; balanced owners are always used where balanced ownership is admitted |
| `developer.ep_owner_routed_prefill` | `ep_owner_routed_prefill` | 0.4.2 | 0.5.0 | none; owner-routed prefill runs wherever its admission conditions hold |
| `developer.qwen4_append_wmma` | `qwen4_append_wmma` | 0.4.3 | 0.5.0 | none; the WMMA append route runs on gfx1151 prefill chunks of 48 to 511 rows when the prefill PM invariant is off (`HIPFIRE_QWEN4_APPEND_WMMA_MIN_ROWS` moves the lower bound) |
| `developer.cb_verify_pm` | `developer.cb_verify_pm` | 0.4.2 | 0.5.0 | `kernel.cb_verify_pm` (HIPF-430; `HIPFIRE_CB_VERIFY_PM` unchanged) |
| `developer.draft_collapse_off` | `developer.draft_collapse_off` | 0.3.1 | 0.5.0 | `kernel.draft_collapse_off` (HIPF-430; `HIPFIRE_DRAFT_COLLAPSE_OFF` unchanged) |
| `developer.hidden_scatter_fuse_off` | `developer.hidden_scatter_fuse_off` | 0.3.1 | 0.5.0 | `kernel.hidden_scatter_fuse_off` (HIPF-430; `HIPFIRE_HIDDEN_SCATTER_FUSE_OFF` unchanged) |
| `developer.gate_up_bt` | `developer.gate_up_bt` | 0.3.1 | 0.5.0 | `kernel.gate_up_bt` (HIPF-430; `HIPFIRE_GATE_UP_BT` unchanged) |
| `developer.a4_slab` | `developer.a4_slab` | 0.4.0 | 0.5.0 | `kernel.a4_slab` (HIPF-430; `HIPFIRE_A4_SLAB` unchanged) |
| `developer.qwen4_moe_ep_a8` | `developer.qwen4_moe_ep_a8` | 0.4.5 | 0.5.0 | `kernel.qwen4_moe_ep_a8` (HIPF-430; `HIPFIRE_QWEN4_MOE_EP_A8` unchanged) |
| `developer.qwen4_qsa_wmma_gather` | `developer.qwen4_qsa_wmma_gather` | 0.4.1 | 0.5.0 | `attention.qwen4_qsa_wmma_gather` (HIPF-430; `HIPFIRE_QWEN4_QSA_WMMA_GATHER` unchanged) |
| `developer.qwen4_qsa_pooled_bf16` | `developer.qwen4_qsa_pooled_bf16` | 0.4.3 | 0.5.0 | `attention.qwen4_qsa_pooled_bf16` (HIPF-430; `HIPFIRE_QWEN4_QSA_POOLED_BF16` unchanged) |
| `developer.dump_hidden` | `developer.dump_hidden` | 0.3.1 | 0.5.0 | `diagnostic.dump_hidden` (HIPF-430; `HIPFIRE_DUMP_HIDDEN` unchanged) |
| `developer.glimmer_spec_profit_guard` | `developer.glimmer_spec_profit_guard` | 0.3.1 | 0.5.0 | `speculation.glimmer_spec_profit_guard` (HIPF-430; `HIPFIRE_GLIMMER_SPEC_PROFIT_GUARD` unchanged) |
| `developer.ep_peer_allreduce` | `developer.ep_peer_allreduce` | 0.2.1 | 0.5.0 | `topology.ep_peer_allreduce` (HIPF-430; `HIPFIRE_EP_PEER_ALLREDUCE` unchanged) |
| `developer.ep_peer_allreduce_decode` | `developer.ep_peer_allreduce_decode` | 0.2.1 | 0.5.0 | `topology.ep_peer_allreduce_decode` (HIPF-430; `HIPFIRE_EP_PEER_ALLREDUCE_DECODE` unchanged) |
| `developer.ep_dump_pos` | `developer.ep_dump_pos` | 0.2.1 | 0.5.0 | `diagnostic.ep_dump_pos` (HIPF-430; `HIPFIRE_EP_DUMP_POS` unchanged) |
| `developer.ep_unit_tail` | `developer.ep_unit_tail` | 0.4.5 | 0.5.0 | `topology.ep_unit_tail` (HIPF-430; `HIPFIRE_EP_UNIT_TAIL` unchanged) |
| `developer.qwen4_ep_tail_borrow` | `developer.qwen4_ep_tail_borrow` | 0.4.5 | 0.5.0 | `topology.qwen4_ep_tail_borrow` (HIPF-430; `HIPFIRE_QWEN4_EP_TAIL_BORROW` unchanged) |
| `developer.qwen4_decode_share` | `developer.qwen4_decode_share` | 0.4.4 | 0.5.0 | `memory.qwen4_decode_share` (HIPF-430; `HIPFIRE_QWEN4_DECODE_SHARE` unchanged) |
| `developer.qwen4_ep_expert_hotset` | `developer.qwen4_ep_expert_hotset` | 0.4.5 | 0.5.0 | `topology.qwen4_ep_expert_hotset` (HIPF-430; `HIPFIRE_QWEN4_EP_EXPERT_HOTSET` unchanged) |
| `developer.qwen4_ep_draft_vocab_shard` | `developer.qwen4_ep_draft_vocab_shard` | 0.4.5 | 0.5.0 | `topology.qwen4_ep_draft_vocab_shard` (HIPF-430; `HIPFIRE_QWEN4_EP_DRAFT_VOCAB_SHARD` unchanged) |
| `developer.mtp_ar_floor` | `developer.mtp_ar_floor` | 0.4.1 | 0.5.0 | `speculation.mtp_ar_floor` (HIPF-430; `HIPFIRE_MTP_AR_FLOOR` unchanged) |
| `developer.qwen4_expert_stage` | `developer.qwen4_expert_stage` | 0.4.1 | 0.5.0 | `memory.qwen4_expert_stage` (HIPF-430; `HIPFIRE_QWEN4_EXPERT_STAGE` unchanged) |
| `developer.qwen4_mtp_draft_rounds` | `developer.qwen4_mtp_draft_rounds` | 0.4.5 | 0.5.0 | `speculation.qwen4_mtp_draft_rounds` (HIPF-430; `HIPFIRE_QWEN4_MTP_DRAFT_ROUNDS` unchanged) |
| `developer.qwen4_mtp_batched_fill` | `developer.qwen4_mtp_batched_fill` | 0.4.1 | 0.5.0 | `speculation.qwen4_mtp_batched_fill` (HIPF-430; `HIPFIRE_QWEN4_MTP_BATCHED_FILL` unchanged) |
| `developer.qwen4_penalty_prepass` | `developer.qwen4_penalty_prepass` | 0.4.1 | 0.5.0 | `kernel.qwen4_penalty_prepass` (HIPF-430; `HIPFIRE_QWEN4_PENALTY_PREPASS` unchanged) |
| `developer.vit_attn` | `developer.vit_attn` | 0.4.0 | 0.5.0 | `vision.vit_attn` (HIPF-430; `HIPFIRE_VIT_ATTN` unchanged) |
| `developer.vit_gemm` | `developer.vit_gemm` | 0.4.4 | 0.5.0 | `vision.vit_gemm` (HIPF-430; `HIPFIRE_VIT_GEMM` unchanged) |
| `developer.mtp_fill_fast` | `developer.mtp_fill_fast` | 0.4.2 | 0.5.0 | `speculation.mtp_fill_fast` (HIPF-430; `HIPFIRE_MTP_FILL_FAST` unchanged) |
| `developer.mtp_fill_pm_gemm` | `developer.mtp_fill_pm_gemm` | 0.4.2 | 0.5.0 | `speculation.mtp_fill_pm_gemm` (HIPF-430; `HIPFIRE_MTP_FILL_PM_GEMM` unchanged) |
| `developer.dflash_prefill_device` | `developer.dflash_prefill_device` | 0.4.2 | 0.5.0 | `speculation.dflash_prefill_device` (HIPF-430; `HIPFIRE_DFLASH_PREFILL_DEVICE` unchanged) |
| `developer.dflash_prefill_scatter_fast` | `developer.dflash_prefill_scatter_fast` | 0.4.2 | 0.5.0 | `speculation.dflash_prefill_scatter_fast` (HIPF-430; `HIPFIRE_DFLASH_PREFILL_SCATTER_FAST` unchanged) |
| `developer.route_plan` | `developer.route_plan` | 0.4.3 | 0.5.0 | `kernel.route_plan` (HIPF-430; `HIPFIRE_ROUTE_PLAN` unchanged) |
| `developer.t5_gpu` | `developer.t5_gpu` | 0.3.1 | 0.5.0 | `kernel.t5_gpu` (HIPF-430; `HIPFIRE_T5_GPU` unchanged) |
| `developer.raon_mirror_q8` | `developer.raon_mirror_q8` | 0.4.5 | 0.5.0 | `attention.raon_mirror_q8` (HIPF-430; `HIPFIRE_RAON_MIRROR_Q8` unchanged) |
| `developer.raon_prefill` | `developer.raon_prefill` | 0.4.5 | 0.5.0 | `kernel.raon_prefill` (HIPF-430; `HIPFIRE_RAON_PREFILL` unchanged) |
| `developer.raon_dflash_rollback` | `developer.raon_dflash_rollback` | 0.4.5 | 0.5.0 | `speculation.raon_dflash_rollback` (HIPF-430; `HIPFIRE_RAON_DFLASH_ROLLBACK` unchanged) |
| `developer.raon_railgun` | `developer.raon_railgun` | 0.4.5 | 0.5.0 | `kernel.raon_railgun` (HIPF-430; `HIPFIRE_RAON_RAILGUN` unchanged) |
| `developer.raon_verify_rowexact` | `developer.raon_verify_rowexact` | 0.4.5 | 0.5.0 | `speculation.raon_verify_rowexact` (HIPF-430; `HIPFIRE_RAON_VERIFY_ROWEXACT` unchanged) |
| `developer.raon_shared_ffn` | `developer.raon_shared_ffn` | 0.4.5 | 0.5.0 | `kernel.raon_shared_ffn` (HIPF-430; `HIPFIRE_RAON_SHARED_FFN` unchanged) |
| `developer.qwen4_mtp_head_d2` | `qwen4_mtp_head_d2` | 0.4.5 | 0.5.0 | none; the head follows the trunk's D2 split on non-EP loads (a resident head is never split) |
| `developer.qwen4_expert_stage_capture` | `qwen4_expert_stage_capture` | 0.4.2 | 0.5.0 | none; capture forwards always stage expert rows above the stage threshold |
| `developer.qwen4_ep_trunk_shard_pmask` | `qwen4_ep_trunk_shard_pmask` | 0.4.5 | 0.5.0 | none; the shard partial tile mask applies wherever the partial route is admitted |
| `developer.qwen4_f16_wmma` | `qwen4_f16_wmma` | 0.4.0 | 0.5.0 | none; the F16 WMMA route is gated by device capability and the batch threshold |
| `developer.qwen4_f16_wmma_gfx1201` | `qwen4_f16_wmma_gfx1201` | 0.4.0 | 0.5.0 | none; exact gfx1201 takes the F16 WMMA route where its batch threshold and shape gates admit it |
| `developer.qwen4_hc8` | `qwen4_hc8` | 0.4.5 | 0.5.0 | none; exact gfx1201 takes the HC8 sidecar route whenever the sidecar is present |
| `developer.qwen4_hc_k4_allrows` | `qwen4_hc_k4_allrows` | 0.4.5 | 0.5.0 | none; exact gfx1201 takes the all-rows HC K4 route where its shape gates admit it |
| `developer.qwen4_lane_append_share` | `qwen4_lane_append_share` | 0.4.5 | 0.5.0 | none; the native-MTP drafter always views the lane store's Append scratch |
| `developer.qwen4_lane_cost` | `qwen4_lane_cost` | 0.4.5 | 0.5.0 | none; exact gfx1201 always uses the gfx1201 lane cost profile |
| `developer.qwen4_lane_device_sample` | `qwen4_lane_device_sample` | 0.4.5 | 0.5.0 | none; exact gfx1201 draws on the device unless serve.batch_exact = seeded |
| `developer.qwen4_lane_measured_depth` | `qwen4_lane_measured_depth` | 0.4.5 | 0.5.0 | none; exact gfx1201 always prices drafting windows with the measured step cost |
| `developer.qwen4_lane_pinned_logits` | `qwen4_lane_pinned_logits` | 0.4.5 | 0.5.0 | none; exact gfx1201 always lands sampled lane logits in pinned host memory |
| `developer.qwen4_lane_ple_batch` | `qwen4_lane_ple_batch` | 0.4.5 | 0.5.0 | none; exact gfx1201 always runs the lane-batched PLE chain |
| `developer.qwen4_lane_ple_project` | `qwen4_lane_ple_project` | 0.4.5 | 0.5.0 | none; exact gfx1201 and gfx942 always run the lane-wide PLE projection |
| `developer.qwen4_lane_reserve_trim` | `qwen4_lane_reserve_trim` | 0.4.5 | 0.5.0 | none; the capture ring is always one shared pool allocation |
| `developer.qwen4_ep_trunk_shard_mtp` | `qwen4_ep_trunk_shard_mtp` | 0.4.5 | 0.5.0 | none; the trunk shard always keeps the native MTP head, replicated on every rank |
| `developer.qwen4_mq4_rows_pm` | `qwen4_mq4_rows_pm` | 0.4.2 | 0.5.0 | none; exact gfx1151 and gfx1201 always take the PeaceMaker MQ4 rows kernels |
| `developer.qwen4_mtp_append_det` | `qwen4_mtp_append_det` | 0.4.2 | 0.5.0 | none; exact gfx1151 always runs the DET Append projections |
| `developer.qwen4_mtp_draft_proj_batch` | `qwen4_mtp_draft_proj_batch` | 0.4.5 | 0.5.0 | none; batched draft rounds always run one projection op over the lanes where the route admits it |
| `developer.qwen4_mtp_draft_rounds_xbatch` | `qwen4_mtp_draft_rounds_xbatch` | 0.4.5 | 0.5.0 | none; draft rounds always rank rows with the x-batched GEMV |
| `developer.qwen4_mtp_fc_one_launch` | `qwen4_mtp_fc_one_launch` | 0.4.5 | 0.5.0 | none; exact gfx1201 always runs MTP fc_hidden in one launch |
| `developer.qwen4_mtp_skip_intermediate_pick` | `qwen4_mtp_skip_intermediate_pick` | 0.4.1 | 0.5.0 | none; only the final prefill chunk runs the LM head pick |
| `developer.qwen4_ple_async_upload` | `qwen4_ple_async_upload` | 0.4.1 | 0.5.0 | none; deferred PLE uploads are always asynchronous outside capture |
| `developer.qwen4_ple_wide_readers` | `qwen4_ple_wide_readers` | 0.4.1 | 0.5.0 | none; large PLE requests always scale to the maximum reader count |
| `developer.qwen4_prefill_lwmma_wave_floor` | `qwen4_prefill_lwmma_wave_floor` | 0.4.5 | 0.5.0 | none; the 49-row floor applies whenever the dense and HC entries are enabled |
| `developer.qwen4_shared_int8` | `qwen4_shared_int8` | 0.4.4 | 0.5.0 | none; exact gfx1201 always takes the INT8 shared-expert route; other arches keep F16 |
| `developer.qwen4_sp_slab` | `qwen4_sp_slab` | 0.4.5 | 0.5.0 | none; hybrid SP is admitted on the slab route like the aggregate route |
| `developer.qwen4_sym_verdict_cache` | `qwen4_sym_verdict_cache` | 0.4.3 | 0.5.0 | none; the routed-header symmetry verdict is always memoized |
| `developer.qwen4_tail_snapshot` | `qwen4_tail_snapshot` | 0.4.3 | 0.5.0 | none; the tail snapshot is always taken |
| `developer.qwen4_token_readback_early` | `qwen4_token_readback_early` | 0.4.3 | 0.5.0 | none; the sampled token is always read back early through the pinned buffer |
| `developer.qwen4_vmm_gfx1100` | `qwen4_vmm_gfx1100` | 0.4.5 | 0.5.0 | none; gfx1100 is always a certified Qwen4 VMM arch |
| `developer.qwen4_wave_head_one` | `qwen4_wave_head_one` | 0.4.5 | 0.5.0 | none; the final rows of EP waves are always head-one-treated |
| `developer.ep_compact_scratch` | `ep_compact_scratch` | 0.4.5 | 0.5.0 | none; an expert-parallel load takes the compact forward scratch plan its source admits |
| `developer.ep_gather_direct` | `ep_gather_direct` | 0.4.5 | 0.5.0 | none; loads with a direct source always gather owned experts with parallel O_DIRECT reads |
| `developer.ep_mtp_lanes` | `ep_mtp_lanes` | 0.4.5 | 0.5.0 | none; EP loads with serve.batch_spec and --spec mtp always stage native-MTP lanes |
| `developer.ep_share_host` | `ep_share_host` | 0.4.5 | 0.5.0 | none; the ranks of one process always share one pinned host copy of a replicated host-mapped weight |
| `developer.flux_f16_act` | `flux_f16_act` | 0.3.1 | 0.5.0 | none; FLUX activations are always carried as f16 |
| `developer.flux_gemm_lds` | `flux_gemm_lds` | 0.3.1 | 0.5.0 | none; FLUX GEMMs always take the LDS-staged macro-tile route when K is a multiple of 64 |
| `developer.flux_gemm_wide` | `flux_gemm_wide` | 0.3.1 | 0.5.0 | none; FLUX GEMMs always pick the per-arch macro-tile |
| `developer.flux_mod_gemv` | `flux_mod_gemv` | 0.3.1 | 0.5.0 | none; FLUX modulation linears always run as GEMVs into one per-forward buffer |
| `developer.gated_delta_vector_chunked` | `gated_delta_vector_chunked` | 0.4.5 | 0.5.0 | none; the chunked core runs wherever its arch and shape admission holds |
| `developer.img_cond_cache` | `img_cond_cache` | 0.3.1 | 0.5.0 | none; prompt conditioning is always cached per daemon |
| `developer.lane_admit_coalesce_first` | `lane_admit_coalesce_first` | 0.4.5 | 0.5.0 | none; a lone request that stays a lane always waits one coalescing gap; HIPFIRE_LANE_ADMIT_COALESCE_MS=0 turns the wait off |
| `developer.lane_early_first_token` | `lane_early_first_token` | 0.4.5 | 0.5.0 | none; a lane's first token always streams in its prefill step |
| `developer.lane_first_token_before_mesh` | `lane_first_token_before_mesh` | 0.4.5 | 0.5.0 | none; prefill ticks always stream before the EP mesh decode window |
| `developer.qwen4_direct_load` | `qwen4_direct_load` | 0.4.3 | 0.5.0 | none; discrete GPUs always use the direct weight reader |
| `developer.qwen4_ep_lone_mtp_lane` | `qwen4_ep_lone_mtp_lane` | 0.4.5 | 0.5.0 | none; a lone EP request with native MTP always enters the lane driver |
| `developer.qwen4_lane_page_budget` | `qwen4_lane_page_budget` | 0.4.5 | 0.5.0 | none; Qwen4 lane admission always applies the page budget |
| `developer.qwen4_tool_arg_replay` | `qwen4_tool_arg_replay` | 0.4.2 | 0.5.0 | none; tool argument replay always runs |
| `developer.raon_a8_fuse_round` | `raon_a8_fuse_round` | 0.4.5 | 0.5.0 | none; Raon GEMMs always round BF16 in the epilogue |
| `developer.raon_a8_reuse` | `raon_a8_reuse` | 0.4.5 | 0.5.0 | none; Raon always reuses a prepared A8 activation |
| `developer.raon_attn_tiled` | `raon_attn_tiled` | 0.4.5 | 0.5.0 | none; Raon MLA always runs the tiled kernels |
| `developer.raon_mhc_bf16_streams` | `raon_mhc_bf16_streams` | 0.4.5 | 0.5.0 | none; Raon mHC stream planes are BF16 wherever the fused aggregate and BF16 selectors admit it |
| `developer.raon_mhc_fused` | `raon_mhc_fused` | 0.4.5 | 0.5.0 | none; the Raon mHC route finalize is fused wherever its shape admission holds |
| `developer.raon_mla_absorb` | `raon_mla_absorb` | 0.4.5 | 0.5.0 | none; Raon attends over the latent cache once a context exceeds the mirror budget |
| `developer.raon_railgun_local_corpus` | `raon_railgun_local_corpus` | 0.4.5 | 0.5.0 | none; the per-user receipt corpus is provisioned at first load when buildable; HIPFIRE_RAON_RAILGUN=0 stays the hard kill |
| `developer.raon_rda_fused_prep` | `raon_rda_fused_prep` | 0.4.5 | 0.5.0 | none; the fused RDA producer runs wherever its wave admission holds |
| `developer.raon_rda_segment` | `raon_rda_segment` | 0.4.5 | 0.5.0 | none; chunked RDA prefill always runs in 256-row segments |
| `developer.spec_window_rollback` | `spec_window_rollback` | 0.3.1 | 0.5.0 | none; strict-prefix terminal repair always replays the retained window |
| `developer.vae_conv` | `vae_conv` | 0.3.1 | 0.5.0 | none; VAE convolutions take the f16 GEMM route wherever K admits it |
| `developer.vae_fuse_norm` | `vae_fuse_norm` | 0.3.1 | 0.5.0 | none; VAE GroupNorm and SiLU are always fused |
| `developer.vae_gpu` | `vae_gpu` | 0.3.1 | 0.5.0 | none; the FLUX pipeline always decodes on the GPU |
| `developer.cb_draft_lane_conv` | `cb_draft_lane_conv` | 0.4.2 | 0.5.0 | none; exact gfx1201 always runs the lane-batched draft convolution where admitted |
| `developer.cb_draft_lane_ctx` | `cb_draft_lane_ctx` | 0.4.2 | 0.5.0 | none; exact gfx1201 always packs the draft ctx/fc rows where admitted |
| `developer.cb_sampled_packed_head` | `cb_sampled_packed_head` | 0.4.2 | 0.5.0 | none; sampled chunks always share one exact F16 head where admitted |
| `developer.dflash_adaptive_b` | | 0.4.0 | 0.5.0 | speculation.dflash_adaptive_b alone decides the adaptive verify block |
| `developer.dflash_draft_penalty` | `dflash_draft_penalty` | 0.4.5 | 0.5.0 | none; the selector always scores candidates after the request's penalties |
| `developer.dflash_fc_skinny` | `dflash_fc_skinny` | 0.4.5 | 0.5.0 | none; the staged fc projection takes gemm_f16_skinny_xf32 where admitted |
| `developer.ep_ar_host_gate` | `ep_ar_host_gate` | 0.4.5 | 0.5.0 | none; every fused all-reduce launch passes the host arrival gate |
| `developer.ep_ar_wire_dense` | `ep_ar_wire_dense` | 0.4.5 | 0.5.0 | none; the fused all-reduce always uses the hybrid tagged/dense wire |
| `developer.fn_gdn_dense_scan` | `fn_gdn_dense_scan` | 0.4.1 | 0.5.0 | none; admitted gfx1201 GDN prefill steps always take the dense scan |
| `developer.gdn_replay_ml_off` | `gdn_replay_ml_off` | 0.4.0 | 0.5.0 | none; gfx1201 always takes the two-launch multi-layer GDN replay where supported |
| `developer.ple_inline_fetch` | `ple_inline_fetch` | 0.4.3 | 0.5.0 | none; small PLE fetches always try their reads inline first |
| `developer.prefill_progress` | `prefill_progress` | 0.4.5 | 0.5.0 | none; the daemon always emits prefill_progress events |
| `developer.qwen4_g942_fold_elem` | `qwen4_g942_fold_elem` | 0.4.6 | 0.5.0 | none; exact gfx942 always runs the folded HC down activation |
| `developer.qwen4_g942_hc_quarters_gates` | `qwen4_g942_hc_quarters_gates` | 0.4.6 | 0.5.0 | none; exact gfx942 unfused HC writes always take the quarters-equivalent gates |
| `developer.qwen4_gdn_capture_direct` | `qwen4_gdn_capture_direct` | 0.4.5 | 0.5.0 | none; exact gfx1201 verify lanes always write the capture in place where admitted |
| `developer.qwen4_gdn_lanes_fuse` | `qwen4_gdn_lanes_fuse` | 0.4.5 | 0.5.0 | none; exact gfx1201 always runs the fused lanes Core (HIPFIRE_QWEN4_GDN_LANES=0 still kills the lanes route) |
| `developer.qwen4_gdn_lanes_rows` | `qwen4_gdn_lanes_rows` | 0.4.5 | 0.5.0 | none; exact gfx1201 always runs the verify-rows lanes core (HIPFIRE_QWEN4_GDN_LANES=0 still kills the lanes route) |
| `developer.qwen4_gdn_pipe` | `qwen4_gdn_pipe` | 0.4.1 | 0.5.0 | none; gfx1201 and gfx942 always take the pipe128 GDN recurrence where admitted |
| `developer.qwen4_hc_down_fused` | `qwen4_hc_down_fused` | 0.4.3 | 0.5.0 | none; gfx1201 and gfx1151 always fuse the HC-down activation where admitted |
| `developer.qwen4_hc_down_tile` | `qwen4_hc_down_tile` | 0.4.1 | 0.5.0 | none; gfx1201 and gfx1151 always take the HC-down tile where admitted |
| `developer.qwen4_hc_pair_wide` | `qwen4_hc_pair_wide` | 0.4.5 | 0.5.0 | none; the wide verify takes the fused HC pair whenever the decode pair is on |
| `developer.qwen4_hc_up_rot` | `qwen4_hc_up_rot` | 0.4.5 | 0.5.0 | none; exact gfx1201 always fuses the next mixer's rotation where admitted |
| `developer.qwen4_moe_down_dni` | `qwen4_moe_down_dni` | 0.4.5 | 0.5.0 | none; exact gfx1201 always runs the dni per-pick down where admitted |
| `developer.qwen4_moe_gu_few_pm` | `qwen4_moe_gu_few_pm` | 0.4.5 | 0.5.0 | none; exact gfx1201 always runs the PeaceMaker module at its row counts |
| `developer.qwen4_mq4_x4_pm` | `qwen4_mq4_x4_pm` | 0.4.2 | 0.5.0 | none; exact gfx1151 always runs the certified PeaceMaker MQ4 prefill module |
| `developer.qwen4_mtp_token_ring` | `qwen4_mtp_token_ring` | 0.4.5 | 0.5.0 | none; MTP token ids always stage through the pinned token ring outside capture |
| `developer.qwen4_qsa_bf16_split` | `qwen4_qsa_bf16_split` | 0.4.3 | 0.5.0 | none; exact gfx1201 and gfx1100 always take the split selector where admitted |
| `developer.qwen4_qsa_split_gfx1100` | `qwen4_qsa_split_gfx1100` | 0.4.5 | 0.5.0 | none; exact gfx1100 always takes the split selector where admitted |
| `developer.stream_ordered_copies` | `stream_ordered_copies` | 0.4.5 | 0.5.0 | none; steady-state copies and fills always run on the active stream |
| `developer.tp_peer_direct` | `tp_peer_direct` | 0.4.0 | 0.5.0 | none; two-rank peer meshes always take the symmetric direct-peer read |
| `developer.a3b_norm_fold` | `a3b_norm_fold` | 0.4.5 | 0.5.0 | none; A3B-class gfx1201 single-row decode always folds the norm into its projection GEMV where admitted |
| `developer.a4_attn_epi` | `a4_attn_epi` | 0.4.0 | 0.5.0 | none; the A4 attention epilogue always runs where its shape and slab gates admit it |
| `developer.a4_fa_gate_il` | `a4_fa_gate_il` | 0.4.0 | 0.5.0 | none; the fp8q prep route always reads the sigmoid gate in place where admitted |
| `developer.attn_fa2_generic` | `attn_fa2_generic` | 0.4.5 | 0.5.0 | none; the FA2 latent-attention flash body is always used where admitted |
| `developer.bf16w_small_rows` | `bf16w_small_rows` | 0.4.5 | 0.5.0 | none; the register-tiled small-rows BF16 GEMM is always used on its admitted arches and shapes |
| `developer.cpu_expert_pin` | `cpu_expert_pin` | 0.4.3 | 0.5.0 | none; CPU splice workers are always pinned to physical cores |
| `developer.cpu_pool_spin` | `cpu_pool_spin` | 0.4.5 | 0.5.0 | none; the CPU splice pool always spins before blocking |
| `developer.dflash_device_accept` | `dflash_device_accept` | 0.4.2 | 0.5.0 | none; singleton sampled DFlash windows always accept on the device where supported |
| `developer.f1lite` | `f1lite` | 0.4.0 | 0.5.0 | none; F1-lite fused gate/up+SwiGLU always runs where shape and tile admit it |
| `developer.fa_batch_fuse_off` | `fa_batch_fuse_off` | 0.4.0 | 0.5.0 | none; DFlash FA prep and KV writes are always batched where admitted |
| `developer.fa_ragged_packet` | `fa_ragged_packet` | 0.4.2 | 0.5.0 | none; ragged chunk tails always take the fp8q prep / Q-resident attention packet where admitted |
| `developer.fp8_prod_inreg` | `fp8_prod_inreg` | 0.4.0 | 0.5.0 | none; fp8 producers always run in-register for K up to 17408 |
| `developer.g942_bf16_wide` | `g942_bf16_wide` | 0.4.6 | 0.5.0 | none; 17+ row gfx942 BF16 groups always take the wide64 entry where admitted |
| `developer.g942_rows16_chain` | `g942_rows16_chain` | 0.4.6 | 0.5.0 | none; gfx942 BF16 projections over 16 rows always chain rows16 launches |
| `developer.gfx1100_fa_prep` | `gfx1100_fa_prep` | 0.4.0 | 0.5.0 | none; gfx1100 always takes the fused FA prep where admitted |
| `developer.gfx1151_fa_prep` | `gfx1151_fa_prep` | 0.4.0 | 0.5.0 | none; gfx1151 always takes the fused FA prep twin where admitted |
| `developer.moe_a8_xlds` | `moe_a8_xlds` | 0.4.5 | 0.5.0 | none; the X-in-LDS grouped routed GEMM is always used where admitted |
| `developer.moe_iu4_wide_tiles` | `moe_iu4_wide_tiles` | 0.4.3 | 0.5.0 | none; exact gfx1201 always widens resident symmetric IU4 gate/up to NT8 where occupancy admits it |
| `developer.mq4v2_shared_down_fused` | `mq4v2_shared_down_fused` | 0.4.0 | 0.5.0 | none; the fused shared-down GEMV always runs on gfx1100/gfx1201 where admitted |
| `developer.pinned_xfer_default` | `pinned_xfer_default` | 0.4.2 | 0.5.0 | none; hipfire always sets GPU_PINNED_MIN_XFER_SIZE unless it is already set |
| `developer.prefill_iu4_c8_pm` | `prefill_iu4_c8_pm` | 0.4.3 | 0.5.0 | none; exact gfx1201 always runs the C8 PM producers where admitted |
| `developer.prefill_iu4_producer_fused` | `prefill_iu4_producer_fused` | 0.4.3 | 0.5.0 | none; exact gfx1201 always fuses the exact IU4 producer where admitted |
| `developer.q8a8_ps` | `q8a8_ps` | 0.4.5 | 0.5.0 | none; T128x128 fast Q8 A8 launches always use the pipelined single-buffer schedule |
| `developer.q8_mmq_gfx11_tiles` | `q8_mmq_gfx11_tiles` | 0.4.5 | 0.5.0 | none; gfx1100/gfx1151 always take the tiled Q8 MMQ route where admitted |
| `developer.qwen4_hc_pair_allrows` | `qwen4_hc_pair_allrows` | 0.4.5 | 0.5.0 | none; exact gfx1201 wide-verify HC reads always hand gates to the paired write |
| `developer.qwen4_hc_pair_decode` | `qwen4_hc_pair_decode` | 0.4.5 | 0.5.0 | none; exact gfx1201 1..=8-row decode always fuses hyper_norm with its GEMV |
| `developer.qwen4_lwmma_multi_part` | `qwen4_lwmma_multi_part` | 0.4.5 | 0.5.0 | none; lane-WMMA projections always share one multi-part launch where planned |
| `developer.qwen4_moe_epilogue_fuse` | `qwen4_moe_epilogue_fuse` | 0.4.5 | 0.5.0 | none; the Qwen4 MoE epilogue is always fused where admitted |
| `developer.qwen4_moe_front_fuse` | `qwen4_moe_front_fuse` | 0.4.3 | 0.5.0 | none; the Qwen4 MoE front producers are always fused where admitted |
| `developer.qwen4_moe_glue_fold` | `qwen4_moe_glue_fold` | 0.4.5 | 0.5.0 | none; all Qwen4 wide-verify MoE glue folds always run where admitted |
| `developer.qwen4_moe_gu_a8` | `qwen4_moe_gu_a8` | 0.4.5 | 0.5.0 | none; the owner-masked wide-verify A8 MoE chain always runs where admitted |
| `developer.qwen4_moe_route_scatter` | `qwen4_moe_route_scatter` | 0.4.5 | 0.5.0 | none; the Qwen4 MoE route always scatters where admitted |
| `developer.qwen4_moe_sym_pm` | `qwen4_moe_sym_pm` | 0.4.1 | 0.5.0 | none; the PeaceMaker symmetric MoE route is always used |
| `developer.qwen4_prefill_lwmma_hc` | `qwen4_prefill_lwmma_hc` | 0.4.5 | 0.5.0 | none; HC read down/up projections always take the lane-WMMA kernels where admitted |
| `developer.qwen4_prefill_lwmma_tile` | `qwen4_prefill_lwmma_tile` | 0.4.5 | 0.5.0 | none; lane-WMMA GEMMs above 64 rows always take the staged-tile kernel where admitted |
| `developer.qwen4_qsa_lanes_fuse` | `qwen4_qsa_lanes_fuse` | 0.4.5 | 0.5.0 | none; the fused QSA lanes path is always used where admitted |
| `developer.qwen4_qsa_pm` | `qwen4_qsa_pm` | 0.4.1 | 0.5.0 | none; the PeaceMaker gathered-route producer is always used where admitted |
| `developer.qwen4_shared_gu_pm` | `qwen4_shared_gu_pm` | 0.4.2 | 0.5.0 | none; the fused shared-expert gate/up + SwiGLU always runs where admitted |
| `developer.qwen4_trunk_a8_x4` | `qwen4_trunk_a8_x4` | 0.4.5 | 0.5.0 | none; same-K trunk members always share one x4 launch where admitted |
| `developer.v2b_addepi` | `v2b_addepi` | 0.4.0 | 0.5.0 | none; the V2B residual add epilogue is always used |
| `developer.verify_tape_copy_batch` | `verify_tape_copy_batch` | 0.4.2 | 0.5.0 | none; singleton chain-verify tape copies are always one batched launch |
| `developer.a3b_moe_dedup` | `a3b_moe_dedup` | 0.4.5 | 0.5.0 | none; A3B lane decode of 2+ lanes always runs the expert-deduplicating routed kernels |
| `developer.a3b_moe_dedup_down` | `a3b_moe_dedup_down` | 0.4.5 | 0.5.0 | none; A3B lane decode of 2+ lanes always runs the expert-deduplicating routed down |
| `developer.a4_hin_tokfast` | `a4_hin_tokfast` | 0.4.0 | 0.5.0 | none; the slab HIN producer always runs the token-fastest grid |
| `developer.a8_fused_prod` | `a8_fused_prod` | 0.4.0 | 0.5.0 | none; admitted A8 prefill sites always emit the A8 sidecar from the fused producers |
| `developer.argmax_regrid_pm` | `argmax_regrid_pm` | 0.4.5 | 0.5.0 | none; exact gfx1201 always runs the builder argmax twin where the row length admits it |
| `developer.bf16_h_fp8` | `bf16_h_fp8` | 0.4.0 | 0.5.0 | none; the fp8 F2 and v2 SiLU-h routes always hand off packed bf16 h |
| `developer.ddtree_topk_direct_off` | `ddtree_topk_direct_off` | 0.4.0 | 0.5.0 | none; the switch had no consumer left |
| `developer.ep_ar_fast_apply` | `ep_ar_fast_apply` | 0.4.5 | 0.5.0 | none; the gfx1201 EP2 AR / SP HC apply always rounds by selects and splits short tagged launches |
| `developer.ep_ar_wide_grid` | `ep_ar_wide_grid` | 0.4.5 | 0.5.0 | none; the gfx1201 EP2 AR non-split entries always take the wide launch grid where it fits |
| `developer.fa2_fill` | `fa2_fill` | 0.4.0 | 0.5.0 | none; gfx1100 and gfx1151 always run their warp-specialized FA2 fill builds |
| `developer.flux_rope_fast` | `flux_rope_fast` | 0.4.0 | 0.5.0 | none; FLUX RoPE always runs the tuned kernel |
| `developer.fp8_decode_attn_gqa` | `fp8_decode_attn_gqa` | 0.4.0 | 0.5.0 | none; gfx1201 fp8 decode attention always takes the GQA-shared tile where its shape admits it |
| `developer.fp8_silu_h` | `fp8_silu_h` | 0.4.0 | 0.5.0 | none; the gfx1201 fp8 v2 gate/up always uses the SiLU-h epilogue where admitted |
| `developer.g12_fp8_isa` | `g12_fp8_isa` | 0.4.0 | 0.5.0 | none; gfx1201 fp8 prefill always takes the builder F2 GEMM where admitted |
| `developer.g12_iu4_isa` | `g12_iu4_isa` | 0.4.0 | 0.5.0 | none; gfx1201 symmetric A4 prefill always takes the builder _b1 GEMM where the shape admits it |
| `developer.g12_iu4_v3` | `g12_iu4_v3` | 0.4.0 | 0.5.0 | none; gfx1201 symmetric IU4 always uses the K1 V3 module where the builder GEMM does not run |
| `developer.g12_raster` | `g12_raster` | 0.4.0 | 0.5.0 | none; the gfx1201 asymmetric IU4 GEMM always uses the banded raster module |
| `developer.gated_delta_vector_pm` | `gated_delta_vector_pm` | 0.4.5 | 0.5.0 | none; exact gfx1100 and gfx1201 always run the twins where admitted |
| `developer.gdn_chunk_pm` | `gdn_chunk_pm` | 0.4.5 | 0.5.0 | none; exact gfx1151 and gfx1100 always run the sealed twins of their variants |
| `developer.gdn_chunk_prep_pm` | `gdn_chunk_prep_pm` | 0.4.3 | 0.5.0 | none; the switch is gone and no route selects the twin: since `3f4ae83087` the canonical GDN stream path always launches the hipcc `gdn_chunk_prep` (the twin is kept with its byte oracle; re-wired it was speed-neutral on 2026-12-15) |
| `developer.gdn_kkt_gfx1100` | `gdn_kkt_gfx1100` | 0.4.0 | 0.5.0 | none; gfx1100 always takes its GDN KKT path |
| `developer.gdn_persistent_staged` | `gdn_persistent_staged` | 0.4.5 | 0.5.0 | none; gfx12 always compiles the staged persistent GDN body |
| `developer.gdn_pre_fuse_off` | `gdn_pre_fuse_off` | 0.4.0 | 0.5.0 | none; the fused GDN pre-kernels always run where admitted |
| `developer.gdn_prep_fused` | `gdn_prep_fused` | 0.4.0 | 0.5.0 | none; gfx1201 always takes the fused GDN prep route where admitted |
| `developer.gdn_prep_gfx11` | `gdn_prep_gfx11` | 0.4.0 | 0.5.0 | none; gfx1100 and gfx1151 always take the row-major GDN prep |
| `developer.gdn_scan_mseg` | `gdn_scan_mseg` | 0.4.0 | 0.5.0 | none; gfx1201 always runs one chunk-scan launch per layer where admitted |
| `developer.gfx1100_decode_attn_gqa` | `gfx1100_decode_attn_gqa` | 0.4.0 | 0.5.0 | none; gfx1100 Q8 decode attention always takes the GQA-shared tile where its shape admits it |
| `developer.gfx1100_fa2_r3` | `gfx1100_fa2_r3` | 0.4.0 | 0.5.0 | none; gfx1100 always runs its CU-mode FA2 fill variant |
| `developer.gfx1100_gated_norm_v2` | `gfx1100_gated_norm_v2` | 0.4.0 | 0.5.0 | none; gfx1100 always runs the v2 gated-norm IU4 producers |
| `developer.gfx1100_pm_gemm` | `gfx1100_pm_gemm` | 0.4.0 | 0.5.0 | none; gfx1100 always runs the builder V2C tile where admitted |
| `developer.gfx1151_fa2_twin` | `gfx1151_fa2_twin` | 0.4.0 | 0.5.0 | none; gfx1151 always runs its FA2 fill twin |
| `developer.gfx1151_q8_decode_attn_gqa` | `gfx1151_q8_decode_attn_gqa` | 0.4.0 | 0.5.0 | none; gfx1151 Q8 decode attention always takes the GQA-shared tile where its shape admits it |
| `developer.gfx1151_q8_decode_attn_gqa_gemma` | `gfx1151_q8_decode_attn_gqa_gemma` | 0.4.2 | 0.5.0 | none; gfx1151 Gemma 4 Q8 decode always takes the GQA tile where its shape admits it |
| `developer.iu4_bafold` | `iu4_bafold` | 0.4.0 | 0.5.0 | none; the beta/alpha fold always applies where admitted |
| `developer.iu4_v2b` | `iu4_v2b` | 0.4.0 | 0.5.0 | none; gfx1151 always takes the V2B tile where admitted |
| `developer.iu4_v2c` | `iu4_v2c` | 0.4.0 | 0.5.0 | none; gfx1100 always takes the V2C tile where admitted |
| `developer.iu4_x5` | `iu4_x5` | 0.4.0 | 0.5.0 | none; gfx11 IU4 always uses X5 packets where admitted |
| `developer.moe_grouped_k2_pm` | `moe_grouped_k2_pm` | 0.4.5 | 0.5.0 | none; exact gfx1100 always runs the twin where admitted |
| `developer.moe_rotate_i4_pm` | `moe_rotate_i4_pm` | 0.4.3 | 0.5.0 | none; exact gfx1201 always runs the twin where the symmetric IU4 route admits it |
| `kernel.gfx11_iu4_symfold` | `gfx11_iu4_symfold` | 0.4.0 | 0.5.0 | none; symmetric MQ4V2 artifacts always take the signed-weight IU4 fold |
| `developer.iu4_symfold` | `iu4_symfold` | 0.4.0 | 0.5.0 | none; symmetric MQ4V2 artifacts always take the signed-weight IU4 fold |
| `developer.mq4v2_k512_r2` | `mq4v2_k512_r2` | 0.4.4 | 0.5.0 | none; the k512 shared-expert GEMV always runs its two-row kernel where admitted |
| `developer.mq6_resid_pm_gfx1100` | `mq6_resid_pm_gfx1100` | 0.4.5 | 0.5.0 | none; exact gfx1100 always runs the MQ6 residual PM twin where admitted |
| `developer.mq6_resid_port_gfx1100` | `mq6_resid_port_gfx1100` | 0.4.5 | 0.5.0 | none; exact gfx1100 always runs the card-proven MQ6 residual ports where admitted |
| `developer.mq_f16_projection_off` | `mq_f16_projection_off` | 0.3.1 | 0.5.0 | none; the F16 projection producers are always used where admitted |
| `developer.mq_f16_residual_off` | `mq_f16_residual_off` | 0.3.1 | 0.5.0 | none; the F16 residual producers are always used where admitted |
| `developer.mq_prologue_fuse_off` | `mq_prologue_fuse_off` | 0.3.1 | 0.5.0 | none; producer + GEMM prologues are always fused where admitted |
| `developer.npu_trunk_pack_a_pm` | `npu_trunk_pack_a_pm` | 0.4.5 | 0.5.0 | none; exact gfx1151 always runs the PM pack-A producer |
| `developer.pmscratch_pm4_scratch` | `pmscratch_pm4_scratch` | 0.4.5 | 0.5.0 | none; retained PM4 dispatch always uses the scratch rings where admitted |
| `developer.q8_gemv_fast` | `q8_gemv_fast` | 0.4.5 | 0.5.0 | none; the fast Q8 GEMV is always used where admitted |
| `developer.q8_prefill_gqa_wmma` | `q8_prefill_gqa_wmma` | 0.4.2 | 0.5.0 | none; Q8 prefill attention always takes the GQA WMMA kernel where admitted |
| `developer.qwen4_bf16_allrows` | `qwen4_bf16_allrows` | 0.4.5 | 0.5.0 | none; exact gfx1201 9..=64-row BF16 router / shared GEMVs always run in one launch |
| `developer.qwen4_bf16_rows_otile` | `qwen4_bf16_rows_otile` | 0.4.5 | 0.5.0 | none; exact gfx1201 always takes the output-tiled BF16 rows GEMVs where admitted |
| `developer.qwen4_hc_mix_fill80_gfx1100` | `qwen4_hc_mix_fill80_gfx1100` | 0.4.5 | 0.5.0 | none; exact gfx1100 always takes the 80x32 fill tile where admitted |
| `developer.qwen4_hc_up_t1` | `qwen4_hc_up_t1` | 0.4.5 | 0.5.0 | none; exact gfx1201 <= 8-row HC read-ups always take the t1 entry |
| `developer.qwen4_hc_up_t1_k320` | `qwen4_hc_up_t1_k320` | 0.4.5 | 0.5.0 | none; t1 HC read-ups with low_rank 320 always take the k320 entry |
| `developer.qwen4_hc_up_twin` | `qwen4_hc_up_twin` | 0.4.3 | 0.5.0 | none; the HC read-up twins are always used where admitted |
| `developer.qwen4_lane_wmma` | `qwen4_lane_wmma` | 0.4.5 | 0.5.0 | none; exact gfx1201 16..=64-row BF16 rows projections always take the lane WMMA route |
| `developer.qwen4_moe_down_c8_pm` | `qwen4_moe_down_c8_pm` | 0.4.5 | 0.5.0 | none; the PM C8 down module is always used where admitted |
| `developer.qwen4_moe_down_twin` | `qwen4_moe_down_twin` | 0.4.3 | 0.5.0 | none; exact gfx1151 always runs the X-in-LDS down twin where admitted |
| `developer.qwen4_moe_gateup_twin` | `qwen4_moe_gateup_twin` | 0.4.3 | 0.5.0 | none; exact gfx1151 always runs the pipelined gate/up twin where admitted |
| `developer.qwen4_moe_gu_c8_pm` | `qwen4_moe_gu_c8_pm` | 0.4.5 | 0.5.0 | none; the PM C8 gate/up entries are always used where admitted |
| `developer.qwen4_moe_x_lds` | `qwen4_moe_x_lds` | 0.4.2 | 0.5.0 | none; the gfx1151 F16 WMMA MoE route always takes the X-LDS entries |
| `developer.qwen4_mq6_r8_pk` | `qwen4_mq6_r8_pk` | 0.4.5 | 0.5.0 | none; exact gfx1201 3..=8-row MQ6 projections always take the packed-epilogue kernels |
| `developer.qwen4_mq6_x4_pm` | `qwen4_mq6_x4_pm` | 0.4.1 | 0.5.0 | none; the PM MQ6 overwrite GEMM is always used where admitted |
| `developer.qwen4_mtp_draft_head_pm` | `qwen4_mtp_draft_head_pm` | 0.4.5 | 0.5.0 | none; the PM draft-head GEMV is always used where admitted |
| `developer.qwen4_prefill_lwmma_dense` | `qwen4_prefill_lwmma_dense` | 0.4.5 | 0.5.0 | none; dense BF16 prefill GEMMs above 64 rows always take the lane-WMMA kernels where admitted |
| `developer.qwen4_qsa_decode_splitk` | `qwen4_qsa_decode_splitk` | 0.4.3 | 0.5.0 | none; QSA decode attention always splits where admitted (F32 split-K on gfx1151, q8 split-KV on gfx1151 and gfx1100) |
| `developer.qwen4_qsa_filter_select` | `qwen4_qsa_filter_select` | 0.4.3 | 0.5.0 | none; exact gfx1151 always takes the filter trio where admitted, other arches never do |
| `developer.qwen4_qsa_hg4_q8_lite` | `qwen4_qsa_hg4_q8_lite` | 0.4.5 | 0.5.0 | none; exact gfx1100 q8 grouped prefill attention always takes the low-LDS twin |
| `developer.qwen4_qsa_norm_epi` | `qwen4_qsa_norm_epi` | 0.4.4 | 0.5.0 | none; exact gfx1201 always fuses q/k norm + RoPE into the PM GEMM epilogue where admitted |
| `developer.qwen4_qsa_scores_reserve` | `qwen4_qsa_scores_reserve` | 0.4.5 | 0.5.0 | none; exact gfx1201 always reserves the QSA score scratch at its shape bound |
| `developer.qwen4_qsa_score_pm` | `qwen4_qsa_score_pm` | 0.4.1 | 0.5.0 | none; exact gfx1151 always uses the PM score kernels where admitted |
| `developer.qwen4_qsa_select_pm` | `qwen4_qsa_select_pm` | 0.4.1 | 0.5.0 | none; exact gfx1151 always uses the PM select kernel where admitted |
| `developer.qwen4_qsa_select_pm_decode` | `qwen4_qsa_select_pm_decode` | 0.4.3 | 0.5.0 | none; the PM QSA score/select pair runs at every admitted row count |
| `developer.qwen4_trunk_a8_x4_shard` | `qwen4_trunk_a8_x4_shard` | 0.4.5 | 0.5.0 | none; the EP2 trunk-shard GDN group always takes the m32n32 x4 tile where measured |
| `developer.qwen4_trunk_iu4_ragged` | `qwen4_trunk_iu4_ragged` | 0.4.2 | 0.5.0 | none; ragged prefill chunks always arm on the zab trunk A4 route where admitted |
| `developer.residual_ksplit_off` | `residual_ksplit_off` | 0.3.1 | 0.5.0 | none; exact gfx1100 N<=16 residuals always take the ldsstage / split-K tiers where admitted |
| `developer.rmsnorm_p1a_batched` | `rmsnorm_p1a_batched` | 0.4.0 | 0.5.0 | none; the batched phase-1a RMSNorm producers are always used where admitted |
| `developer.select_regrid_off` | `select_regrid_off` | 0.4.0 | 0.5.0 | none; the regridded top-K / argmax kernels are always used where admitted |
| `developer.v2b_pm` | `v2b_pm` | 0.4.0 | 0.5.0 | none; gfx1151 V2B entries always run their builder twins where admitted |
| `developer.v2b_zba_scatter` | `v2b_zba_scatter` | 0.4.0 | 0.5.0 | none; the V2B Z|beta|alpha SET always scatters where admitted |
| `developer.v2c_addepi` | `v2c_addepi` | 0.4.0 | 0.5.0 | none; the V2C ADD always takes the residual-touch entry |
| `developer.qwen4_lane_allrows` | `qwen4_lane_allrows` | 0.4.5 | 0.5.0 | none; on by arch (exact gfx1201 or gfx942); no kill switch |
| `developer.qwen4_lane_allrows_moe` | `qwen4_lane_allrows_moe` | 0.4.5 | 0.5.0 | none; on by arch (exact gfx1201 or gfx942); no kill switch |
| `developer.qwen4_lane_hc_allrows` | `qwen4_lane_hc_allrows` | 0.4.5 | 0.5.0 | none; on by arch (exact gfx1201 or gfx942); no kill switch |
| `developer.verify_v64` | `verify_v64` | 0.4.5 | 0.5.0 | none; the verify GEMM always takes the wave64 variant where admitted |
| `kernel.gfx12_gdn_pre_fused` | `gfx12_gdn_pre_fused` | 0.4.0 | 0.5.0 | none; exact gfx1201 always runs the fused GDN preamble (byte-identical) |
| `developer.gfx12_gdn_pre_fused` | `gfx12_gdn_pre_fused` | 0.4.0 | 0.5.0 | none; exact gfx1201 always runs the fused GDN preamble (byte-identical) |
| `kernel.gfx12_silu_quant_fused` | `gfx12_silu_quant_fused` | 0.4.0 | 0.5.0 | none; exact gfx1201 IU4 always fuses the quantiser into the SwiGLU producer (bit-identical) |
| `developer.gfx12_silu_quant_fused` | `gfx12_silu_quant_fused` | 0.4.0 | 0.5.0 | none; exact gfx1201 IU4 always fuses the quantiser into the SwiGLU producer (bit-identical) |
| `kernel.gfx12_producer_quant_fused` | `gfx12_producer_quant_fused` | 0.4.0 | 0.5.0 | none; exact gfx1201 always fuses the quantiser into the admitted producers (bit-identical) |
| `developer.gfx12_producer_quant_fused` | `gfx12_producer_quant_fused` | 0.4.0 | 0.5.0 | none; exact gfx1201 always fuses the quantiser into the admitted producers (bit-identical) |
| `kernel.g12_norm` | `g12_norm` | 0.4.0 | 0.5.0 | none; exact gfx1201 always launches the _v2 norm producers (bit-identical) |
| `developer.g12_norm` | `g12_norm` | 0.4.0 | 0.5.0 | none; exact gfx1201 always launches the _v2 norm producers (bit-identical) |
| `kernel.g12_dec_norm` | `g12_dec_norm` | 0.4.0 | 0.5.0 | none; exact gfx1201 and gfx1151 always launch the multi-workgroup decode norms (bit-identical) |
| `developer.g12_dec_norm` | `g12_dec_norm` | 0.4.0 | 0.5.0 | none; exact gfx1201 and gfx1151 always launch the multi-workgroup decode norms (bit-identical) |
| `kernel.gfx1100_dec_norm` | `gfx1100_dec_norm` | 0.4.0 | 0.5.0 | none; exact gfx1100 always launches the multi-workgroup decode norms (bit-identical) |
| `developer.gfx1100_dec_norm` | `gfx1100_dec_norm` | 0.4.0 | 0.5.0 | none; exact gfx1100 always launches the multi-workgroup decode norms (bit-identical) |
| `kernel.gfx11_producer_quant_fused` | `gfx11_producer_quant_fused` | 0.4.0 | 0.5.0 | none; exact gfx1100 and gfx1151 always fuse the quantiser into the admitted producers (bit-identical) |
| `developer.gfx11_producer_quant_fused` | `gfx11_producer_quant_fused` | 0.4.0 | 0.5.0 | none; exact gfx1100 and gfx1151 always fuse the quantiser into the admitted producers (bit-identical) |
| `kernel.gfx12_fp8_stream` | `gfx12_fp8_stream` | 0.4.0 | 0.5.0 | none; exact gfx1201 always fuses the MQ4v2 FP8 pre-pass into the producers (byte-identical) |
| `developer.gfx12_fp8_stream` | `gfx12_fp8_stream` | 0.4.0 | 0.5.0 | none; exact gfx1201 always fuses the MQ4v2 FP8 pre-pass into the producers (byte-identical) |
| `kernel.gfx12_fa_packet` | `gfx12_fa_packet` | 0.4.0 | 0.5.0 | none; exact gfx1201 always takes the packet-minimal Q128 FA2 body (exact arithmetic) |
| `developer.gfx12_fa_packet` | `gfx12_fa_packet` | 0.4.0 | 0.5.0 | none; exact gfx1201 always takes the packet-minimal Q128 FA2 body (exact arithmetic) |
| `kernel.attn_qresident_v2` | `attn_qresident_v2` | 0.4.0 | 0.5.0 | none; the gfx1201 Q-resident FA2 route always takes the v2 schedule (bit-exact) |
| `developer.attn_qresident_v2` | `attn_qresident_v2` | 0.4.0 | 0.5.0 | none; the gfx1201 Q-resident FA2 route always takes the v2 schedule (bit-exact) |
| `kernel.draft_shared_qkv_rotation` | `draft_shared_qkv_rotation` | 0.4.2 | 0.5.0 | none; exact gfx1100 always rotates the draft Q/K/V input once (bit-identical) |
| `developer.draft_shared_qkv_rotation` | `draft_shared_qkv_rotation` | 0.4.2 | 0.5.0 | none; exact gfx1100 always rotates the draft Q/K/V input once (bit-identical) |
| `kernel.draft_shared_ffn_rotation` | `draft_shared_ffn_rotation` | 0.4.2 | 0.5.0 | none; exact gfx1100 always rotates the draft FFN input once (bit-identical) |
| `developer.draft_shared_ffn_rotation` | `draft_shared_ffn_rotation` | 0.4.2 | 0.5.0 | none; exact gfx1100 always rotates the draft FFN input once (bit-identical) |
| `kernel.draft_shared_ctx_kv_rotation` | `draft_shared_ctx_kv_rotation` | 0.4.2 | 0.5.0 | none; exact gfx1100 always rotates the draft context input once (bit-identical) |
| `developer.draft_shared_ctx_kv_rotation` | `draft_shared_ctx_kv_rotation` | 0.4.2 | 0.5.0 | none; exact gfx1100 always rotates the draft context input once (bit-identical) |
| `developer.gdn_kkt_batched` | `gdn_kkt_batched` | 0.4.0 | 0.5.0 | none; exact gfx1201 always runs one KKT launch per layer (byte-identical) |
| `developer.gfx1151_gdn_scan` | `gfx1151_gdn_scan` | 0.4.0 | 0.5.0 | none; exact gfx1151 always runs gdn_chunk_scan_gfx1151 for F32 scan output (bit-exact) |
| `developer.gfx1151_xlds` | `gfx1151_xlds` | 0.4.2 | 0.5.0 | none; exact gfx1151 always takes the 1..=16-row GEMM twins where admitted (identical outputs) |
| `developer.qwen4_gdn_chain_fuse` | `qwen4_gdn_chain_fuse` | 0.4.3 | 0.5.0 | none; exact gfx1201 always runs the fused dense-GDN producer (byte-identical) |
| `developer.batched_head` | `batched_head` | 0.4.5 | 0.5.0 | none; exact gfx1201 multi-slot decode always batches the LM head (byte-identical) |
| `developer.raon_gfx1100_down_producer` | `raon_gfx1100_down_producer` | 0.4.5 | 0.5.0 | none; exact gfx1100 always runs the fused grouped down producer (bytewise the chain) |
| `developer.qwen4_ep_vocab_shard` | `qwen4_ep_vocab_shard` | 0.4.5 | 0.5.0 | none; EP2 over two gfx1201 cards always shards the LM head where admitted (bitwise the whole head) |
| `kernel.gfx12_gdn_chunk_scan` | `gfx12_gdn_chunk_scan` | 0.4.0 | 0.5.0 | none; the arch default applies (on for gfx1100, gfx1151 and gfx1201) |

<!-- lifecycle-table:begin (generated by scripts/check-lifecycle.py --write) -->

**Count:** 366 schema keys, plus the `developer.<name>` namespace.

| Key | Legacy key | Env | Lifecycle |
|---|---|---|---|
| `attention.ck_runtime_lib` | `ck_runtime_lib` | `HIPFIRE_FLASH_ATTN_CK_LIB` | experimental |
| `attention.ck_workspace_bytes` | `ck_workspace_bytes` | `HIPFIRE_FLASH_ATTN_CK_WORKSPACE_BYTES` | experimental |
| `attention.fa_qresident_pm` | `fa_qresident_pm` | `HIPFIRE_FA_QRESIDENT_PM` | experimental |
| `attention.flash` | `flash_mode` | `HIPFIRE_ATTN_FLASH` | stable |
| `attention.flash_prefill` | `flash_prefill` | `HIPFIRE_FLASH_PREFILL` | experimental |
| `attention.qwen4_qsa_pooled_bf16` | `qwen4_qsa_pooled_bf16` | `HIPFIRE_QWEN4_QSA_POOLED_BF16` | experimental |
| `attention.qwen4_qsa_wmma_gather` | `qwen4_qsa_wmma_gather` | `HIPFIRE_QWEN4_QSA_WMMA_GATHER` | experimental |
| `attention.raon_mirror_q8` | `raon_mirror_q8` | `HIPFIRE_RAON_MIRROR_Q8` | experimental |
| `attention.yarn_factor` | `yarn_factor` | `HIPFIRE_YARN_FACTOR` | stable |
| `decide.calibration.choice` | `decide_calibration_choice` |  | stable |
| `decide.calibration.noul` | `decide_calibration_noul` |  | stable |
| `decide.calibration.score` | `decide_calibration_score` |  | stable |
| `diagnostic.blob_force` | `blob_force` | `HIPFIRE_BLOB_FORCE` | experimental |
| `diagnostic.compiler.hipcc_extra_flags` | `hipcc_extra_flags` | `HIPFIRE_HIPCC_EXTRA_FLAGS` | experimental |
| `diagnostic.compiler.no_device_compiler` | `no_device_compiler` | `HIPFIRE_NO_DEVICE_COMPILER` | experimental |
| `diagnostic.draft_gemm_dump` | `draft_gemm_dump` | `HIPFIRE_DRAFT_GEMM_DUMP` | experimental |
| `diagnostic.draft_subphase` | `draft_subphase` | `HIPFIRE_DRAFT_SUBPHASE` | experimental |
| `diagnostic.dump_hidden` | `dump_hidden` | `HIPFIRE_DUMP_HIDDEN` | experimental |
| `diagnostic.ep_dump_pos` | `ep_dump_pos` | `HIPFIRE_EP_DUMP_POS` | experimental |
| `diagnostic.gemm_dump` | `gemm_dump` | `HIPFIRE_GEMM_DUMP` | experimental |
| `diagnostic.kernel.fp16_layer_max` | `fp16_layer_max` | `HIPFIRE_FP16_LAYER_MAX` | experimental |
| `diagnostic.kernel.fp16_layer_min` | `fp16_layer_min` | `HIPFIRE_FP16_LAYER_MIN` | experimental |
| `diagnostic.kernel.gate_up_variant` | `gate_up_variant` | `HIPFIRE_GATE_UP_VARIANT` | experimental |
| `diagnostic.kernel.gemv_rows` | `gemv_rows` | `HIPFIRE_GEMV_ROWS` | experimental |
| `diagnostic.kernel.gfx11_weight_load_policy` | `gfx11_weight_load_policy` | `HIPFIRE_GFX11_WEIGHT_LOAD_POLICY` | experimental |
| `diagnostic.kernel.gfx12_weight_load_policy` | `gfx12_weight_load_policy` | `HIPFIRE_GFX12_WEIGHT_LOAD_POLICY` | experimental |
| `diagnostic.kernel.gfx942_mfma_prefill` | `gfx942_mfma_prefill` | `HIPFIRE_GFX942_MFMA_PREFILL` | experimental |
| `diagnostic.kernel.hfq3_mmq_layer_max` | `hfq3_mmq_layer_max` | `HIPFIRE_HFQ3_MMQ_LAYER_MAX` | experimental |
| `diagnostic.kernel.hfq3_mmq_layer_min` | `hfq3_mmq_layer_min` | `HIPFIRE_HFQ3_MMQ_LAYER_MIN` | experimental |
| `diagnostic.kernel.lloyd_mb4` | `lloyd_mb4` | `HIPFIRE_LLOYD_MB4` | experimental |
| `diagnostic.kernel.mmq_min_batch` | `mmq_min_batch` | `HIPFIRE_MMQ_MIN_BATCH` | experimental |
| `diagnostic.kernel.mq3_mb4` | `mq3_mb4` | `HIPFIRE_MQ3_MB4` | experimental |
| `diagnostic.kernel.rdna2_variant` | `rdna2_variant` | `HIPFIRE_RDNA2_VARIANT` | experimental |
| `diagnostic.kernel.rocblas_min_batch` | `rocblas_min_batch` | `HIPFIRE_ROCBLAS_MIN_BATCH` | experimental |
| `diagnostic.kernel.wo_wmma_variant` | `wo_wmma_variant` | `HIPFIRE_WO_WMMA_VARIANT` | experimental |
| `diagnostic.mmq_quantize_only` | `mmq_diag_quantize_only` | `HIPFIRE_MMQ_DIAG_QUANTIZE_ONLY` | experimental |
| `diagnostic.prompt_heat_json` | `prompt_heat_json` | `HIPFIRE_PROMPT_HEAT_JSON` | experimental |
| `diagnostic.prompt_heat_limit` | `prompt_heat_limit` | `HIPFIRE_PROMPT_HEAT_LIMIT` | experimental |
| `diagnostic.prompt_token_heat` | `prompt_token_heat` | `HIPFIRE_PROMPT_TOKEN_HEAT` | experimental |
| `diagnostic.qkv_bias` | `fuse_qkv_bias_debug` | `HIPFIRE_FUSE_QKV_BIAS_DEBUG` | experimental |
| `diagnostic.replay.dispatch_profile` | `replay_dispatch_profile` | `HIPFIRE_REDLINE_DISPATCH_PROFILE` | experimental |
| `diagnostic.replay.gfx1151_entry_acquire` | `gfx1151_pm4_entry_acquire` | `HIPFIRE_GFX1151_PM4_ENTRY_ACQUIRE` | experimental |
| `diagnostic.replay.gfx1151_initiator` | `gfx1151_pm4_initiator` | `HIPFIRE_GFX1151_PM4_INITIATOR` | experimental |
| `diagnostic.replay.gfx1151_interleave` | `gfx1151_pm4_interleave` | `HIPFIRE_GFX1151_PM4_INTERLEAVE` | experimental |
| `diagnostic.replay.gfx1151_resource_limits` | `gfx1151_pm4_resource_limits` | `HIPFIRE_GFX1151_PM4_RESOURCE_LIMITS` | experimental |
| `diagnostic.replay.manual_capture` | `replay_manual_capture` | `HIPFIRE_REPLAY_MANUAL_CAPTURE` | experimental |
| `diagnostic.replay.pm4_acquire_policy` | `replay_pm4_acquire_policy` | `HIPFIRE_REPLAY_PM4_ACQUIRE_POLICY` | experimental |
| `diagnostic.replay.pm4_dynamic_grid` | `replay_pm4_dynamic_grid` | `HIPFIRE_REPLAY_PM4_DYNAMIC_GRID` | experimental |
| `diagnostic.replay.pm4_kernarg_pool` | `replay_pm4_kernarg_pool` | `HIPFIRE_PM4_KERNARG_POOL` | experimental |
| `diagnostic.replay.pm4_max_parallel_phases` | `replay_pm4_max_parallel_phases` | `HIPFIRE_REPLAY_PM4_MAX_PARALLEL_PHASES` | experimental |
| `diagnostic.replay.pm4_min_parallel_width` | `replay_pm4_min_parallel_width` | `HIPFIRE_REPLAY_PM4_MIN_PARALLEL_WIDTH` | experimental |
| `diagnostic.replay.pm4_min_parallel_workgroups` | `replay_pm4_min_parallel_workgroups` | `HIPFIRE_REPLAY_PM4_MIN_PARALLEL_WORKGROUPS` | experimental |
| `diagnostic.replay.pm4_native_phases` | `replay_pm4_native_phases` | `HIPFIRE_REPLAY_PM4_NATIVE_PHASES` | experimental |
| `diagnostic.replay.pm4_queues` | `replay_pm4_queues` | `HIPFIRE_REPLAY_PM4_QUEUES` | experimental |
| `diagnostic.replay.pm4_register_policy` | `replay_pm4_stateful` | `HIPFIRE_REPLAY_PM4_STATEFUL` | experimental |
| `diagnostic.replay.pm4_wait_policy` | `replay_pm4_wait_policy` | `HIPFIRE_REPLAY_PM4_WAIT_POLICY` | experimental |
| `diagnostic.replay.pool_debug` | `replay_pool_debug` | `HIPFIRE_REDLINE_POOL_DEBUG` | experimental |
| `diagnostic.replay.route_proof_log` | `replay_route_proof_log` | `HIPFIRE_REPLAY_ROUTE_PROOF_LOG` | experimental |
| `experimental.budget_alert` | `experimental_budget_alert` | `HIPFIRE_EXPERIMENTAL_BUDGET_ALERT` | experimental |
| `experimental.graph.ar` | `graph_ar` | `HIPFIRE_AR_GRAPH` | experimental |
| `experimental.graph.forward` | `graph_forward` | `HIPFIRE_GRAPH` | experimental |
| `fusions.force_unfused` | `force_unfused` | `HIPFIRE_FORCE_UNFUSED` | experimental |
| `fusions.npu_trunk` | `npu_trunk` | `HIPFIRE_QWEN4_NPU_TRUNK` | experimental |
| `fusions.npu_trunk_calibration` | `npu_trunk_calibration` | `HIPFIRE_QWEN4_NPU_TRUNK_CAL` | experimental |
| `fusions.qwen35_npu_trunk` | `qwen35_npu_trunk` | `HIPFIRE_QWEN35_NPU_TRUNK` | experimental |
| `generation.engine_loop` | `engine_loop` | `HIPFIRE_ENGINE_LOOP` | experimental |
| `generation.loop_guard_threshold` | `ngram_loop_threshold` | `HIPFIRE_NGRAM_LOOP_THRESHOLD` | stable |
| `generation.loop_guard_window` | `ngram_window` | `HIPFIRE_NGRAM_WINDOW` | stable |
| `generation.max_tokens` | `max_tokens` |  | stable |
| `generation.min_p` | `min_p` |  | stable |
| `generation.presence_penalty` | `presence_penalty` |  | stable |
| `generation.repeat_penalty` | `repeat_penalty` |  | stable |
| `generation.temperature` | `temperature` |  | stable |
| `generation.top_k` | `top_k` |  | stable |
| `generation.top_p` | `top_p` |  | stable |
| `hardware.allow_mixed_arch` | `allow_mixed_arch` | `HIPFIRE_ALLOW_MIXED_ARCH` | stable |
| `hardware.deepseek4_compute_placement` | `deepseek4_compute_placement` |  | stable |
| `hardware.devices` | `devices` | `HIPFIRE_DEVICES` | stable |
| `hardware.tp_use_rccl` | `tp_use_rccl` | `HIPFIRE_TP_USE_RCCL` | stable |
| `hardware.uniform_vram_tolerance_gb` | `uniform_vram_tolerance_gb` | `HIPFIRE_UNIFORM_VRAM_TOLERANCE_GB` | stable |
| `image.decode` | `image_decode` | `HIPFIRE_IMAGE_DECODE` | stable |
| `kernel.a4_slab` | `a4_slab` | `HIPFIRE_A4_SLAB` | experimental |
| `kernel.attn_qresident` | `attn_qresident` | `HIPFIRE_ATTN_QRESIDENT` | stable |
| `kernel.calib_force_bf16` | `calib_force_bf16` | `HIPFIRE_CALIB_BF16` | experimental |
| `kernel.cb_verify_chunk128` | `cb_verify_chunk128` | `HIPFIRE_CB_VERIFY_CHUNK128` | experimental |
| `kernel.cb_verify_pm` | `cb_verify_pm` | `HIPFIRE_CB_VERIFY_PM` | experimental |
| `kernel.conv_qknorm` | `conv_qknorm` | `HIPFIRE_CONV_QKNORM` | experimental |
| `kernel.deepseek4_attn_topk_direct` | `deepseek4_attn_topk_direct` | `HIPFIRE_DEEPSEEK4_ATTN_TOPK_DIRECT` | experimental |
| `kernel.deepseek4_graph` | `deepseek4_graph` | `HIPFIRE_DEEPSEEK4_GRAPH` | experimental |
| `kernel.deepseek4_wo_q8_wmma` | `deepseek4_wo_q8_wmma` | `HIPFIRE_DEEPSEEK4_WO_Q8_WMMA` | experimental |
| `kernel.deterministic` | `deterministic` | `HIPFIRE_DETERMINISTIC` | experimental |
| `kernel.dot2_gemv` | `dot2_gemv` | `HIPFIRE_DOT2_GEMV` | experimental |
| `kernel.draft_collapse_off` | `draft_collapse_off` | `HIPFIRE_DRAFT_COLLAPSE_OFF` | experimental |
| `kernel.fa2_lloydv_q16` | `fa2_lloydv_q16` | `HIPFIRE_FA2_LLOYDV_Q16` | experimental |
| `kernel.flash_partials_batch` | `flash_partials_batch` | `HIPFIRE_FLASH_PARTIALS_BATCH` | experimental |
| `kernel.fn_lane_pm_rows` | `fn_lane_pm_rows` | `HIPFIRE_FN_LANE_PM_ROWS` | experimental |
| `kernel.fp16` | `fp16` | `HIPFIRE_FP16` | stable |
| `kernel.fp8_wmma` | `fp8_wmma` | `HIPFIRE_FP8_WMMA` | experimental |
| `kernel.g12_a4c2` | `g12_a4c2` | `HIPFIRE_G12_A4C2` | stable |
| `kernel.gate_up_bt` | `gate_up_bt` | `HIPFIRE_GATE_UP_BT` | experimental |
| `kernel.gate_up_nosync` | `gate_up_nosync` | `HIPFIRE_GATE_UP_NOSYNC` | experimental |
| `kernel.gateup_ldsstage` | `gateup_ldsstage` | `HIPFIRE_GATEUP_LDSSTAGE` | experimental |
| `kernel.gcn5_wave64_hybrid` | `gcn5_wave64_hybrid` | `HIPFIRE_GCN5_WAVE64_HYBRID` | experimental |
| `kernel.gdn_compact2` | `gdn_compact2` | `HIPFIRE_GDN_COMPACT2` | experimental |
| `kernel.gemma4_batched_embedding_prefill` | `gemma4_batched_embedding_prefill` | `HIPFIRE_GEMMA4_BATCHED_EMBEDDING_PREFILL` | experimental |
| `kernel.gemma4_ple_activation_fused_prefill` | `gemma4_ple_activation_fused_prefill` | `HIPFIRE_GEMMA4_PLE_ACTIVATION_FUSED_PREFILL` | experimental |
| `kernel.gemma4_ple_batched_prefill` | `gemma4_ple_batched_prefill` | `HIPFIRE_GEMMA4_PLE_BATCHED_PREFILL` | experimental |
| `kernel.gemma4_ple_branch_batched_prefill` | `gemma4_ple_branch_batched_prefill` | `HIPFIRE_GEMMA4_PLE_BRANCH_BATCHED_PREFILL` | experimental |
| `kernel.gemma4_q8_fused_prefill` | `gemma4_q8_fused_prefill` | `HIPFIRE_GEMMA4_Q8_FUSED_PREFILL` | experimental |
| `kernel.gemv_dp4a` | `gemv_dp4a` | `HIPFIRE_GEMV_DP4A` | stable |
| `kernel.gemv_prefetch` | `gemv_prefetch` | `HIPFIRE_GEMV_PREFETCH` | stable |
| `kernel.gfx1100_dflash_snapshot_overlap` | `gfx1100_dflash_snapshot_overlap` | `HIPFIRE_GFX1100_DFLASH_SNAPSHOT_OVERLAP` | stable |
| `kernel.gfx1100_fa2_split_verify` | `gfx1100_fa2_split_verify` | `HIPFIRE_GFX1100_FA2_SPLIT_VERIFY` | stable |
| `kernel.gfx1100_q8x_verify` | `gfx1100_q8x_verify` | `HIPFIRE_GFX1100_Q8X_VERIFY` | experimental |
| `kernel.gfx1100_router_w64` | `gfx1100_router_w64` | `HIPFIRE_GFX1100_ROUTER_W64` | experimental |
| `kernel.gfx1100_wmma_verify_attn` | `gfx1100_wmma_verify_attn` | `HIPFIRE_GFX1100_WMMA_VERIFY_ATTN` | experimental |
| `kernel.gfx11_a4_candidates` | `gfx11_a4_candidates` | `HIPFIRE_GFX11_A4_CANDIDATES` | experimental |
| `kernel.gfx11_a8_prefill` | `gfx11_a8_prefill` | `HIPFIRE_GFX11_A8_PREFILL` | experimental |
| `kernel.gfx11_fa2_prefill` | `gfx11_fa2_prefill` | `HIPFIRE_GFX11_FA2_PREFILL` | stable |
| `kernel.gfx11_iu4_gridspec` | `gfx11_iu4_gridspec` | `HIPFIRE_GFX11_IU4_GRIDSPEC` | stable |
| `kernel.gfx11_iu4_shape` | `gfx11_iu4_shape` | `HIPFIRE_GFX11_IU4_SHAPE` | experimental |
| `kernel.gfx11_mmq_x128` | `gfx11_mmq_x128` | `HIPFIRE_GFX11_MMQ_X128` | experimental |
| `kernel.gfx11_q8_fa2_wide` | `gfx11_q8_fa2_wide` | `HIPFIRE_GFX11_Q8_FA2_WIDE` | experimental |
| `kernel.gfx12_fa2_prefill` | `gfx12_fa2_prefill` | `HIPFIRE_GFX12_FA2_PREFILL` | stable |
| `kernel.gfx12_fa_prep_fp8q` | `gfx12_fa_prep_fp8q` | `HIPFIRE_GFX12_FA_PREP_FP8Q` | stable |
| `kernel.gfx12_fa_prep_fused` | `gfx12_fa_prep_fused` | `HIPFIRE_GFX12_FA_PREP_FUSED` | stable |
| `kernel.gfx12_gate_up_tile_loop` | `gfx12_gate_up_tile_loop` | `HIPFIRE_GFX12_GATE_UP_TILE_LOOP` | experimental |
| `kernel.gfx12_mq4v2_fp8_gateup` | `gfx12_mq4v2_fp8_gateup` | `HIPFIRE_GFX12_MQ4V2_FP8_GATEUP` | stable |
| `kernel.gfx12_mq4v2_fp8_qkv` | `gfx12_mq4v2_fp8_qkv` | `HIPFIRE_GFX12_MQ4V2_FP8_QKV` | stable |
| `kernel.gfx12_mq4v2_fp8_qkvza` | `gfx12_mq4v2_fp8_qkvza` | `HIPFIRE_GFX12_MQ4V2_FP8_QKVZA` | stable |
| `kernel.gfx12_mq4v2_fp8_resid` | `gfx12_mq4v2_fp8_resid` | `HIPFIRE_GFX12_MQ4V2_FP8_RESID` | stable |
| `kernel.gfx12_mq4v2_fp8_v2` | `gfx12_mq4v2_fp8_v2` | `HIPFIRE_GFX12_MQ4V2_FP8_V2` | stable |
| `kernel.gfx12_mq4v2_gateup_k5120` | `gfx12_mq4v2_gateup_k5120` | `HIPFIRE_GFX12_MQ4V2_GATEUP_K5120` | experimental |
| `kernel.gfx942_gemv_v2` | `gfx942_gemv_v2` | `HIPFIRE_GFX942_GEMV_V2` | experimental |
| `kernel.gfx942_gemv_v3` | `gfx942_gemv_v3` | `HIPFIRE_GFX942_GEMV_V3` | experimental |
| `kernel.gfx942_lds_gemv` | `gfx942_lds_gemv` | `HIPFIRE_GFX942_LDS_GEMV` | experimental |
| `kernel.gfx942_rmsnorm_split` | `gfx942_rmsnorm_split` | `HIPFIRE_GFX942_RMSNORM_SPLIT` | experimental |
| `kernel.hfq3_dp4a` | `hfq3_dp4a` | `HIPFIRE_HFQ3_DP4A` | experimental |
| `kernel.hfq3_mmq` | `hfq3_mmq` | `HIPFIRE_HFQ3_MMQ` | experimental |
| `kernel.hfq4_mmq_gfx906_y64` | `hfq4_mmq_gfx906_y64` | `HIPFIRE_HFQ4_MMQ_GFX906_Y64` | experimental |
| `kernel.hfq4_mmq_rdna2` | `hfq4_mmq_rdna2` | `HIPFIRE_HFQ4_MMQ_RDNA2` | experimental |
| `kernel.hfq4g128_mmq` | `hfq4g128_mmq` | `HIPFIRE_HFQ4G128_MMQ` | stable |
| `kernel.hidden_scatter_fuse_off` | `hidden_scatter_fuse_off` | `HIPFIRE_HIDDEN_SCATTER_FUSE_OFF` | experimental |
| `kernel.iu4_prefill` | `iu4_prefill` | `HIPFIRE_IU4_PREFILL` | stable |
| `kernel.lloyd_force_baseline` | `lloyd_force_baseline` | `HIPFIRE_LLOYD_FORCE_BASELINE` | experimental |
| `kernel.lm_head_f16` | `lm_head_f16` | `HIPFIRE_LM_HEAD_F16` | stable |
| `kernel.lm_head_overwrite` | `lm_head_overwrite` | `HIPFIRE_LM_HEAD_OVERWRITE` | experimental |
| `kernel.mmq` | `mmq` | `HIPFIRE_MMQ` | stable |
| `kernel.moe_down_combine_vec4` | `moe_down_combine_vec4` | `HIPFIRE_MOE_DOWN_COMBINE_VEC4` | experimental |
| `kernel.moe_grouped_4w` | `moe_grouped_4w` | `HIPFIRE_MOE_GROUPED_4W` | experimental |
| `kernel.moe_grouped_i8` | `moe_grouped_i8` | `HIPFIRE_MOE_GROUPED_I8` | experimental |
| `kernel.moe_grouped_i8_k4` | `moe_grouped_i8_k4` | `HIPFIRE_MOE_GROUPED_I8_K4` | experimental |
| `kernel.moe_grouped_i8_k4_gfx12` | `moe_grouped_i8_k4_gfx12` | `HIPFIRE_MOE_GROUPED_I8_K4_GFX12` | experimental |
| `kernel.moe_grouped_i8_k8` | `moe_grouped_i8_k8` | `HIPFIRE_MOE_GROUPED_I8_K8` | experimental |
| `kernel.moe_grouped_m2` | `moe_grouped_m2` | `HIPFIRE_MOE_GROUPED_M2` | experimental |
| `kernel.moe_hfq6_i8` | `moe_hfq6_i8` | `HIPFIRE_MOE_HFQ6_I8` | experimental |
| `kernel.moe_hfq6_v2` | `moe_hfq6_v2` | `HIPFIRE_MOE_HFQ6_V2` | experimental |
| `kernel.moe_mq6_admit` | `moe_mq6_admit` | `HIPFIRE_MOE_MQ6_ADMIT` | experimental |
| `kernel.mq3v25_a4` | `mq3v25_a4` | `HIPFIRE_MQ3V25_A4` | experimental |
| `kernel.mq4g128v2_ninepath_pf` | `mq4g128v2_ninepath_pf` | `HIPFIRE_MQ4G128V2_NINEPATH_PF` | experimental |
| `kernel.mq4v2_gate_up_tight_grid` | `mq4v2_gate_up_tight_grid` | `HIPFIRE_MQ4V2_GATE_UP_TIGHT_GRID` | experimental |
| `kernel.mq4v2_gateup_k5120` | `mq4v2_gateup_k5120` | `HIPFIRE_MQ4V2_GATEUP_K5120` | stable |
| `kernel.mq6_i8` | `mq6_i8` | `HIPFIRE_MQ6_I8` | experimental |
| `kernel.mq6_rows_split` | `mq6_rows_split` | `HIPFIRE_MQ6_ROWS_SPLIT` | experimental |
| `kernel.npu_spillover` | `npu_spillover` | `HIPFIRE_NPU_SPILLOVER` | experimental |
| `kernel.pm_decode` | `pm_decode` | `HIPFIRE_PM_DECODE` | experimental |
| `kernel.prefill_batched` | `prefill_batched` | `HIPFIRE_PREFILL_BATCHED` | stable |
| `kernel.q8_batched_legacy` | `q8_batched_legacy` | `HIPFIRE_Q8_BATCHED_LEGACY` | experimental |
| `kernel.qkvza_split_tail` | `qkvza_split_tail` | `HIPFIRE_QKVZA_SPLIT_TAIL` | experimental |
| `kernel.qwen4_decode_head_fuse` | `qwen4_decode_head_fuse` | `HIPFIRE_QWEN4_DECODE_HEAD_FUSE` | experimental |
| `kernel.qwen4_decode_zba_x3` | `qwen4_decode_zba_x3` | `HIPFIRE_QWEN4_DECODE_ZBA_X3` | experimental |
| `kernel.qwen4_draft_glue_fold` | `qwen4_draft_glue_fold` | `HIPFIRE_QWEN4_DRAFT_GLUE_FOLD` | experimental |
| `kernel.qwen4_draft_topk8_rows` | `qwen4_draft_topk8_rows` | `HIPFIRE_QWEN4_DRAFT_TOPK8_ROWS` | experimental |
| `kernel.qwen4_ep_pmask_implicit_zero` | `qwen4_ep_pmask_implicit_zero` | `HIPFIRE_QWEN4_EP_PMASK_IMPLICIT_ZERO` | experimental |
| `kernel.qwen4_ffn_clear_absorb` | `qwen4_ffn_clear_absorb` | `HIPFIRE_QWEN4_FFN_CLEAR_ABSORB` | experimental |
| `kernel.qwen4_ffn_clear_absorb_rows` | `qwen4_ffn_clear_absorb_rows` | `HIPFIRE_QWEN4_FFN_CLEAR_ABSORB_ROWS` | experimental |
| `kernel.qwen4_gdn_conv_qknorm` | `qwen4_gdn_conv_qknorm` | `HIPFIRE_QWEN4_GDN_CONV_QKNORM` | experimental |
| `kernel.qwen4_gdn_i8_fuse` | `qwen4_gdn_i8_fuse` | `HIPFIRE_QWEN4_GDN_I8_FUSE` | experimental |
| `kernel.qwen4_gdn_lanes` | `qwen4_gdn_lanes` | `HIPFIRE_QWEN4_GDN_LANES` | experimental |
| `kernel.qwen4_hc_fuse` | `qwen4_hc_fuse` | `HIPFIRE_QWEN4_HC_FUSE` | experimental |
| `kernel.qwen4_hc_row_fold` | `qwen4_hc_row_fold` | `HIPFIRE_QWEN4_HC_ROW_FOLD` | experimental |
| `kernel.qwen4_hc_up_tile` | `qwen4_hc_up_tile` | `HIPFIRE_QWEN4_HC_UP_TILE` | experimental |
| `kernel.qwen4_hc_up_v2` | `qwen4_hc_up_v2` | `HIPFIRE_QWEN4_HC_UP_V2` | experimental |
| `kernel.qwen4_lane_commit_fill` | `qwen4_lane_commit_fill` | `HIPFIRE_QWEN4_LANE_COMMIT_FILL` | experimental |
| `kernel.qwen4_lane_prepare_async` | `qwen4_lane_prepare_async` | `HIPFIRE_QWEN4_LANE_PREPARE_ASYNC` | experimental |
| `kernel.qwen4_moe_combine_inline_order` | `qwen4_moe_combine_inline_order` | `HIPFIRE_QWEN4_MOE_COMBINE_INLINE_ORDER` | experimental |
| `kernel.qwen4_moe_combine_zinit` | `qwen4_moe_combine_zinit` | `HIPFIRE_QWEN4_MOE_COMBINE_ZINIT` | experimental |
| `kernel.qwen4_moe_down_r4` | `qwen4_moe_down_r4` | `HIPFIRE_QWEN4_MOE_DOWN_R4` | experimental |
| `kernel.qwen4_moe_ep_a8` | `qwen4_moe_ep_a8` | `HIPFIRE_QWEN4_MOE_EP_A8` | experimental |
| `kernel.qwen4_moe_iu4_layers` | `qwen4_moe_iu4_layers` | `HIPFIRE_QWEN4_MOE_IU4_LAYERS` | experimental |
| `kernel.qwen4_moe_scatter_scan` | `qwen4_moe_scatter_scan` | `HIPFIRE_QWEN4_MOE_SCATTER_SCAN` | experimental |
| `kernel.qwen4_penalty_prepass` | `qwen4_penalty_prepass` | `HIPFIRE_QWEN4_PENALTY_PREPASS` | experimental |
| `kernel.qwen4_ple_fuse` | `qwen4_ple_fuse` | `HIPFIRE_QWEN4_PLE_FUSE` | experimental |
| `kernel.qwen4_qsa_lanes` | `qwen4_qsa_lanes` | `HIPFIRE_QWEN4_QSA_LANES` | experimental |
| `kernel.qwen4_router_fast` | `qwen4_router_fast` | `HIPFIRE_QWEN4_ROUTER_FAST` | experimental |
| `kernel.qwen4_shared_down_fuse` | `qwen4_shared_down_fuse` | `HIPFIRE_QWEN4_SHARED_DOWN_FUSE` | experimental |
| `kernel.raon_prefill` | `raon_prefill` | `HIPFIRE_RAON_PREFILL` | experimental |
| `kernel.raon_railgun` | `raon_railgun` | `HIPFIRE_RAON_RAILGUN` | experimental |
| `kernel.raon_shared_ffn` | `raon_shared_ffn` | `HIPFIRE_RAON_SHARED_FFN` | experimental |
| `kernel.rdna3_hfq4_lm_head_k2048` | `rdna3_hfq4_lm_head_k2048` | `HIPFIRE_RDNA3_HFQ4_LM_HEAD_K2048` | experimental |
| `kernel.rdna3_hfq4_moe_gate_up_k2048` | `rdna3_hfq4_moe_gate_up_k2048` | `HIPFIRE_RDNA3_HFQ4_MOE_GATE_UP_K2048` | experimental |
| `kernel.rdna3_hfq4_qkv_wave64` | `rdna3_hfq4_qkv_wave64` | `HIPFIRE_RDNA3_HFQ4_QKV_WAVE64` | experimental |
| `kernel.rdna3_hfq4_qkvza_2wave` | `rdna3_hfq4_qkvza_2wave` | `HIPFIRE_RDNA3_HFQ4_QKVZA_2WAVE` | experimental |
| `kernel.rdna3_hfq4_qkvza_hoist_x32` | `rdna3_hfq4_qkvza_hoist_x32` | `HIPFIRE_RDNA3_HFQ4_QKVZA_HOIST_X32` | experimental |
| `kernel.rdna3_hfq4_qkvza_k2048` | `rdna3_hfq4_qkvza_k2048` | `HIPFIRE_RDNA3_HFQ4_QKVZA_K2048` | experimental |
| `kernel.rdna3_hfq4_qkvza_ldsx8` | `rdna3_hfq4_qkvza_ldsx8` | `HIPFIRE_RDNA3_HFQ4_QKVZA_LDSX8` | experimental |
| `kernel.rdna3_hfq4_qkvza_reduce_chain` | `rdna3_hfq4_qkvza_reduce_chain` | `HIPFIRE_RDNA3_HFQ4_QKVZA_REDUCE_CHAIN` | experimental |
| `kernel.rdna3_hfq4_qkvza_wavepack4` | `rdna3_hfq4_qkvza_wavepack4` | `HIPFIRE_RDNA3_HFQ4_QKVZA_WAVEPACK4` | experimental |
| `kernel.rdna3_hfq4_residual_k2048` | `rdna3_hfq4_residual_k2048` | `HIPFIRE_RDNA3_HFQ4_RESIDUAL_K2048` | experimental |
| `kernel.rdna3_hfq4_residual_stage_x32` | `rdna3_hfq4_residual_stage_x32` | `HIPFIRE_RDNA3_HFQ4_RESIDUAL_STAGE_X32` | experimental |
| `kernel.rdna3_hfq4_sigmoid_buffer` | `rdna3_hfq4_sigmoid_buffer` | `HIPFIRE_RDNA3_HFQ4_SIGMOID_BUFFER` | experimental |
| `kernel.rdna3_hfq4_sigmoid_rows4` | `rdna3_hfq4_sigmoid_rows4` | `HIPFIRE_RDNA3_HFQ4_SIGMOID_ROWS4` | experimental |
| `kernel.rdna3_hfq4_sigmoid_tight_grid` | `rdna3_hfq4_sigmoid_tight_grid` | `HIPFIRE_RDNA3_HFQ4_SIGMOID_TIGHT_GRID` | experimental |
| `kernel.rdna3_rmsnorm_sign_const` | `rdna3_rmsnorm_sign_const` | `HIPFIRE_RDNA3_RMSNORM_SIGN_CONST` | experimental |
| `kernel.rdna3_rmsnorm_sign_lds` | `rdna3_rmsnorm_sign_lds` | `HIPFIRE_RDNA3_RMSNORM_SIGN_LDS` | experimental |
| `kernel.rdna3_rmsnorm_split` | `rdna3_rmsnorm_split` | `HIPFIRE_RDNA3_RMSNORM_SPLIT` | experimental |
| `kernel.rdna3_rmsnorm_vecsum` | `rdna3_rmsnorm_vecsum` | `HIPFIRE_RDNA3_RMSNORM_VECSUM` | experimental |
| `kernel.rdna3_rmsnorm_wavegrid` | `rdna3_rmsnorm_wavegrid` | `HIPFIRE_RDNA3_RMSNORM_WAVEGRID` | experimental |
| `kernel.residual_ldsstage` | `residual_ldsstage` | `HIPFIRE_RESIDUAL_LDSSTAGE` | experimental |
| `kernel.rmsnorm_mq_tight_lds` | `rmsnorm_mq_tight_lds` | `HIPFIRE_RMSNORM_MQ_TIGHT_LDS` | experimental |
| `kernel.rocblas_all_archs` | `rocblas_all_archs` | `HIPFIRE_ROCBLAS_ALL_ARCHS` | experimental |
| `kernel.rocblas_off` | `rocblas_off` | `HIPFIRE_ROCBLAS_OFF` | stable |
| `kernel.rope_interleaved_legacy` | `rope_interleaved_legacy` | `HIPFIRE_ROPE_INTERLEAVED_LEGACY` | experimental |
| `kernel.route_plan` | `route_plan` | `HIPFIRE_ROUTE_PLAN` | experimental |
| `kernel.t5_gpu` | `t5_gpu` | `HIPFIRE_T5_GPU` | experimental |
| `kernel.v2b_a4_epi` | `v2b_a4_epi` | `HIPFIRE_V2B_A4_EPI` | experimental |
| `kernel.verify_attn` | `verify_attn` | `HIPFIRE_VERIFY_ATTN` | stable |
| `kernel.verify_graph` | `verify_graph` | `HIPFIRE_VERIFY_GRAPH` | experimental |
| `kernel.wmma_batch_tiles` | `wmma_batch_tiles` | `HIPFIRE_WMMA_BATCH_TILES` | experimental |
| `kernel.wo_mmq` | `wo_mmq` | `HIPFIRE_WO_MMQ` | experimental |
| `memory.embed_host` | `embed_host` | `HIPFIRE_EMBED_HOST` | stable |
| `memory.gpu_layer_budget` | `gpu_layer_budget` | `HIPFIRE_GPU_LAYER_BUDGET` | stable |
| `memory.kv_adaptive` | `kv_adaptive` | `HIPFIRE_KV_ADAPTIVE` | stable |
| `memory.kv_backend` | `kv_backend` |  | stable |
| `memory.kv_cache` | `kv_cache` | `HIPFIRE_KV_MODE` | stable |
| `memory.kv_k` | `kv_k` |  | stable |
| `memory.kv_v` | `kv_v` |  | stable |
| `memory.max_seq` | `max_seq` |  | stable |
| `memory.mmq.screen` | `mmq_screen` | `HIPFIRE_MMQ_SCREEN` | stable |
| `memory.mmq.screen_threshold` | `mmq_screen_threshold` | `HIPFIRE_MMQ_SCREEN_THRESHOLD` | stable |
| `memory.moe_expert_budget` | `moe_expert_budget` | `HIPFIRE_MOE_EXPERT_BUDGET` | stable |
| `memory.moe_expert_cache` | `moe_expert_cache` | `HIPFIRE_MOE_EXPERT_CACHE` | experimental |
| `memory.moe_expert_cache_tail_bytes` | `moe_expert_cache_tail_bytes` | `HIPFIRE_MOE_EXPERT_CACHE_TAIL_BYTES` | experimental |
| `memory.offload_exec` | `offload_exec` | `HIPFIRE_OFFLOAD_EXEC` | stable |
| `memory.offload_passback_share` | `offload_passback_share` | `HIPFIRE_OFFLOAD_PASSBACK_SHARE` | stable |
| `memory.oom_guard` | `oom_guard` | `HIPFIRE_OOM_GUARD` | stable |
| `memory.page_eviction` | `page_eviction` | `HIPFIRE_PAGE_EVICTION` | experimental |
| `memory.ple_format` | `ple_format` | `HIPFIRE_PLE_FORMAT` | stable |
| `memory.ple_hot_store_bytes` | `ple_hot_store_bytes` | `HIPFIRE_PLE_HOT_STORE_BYTES` | stable |
| `memory.ple_load_fill_bytes` | `ple_load_fill_bytes` | `HIPFIRE_PLE_LOAD_FILL_BYTES` | stable |
| `memory.ple_prewarm_bytes` | `ple_prewarm_bytes` | `HIPFIRE_PLE_PREWARM_BYTES` | stable |
| `memory.prompt_cache_capacity` | `prompt_cache_capacity` | `HIPFIRE_PROMPT_CACHE_CAP` | stable |
| `memory.prompt_cache_unbounded` | `prompt_cache_unbounded` | `HIPFIRE_PROMPT_CACHE_UNBOUNDED` | experimental |
| `memory.qwen4_d2_mixed_cpwait` | `qwen4_d2_mixed_cpwait` | `HIPFIRE_QWEN4_D2_MIXED_CPWAIT` | experimental |
| `memory.qwen4_decode_share` | `qwen4_decode_share` | `HIPFIRE_QWEN4_DECODE_SHARE` | experimental |
| `memory.qwen4_expert_drop_zero` | `qwen4_expert_drop_zero` | `HIPFIRE_QWEN4_EXPERT_DROP_ZERO` | experimental |
| `memory.qwen4_expert_hotset_census_reserve` | `qwen4_expert_hotset_census_reserve` | `HIPFIRE_QWEN4_EXPERT_HOTSET_CENSUS_RESERVE` | experimental |
| `memory.qwen4_expert_hotset_gfx1100` | `qwen4_expert_hotset_gfx1100` | `HIPFIRE_QWEN4_EXPERT_HOTSET_GFX1100` | experimental |
| `memory.qwen4_expert_stage` | `qwen4_expert_stage` | `HIPFIRE_QWEN4_EXPERT_STAGE` | experimental |
| `memory.qwen4_s1_tier` | `qwen4_s1_tier` | `HIPFIRE_QWEN4_S1_TIER` | experimental |
| `memory.session_cache_bytes` | `session_cache_bytes` | `HIPFIRE_SESSION_CACHE_BYTES` | stable |
| `memory.session_cache_dir` | `session_cache_dir` | `HIPFIRE_SESSION_CACHE_DIR` | stable |
| `memory.session_cache_disk_bytes` | `session_cache_disk_bytes` | `HIPFIRE_SESSION_CACHE_DISK_BYTES` | stable |
| `memory.session_cache_host_bytes` | `session_cache_host_bytes` | `HIPFIRE_SESSION_CACHE_HOST_BYTES` | stable |
| `memory.state_quant` | `state_quant` | `HIPFIRE_STATE_QUANT` | stable |
| `memory.unsafe_wsl_vmm_kv` | `unsafe_wsl_vmm_kv` | `HIPFIRE_UNSAFE_WSL_VMM_KV` | experimental |
| `memory.widened_pbs_grow_only` | `widened_pbs_grow_only` | `HIPFIRE_WIDENED_PBS_GROW_ONLY` | experimental |
| `model.deepseek4_experts_per_token` | `deepseek4_experts_per_token` |  | stable |
| `prefill.chunk_rows` | `prefill_chunk_rows` | `HIPFIRE_PREFILL_CHUNK_ROWS` | stable |
| `prompt.chat_template` | `chat_template` | `HIPFIRE_CHAT_TEMPLATE_FILE` | stable |
| `prompt.default_chatml` | `default_chatml` | `HIPFIRE_DEFAULT_CHATML` | stable |
| `prompt.normalize` | `prompt_normalize` | `HIPFIRE_NORMALIZE_PROMPT` | stable |
| `prompt.system` | `system_prompt` |  | stable |
| `reasoning.budget` | `thinking_budget` |  | stable |
| `reasoning.effort` | `reasoning_effort` |  | stable |
| `reasoning.max_tokens` | `max_think_tokens` |  | stable |
| `reasoning.max_total_tokens` | `max_total_think_tokens` | `HIPFIRE_MAX_TOTAL_THINK_TOKENS` | stable |
| `reasoning.mode` | `thinking` |  | stable |
| `replay.backend` | `replay_backend` | `HIPFIRE_REPLAY_BACKEND` | stable |
| `replay.gfx1201_pm4_pacing` | `gfx1201_pm4_pacing` | `HIPFIRE_GFX1201_PM4_PACING` | stable |
| `replay.pm4_gfx11_vmem_acquire` | `replay_pm4_gfx11_vmem_acquire` | `HIPFIRE_REPLAY_PM4_GFX11_VMEM_ACQUIRE` | experimental |
| `replay.transport` | `replay_transport` | `HIPFIRE_REPLAY_TRANSPORT` | experimental |
| `replay.unsafe_wsl_redline` | `unsafe_wsl_redline` | `HIPFIRE_UNSAFE_WSL_REDLINE` | experimental |
| `serve.allow_request_paths` | `allow_request_paths` | `HIPFIRE_SERVE_ALLOW_REQUEST_PATHS` | stable |
| `serve.allow_request_pull` | `allow_request_pull` | `HIPFIRE_SERVE_ALLOW_REQUEST_PULL` | stable |
| `serve.api_key_file` | `api_key_file` | `HIPFIRE_SERVE_API_KEY_FILE` | stable |
| `serve.batch_exact` | `serve_batch_exact` | `HIPFIRE_QWEN4_LANE_ROW_EXACT` | experimental |
| `serve.batch_nonexact` | `serve_batch_nonexact` | `HIPFIRE_SERVE_BATCH_NONEXACT` | experimental |
| `serve.batch_sampled` | `serve_batch_sampled` | `HIPFIRE_SERVE_BATCH_SAMPLED` | experimental |
| `serve.batch_spec` | `serve_batch_spec` | `HIPFIRE_SERVE_BATCH_SPEC` | experimental |
| `serve.continuous_batch_size` | `continuous_batch_size` | `HIPFIRE_CONTINUOUS_BATCH_SIZE` | stable |
| `serve.default_model` | `default_model` | `HIPFIRE_MODEL` | stable |
| `serve.host` | `host` | `HIPFIRE_HOST` | stable |
| `serve.idle_timeout_seconds` | `idle_timeout` | `HIPFIRE_IDLE_TIMEOUT` | stable |
| `serve.lane_prefill_step_ms` | `lane_prefill_step_ms` |  | experimental |
| `serve.local` | `local` | `HIPFIRE_LOCAL` | stable |
| `serve.max_batch_tokens` | `max_batch_tokens` | `HIPFIRE_SERVE_MAX_BATCH_TOKENS` | experimental |
| `serve.max_queue` | `serve_max_queue` | `HIPFIRE_SERVE_MAX_QUEUE` | stable |
| `serve.max_queue_bytes` | `max_queue_bytes` | `HIPFIRE_SERVE_MAX_QUEUE_BYTES` | experimental |
| `serve.max_request_bytes` | `max_request_bytes` | `HIPFIRE_MAX_REQUEST_BYTES` | stable |
| `serve.multi_slot` | `multi_slot` | `HIPFIRE_SERVE_MULTI_SLOT` | stable |
| `serve.multi_slot_ctx` | `multi_slot_ctx` | `HIPFIRE_SERVE_MULTI_SLOT_CTX` | stable |
| `serve.multi_slot_max_sessions` | `multi_slot_max_sessions` | `HIPFIRE_SERVE_MULTI_SLOT_MAX_SESSIONS` | experimental |
| `serve.multi_slot_paged` | `multi_slot_paged` | `HIPFIRE_SERVE_MULTI_SLOT_PAGED` | stable |
| `serve.multi_slot_paged_backend` | `multi_slot_paged_backend` | `HIPFIRE_SERVE_MULTI_SLOT_PAGED_BACKEND` | experimental |
| `serve.multi_slot_paged_pages` | `multi_slot_paged_pages` | `HIPFIRE_SERVE_MULTI_SLOT_PAGED_PAGES` | stable |
| `serve.multi_slot_prefill_chunk` | `multi_slot_prefill_chunk` | `HIPFIRE_SERVE_MULTI_SLOT_PREFILL_CHUNK` | stable |
| `serve.multi_slot_session_ttl_secs` | `multi_slot_session_ttl_secs` | `HIPFIRE_SERVE_MULTI_SLOT_SESSION_TTL_SECS` | experimental |
| `serve.multi_slot_slots` | `multi_slot_slots` | `HIPFIRE_SERVE_MULTI_SLOT_SLOTS` | stable |
| `serve.paged_idle_reclaim_ms` | `paged_idle_reclaim_ms` | `HIPFIRE_SERVE_PAGED_IDLE_RECLAIM_MS` | experimental |
| `serve.port` | `port` | `HIPFIRE_PORT` | stable |
| `serve.prefill_min_tokens` | `prefill_min_tokens` | `HIPFIRE_SERVE_PREFILL_MIN_TOKENS` | experimental |
| `serve.prefix_cache` | `prefix_cache` | `HIPFIRE_SERVE_PREFIX_CACHE` | experimental |
| `serve.prefix_cache_max_bytes` | `prefix_cache_max_bytes` | `HIPFIRE_SERVE_PREFIX_CACHE_MAX_BYTES` | experimental |
| `serve.queue_timeout_ms` | `serve_queue_timeout_ms` | `HIPFIRE_SERVE_QUEUE_TIMEOUT_MS` | stable |
| `serve.retry_backoff_ms` | `retry_backoff_ms` | `HIPFIRE_SERVE_RETRY_BACKOFF_MS` | experimental |
| `serve.retry_enabled` | `retry_enabled` | `HIPFIRE_SERVE_RETRY_ENABLED` | experimental |
| `serve.stream_stall_timeout_ms` | `stream_stall_timeout_ms` | `HIPFIRE_SERVE_STREAM_STALL_TIMEOUT_MS` | experimental |
| `serve.structured_jump_forward` | `structured_jump_forward` | `HIPFIRE_SERVE_STRUCTURED_JUMP_FORWARD` | experimental |
| `serve.swap_dir` | `swap_dir` | `HIPFIRE_SWAP_DIR` | experimental |
| `serve.swap_disk_bytes` | `swap_disk_bytes` | `HIPFIRE_SWAP_DISK_BYTES` | experimental |
| `serve.swap_host_bytes` | `swap_host_bytes` | `HIPFIRE_SWAP_HOST_BYTES` | experimental |
| `serve.target_itl_ms` | `target_itl_ms` | `HIPFIRE_SERVE_TARGET_ITL_MS` | experimental |
| `serve.ui` | `serve_ui` | `HIPFIRE_SERVE_UI` | stable |
| `serve.vmm_batch` | `serve_vmm_batch` | `HIPFIRE_SERVE_VMM_BATCH` | experimental |
| `speculation.dflash` | `dflash_mode` | `HIPFIRE_DFLASH_MODE` | stable |
| `speculation.dflash_adaptive_b` | `dflash_adaptive_b` |  | stable |
| `speculation.dflash_block` | `dflash_block` | `HIPFIRE_DFLASH_BLOCK` | stable |
| `speculation.dflash_lookup` | `dflash_lookup` | `HIPFIRE_DFLASH_LOOKUP` | stable |
| `speculation.dflash_ngram_block` | `dflash_ngram_block` | `HIPFIRE_DFLASH_NGRAM_BLOCK` | stable |
| `speculation.dflash_prefill_device` | `dflash_prefill_device` | `HIPFIRE_DFLASH_PREFILL_DEVICE` | experimental |
| `speculation.dflash_prefill_scatter_fast` | `dflash_prefill_scatter_fast` | `HIPFIRE_DFLASH_PREFILL_SCATTER_FAST` | experimental |
| `speculation.dspark_confidence` | `dspark_conf_threshold` |  | experimental |
| `speculation.gfx1100_draft_vocab` | `gfx1100_draft_vocab` | `HIPFIRE_GFX1100_DRAFT_VOCAB` | experimental |
| `speculation.glimmer_spec_profit_guard` | `glimmer_spec_profit_guard` | `HIPFIRE_GLIMMER_SPEC_PROFIT_GUARD` | experimental |
| `speculation.inkling_window_tape` | `inkling_window_tape` |  | experimental |
| `speculation.mode` | `speculation` | `HIPFIRE_SPECULATION` | stable |
| `speculation.mtp` | `mtp_mode` | `HIPFIRE_MTP_MODE` | stable |
| `speculation.mtp_ar_floor` | `mtp_ar_floor` | `HIPFIRE_MTP_AR_FLOOR` | experimental |
| `speculation.mtp_fill_fast` | `mtp_fill_fast` | `HIPFIRE_MTP_FILL_FAST` | experimental |
| `speculation.mtp_fill_pm_gemm` | `mtp_fill_pm_gemm` | `HIPFIRE_MTP_FILL_PM_GEMM` | experimental |
| `speculation.mtp_k` | `mtp_k` | `HIPFIRE_MTP_K` | stable |
| `speculation.mtp_ngram` | `mtp_ngram` | `HIPFIRE_MTP_NGRAM` | stable |
| `speculation.mtp_ngram_copy` | `mtp_ngram_copy` | `HIPFIRE_MTP_NGRAM_COPY` | stable |
| `speculation.ngram` | `ngram_mode` | `HIPFIRE_NGRAM_DRAFT` | stable |
| `speculation.ngram_k` | `ngram_k` | `HIPFIRE_NGRAM_DRAFT_K` | stable |
| `speculation.ngram_min_count` | `ngram_min_count` | `HIPFIRE_NGRAM_MIN_COUNT` | stable |
| `speculation.qwen4_mtp_batched_fill` | `qwen4_mtp_batched_fill` | `HIPFIRE_QWEN4_MTP_BATCHED_FILL` | experimental |
| `speculation.qwen4_mtp_draft_rounds` | `qwen4_mtp_draft_rounds` | `HIPFIRE_QWEN4_MTP_DRAFT_ROUNDS` | experimental |
| `speculation.raon_dflash_rollback` | `raon_dflash_rollback` | `HIPFIRE_RAON_DFLASH_ROLLBACK` | experimental |
| `speculation.raon_verify_rowexact` | `raon_verify_rowexact` | `HIPFIRE_RAON_VERIFY_ROWEXACT` | experimental |
| `topology.ep` | `ep` | `HIPFIRE_TOPOLOGY_EP` | experimental |
| `topology.ep_ar_wire` | `ep_ar_wire` |  | experimental |
| `topology.ep_peer_allreduce` | `ep_peer_allreduce` | `HIPFIRE_EP_PEER_ALLREDUCE` | experimental |
| `topology.ep_peer_allreduce_decode` | `ep_peer_allreduce_decode` | `HIPFIRE_EP_PEER_ALLREDUCE_DECODE` | experimental |
| `topology.ep_unit_tail` | `ep_unit_tail` | `HIPFIRE_EP_UNIT_TAIL` | experimental |
| `topology.pp` | `pp` | `HIPFIRE_TOPOLOGY_PP` | experimental |
| `topology.qwen4_ep_draft_vocab_shard` | `qwen4_ep_draft_vocab_shard` | `HIPFIRE_QWEN4_EP_DRAFT_VOCAB_SHARD` | experimental |
| `topology.qwen4_ep_expert_hotset` | `qwen4_ep_expert_hotset` | `HIPFIRE_QWEN4_EP_EXPERT_HOTSET` | experimental |
| `topology.qwen4_ep_tail_borrow` | `qwen4_ep_tail_borrow` | `HIPFIRE_QWEN4_EP_TAIL_BORROW` | experimental |
| `topology.tp_exchange` | `tp_exchange` | `HIPFIRE_TP_EXCHANGE` | experimental |
| `topology.tp_peer_alternating` | `tp_peer_alternating` | `HIPFIRE_TP_PEER_ALTERNATING` | experimental |
| `topology.tp_peer_push` | `tp_peer_push` | `HIPFIRE_TP_PEER_PUSH` | experimental |
| `vision.mode` | `vision_mode` | `HIPFIRE_VISION_MODE` | stable |
| `vision.vit_attn` | `vit_attn` | `HIPFIRE_VIT_ATTN` | experimental |
| `vision.vit_gemm` | `vit_gemm` | `HIPFIRE_VIT_GEMM` | experimental |
| `developer.<name>` | | `HIPFIRE_<NAME>` | developer |

<!-- lifecycle-table:end -->

## Serve bearer credential file

`serve.api_key_file` is an optional process-scoped string, empty/unset by default
(no authentication). Set an absolute path, never the secret itself.
`hipfire serve --api-key-file` overrides it for that process;
`HIPFIRE_SERVE_API_KEY_FILE` is the environment override. CLI/TUI local HTTP
calls load the same configured credential.
The file must be UTF-8 with at least 32 bytes after trimming trailing whitespace;
Unix group/other permissions are refused (`chmod 600`). Windows ACLs are not
checked yet, and Windows never auto-generates a key. A key is recommended, not
required, on a non-loopback bind, and remote bearer traffic requires an HTTPS
proxy for confidentiality. See [SERVE.md](SERVE.md#security-bearer-authentication-and-https-proxies).

## Related

| Topic | Owner |
|---|---|
| Copyable TOML profiles | [`configs/`](configs/README.md) |
| Env inventory | [`env-vars.md`](env-vars.md) |
| Models / registry sampling | [`MODELS.md`](MODELS.md) |
| Serve API | [`SERVE.md`](SERVE.md) |
| CLI | [`CLI.md`](CLI.md) |
| Multi-GPU | [`multi-gpu.md`](multi-gpu.md) |
