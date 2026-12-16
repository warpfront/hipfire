# Qwen4-35B-A3B forward route on gfx1100

Status: plan. Base: `1a76386c4` (origin/beta, 2026-12-04).
Scope: run the Qwen4-35B-A3B MoE (256 experts, top-8, hidden 2048,
intermediate 512) through the arch-16 forward on gfx1100 without moving
Flash-Next numerics or routes. This document ships in the PR so the plan
and the coordination questions are public. Supersedes #1267.

## 1. Verified current state

Loader work is done. `Qwen4Profile::Moe35bA3b` is selected by model type
(`crates/hipfire-arch-qwen4/src/config.rs`), never by geometry. Manifest,
artifact admission, PLE metadata checks, and structural validation are in
place (`config.rs`, `weights.rs`, `artifact.rs`).

Forward work to date, all on beta:

- `305f74095`: a QT44/QT53 layer whose geometry the sealed kernels do not
  serve declares no route policy and lowers through the generic k8 route.
  CPU tests pin decode, verify windows, and prefill resolution on
  gfx1201, gfx1100, and gfx1151.
- `6bb320b35`: the generic route runs the BF16-recipe router and shared
  expert (decode and prefill).
- `21abb233e`: Q8_0 trunk prefill wider than the few-row window takes
  `gemm_q8_0_batched_chunked` off the Flash-Next geometry
  (`Gpu::qwen4_q8_prefill_wmma`).
- `fbded1467` + `5f2ab0fda`: symmetric IU4 expert prefill is available to
  the generic route but opt-in only
  (`HIPFIRE_MOE_SYM_IU4=1` / `developer.moe_sym_iu4 = true`). Default is
  the F32 expert route.
- `8494ccd8e`: the int8 A8 chain is the default generic-route expert
  prefill on exact gfx1201 only. gfx1100 keeps the F32 route.
- `93b48f8a3` / `8d55be55e` / `1a76386c4`: the 35B native MTP head is armed
  under `auto` where its AR floor was measured
  (`QWEN4_35B_MTP_FLOOR_ARCHS`: gfx1201, gfx1151, gfx1100). The generic
  verify is not row-exact against single-row decode, so head-on greedy
  output can diverge from the AR stream. This is recorded, not fixed.
- `87ebd977f` / `9529ee95f` / `a16349038`: gfx1100 placement is
  residency-first with a 704 MiB runtime overhead term. A 32K-context load
  now keeps all experts resident.

Still open: no end-to-end run of this profile on gfx1100 exists. No
walked route plan exists for its header layout on gfx1100, so a cold load
falls back to the predicted kernel set and compiles the full gfx1100
inventory. Retained Redline refuses arch 16, so the route stays on the
HIP graph. There is no registry card; the build path is
`hipfire-quantize --qwen4-flash-next` with `--qwen4-expert-grid symmetric`
for IU4-capable bytes.

## 2. Gfx1100 forward gap

Decode (1 row and 2..=8 verify windows). The stages exist and admit the
shape: `moe_router_softmax_topk_k8_wave64_exact`,
`Gpu::gemv_mq4g256v2_moe_gate_up_k8_indexed`,
`silu_mul_f32` + `rotate_x_mq_128_v2`,
`Gpu::gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded`
(k_top is a runtime value despite the name),
`moe_down_combine_k8_batched`
(`crates/hipfire-dispatch/src/pipeline/mod.rs`,
`crates/hipfire-dispatch/src/families/moe.rs`,
`crates/rdna-compute/src/gemm.rs`). The fused qt53 nine-path is
gfx1201-only (`moe_program.rs::select_decode`), so gfx1100 runs the
split sequence. One refusal needs a reachability check on gfx1100
defaults: `unsupported legacy MQ4 down row-tile shape` for batch > 8
with the row-tile twin enabled.

Prefill. Gate/up runs `gemm_mq4g256v2_moe_grouped_wmma_k2` with the
gfx1100 PM twin (M%64, K%256 admit 1024/2048). The routed down has no
fast arm at 2048/512: the WMMA arm, the gfx1151 twin arm, and the O8R16
arm all pin M 2560 / K 640, so the call lands on the F32 scalar
`gemm_mq4g128v2_moe_grouped_top10_multirow`. That fallback is the main
prefill cost on gfx1100. The int8 A8 chain
(`qwen4_moe_rotate256_i8`, `gemm_qwen4_moe_gate_up_silu_a8_sym`,
`qwen4_moe_rotate128_i8`, `gemm_qwen4_moe_down_a8_sym`) reads M, K, and
the tile table at run time and its host checks admit 2048/512/8, but it
binds on exact gfx1201 only today. The gfx1100 IU4 descriptor
(`qwen4_moe_iu4_sym_pm_gfx1100`) admits the geometry with a 1-row floor,
behind the same opt-in flag.

Non-MoE stages at the 35B dims are unverified on gfx1100: GDN with 32
value heads, QSA with head_dim 256 and 2 KV heads, HC with rank 256,
PLE with a 10M base and 512 divisibility. The tuned routes that pin
2560 / rank 320 / 48 value heads are meant to decline to generic
kernels (`crates/hipfire-arch-qwen4/src/gpu_forward.rs`,
`projection.rs`, `ple.rs`, `ple_stage.rs`, `state.rs`), but no card run
has confirmed the fallback admits these dims on gfx1100.

Load side. `resolve_qwen4_route_plan`
(`crates/hipfire-loader/src/lib.rs`) finds no walked plan for the 35B
header on gfx1100 and uses `predicted_kernels`. The env-var semantics
for arch 16 (opt-in only, unlike the Qwen3.5 on-by-capability default)
are not written down in `docs/env-vars.md` or `docs/CONFIG.md`, which
the lifecycle checks enforce.

## 3. Approach

Keep the generic route; add no sealed fixed-shape route for the 35B.
Admit new kernels by geometry and weight format, never by profile name
or model string, following `sealed_grouped_route_geometry`,
`qwen4_route_geometry`, `qwen4_declares_route_policy`, and
`q8_trunk_prefill_wmma_declared`.

Concretely: bind the A8 chain (or the IU4 arm) on gfx1100 where the
existing checks already admit 2048/512/8, behind the present typed keys
(`kernel.qwen4_moe_ep_a8`, `developer.moe_sym_iu4`,
`developer.qwen4_moe_sym_iu4`) with F32 as the killed-key fallback.
Flash-Next keeps its sealed policy, its kernels, and its bytes; every
new predicate is verified against the Flash-Next geometry in CPU tests
first. Walk the gfx1100 route plan for the 35B header with the existing
`route_plan_walk.py` / `route_plan_build.py` flow instead of hand
listing kernels. Document the arch-16 flag semantics in both docs files
in the same commit.

## 4. Bring-up order

1. Load: admit on gfx1100, confirm fully resident placement at the
   default context, record the predicted-fallback compile cost as the
   baseline the route plan must remove.
2. Single-token decode: one greedy row through the generic route, dump
   and read the text.
3. Prefill: short prompt, then 2048-row prefill on the F32 route;
   record tok/s and KLD against the BF16 reference before binding any
   fast arm.
4. Correctness harnesses on the exact model and settings:
   `scripts/serve_harness.py` battery/chain/session, plus
   `scripts/redline_daemon_harness.py` for any kernel, dispatch, graph,
   or replay change. Read the decoded text every time.
5. Perf: prefill first (the down fallback dominates), then decode,
   with byte-identical committed prompts, interleaved fresh loads, and
   bootstrap CIs per `docs/methodology/lessons-0.4.5.md`.

## 5. Milestones

- M1 (CPU-only): admission and route-selection predicates for the 35B
  geometry on gfx1100; generic-parameter launchers where the ABI
  allows; unit tests that build and run without a device
  (config/manifest/shape validation, route selection, opt-in matrix);
  env-docs updated. Pass: `cargo test -p hipfire-arch-qwen4
  -p hipfire-dispatch --lib` green except known Windows-environment
  failures; `scripts/pre-commit-ci.sh origin/beta` clean;
  `cargo test -p railgun-cert` clean.
- M2 (GPU-gated): first greedy text on gfx1100, serve battery green,
  decoded output read and sane. Pass: harness pass plus eyeball check.
- M3 (GPU-gated): walked gfx1100 route plan checked in; cold load no
  longer compiles the full inventory. Pass: cold-HOME load binds the
  plan with zero `hipcc compiled` lines.
- M4 (GPU-gated): prefill fast arm on gfx1100 (A8 or IU4) with KLD
  parity against the F32 route and a served A/B win. Pass: KLD within
  the recorded margin, bootstrap CI excludes zero, Flash-Next
  byte-identical.

M1 needs no device. M2 through M4 need the card and run on the Linux
checkout for the `_hw`-gated targets.

## 5a. M1 progress (this branch, CPU-only)

Status: in progress. Added CPU tests locking the admission/decline contracts for the
non-MoE stages at the 35B dims on gfx1100 (GDN 32 value heads, QSA head_dim 256 /
2 KV, HC rank 256, PLE 10M base / 512 divisibility, Full scratch mode). All tuned
routes decline by geometry/arch rather than refusing the load, so no production
code change was needed. Findings:

- Every 35B non-MoE dim is admitted by a generic, geometry-driven predicate; the
  one item CPU tests cannot close is the GDN prefill route selection on gfx1100
  (the gfx11 chunk path pins 16 key / 48 value heads while the generic chunked and
  single-step kernels are head-generic) — this is the M2 card gate.
- New tests (all CPU-only, no device):
  - `state::tests::non_moe_stages_at_35b_dims_resolve_q8_on_gfx1100`
  - `config::moe_35b_tests::the_35b_ple_padding_divides_evenly_and_static_terms_hold`
  - `gpu_forward::moe_35b_forward_tests::compact_plan_is_impossible_off_exact_gfx1201_for_35b`
  - `feature_flags::tests::hc_fusions_are_off_on_gfx1100_test_flags`
  - (dense-GDN decline and Full-scratch `HcLow`/`Streams` sizing already covered)
- Env-docs: added the opt-in posture note for the generic route (Qwen4-35B-A3B,
  arch 16) to `docs/env-vars.md` and `docs/CONFIG.md` — `developer.moe_sym_iu4`
  (`HIPFIRE_MOE_SYM_IU4`) defaults off, `kernel.qwen4_moe_ep_a8`
  (`HIPFIRE_QWEN4_MOE_EP_A8`) defaults `auto` (A8 on exact gfx1201 only); MTP is
  the exception (`auto` arms the 35B head on gfx1100/gfx1151/gfx1201).
- Known Windows-environment test failures (20 in `hipfire-arch-qwen4`, plus an
  access violation in `rdna-compute`) reproduce on the clean tree and are
  unrelated to this change.
- GPU tests (M2–M4) parked pending the card and the model weights.

Model weights: Qwen4-35B-A3B is being downloaded to
`C:\Users\Jan\.cache\huggingface\hub\models--Qwen--Qwen4-35B-A3B` for quantization
and bring-up.

## 6. Coordination questions:

1. Is the gfx1100 A8/IU4 expert-prefill port assigned? If a maintainer
   plans to flip the A8 chain to gfx1100 as was done for gfx1201, this
   work stops at the route plan and verification instead of writing a
   parallel port.
2. Does the generic E256/top-8 verify non-row-exactness need a fix
   before perf claims, or do we report head-on numbers with the
   divergence caveat as the MTP floor commits did?
3. Is `Qwen4-35B-A3B` heading for a registry card, or do local
   `quantize` builds stay the only source? The answer decides whether
   a walked route plan can pin a canonical header.
