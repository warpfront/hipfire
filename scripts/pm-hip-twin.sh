#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
#
# Route A seal of the gfx1100 / gfx1201 hipcc twins into embedded `kernels/*.hxaco`:
#   kernels/gated_delta_vector_pm_gfx1100.hip          (RDA serial + depthwise conv rows, XTX judge)
#   kernels/gemm_mq4g256v2_moe_grouped_k2_pm_gfx1100.hip
#   kernels/gated_delta_vector_pm_gfx1201.hip          (the same two bodies, R9700 card judge)
#   kernels/npu_trunk_pack_pm_gfx1151.hip              (Flash-Next A-pack K2560 / K5120, the incumbent bodies verbatim)
#   kernels/gated_delta_chunk_{,arena_,q8_,q8_arena_}pm_gfx1151.hip, kernels/gated_delta_chunk_pm_gfx1100.hip
#                                                      (GDN chunk recurrence twins; judged code = the incumbent hipcc .text)
#
# Each source is compiled with EXACTLY the runtime JIT argv (crates/rdna-compute/src/compiler.rs
# `core_hipcc_flags` + the rocm path flags the card judge recorded in candidate.co.json), the
# shipped incumbent source (kernels/src) is compiled the same way as the kernarg `--abi-ref`, and
# the `hip_twin` example seals every twin symbol (lift identity via emit::checked, hazards,
# SGPR >= 16, kernarg ABI == incumbent). Each twin symbol's `.text` sha256 must equal the
# card-judged candidate's `code_sha256`; a mismatch aborts (the rename must not change code).
#
# Writes kernels/<module>.hxaco, kernels/<module>.hxaco.sha256 and kernels/<module>.twin.json.
#
# Env: ROCM_PATH (default /opt/rocm/core), CARGO_TARGET_DIR, PM_TWIN_WORK (scratch dir, default
#      <repo>/target/pm-hip-twin), PM_TWIN_ARCH (seal only that arch's modules; default all), PM_TWIN_MODULE (seal only
#      the modules matching this glob; default all).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROCM="${ROCM_PATH:-/opt/rocm/core}"
WORK="${PM_TWIN_WORK:-$REPO/target/pm-hip-twin}"
ONLY_ARCH="${PM_TWIN_ARCH:-}"
mkdir -p "$WORK"

# Mirror of compiler.rs `core_hipcc_flags(arch)` followed by the recorded rocm path flags.
hipcc_compile() { # src out arch
  local src="$1" out="$2" arch="$3"
  "$ROCM/bin/hipcc" --genco "--offload-arch=$arch" -O3 --no-offload-compress -fuse-cuid=none \
    -mcode-object-version=6 "--rocm-path=$ROCM" "--hip-path=$ROCM" "-I$ROCM/include" \
    "-fmacro-prefix-map=$(dirname "$src")/=" -o "$out" "$src"
}

( cd "$REPO" && cargo build --release -p peacemaker-isa --features lab --example hip_twin )
TWIN_BIN="${CARGO_TARGET_DIR:-$REPO/target}/release/examples/hip_twin"

# seal_module <arch> <module> <twin-src> <spec>...
#   spec = twin_sym:incumbent_src:incumbent_sym:judged_candidate:judged_code_sha256
#   (judged_code_sha256 may be `incumbent`: the incumbent's own sealed .text sha256; incumbent_src may be
#   `arena@<file>`: the product NPU-arena source built from <file>)
seal_module() {
  local arch="$1" module="$2" src="$3"
  shift 3
  if [[ -n "$ONLY_ARCH" && "$ONLY_ARCH" != "$arch" ]]; then return 0; fi
  # shellcheck disable=SC2053
  if [[ -n "${PM_TWIN_MODULE:-}" && "$module" != $PM_TWIN_MODULE ]]; then return 0; fi
  local dir="$WORK/$module"
  mkdir -p "$dir"
  hipcc_compile "$REPO/kernels/$src" "$dir/twin.co" "$arch"
  local args=(--in "$dir/twin.co" --arch "$arch" --out "$REPO/kernels/$module.hxaco" --report "$dir/report.json")
  local spec i=0 tsym isrc isym label want resolved=() isrc_path
  for spec in "$@"; do
    IFS=: read -r tsym isrc isym label want <<<"$spec"
    isrc_path="$REPO/kernels/src/$isrc"
    if [[ "$isrc" == arena@* ]]; then
      # The product arena twin source is `#define NPU_TRUNK_ARENA 1` + `#define <kernel> <kernel>_arena` +
      # the shared source (npu_trunk_consumers.rs CHUNK_ARENA_SRC / CHUNK_Q8_ARENA_SRC), compiled from one file.
      isrc_path="$dir/incumbent$i.hip"
      printf '#define NPU_TRUNK_ARENA 1\n#define %s %s\n' "${isym%_arena}" "$isym" >"$isrc_path"
      cat "$REPO/kernels/src/${isrc#arena@}" >>"$isrc_path"
    fi
    hipcc_compile "$isrc_path" "$dir/incumbent$i.co" "$arch"
    args+=(--kernel "$tsym" --abi-ref "$dir/incumbent$i.co" --abi-ref-symbol "$isym")
    if [[ "$want" == incumbent ]]; then
      # The judged code is the incumbent hipcc kernel itself: its `.text` sha256 is read from a seal of the
      # incumbent object (same lift identity / hazard gates), so the twin must be byte-identical code.
      "$TWIN_BIN" --in "$dir/incumbent$i.co" --arch "$arch" --out "$dir/incumbent$i.hxaco" \
        --report "$dir/incumbent$i.report.json" --kernel "$isym" >/dev/null
      want="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["text_sha256"])' "$dir/incumbent$i.report.json")"
    fi
    resolved+=("$tsym:$isrc:$isym:$label:$want")
    i=$((i + 1))
  done
  "$TWIN_BIN" "${args[@]}" >/dev/null
  python3 - "$dir/report.json" "$REPO/kernels/$module.twin.json" "$module" "$arch" "${resolved[@]}" <<'PY'
import json, sys
report_path, out_path, module, arch, *specs = sys.argv[1:]
reports = json.load(open(report_path))
if isinstance(reports, dict):
    reports = [reports]
assert len(reports) == len(specs), (len(reports), len(specs))
judged, bad = [], []
for rep, spec in zip(reports, specs):
    tsym, _isrc, _isym, label, want = spec.split(":")
    got = rep["text_sha256"]
    judged.append({"symbol": tsym, "judged_candidate": label, "judged_code_sha256": want,
                   "twin_text_sha256": got, "equal": want == got})
    if want != got:
        bad.append(f"{tsym}: twin .text {got} != judged {want} ({label})")
with open(out_path, "w") as f:
    json.dump({"module": module, "arch": arch, "reports": reports, "judged_text_check": judged}, f, indent=2)
    f.write("\n")
if bad:
    sys.exit("pm-hip-twin: rename/compile changed .text vs the judged code:\n  " + "\n  ".join(bad))
PY
  echo "sealed kernels/$module.hxaco sha256 $(cat "$REPO/kernels/$module.hxaco.sha256")"
}

# spec = twin_sym:incumbent_src:incumbent_sym:judged_candidate:judged_code_sha256 (the candidate's `.text` sha256 as
# compiled and timed by the card judge: gfx1100 hip_loop R1/R2 on the XTX, gfx1201 hip_loop on R9700 E; bit-identical
# to the incumbent on the respective card).
seal_module gfx1100 gated_delta_vector_pm_gfx1100 gated_delta_vector_pm_gfx1100.hip \
  "gated_delta_net_vector_serial_f32_pm_gfx1100:gated_delta_net_vector_serial.hip:gated_delta_net_vector_serial_f32:R2Rda-05-rs-tv8-prio:6d0b57fb7bb4d8f5f8ab1bbd3ceffeb31ffdb08bd1a761dbfebc8b8b60e8113f" \
  "causal_conv_depthwise_silu_rows_f32_pm_gfx1100:causal_conv_depthwise_rows.hip:causal_conv_depthwise_silu_rows_f32:R1Conv-04-rpw32-k4:95629e55cb81c016bbca77dd366aebce2830c2612e7c8e9d4d927570b20e1a0a"

seal_module gfx1100 gemm_mq4g256v2_moe_grouped_k2_pm_gfx1100 gemm_mq4g256v2_moe_grouped_k2_pm_gfx1100.hip \
  "gemm_mq4g256v2_moe_grouped_wmma_k2_pm_gfx1100:gemm_mq4g256v2_moe_grouped_wmma_k2.hip:gemm_mq4g256v2_moe_grouped_wmma_k2:R1Moe-04-xlds-w4-t2:33675b778bc94940ad4fa6600111953b32eaeb2eb503ed530cd4b1b78ef4228d"

# gfx1201: the identical bodies (symbol rename only), judged on R9700 E by hip_loop (`rda_serial`, `conv_rows`).
seal_module gfx1201 gated_delta_vector_pm_gfx1201 gated_delta_vector_pm_gfx1201.hip \
  "gated_delta_net_vector_serial_f32_pm_gfx1201:gated_delta_net_vector_serial.hip:gated_delta_net_vector_serial_f32:R2Rda-05-rs-tv8-prio:4b0f755c125e8024da75103a4c1c7d6e73bf329815b77ee15e164c67fd1485ec" \
  "causal_conv_depthwise_silu_rows_f32_pm_gfx1201:causal_conv_depthwise_rows.hip:causal_conv_depthwise_silu_rows_f32:R1Conv-04-rpw32-k4:35985539865d2a7e5a1ea193f1ee2287722fa528f551f115bd4e55f8c8fb8e83"

# gfx1151 (Strix Halo): the hipcc A-pack fast producers of `kernels/src/npu_trunk.hip`, verbatim (symbol rename only), sealed so the
# producer no longer needs the hipcc JIT (`v_ceil_f32` for the grid15-up scale snap and the other new gfx11 rows are in the PM tables). The
# "judged" sha256 is the incumbent symbol's own `.text` as compiled by the same argv (llvm-readelf symbol bytes of the incumbent object):
# the twin must equal it byte for byte.
seal_module gfx1151 npu_trunk_pack_pm_gfx1151 npu_trunk_pack_pm_gfx1151.hip \
  "npu_trunk_pack_a_bf16_pm:npu_trunk.hip:npu_trunk_pack_a_bf16:incumbent-hipcc:33b905ec30f54cf0cd09b9ea24d1f6d32406aaffd942b4ec5b78128dc06aaf5d" \
  "npu_trunk_pack_a_bf16_k5120_pm:npu_trunk.hip:npu_trunk_pack_a_bf16_k5120:incumbent-hipcc:812d6c31c54276fe6525b6741a5b043099ce117588b674b2a988873996d91943" \
  "npu_trunk_pack_a_bf16_k2048_pm:npu_trunk.hip:npu_trunk_pack_a_bf16_k2048:incumbent-hipcc:incumbent"

# GDN chunk recurrence + gated RMSNorm (`gated_delta_chunk_gate_wmma` and the NPU-arena / inline-Q8 variants): the
# shipped hipcc kernel itself, renamed by a macro before `#include`-ing the shared source (no copy of the source).
# The judged code is the incumbent hipcc object compiled with the identical argv (`incumbent`: the twin `.text`
# sha256 must equal the incumbent's). Product defines: arena = `NPU_TRUNK_ARENA` + `<kernel>_arena` rename
# (npu_trunk_consumers.rs CHUNK_ARENA_SRC / CHUNK_Q8_ARENA_SRC; the `arena@` prefix builds that source).
# gfx1151 serves all four; gfx1100 serves the F32 chunk kernel (the NPU arena and inline-Q8 arms are gfx1151 only).
seal_module gfx1151 gated_delta_chunk_pm_gfx1151 gated_delta_chunk_pm_gfx1151.hip \
  "gated_delta_chunk_gate_wmma_pm_gfx1151:gated_delta_chunk_wmma.gfx1151.hip:gated_delta_chunk_gate_wmma:incumbent-hipcc:incumbent"
seal_module gfx1151 gated_delta_chunk_arena_pm_gfx1151 gated_delta_chunk_arena_pm_gfx1151.hip \
  "gated_delta_chunk_gate_wmma_arena_pm_gfx1151:arena@gated_delta_chunk_wmma.gfx1151.hip:gated_delta_chunk_gate_wmma_arena:incumbent-hipcc:incumbent"
seal_module gfx1151 gated_delta_chunk_q8_pm_gfx1151 gated_delta_chunk_q8_pm_gfx1151.hip \
  "gated_delta_chunk_gate_q8_wmma_pm_gfx1151:gated_delta_chunk_q8_wmma.gfx1151.hip:gated_delta_chunk_gate_q8_wmma:incumbent-hipcc:incumbent"
seal_module gfx1151 gated_delta_chunk_q8_arena_pm_gfx1151 gated_delta_chunk_q8_arena_pm_gfx1151.hip \
  "gated_delta_chunk_gate_q8_wmma_arena_pm_gfx1151:arena@gated_delta_chunk_q8_wmma.gfx1151.hip:gated_delta_chunk_gate_q8_wmma_arena:incumbent-hipcc:incumbent"
seal_module gfx1100 gated_delta_chunk_pm_gfx1100 gated_delta_chunk_pm_gfx1100.hip \
  "gated_delta_chunk_gate_wmma_pm_gfx1100:gated_delta_chunk_wmma.gfx1151.hip:gated_delta_chunk_gate_wmma:incumbent-hipcc:incumbent"
