#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 hipfire contributors
# hipfire — see LICENSE and NOTICE in the project root.

# test-speed-gate-arch-detection.sh — GPU-free regression test for the arch
# detection chain shared by scripts/speed-gate.sh and scripts/_detect-gpu.sh.
#
# Covers the gfx1012 (RX 5500 XT / Navi 14) fix plus the neighbouring targets
# it must not disturb:
#   1. amdgpu-arch / offload-arch printing a target-feature suffix
#      ("gfx1012:xnack-", real ROCm 6.4 output) normalizes to the bare arch
#   2. KFD topology gfx_target_version 100102 maps to gfx1012
#   3. rocminfo fallback strips the same ":xnack-" suffix
#   4. HSA_OVERRIDE_GFX_VERSION 10.1.2 maps to gfx1012 without changing
#      10.1.0 -> gfx1010 or 10.3.0 -> gfx1030
#
# No GPU, no ROCm and no network needed: probes are PATH stubs and the KFD
# topology directory is redirected into a temp dir before sourcing.

set -uo pipefail
cd "$(dirname "$0")/../.."

TMP=$(mktemp -d)
# mktemp on Windows/Git Bash can return "D:\Temp\..."; sed treats backslashes
# as escape characters in replacement text, so normalize to a POSIX path.
TMP="$(printf '%s' "$TMP" | tr '\\' '/')"
case "$TMP" in
    [A-Za-z]:/*) TMP="/$(printf '%s' "${TMP%%:*}" | tr '[:upper:]' '[:lower:]')${TMP#*:}" ;;
esac
trap 'rm -rf "$TMP"' EXIT

SPEED_GATE="scripts/speed-gate.sh"
DETECT_HELPER="scripts/_detect-gpu.sh"
pass=0
fail=0

check() {
    local name="$1" expected="$2" got="$3"
    if [ "$got" = "$expected" ]; then
        echo "PASS  $name -> $got"
        pass=$((pass + 1))
    else
        echo "FAIL  $name -> got '$got', expected '$expected'"
        fail=$((fail + 1))
    fi
}

# ── Fixtures ──────────────────────────────────────────────────────────────
mkdir -p "$TMP/bin-empty" "$TMP/bin-amdgpu" "$TMP/bin-rocminfo" \
         "$TMP/topology/nodes/0"

# Keep the caller's PATH for POSIX tools (NixOS has no /usr/bin:/bin); the
# stub directories are prepended so they shadow any real probes. Absolute
# /opt/rocm probes cannot be shadowed by PATH, so the temporary copies below
# redirect them into a non-existent $TMP/no-rocm directory.
BASE_PATH="$TMP/bin-empty:$PATH"

cat > "$TMP/bin-empty/amdgpu-arch" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
cat > "$TMP/bin-empty/offload-arch" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
cat > "$TMP/bin-empty/rocminfo" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF

cat > "$TMP/bin-amdgpu/amdgpu-arch" <<'EOF'
#!/usr/bin/env bash
echo "gfx1012:xnack-"
EOF
cat > "$TMP/bin-amdgpu/offload-arch" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF

cat > "$TMP/bin-rocminfo/rocminfo" <<'EOF'
#!/usr/bin/env bash
printf '  Name:                        gfx1012:xnack-\n'
EOF
cat > "$TMP/bin-rocminfo/amdgpu-arch" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
cat > "$TMP/bin-rocminfo/offload-arch" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
chmod +x "$TMP/bin-"*/*

echo "gfx_target_version 100102" > "$TMP/topology/nodes/0/properties"

# ── speed-gate.sh: extract the detection block verbatim ──────────────────
awk '/^BASELINE_ARCH=""/{f=1} /^BASELINE_FILE=/{f=0} f' "$SPEED_GATE" > "$TMP/sg-detect.sh"
bash -n "$TMP/sg-detect.sh"
# Neutralize absolute ROCm probe paths too: on machines with ROCm installed,
# /opt/rocm/llvm/bin/amdgpu-arch would otherwise resolve a real GPU before the
# stubbed PATH probes or the KFD/rocminfo cases ever run.
sed -e "s#/sys/class/kfd/kfd/topology#$TMP/topology#g" \
    -e "s#/opt/rocm#$TMP/no-rocm#g" \
    "$TMP/sg-detect.sh" > "$TMP/sg-detect-kfd.sh"
sed -e "s#/sys/class/kfd/kfd/topology#$TMP/no-such-topology#g" \
    -e "s#/opt/rocm#$TMP/no-rocm#g" \
    "$TMP/sg-detect.sh" > "$TMP/sg-detect-nokfd.sh"

run_sg() {
    # $1 = detection script, $2 = PATH
    PATH="$2" bash -c 'unset HIPFIRE_BASELINE_ARCH HSA_OVERRIDE_GFX_VERSION; source "$1"; printf "%s" "$BASELINE_ARCH"' _ "$1"
}

echo "== scripts/speed-gate.sh =="
check "amdgpu-arch suffix strip (gfx1012:xnack-)" "gfx1012" \
    "$(run_sg "$TMP/sg-detect-kfd.sh" "$TMP/bin-amdgpu:$BASE_PATH")"
check "KFD 100102 mapping" "gfx1012" \
    "$(run_sg "$TMP/sg-detect-kfd.sh" "$TMP/bin-empty:$BASE_PATH")"
check "rocminfo suffix strip" "gfx1012" \
    "$(run_sg "$TMP/sg-detect-nokfd.sh" "$TMP/bin-rocminfo:$BASE_PATH")"
check "HSA_OVERRIDE 10.1.2" "gfx1012" \
    "$(HSA_OVERRIDE_GFX_VERSION=10.1.2 PATH="$TMP/bin-empty:$BASE_PATH" bash -c 'unset HIPFIRE_BASELINE_ARCH; source "$1"; printf "%s" "$BASELINE_ARCH"' _ "$TMP/sg-detect-nokfd.sh")"
check "HSA_OVERRIDE 10.1.0 unchanged" "gfx1010" \
    "$(HSA_OVERRIDE_GFX_VERSION=10.1.0 PATH="$TMP/bin-empty:$BASE_PATH" bash -c 'unset HIPFIRE_BASELINE_ARCH; source "$1"; printf "%s" "$BASELINE_ARCH"' _ "$TMP/sg-detect-nokfd.sh")"
check "HSA_OVERRIDE 10.3.0 unchanged" "gfx1030" \
    "$(HSA_OVERRIDE_GFX_VERSION=10.3.0 PATH="$TMP/bin-empty:$BASE_PATH" bash -c 'unset HIPFIRE_BASELINE_ARCH; source "$1"; printf "%s" "$BASELINE_ARCH"' _ "$TMP/sg-detect-nokfd.sh")"

# ── _detect-gpu.sh: source a copy with the KFD path redirected ────────────
echo
echo "== scripts/_detect-gpu.sh =="
sed -e "s#/sys/class/kfd/kfd/topology#$TMP/topology#g" \
    -e "s#/opt/rocm#$TMP/no-rocm#g" \
    "$DETECT_HELPER" > "$TMP/detect-helper-kfd.sh"
sed -e "s#/sys/class/kfd/kfd/topology#$TMP/no-such-topology#g" \
    -e "s#/opt/rocm#$TMP/no-rocm#g" \
    "$DETECT_HELPER" > "$TMP/detect-helper-nokfd.sh"

run_dg() {
    # $1 = helper script, $2 = PATH
    PATH="$2" bash -c 'unset HIPFIRE_DETECTED_ARCH HSA_OVERRIDE_GFX_VERSION; source "$1"; printf "%s" "${HIPFIRE_DETECTED_ARCH:-}"' _ "$1"
}

check "amdgpu-arch suffix strip (gfx1012:xnack-)" "gfx1012" \
    "$(run_dg "$TMP/detect-helper-kfd.sh" "$TMP/bin-amdgpu:$BASE_PATH")"
check "KFD 100102 mapping" "gfx1012" \
    "$(run_dg "$TMP/detect-helper-kfd.sh" "$TMP/bin-empty:$BASE_PATH")"
check "rocminfo suffix strip" "gfx1012" \
    "$(run_dg "$TMP/detect-helper-nokfd.sh" "$TMP/bin-rocminfo:$BASE_PATH")"
check "HSA_OVERRIDE 10.1.2" "gfx1012" \
    "$(HSA_OVERRIDE_GFX_VERSION=10.1.2 PATH="$TMP/bin-empty:$BASE_PATH" bash -c 'unset HIPFIRE_DETECTED_ARCH; source "$1"; printf "%s" "${HIPFIRE_DETECTED_ARCH:-}"' _ "$TMP/detect-helper-nokfd.sh")"
check "HSA_OVERRIDE 10.1.0 unchanged" "gfx1010" \
    "$(HSA_OVERRIDE_GFX_VERSION=10.1.0 PATH="$TMP/bin-empty:$BASE_PATH" bash -c 'unset HIPFIRE_DETECTED_ARCH; source "$1"; printf "%s" "${HIPFIRE_DETECTED_ARCH:-}"' _ "$TMP/detect-helper-nokfd.sh")"
check "HSA_OVERRIDE 10.3.0 unchanged" "gfx1030" \
    "$(HSA_OVERRIDE_GFX_VERSION=10.3.0 PATH="$TMP/bin-empty:$BASE_PATH" bash -c 'unset HIPFIRE_DETECTED_ARCH; source "$1"; printf "%s" "${HIPFIRE_DETECTED_ARCH:-}"' _ "$TMP/detect-helper-nokfd.sh")"

echo
echo "=== $pass passed, $fail failed ==="
[ "$fail" -eq 0 ]
