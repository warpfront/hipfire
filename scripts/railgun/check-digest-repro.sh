#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
#
# Two-build reproducibility of everything a pinned digest is built from: builds the receipt corpus tool
# (`railgun-jit-corpus`) twice from one commit the way scripts/build-binary-archive.sh does (a `git archive`
# of the commit in a fresh, differently named source directory, a fresh target dir, a clean environment, the
# pinned toolchain), runs `railgun-jit-corpus native-receipts` of both for every arch, and requires the
# lines (`<arch> <module> <image sha256> <receipt sha256>`) to be identical. The receipt digest is what a
# node's `receipt_sha256` and so every mixed-profile digest (`railgun::g4::mixed_profile_digest`) covers.
#
# What it catches: a receipt that reads anything but the object and the certifier's code. The B3 inventory
# (2026-12-02) found the receipts carried `git rev-parse HEAD` of the build-time source directory, run when
# the tool ran: one fixed hipfire binary named four different digests of one program in four jobs, a release
# binary wrote `unknown`, and no pin captured in a worktree could hold anywhere else. One tool is also run
# with GIT_DIR pointing at the real repository and one with `git` unfindable; all runs must agree.
#
# CPU only, no GPU, no hipcc: embedded objects and the certifier only. Minutes of build per tool (two cold
# release builds); not a per-PR gate, a nightly / release one.
#
# Usage: scripts/railgun/check-digest-repro.sh [--commit REV] [--work DIR] [--keep] [--require-identical-binary]
#   --commit REV   default HEAD
#   --work DIR     scratch (default $REPO/target/digest-repro; removed on success, kept on failure)
#   --keep         keep the scratch (both tools, the receipt lines) on success too
#   --require-identical-binary
#                  also fail when the two tool binaries differ (cargo embeds the source directory's path, so
#                  they differ unless both builds use one path; informational otherwise)
# Environment: REPRO_BUILD_WRAPPER (a command that runs its arguments, e.g. a build-slot lock), CARGO_BUILD_JOBS.
# Exit 0: identical. 1: lines differ (the diff is printed). 2: usage or build failure.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
REV=HEAD
WORK="$REPO/target/digest-repro"
STRICT_BIN=0
KEEP=0
ARCHS=(gfx1100 gfx1151 gfx1201)

while [ "$#" -gt 0 ]; do
    case "$1" in
        --commit) REV="${2:?--commit needs a value}"; shift 2 ;;
        --work) WORK="${2:?--work needs a value}"; shift 2 ;;
        --require-identical-binary) STRICT_BIN=1; shift ;;
        --keep) KEEP=1; shift ;;
        -h|--help) sed -n '2,31p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "ERROR: unknown argument $1" >&2; exit 2 ;;
    esac
done

COMMIT="$(git -C "$REPO" rev-parse --verify --quiet "$REV^{commit}")" \
    || { echo "ERROR: $REV is not a commit in $REPO" >&2; exit 2; }
TOOLCHAIN="$(tr -d '[:space:]' < "$REPO/scripts/release-toolchain.txt")"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"

build() { # build <n>: prints the tool path
    local n=$1 src
    src="$(mktemp -d "$WORK/src-$n.XXXXXXXX")"
    git -C "$REPO" archive --format=tar "$COMMIT" | tar -x -C "$src"
    mkdir -p "$WORK/home-$n" "$WORK/target-$n"
    (
        cd "$src"
        # shellcheck disable=SC2086
        env -i "PATH=$PATH" "HOME=$WORK/home-$n" LANG=C.UTF-8 \
            "CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}" "RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}" \
            "RUSTUP_TOOLCHAIN=$TOOLCHAIN" RUSTUP_AUTO_INSTALL=0 \
            "CARGO_TARGET_DIR=$WORK/target-$n" "HIPFIRE_KERNEL_CACHE=$WORK/kernel-cache-$n" \
            "HIPFIRE_BUILD_COMMIT_OVERRIDE=$COMMIT" ${CARGO_BUILD_JOBS:+"CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS"} \
            ${REPRO_BUILD_WRAPPER:-} cargo +"$TOOLCHAIN" build --release --locked \
            -p railgun-jitcorpus --bin railgun-jit-corpus >&2
    ) || { echo "ERROR: build $n failed" >&2; exit 2; }
    echo "$WORK/target-$n/release/railgun-jit-corpus"
}

run_tool() { # run_tool <tool> <out> [env assignments...]
    local tool=$1 out=$2
    shift 2
    local arch_args=()
    for a in "${ARCHS[@]}"; do arch_args+=(--arch "$a"); done
    # Neutral cwd, no inherited environment: the tool must not need either.
    (cd "$WORK" && env -i "PATH=$PATH" "$@" "$tool" native-receipts "${arch_args[@]}") > "$out"
}

T1="$(build 1)"
T2="$(build 2)"
echo "tool 1: $(sha256sum "$T1" | cut -d' ' -f1)"
echo "tool 2: $(sha256sum "$T2" | cut -d' ' -f1)"

run_tool "$T1" "$WORK/receipts-1.txt"
run_tool "$T2" "$WORK/receipts-2.txt"
run_tool "$T1" "$WORK/receipts-1-gitdir.txt" "GIT_DIR=$REPO/.git"
run_tool "$T1" "$WORK/receipts-1-nogit.txt" "PATH=/nonexistent"

fail=0
[ -s "$WORK/receipts-1.txt" ] || { echo "FAIL: tool 1 printed no receipt digests"; fail=1; }
for f in receipts-2 receipts-1-gitdir receipts-1-nogit; do
    if ! diff -u "$WORK/receipts-1.txt" "$WORK/$f.txt"; then
        echo "FAIL: $f differs from receipts-1 (a receipt depends on more than the object and the certifier)"
        fail=1
    fi
done
if [ "$(sha256sum < "$T1")" != "$(sha256sum < "$T2")" ]; then
    echo "NOTE: the two tool binaries differ (the embedded source directory differs between the builds)"
    [ "$STRICT_BIN" -eq 0 ] || { echo "FAIL: --require-identical-binary"; fail=1; }
fi
if [ "$fail" -eq 0 ]; then
    echo "OK: $(wc -l < "$WORK/receipts-1.txt") native receipt digests, identical across two builds of $COMMIT"
    [ "$KEEP" -eq 1 ] || rm -rf "$WORK"
    exit 0
fi
echo "kept $WORK"
exit 1
