#!/usr/bin/env bash
# Routing test for the HOTSPOT early exit, GPU-gate switch, and serve-gate
# build, validation, binary paths and exit contracts in pre-commit.
# Runs the real hook in a scratch repo. Gate stubs record their own paths.
# Synthetic daemon logs exercise the real Qwen2 gate on the CPU.
set -u
unset $(git rev-parse --local-env-vars)  # scratch repos must not see the caller's repo (HIPF-1792)
# Env config overrides the repo-local core.quotePath pin below.
unset GIT_CONFIG_PARAMETERS GIT_CONFIG_COUNT HIPFIRE_PRECOMMIT_GPU HALO_GPU_LOCK
ROOT=$(cd "$(dirname "$0")/.." && pwd)
REAL_PYTHON3=$(command -v python3)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cd "$T" && git init -q . && git config core.quotePath true && mkdir -p .githooks scripts
cp "$ROOT/.githooks/pre-commit" .githooks/
for g in "$ROOT"/scripts/*gate*.sh; do
    [ -e "$g" ] || continue
    n=$(basename "$g" .sh)
    if [ "$n" = qwen2-reset-gate ]; then
        printf '#!/bin/sh\necho "%s daemon=${HIPFIRE_DAEMON_BIN:-}" >> "%s/calls"\nexit $(cat "%s/rc.%s" 2>/dev/null || echo 0)\n' "$n" "$T" "$T" "$n" > "scripts/$n.sh"
    else
        printf '#!/bin/sh\necho "%s daemon=${HIPFIRE_DAEMON_BIN:-} cli=${HIPFIRE_CLI_BIN:-}" >> "%s/calls"\nexit $(cat "%s/rc.%s" 2>/dev/null || echo 0)\n' "$n" "$T" "$T" "$n" > "scripts/$n.sh"
    fi
    chmod +x "scripts/$n.sh"
done
cp scripts/qwen2-reset-gate.sh "$T/qwen2-reset-gate.stub"
cp scripts/serve-loop-gate.sh "$T/serve-loop-gate.stub"
stub() { # name file-body: a GPU-free gate that records its name in `free`, fails if STUB_FAIL=name
    printf '%s\n' "$2" > "scripts/$1"; chmod +x "scripts/$1"
}
stub verify-bind-thread.sh "#!/bin/sh
echo bind >> \"$T/free\"; [ \"\${STUB_FAIL:-}\" != bind ]"
stub check-fmt-bomb.sh "#!/bin/sh
echo fmt >> \"$T/free\"; [ \"\${STUB_FAIL:-}\" != fmt ]"
printf 'import os, sys\nsys.exit(os.environ.get("STUB_FAIL") == "maps")\n' > scripts/check-crate-maps.py
printf ":\n" > scripts/leanup-ratchets.sh
mkdir -p bin
printf '#!/bin/sh\necho "cargo $*" >> "%s/calls"\n[ "${STUB_FAIL:-}" != cargo ] || exit 1\nmkdir -p target/test-target/release\nfor b in daemon hipfire; do\n    [ "${STUB_MISSING_BIN:-}" = "$b" ] && continue\n    : > "target/test-target/release/$b"\n    chmod +x "target/test-target/release/$b"\ndone\n' "$T" > bin/cargo; chmod +x bin/cargo
printf '#!/bin/sh\n[ "${STUB_EMPTY_HOST:-}" != 1 ] || exit 0\necho "host: ${STUB_HOST_TARGET:-test-target}"\n' > bin/rustc; chmod +x bin/rustc
printf '#!/bin/sh\nif [ "${1:-}" = - ]; then\n    [ "$2" = "%s/target/test-target/release/daemon" ] || { echo "wrong daemon path: $2" >&2; exit 88; }\n    echo "qwen-python daemon=$2" >> "%s/calls"\n    cat "$QWEN_TEST_LOG"\n    exit "${QWEN_TEST_RC:-0}"\nfi\nexec "$REAL_PYTHON3" "$@"\n' "$T" "$T" > bin/python3; chmod +x bin/python3
fail=0
HOOK_ENV="HIPFIRE_PRECOMMIT_GPU=1" # VAR=val words for the hook; the halo-lock cases override it
run() { # name expect(gates|none|any) paths...; WANT_RC (default 0), GATE_RC (words gate=rc), REAL_QWEN, MISSING_GATE, MALFORMED_GATE, WANT_CALL / WANT_NOT_CALL, WANT_SERVE / WANT_QWEN, WANT_OUT / WANT_OUT2 / WANT_NOT_OUT
    local name=$1 expect=$2 rc reason miss extra c kv; shift 2
    : > "$T/calls"; : > "$T/free"; rm -rf "$T/target"; rm -f "$T"/rc.*; git reset -q; mkdir -p benchmarks/engine-loop-ab crates/x/src
    cp "$T/serve-loop-gate.stub" scripts/serve-loop-gate.sh
    if [ "${REAL_QWEN:-0}" = 1 ]; then cp "$ROOT/scripts/qwen2-reset-gate.sh" scripts/qwen2-reset-gate.sh; else cp "$T/qwen2-reset-gate.stub" scripts/qwen2-reset-gate.sh; fi
    [ -z "${MISSING_GATE:-}" ] || rm -f "scripts/$MISSING_GATE"
    if [ -n "${MALFORMED_GATE:-}" ]; then printf 'if true; then\n' > "scripts/$MALFORMED_GATE"; chmod +x "scripts/$MALFORMED_GATE"; fi
    for kv in ${GATE_RC:-}; do echo "${kv#*=}" > "$T/rc.${kv%%=*}"; done
    for f in "$@"; do mkdir -p "$(dirname "$f")"; echo "$RANDOM" > "$f"; git add -f "$f"; done
    env PATH="$T/bin:$PATH" REAL_PYTHON3="$REAL_PYTHON3" $HOOK_ENV SKIP_REGEN=1 SKIP_FMT_CHECK=1 HIPFIRE_SKIP_AGENTIC_GATE=0 bash .githooks/pre-commit >"$T/out" 2>&1
    rc=$?
    miss=; for c in ${WANT_CALL:-}; do grep -q "$c" "$T/calls" || miss=$c; done
    extra=; for c in ${WANT_NOT_CALL:-}; do ! grep -q "$c" "$T/calls" || extra=$c; done
    if [ "$rc" -ne "${WANT_RC:-0}" ]; then reason="hook exit $rc"
    elif [ "$expect" = none ] && [ -s "$T/calls" ]; then reason="gates ran"
    elif [ "$expect" = gates ] && ! grep -q gate "$T/calls"; then reason="no gate"
    elif [ -n "$miss" ]; then reason="call $miss did not occur"
    elif [ -n "$extra" ]; then reason="call $extra occurred"
    elif [ -n "${WANT_SERVE:-}" ] && ! grep -Fxq "$WANT_SERVE" "$T/calls"; then reason="serve gate did not receive its exact binary paths"
    elif [ -n "${WANT_QWEN:-}" ] && ! grep -Fxq "$WANT_QWEN" "$T/calls"; then reason="Qwen2 gate did not receive its exact daemon path"
    elif [ -n "${WANT_FIRST:-}" ] && ! head -n1 "$T/calls" | grep -q "$WANT_FIRST"; then reason="first call is not $WANT_FIRST"
    elif [ -n "${WANT_OUT:-}" ] && ! grep -Fq "$WANT_OUT" "$T/out"; then reason="output lacks $WANT_OUT"
    elif [ -n "${WANT_OUT2:-}" ] && ! grep -Fq "$WANT_OUT2" "$T/out"; then reason="output lacks $WANT_OUT2"
    elif [ -n "${WANT_NOT_OUT:-}" ] && grep -Fq "$WANT_NOT_OUT" "$T/out"; then reason="output contains $WANT_NOT_OUT"
    elif [ -n "${WANT_HINT:-}" ] && [ "$WANT_HINT" = yes ] && ! grep -q halo-gpu-run "$T/out"; then reason="no queue hint"
    elif [ "${WANT_HINT:-}" = no ] && grep -q halo-gpu-run "$T/out"; then reason="queue hint on a box without the lock"
    elif [ -n "${WANT_FREE:-}" ] && ! grep -q "$WANT_FREE" "$T/free"; then reason="GPU-free gate $WANT_FREE did not run"
    else echo "ok   $name"; return; fi
    echo "FAIL $name: $reason"
    sed 's/^/    /' "$T/out"
    fail=1
}
make_qwen_log() {
    local log=$1 ceiling=$2 commits=$3 panic=$4 tokens=${5:-16} i
    : > "$log"
    [ "$ceiling" = 1 ] && echo "resetting Qwen2State.next_pos" >> "$log"
    [ "$panic" = 1 ] && echo '{"type":"error","message":"daemon failed"}' >> "$log"
    for ((i=0; i<tokens; i++)); do echo '{"type":"token"}' >> "$log"; done
    for ((i=0; i<commits; i++)); do echo '{"type":"done","finish_reason":"stop"}' >> "$log"; done
    [ "$commits" -lt 16 ] && echo '{"type":"done","finish_reason":"aborted"}' >> "$log"
}
run json-only none benchmarks/engine-loop-ab/qwen4-mq4xts-mtp.lane-tau.json
run json-nonascii none "benchmarks/engine-loop-ab/mq4-café.json"
run bench-txt none benchmarks/mq4.txt
run fixture-json none fixtures/mq4.json
run code gates crates/x/src/forward.rs
run quoted-path gates "kernels/ü.hip"
run mixed gates crates/x/src/forward.rs benchmarks/engine-loop-ab/mq4-a.json
# GPU gates are off by env or by the halo lock.
mkdir -p "$T/halo" "$T/plain"; : > "$T/halo/.halo-gpu.lock"
HOOK_ENV="HOME=$T/plain HIPFIRE_PRECOMMIT_GPU=0" WANT_HINT=no run gpu-off none crates/x/src/forward.rs
HOOK_ENV="HOME=$T/plain HIPFIRE_PRECOMMIT_GPU=true" run gpu-other-value none crates/x/src/forward.rs
HOOK_ENV="HOME=$T/plain HIPFIRE_PRECOMMIT_GPU=" run gpu-empty-value none crates/x/src/forward.rs
HOOK_ENV="HOME=$T/halo" WANT_HINT=yes run halo-lock-default none crates/x/src/forward.rs
HOOK_ENV="HOME=$T/plain HALO_GPU_LOCK=$T/halo/.halo-gpu.lock" run halo-lock-env none crates/x/src/forward.rs
HOOK_ENV="HOME=$T/halo HALO_GPU_LOCK=$T/missing.lock" run halo-lock-env-missing gates crates/x/src/forward.rs
HOOK_ENV="HOME=$T/halo HALO_GPU_LOCK=" run halo-lock-env-empty none crates/x/src/forward.rs
HOOK_ENV="HOME=$T/halo HIPFIRE_PRECOMMIT_GPU=1" run halo-lock-forced gates crates/x/src/forward.rs
HOOK_ENV="HOME=$T/plain" run no-halo-lock-default gates crates/x/src/forward.rs
HOOK_ENV="HOME=$T/halo" WANT_HINT=yes WANT_OUT='HIPFIRE_DAEMON_BIN="$GATE_BIN_DIR/daemon" HIPFIRE_CLI_BIN="$GATE_BIN_DIR/hipfire" halo-gpu-run --issue HIPF-N --class short -- ./scripts/serve-loop-gate.sh' WANT_OUT2='HIPFIRE_DAEMON_BIN="$GATE_BIN_DIR/daemon" halo-gpu-run --issue HIPF-N --class short -- bash ./scripts/qwen2-reset-gate.sh' run halo-lock-serve none crates/hipfire-daemon/src/main.rs
# Daemon state changes build host binaries before both gates.
HOOK_ENV="HOME=$T/plain CARGO_TARGET_DIR=$T/custom CARGO_BUILD_TARGET_DIR=$T/configured CARGO_BUILD_TARGET=other-target HIPFIRE_DAEMON_BIN=$T/stale-daemon HIPFIRE_CLI_BIN=$T/stale-cli" WANT_FIRST="cargo build --release --target test-target --target-dir $T/target -p hipfire-daemon -p hipfire-cli" WANT_CALL="serve-loop-gate qwen2-reset-gate daemon=$T/target/test-target/release/daemon cli=$T/target/test-target/release/hipfire" WANT_SERVE="serve-loop-gate daemon=$T/target/test-target/release/daemon cli=$T/target/test-target/release/hipfire" WANT_QWEN="qwen2-reset-gate daemon=$T/target/test-target/release/daemon" run daemon-main gates crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" WANT_CALL="serve-loop-gate qwen2-reset-gate" run daemon-slots gates crates/hipfire-daemon/src/slots.rs
HOOK_ENV="HOME=$T/plain" WANT_CALL="serve-loop-gate qwen2-reset-gate" run daemon-request-guards gates crates/hipfire-daemon/src/request_guards.rs
HOOK_ENV="HOME=$T/plain" WANT_NOT_CALL="serve-loop-gate qwen2-reset-gate cargo" run daemon-bench gates crates/hipfire-daemon/src/bench.rs
HOOK_ENV="HOME=$T/plain" run daemon-bin gates crates/hipfire-daemon/src/bin/hipfire-weight-host.rs
HOOK_ENV="HOME=$T/plain" WANT_NOT_CALL="serve-loop-gate qwen2-reset-gate" run forward-slots gates crates/hipfire-arch-qwen35/src/forward_slots.rs
HOOK_ENV="HOME=$T/plain" WANT_FIRST="cargo build" WANT_CALL="serve-loop-gate qwen2-reset-gate" run speculative gates crates/hipfire-arch-qwen35/src/speculative.rs
# Missing or malformed gate scripts fail before the build or any gate runs.
HOOK_ENV="HOME=$T/plain" MISSING_GATE=serve-loop-gate.sh WANT_RC=1 WANT_NOT_CALL="cargo serve-loop-gate qwen2-reset-gate" WANT_OUT="required gate script is missing or unreadable" run serve-gate-missing any crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" MISSING_GATE=qwen2-reset-gate.sh WANT_RC=1 WANT_NOT_CALL="cargo serve-loop-gate qwen2-reset-gate" WANT_OUT="required gate script is missing or unreadable" run qwen2-gate-missing any crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" MALFORMED_GATE=serve-loop-gate.sh WANT_RC=1 WANT_NOT_CALL="cargo serve-loop-gate qwen2-reset-gate" WANT_OUT="failed Bash syntax check" run serve-gate-malformed any crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" MALFORMED_GATE=qwen2-reset-gate.sh WANT_RC=1 WANT_NOT_CALL="cargo serve-loop-gate qwen2-reset-gate" WANT_OUT="failed Bash syntax check" run qwen2-gate-malformed any crates/hipfire-daemon/src/main.rs
# Target or binary setup failures also block.
HOOK_ENV="HOME=$T/plain STUB_EMPTY_HOST=1" WANT_RC=1 WANT_NOT_CALL="cargo serve-loop-gate qwen2-reset-gate" WANT_OUT="rustc did not report the host target" run serve-host-missing any crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain STUB_MISSING_BIN=daemon" WANT_RC=1 WANT_CALL=cargo WANT_NOT_CALL="serve-loop-gate qwen2-reset-gate" WANT_OUT="cargo build did not produce" run serve-daemon-missing any crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain STUB_MISSING_BIN=hipfire" WANT_RC=1 WANT_CALL=cargo WANT_NOT_CALL="serve-loop-gate qwen2-reset-gate" WANT_OUT="cargo build did not produce" run serve-cli-missing any crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain STUB_FAIL=cargo" WANT_RC=1 WANT_NOT_CALL="serve-loop-gate qwen2-reset-gate" WANT_OUT="COMMIT BLOCKED: cargo build" run serve-build-fails any crates/hipfire-daemon/src/main.rs
# Only documented no-verdict statuses warn; unexpected exits block.
HOOK_ENV="HOME=$T/plain" GATE_RC="serve-loop-gate=1" WANT_RC=1 WANT_NOT_CALL="qwen2-reset-gate" WANT_OUT="COMMIT BLOCKED: serve-loop gate" run serve-gate-fails any crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" GATE_RC="serve-loop-gate=2" WANT_CALL="qwen2-reset-gate agentic-gate speed-gate" WANT_OUT="serve-loop-gate: no verdict" WANT_NOT_OUT="Both gates passed" run serve-gate-no-verdict gates crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" GATE_RC="qwen2-reset-gate=1" WANT_RC=1 WANT_NOT_CALL="agentic-gate" WANT_OUT="COMMIT BLOCKED: qwen2 reset gate reported a failure" run qwen2-gate-fails gates crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" GATE_RC="qwen2-reset-gate=2" WANT_CALL="agentic-gate speed-gate" WANT_OUT="qwen2-reset-gate: no verdict" run qwen2-gate-incomplete-or-infra gates crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" GATE_RC="qwen2-reset-gate=3" WANT_CALL="agentic-gate speed-gate" WANT_OUT="qwen2-reset-gate: no verdict" run qwen2-gate-no-model gates crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" GATE_RC="serve-loop-gate=2 qwen2-reset-gate=1" WANT_RC=1 WANT_NOT_CALL="agentic-gate" WANT_OUT="COMMIT BLOCKED: qwen2 reset gate reported a failure" run serve-no-verdict-qwen-fails gates crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" GATE_RC="serve-loop-gate=126" WANT_RC=1 WANT_NOT_CALL="agentic-gate" WANT_OUT="COMMIT BLOCKED: serve-loop gate exited unexpectedly" run serve-gate-unexpected-exit gates crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" GATE_RC="qwen2-reset-gate=126" WANT_RC=1 WANT_NOT_CALL="agentic-gate" WANT_OUT="COMMIT BLOCKED: qwen2 reset gate exited unexpectedly" run qwen2-gate-unexpected-exit gates crates/hipfire-daemon/src/main.rs
# The real Qwen2 gate handles daemon logs and process statuses on the CPU.
mkdir -p "$T/models"; : > "$T/models/qwen25-0.5b-instruct.mq4"
make_qwen_log "$T/qwen-reset-noop.log" 1 15 0
HOOK_ENV="HOME=$T/plain HIPFIRE_MODELS_DIR=$T/models QWEN_TEST_LOG=$T/qwen-reset-noop.log QWEN_TEST_RC=0" REAL_QWEN=1 WANT_RC=1 WANT_NOT_CALL="agentic-gate" WANT_OUT="COMMIT BLOCKED: qwen2 reset gate reported a failure" run qwen2-real-reset-noop gates crates/hipfire-daemon/src/main.rs
make_qwen_log "$T/qwen-panic.log" 0 16 1
HOOK_ENV="HOME=$T/plain HIPFIRE_MODELS_DIR=$T/models QWEN_TEST_LOG=$T/qwen-panic.log QWEN_TEST_RC=0" REAL_QWEN=1 WANT_RC=1 WANT_NOT_CALL="agentic-gate" WANT_OUT="COMMIT BLOCKED: qwen2 reset gate reported a failure" run qwen2-real-panic-exit-zero gates crates/hipfire-daemon/src/main.rs
make_qwen_log "$T/qwen-panic-line.log" 0 16 0
echo "thread worker panicked" >> "$T/qwen-panic-line.log"
HOOK_ENV="HOME=$T/plain HIPFIRE_MODELS_DIR=$T/models QWEN_TEST_LOG=$T/qwen-panic-line.log QWEN_TEST_RC=0" REAL_QWEN=1 WANT_RC=1 WANT_NOT_CALL="agentic-gate" WANT_OUT="COMMIT BLOCKED: qwen2 reset gate reported a failure" run qwen2-real-plain-panic-exit-zero gates crates/hipfire-daemon/src/main.rs
make_qwen_log "$T/qwen-daemon-exit.log" 0 16 0
HOOK_ENV="HOME=$T/plain HIPFIRE_MODELS_DIR=$T/models QWEN_TEST_LOG=$T/qwen-daemon-exit.log QWEN_TEST_RC=42" REAL_QWEN=1 WANT_RC=1 WANT_NOT_CALL="agentic-gate" WANT_OUT="COMMIT BLOCKED: qwen2 reset gate reported a failure" run qwen2-real-nonzero-daemon-exit gates crates/hipfire-daemon/src/main.rs
make_qwen_log "$T/qwen-zero-tokens.log" 0 16 0 0
HOOK_ENV="HOME=$T/plain HIPFIRE_MODELS_DIR=$T/models QWEN_TEST_LOG=$T/qwen-zero-tokens.log QWEN_TEST_RC=0" REAL_QWEN=1 WANT_RC=1 WANT_NOT_CALL="agentic-gate" WANT_OUT="COMMIT BLOCKED: qwen2 reset gate reported a failure" run qwen2-real-zero-tokens gates crates/hipfire-daemon/src/main.rs
make_qwen_log "$T/qwen-incomplete.log" 0 15 0
HOOK_ENV="HOME=$T/plain HIPFIRE_MODELS_DIR=$T/models QWEN_TEST_LOG=$T/qwen-incomplete.log QWEN_TEST_RC=0" REAL_QWEN=1 WANT_CALL="agentic-gate speed-gate" WANT_OUT="incomplete turns" run qwen2-real-incomplete-turns gates crates/hipfire-daemon/src/main.rs
make_qwen_log "$T/qwen-hang.log" 0 0 0
HOOK_ENV="HOME=$T/plain HIPFIRE_MODELS_DIR=$T/models QWEN_TEST_LOG=$T/qwen-hang.log QWEN_TEST_RC=124" REAL_QWEN=1 WANT_RC=1 WANT_NOT_CALL="agentic-gate" WANT_OUT="COMMIT BLOCKED: qwen2 reset gate reported a failure" run qwen2-real-hang gates crates/hipfire-daemon/src/main.rs
make_qwen_log "$T/qwen-pass.log" 0 16 0
HOOK_ENV="HOME=$T/plain HIPFIRE_MODELS_DIR=$T/models QWEN_TEST_LOG=$T/qwen-pass.log QWEN_TEST_RC=0" REAL_QWEN=1 WANT_CALL="agentic-gate speed-gate" WANT_OUT="daemon=$T/target/test-target/release/daemon" run qwen2-real-pass gates crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain HIPFIRE_MODELS_DIR=$T/no-models" REAL_QWEN=1 WANT_CALL="agentic-gate speed-gate" WANT_OUT="qwen2-reset-gate: SKIPPED" run qwen2-real-no-model gates crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/halo" WANT_FREE=bind run halo-lock-bind none crates/rdna-compute/src/dispatch.rs
HOOK_ENV="HOME=$T/halo STUB_FAIL=bind" WANT_RC=1 run halo-lock-bind-fails none crates/rdna-compute/src/dispatch.rs
HOOK_ENV="HOME=$T/halo STUB_FAIL=maps" WANT_RC=1 run halo-lock-maps-fails none crates/x/src/forward.rs
HOOK_ENV="HOME=$T/halo STUB_FAIL=fmt" WANT_RC=1 run halo-lock-fmt-fails none crates/x/src/forward.rs
exit $fail
