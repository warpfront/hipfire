#!/usr/bin/env bash
# Routing test for the HOTSPOT early exit and the GPU-gate switch in
# .githooks/pre-commit (HIPF-630, HIPF-1073).
# Runs the real hook in a scratch repo. Gate scripts are stubs that record calls;
# GPU-free gate stubs record in `free` and fail when STUB_FAIL names them.
set -u
# Env config overrides the repo-local core.quotePath pin below.
unset GIT_CONFIG_PARAMETERS GIT_CONFIG_COUNT HIPFIRE_PRECOMMIT_GPU HALO_GPU_LOCK
ROOT=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cd "$T" && git init -q . && git config core.quotePath true && mkdir -p .githooks scripts
cp "$ROOT/.githooks/pre-commit" .githooks/
for g in "$ROOT"/scripts/*gate*.sh; do
    [ -e "$g" ] && printf '#!/bin/sh\necho "$0" >> "%s"\n' "$T/calls" > "scripts/$(basename "$g")" && chmod +x "scripts/$(basename "$g")"
done
stub() { # name file-body: a GPU-free gate that records its name in `free`, fails if STUB_FAIL=name
    printf '%s\n' "$2" > "scripts/$1"; chmod +x "scripts/$1"
}
stub verify-bind-thread.sh "#!/bin/sh
echo bind >> \"$T/free\"; [ \"\${STUB_FAIL:-}\" != bind ]"
stub check-fmt-bomb.sh "#!/bin/sh
echo fmt >> \"$T/free\"; [ \"\${STUB_FAIL:-}\" != fmt ]"
printf 'import os, sys\nsys.exit(os.environ.get("STUB_FAIL") == "maps")\n' > scripts/check-crate-maps.py
printf ":\n" > scripts/leanup-ratchets.sh
fail=0
HOOK_ENV="HIPFIRE_PRECOMMIT_GPU=1" # VAR=val words for the hook; the halo-lock cases override it
run() { # name expect(gates|none) paths...; WANT_RC (default 0), WANT_FREE (a GPU-free gate that must have run), WANT_HINT (yes|no: queue hint in the output), WANT_CALL / WANT_NOT_CALL (words: gate scripts that must / must not have run)
    local name=$1 expect=$2 rc reason miss extra c; shift 2
    : > "$T/calls"; : > "$T/free"; git reset -q; mkdir -p benchmarks/engine-loop-ab crates/x/src
    for f in "$@"; do mkdir -p "$(dirname "$f")"; echo "$RANDOM" > "$f"; git add -f "$f"; done
    env $HOOK_ENV SKIP_REGEN=1 SKIP_FMT_CHECK=1 HIPFIRE_SKIP_AGENTIC_GATE=0 bash .githooks/pre-commit >"$T/out" 2>&1
    rc=$?
    miss=; for c in ${WANT_CALL:-}; do grep -q "$c" "$T/calls" || miss=$c; done
    extra=; for c in ${WANT_NOT_CALL:-}; do ! grep -q "$c" "$T/calls" || extra=$c; done
    if [ "$rc" -ne "${WANT_RC:-0}" ]; then reason="hook exit $rc"
    elif [ "$expect" = none ] && [ -s "$T/calls" ]; then reason="gates ran"
    elif [ "$expect" = gates ] && ! grep -q gate "$T/calls"; then reason="no gate"
    elif [ -n "$miss" ]; then reason="gate $miss did not run"
    elif [ -n "$extra" ]; then reason="gate $extra ran"
    elif [ -n "${WANT_FREE:-}" ] && ! grep -q "$WANT_FREE" "$T/free"; then reason="GPU-free gate $WANT_FREE did not run"
    elif [ "${WANT_HINT:-}" = yes ] && ! grep -q halo-gpu-run "$T/out"; then reason="no queue hint"
    elif [ "${WANT_HINT:-}" = no ] && grep -q halo-gpu-run "$T/out"; then reason="queue hint on a box without the lock"
    else echo "ok   $name"; return; fi
    echo "FAIL $name: $reason"
    sed 's/^/    /' "$T/out"
    fail=1
}
run json-only none benchmarks/engine-loop-ab/qwen4-mq4xts-mtp.lane-tau.json
run json-nonascii none "benchmarks/engine-loop-ab/mq4-café.json"
run bench-txt none benchmarks/mq4.txt
run fixture-json none fixtures/mq4.json
run code gates crates/x/src/forward.rs
run quoted-path gates "kernels/ü.hip"
run mixed gates crates/x/src/forward.rs benchmarks/engine-loop-ab/mq4-a.json
# GPU gates: off by env, and off by default where the halo GPU lock exists (HIPF-1073).
# The skip comes after every GPU-free gate and before every GPU gate, so each case
# below pins one side: GPU-free gates still run and still fail (rc 1), GPU gates do not.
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
HOOK_ENV="HOME=$T/halo" WANT_HINT=yes run halo-lock-serve none crates/hipfire-daemon/src/main.rs
# The daemon crate moved from examples/daemon.rs (HIPF-1098): its sources start the gates.
HOOK_ENV="HOME=$T/plain" WANT_CALL="serve-loop-gate qwen2-reset-gate" run daemon-main gates crates/hipfire-daemon/src/main.rs
HOOK_ENV="HOME=$T/plain" WANT_CALL="serve-loop-gate qwen2-reset-gate" run daemon-slots gates crates/hipfire-daemon/src/slots.rs
HOOK_ENV="HOME=$T/plain" WANT_CALL="serve-loop-gate qwen2-reset-gate" run daemon-request-guards gates crates/hipfire-daemon/src/request_guards.rs
HOOK_ENV="HOME=$T/plain" WANT_NOT_CALL="serve-loop-gate qwen2-reset-gate" run daemon-bench gates crates/hipfire-daemon/src/bench.rs
HOOK_ENV="HOME=$T/plain" run daemon-bin gates crates/hipfire-daemon/src/bin/hipfire-weight-host.rs
HOOK_ENV="HOME=$T/plain" WANT_NOT_CALL="serve-loop-gate qwen2-reset-gate" run forward-slots gates crates/hipfire-arch-qwen35/src/forward_slots.rs
HOOK_ENV="HOME=$T/plain" WANT_CALL="serve-loop-gate qwen2-reset-gate" run speculative gates crates/hipfire-arch-qwen35/src/speculative.rs
HOOK_ENV="HOME=$T/halo" WANT_FREE=bind run halo-lock-bind none crates/rdna-compute/src/dispatch.rs
HOOK_ENV="HOME=$T/halo STUB_FAIL=bind" WANT_RC=1 run halo-lock-bind-fails none crates/rdna-compute/src/dispatch.rs
HOOK_ENV="HOME=$T/halo STUB_FAIL=maps" WANT_RC=1 run halo-lock-maps-fails none crates/x/src/forward.rs
HOOK_ENV="HOME=$T/halo STUB_FAIL=fmt" WANT_RC=1 run halo-lock-fmt-fails none crates/x/src/forward.rs
exit $fail
