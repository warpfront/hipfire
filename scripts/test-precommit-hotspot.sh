#!/usr/bin/env bash
# Routing test for the HOTSPOT early exit and the GPU-gate switch in
# .githooks/pre-commit (HIPF-630, HIPF-1073).
# Runs the real hook in a scratch repo. Gate scripts are stubs that record calls.
set -u
# Env config overrides the repo-local core.quotePath pin below.
unset GIT_CONFIG_PARAMETERS GIT_CONFIG_COUNT HIPFIRE_PRECOMMIT_GPU
ROOT=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cd "$T" && git init -q . && git config core.quotePath true && mkdir -p .githooks scripts
cp "$ROOT/.githooks/pre-commit" .githooks/
for g in "$ROOT"/scripts/*gate*.sh "$ROOT"/scripts/verify-bind-thread.sh "$ROOT"/scripts/check-fmt-bomb.sh; do
    [ -e "$g" ] && case "$g" in *gate*) b="echo \"\$0\" >> \"$T/calls\"";; *) b=:;; esac && printf "#!/bin/sh\n%s\n" "$b" > "scripts/$(basename "$g")" \
        && chmod +x "scripts/$(basename "$g")"
done
printf "pass\n" > scripts/check-crate-maps.py; printf ":\n" > scripts/leanup-ratchets.sh
fail=0
HOOK_ENV="HIPFIRE_PRECOMMIT_GPU=1" # VAR=val words for the hook; the halo-lock cases override it
run() { # name expect(gates|none) paths...
    local name=$1 expect=$2 rc reason; shift 2
    : > "$T/calls"; git reset -q; mkdir -p benchmarks/engine-loop-ab crates/x/src
    for f in "$@"; do mkdir -p "$(dirname "$f")"; echo "$RANDOM" > "$f"; git add -f "$f"; done
    env $HOOK_ENV SKIP_REGEN=1 SKIP_FMT_CHECK=1 HIPFIRE_SKIP_AGENTIC_GATE=0 bash .githooks/pre-commit >"$T/out" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then reason="hook exit $rc"
    elif [ "$expect" = none ] && [ -s "$T/calls" ]; then reason="gates ran"
    elif [ "$expect" = gates ] && ! grep -q gate "$T/calls"; then reason="no gate"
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
# GPU gates: off by env, and off by default where ~/.halo-gpu.lock exists (HIPF-1073).
mkdir -p "$T/halo" "$T/plain"; : > "$T/halo/.halo-gpu.lock"
HOOK_ENV="HIPFIRE_PRECOMMIT_GPU=0" run gpu-off none crates/x/src/forward.rs
HOOK_ENV="HOME=$T/halo" run halo-lock-default none crates/x/src/forward.rs
HOOK_ENV="HOME=$T/halo HIPFIRE_PRECOMMIT_GPU=1" run halo-lock-forced gates crates/x/src/forward.rs
HOOK_ENV="HOME=$T/plain" run no-halo-lock-default gates crates/x/src/forward.rs
exit $fail
