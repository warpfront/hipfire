#!/bin/bash
# Halo slice-0a J1 capture (runs on hipx inside ONE fabric correct-class job; never nest).
#   (a) ledger tool at ctx 128 (cold private cache + module-load audit -> exact-object census)
#       and ctx 2048 (fresh process, own private cache), both bodies, with pointer resolution
#   (b) rocprofv3 --kernel-trace of the eager decode (--no-ledger --steps 32) at ctx 128 / 2048
#   (c) served-ref: inkling_kld bench-decode --body stock (diagnostic; not counted toward any A/A rule)
# usage: j1-capture.sh <tag> ; env: H_ROOT (default ~/qcal/release-0.5.0/inkling/halo-pm/halo0a-run),
#   H_MODEL, H_REF, H_KLD (staged inkling_kld), H_KV (default f16)
set -u
tag=$1
H_ROOT=${H_ROOT:-$HOME/qcal/release-0.5.0/inkling/halo-pm/halo0a-run}
H_MODEL=${H_MODEL:-$HOME/qcal/models/inkling2/inkling2-mini.mq4-xts}
H_REF=${H_REF:-$HOME/qcal/release-0.5.0/inkling/cards/stage/refs/inkling2-src-wt2-24x2048.kldref}
H_KLD=${H_KLD:-$HOME/qcal/release-0.5.0/inkling/pmrg-m4aflip-run/bin/inkling_kld}
KV=${H_KV:-f16}
cd "$H_ROOT" || exit 2
for v in $(env | grep -oE "^(HIPFIRE_[A-Z0-9_]+)"); do case $v in HIPFIRE_DEVICES|HIPFIRE_FABRIC_ADMISSION|HIPFIRE_LOCK_DIR) ;; *) unset $v;; esac; done
B=$H_ROOT/bin/inkling_halo_ledger
O=$H_ROOT/out/$tag
rm -rf "$O" "$H_ROOT/kc/$tag" "$H_ROOT/home-$tag"
mkdir -p "$O/objects" "$O/ledger" "$O/trace" "$O/served"
md5sum "$B" "$H_KLD" > "$O/bins.md5"
sha256sum "$B" "$H_KLD" > "$O/bins.sha256"
env | grep -E "HIPFIRE|HIP_VIS|ROCR|FABRIC" > "$O/env.txt"
date -u > "$O/start.txt"
uname -a > "$O/host.txt"; (rocminfo 2>/dev/null | grep -m3 -E "Marketing|gfx") >> "$O/host.txt"

run() { # name, cache-dir-name, -- env... cmd
  local n=$1 kc=$2; shift 2
  local s=$(date +%s.%N)
  env HIPFIRE_HOME=$H_ROOT/home-$tag HIPFIRE_KERNEL_CACHE=$H_ROOT/kc/$tag/$kc HIPFIRE_GRAPH=0 "$@"
  local rc=$?
  echo "[$n] rc=$rc $(echo "$(date +%s.%N) - $s" | bc)s" | tee -a "$O/steps.txt"
  return $rc
}

# (a) ledgers. ctx128: cold private cache, audit on; stderr carries the audit lines.
run ledger-128 c128 HIPFIRE_MODULE_LOAD_AUDIT=1 \
  "$B" --model "$H_MODEL" --ref "$H_REF" --kv "$KV" --ctx 128 --out "$O/ledger" \
  > "$O/ledger/ledger-128.out" 2> "$O/ledger/ledger-128.err"
# ctx2048: fresh process, own cold private cache, no audit.
run ledger-2048 c2048 \
  "$B" --model "$H_MODEL" --ref "$H_REF" --kv "$KV" --ctx 2048 --out "$O/ledger" \
  > "$O/ledger/ledger-2048.out" 2> "$O/ledger/ledger-2048.err"

# census: audit lines of the cold ctx128 run joined to both ledgers; archives every loaded object
python3 "$H_ROOT/scripts/census_join.py" "$O/ledger/ledger-128.err" "$O/ledger" 128 "$O/objects" "$O/census.json" \
  > "$O/census.txt" 2>&1
echo "[census] rc=$?" | tee -a "$O/steps.txt"

# (b) rocprofv3 kernel traces of the eager decode, no ledger, 32 timed steps. Warm cache from (a).
for ctx in 128 2048; do
  K=$O/trace/kt$ctx; rm -rf "$K"; mkdir -p "$K"
  run trace-$ctx c$ctx ROCPROF_TMPDIR=$K rocprofv3 --kernel-trace -f csv -d "$K/trace" -o bd -- \
    "$B" --model "$H_MODEL" --ref "$H_REF" --kv "$KV" --ctx $ctx --no-ledger --steps 32 --out "$K" \
    > "$K/run.log" 2>&1
  python3 "$H_ROOT/scripts/family_trace.py" "$K/trace/bd_kernel_trace.csv" "$O/ledger/ledger-stock-ctx$ctx.jsonl" 32 \
    "$O/family_trace-ctx$ctx.json" > "$K/family.txt" 2>&1
  echo "[family-$ctx] rc=$?" | tee -a "$O/steps.txt"
done

# (c) served-ref: the product eager (stock) bench-decode of the existing staged binary; 3 reps, fresh process per ctx.
for ctx in 128 2048; do
  run served-$ctx main \
    "$H_KLD" bench-decode --body stock --model "$H_MODEL" --ref "$H_REF" --ctx $ctx --steps 64 --reps 3 --kv "$KV" \
    --output "$O/served/served-$ctx.json" > "$O/served/served-$ctx.log" 2>&1
done

date -u > "$O/end.txt"
