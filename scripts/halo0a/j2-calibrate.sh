#!/bin/bash
# Halo0a J2: kernel traces of the eager decode + the harness `calibrate` (one fabric correct-class job on hipx).
# usage: j2-calibrate.sh <tag> ; env: H_ROOT, H_MODEL, H_REF, H_KV, HEAD, SERVED_MS_128, SERVED_MS_2048
set -u
tag=$1
H_ROOT=${H_ROOT:-$HOME/qcal/release-0.5.0/inkling/halo-pm/halo0a-run}
H_MODEL=${H_MODEL:-$HOME/qcal/models/inkling2/inkling2-mini.mq4-xts}
H_REF=${H_REF:-$HOME/qcal/release-0.5.0/inkling/cards/stage/refs/inkling2-src-wt2-24x2048.kldref}
H_DATA=${H_DATA:-$H_ROOT/data}
KV=${H_KV:-f16}
cd "$H_ROOT" || exit 2
for v in $(env | grep -oE "^(HIPFIRE_[A-Z0-9_]+)"); do case $v in HIPFIRE_DEVICES|HIPFIRE_FABRIC_ADMISSION|HIPFIRE_LOCK_DIR) ;; *) unset $v;; esac; done
. "$H_ROOT/scripts/halo-only.sh" || exit 4
B=$H_ROOT/bin/inkling_halo_ledger
T=$H_ROOT/bin/halo0a_transport
O=$H_ROOT/out/$tag
rm -rf "$O" "$H_ROOT/kc/$tag" "$H_ROOT/home-$tag"
mkdir -p "$O/trace"
sha256sum "$B" "$T" > "$O/bins.sha256"
env | grep -E "HIPFIRE|HIP_VIS|ROCR|FABRIC|HALO0A" > "$O/env.txt"
date -u > "$O/start.txt"; uname -a > "$O/host.txt"; (rocminfo 2>/dev/null | grep -m3 -E "Marketing|gfx") >> "$O/host.txt"
rc_all=0
step() { echo "[$1] rc=$2 $3" | tee -a "$O/steps.txt"; }
for ctx in 128 2048; do
  K=$O/trace/kt$ctx; mkdir -p "$K"
  s=$(date +%s.%N)
  env HIPFIRE_HOME=$H_ROOT/home-$tag HIPFIRE_KERNEL_CACHE=$H_ROOT/kc/$tag/main HIPFIRE_GRAPH=0 ROCPROF_TMPDIR=$K \
    rocprofv3 --kernel-trace -f csv -d "$K/trace" -o bd -- \
    "$B" --model "$H_MODEL" --ref "$H_REF" --kv "$KV" --ctx $ctx --no-ledger --steps 32 --body frozen --out "$K" > "$K/run.log" 2>&1
  rc=$?; step trace-$ctx $rc "$(echo "$(date +%s.%N) - $s" | bc)s"; [ $rc -eq 0 ] || rc_all=$rc
  python3 "$H_ROOT/scripts/family_trace2.py" "$K/trace/bd_kernel_trace.csv" "$H_DATA/ledger-frozen-ctx$ctx.jsonl" 32 \
    "$O/family_trace-ctx$ctx.json" > "$K/family.txt" 2>&1
  rc=$?; step family-$ctx $rc ""; [ $rc -eq 0 ] || rc_all=$rc
done
s=$(date +%s.%N)
env HALO0A_DATA=$H_DATA HALO0A_TRACE_DIR=$O HALO0A_CTXS=128,2048 HALO0A_SEED=1 \
  HALO0A_SERVED_MS_128=${SERVED_MS_128:-21.4875} HALO0A_SERVED_MS_2048=${SERVED_MS_2048:-23.892} HALO0A_HEAD=${HEAD:-unknown} \
  HIPFIRE_HOME=$H_ROOT/home-$tag HIPFIRE_KERNEL_CACHE=$H_ROOT/kc/$tag/main \
  "$T" calibrate "$O/calibrate.json" > "$O/calibrate.log" 2>&1
rc=$?; step calibrate $rc "$(echo "$(date +%s.%N) - $s" | bc)s"; [ $rc -eq 0 ] || rc_all=$rc
date -u > "$O/end.txt"
exit $rc_all
