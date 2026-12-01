#!/bin/bash
# Halo0a J3: harness `cpu` then `oracle` (one fabric correct-class job on hipx). Exit code propagated (last nonzero).
# usage: j3-oracle.sh <tag> ; env: H_ROOT, H_DATA, HEAD, HALO0A_NO_D
set -u
tag=$1
H_ROOT=${H_ROOT:-$HOME/qcal/release-0.5.0/inkling/halo-pm/halo0a-run}
H_DATA=${H_DATA:-$H_ROOT/data}
cd "$H_ROOT" || exit 2
for v in $(env | grep -oE "^(HIPFIRE_[A-Z0-9_]+)"); do case $v in HIPFIRE_DEVICES|HIPFIRE_FABRIC_ADMISSION|HIPFIRE_LOCK_DIR) ;; *) unset $v;; esac; done
. "$H_ROOT/scripts/halo-only.sh" || exit 4
T=$H_ROOT/bin/halo0a_transport
O=$H_ROOT/out/$tag
rm -rf "$O" "$H_ROOT/home-$tag" "$H_ROOT/kc/$tag"; mkdir -p "$O"
sha256sum "$T" > "$O/halo0a_transport.sha256"
env | grep -E "HIPFIRE|HIP_VIS|ROCR|FABRIC|HALO0A" > "$O/env.txt"
date -u > "$O/start.txt"; uname -a > "$O/host.txt"
export HALO0A_DATA=$H_DATA HALO0A_STANDINS_DIR=$H_DATA HALO0A_CTXS=128,2048 HALO0A_SIZES=1,64,full \
  HALO0A_QUARANTINE_RECORD=$O/quarantine.json HALO0A_HEAD=${HEAD:-unknown} \
  HIPFIRE_HOME=$H_ROOT/home-$tag HIPFIRE_KERNEL_CACHE=$H_ROOT/kc/$tag/main
rc_all=0
for sub in cpu oracle; do
  s=$(date +%s.%N)
  "$T" $sub "$O/$sub.json" > "$O/$sub.log" 2>&1
  rc=$?
  echo "[$sub] rc=$rc $(echo "$(date +%s.%N) - $s" | bc)s" | tee -a "$O/steps.txt"
  [ $rc -eq 0 ] || rc_all=$rc
done
date -u > "$O/end.txt"
exit $rc_all
