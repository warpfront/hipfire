#!/bin/bash
# Halo slice-D W10 correctness smoke (runs on hipx inside ONE fabric correct-class job; never nest).
# The Halo owned route's host integration: the lab opt-in loads, prepares, admits and runs N tokens across
# the 128/129 bucket edge; owned_steps == submits == retired == commits, fallback 0; logits bitwise eager.
# usage: w10-smoke.sh <tag> <halo_owned_serve_hw test binary> <corpus dir (gfx1151 closed-body owned corpus)>
# env: W_ROOT (default ~/qcal/release-0.5.0/inkling/halo-pm/halod-w10-run), W_MODEL, W_KVS (default "f16 q8"),
#      HALO_OWNED_N (default 12)
set -u
tag=$1; bin=$2; corpus=$3
W_ROOT=${W_ROOT:-$HOME/qcal/release-0.5.0/inkling/halo-pm/halod-w10-run}
W_MODEL=${W_MODEL:-$HOME/qcal/models/inkling2/inkling2-mini.mq4-xts}
cd "$W_ROOT" || exit 2
for v in $(env | grep -oE "^(HIPFIRE_[A-Z0-9_]+)"); do case $v in HIPFIRE_DEVICES|HIPFIRE_FABRIC_ADMISSION|HIPFIRE_LOCK_DIR) ;; *) unset $v;; esac; done
O=$W_ROOT/out/$tag
rm -rf "$O" "$W_ROOT/kc/$tag" "$W_ROOT/home-$tag"
mkdir -p "$O"
sha256sum "$bin" > "$O/bins.sha256"
find "$corpus" -type f -name index.json -exec sha256sum {} + > "$O/corpus.sha256"
env | grep -E "HIPFIRE|HIP_VIS|ROCR|FABRIC" > "$O/env.txt"
date -u > "$O/start.txt"
uname -a > "$O/host.txt"; (rocminfo 2>/dev/null | grep -m3 -E "Marketing|gfx") >> "$O/host.txt"
rc=0
for kv in ${W_KVS:-f16 q8}; do
  # The registry opt-in is the Halo opt-in; HIPFIRE_GRAPH / HIPFIRE_REPLAY_BACKEND stay unset (serve route, unpinned Halo).
  env HIPFIRE_HOME=$W_ROOT/home-$tag HIPFIRE_KERNEL_CACHE=$W_ROOT/kc/$tag \
      HIPFIRE_LAB_INKLING2_OWNED_HALO=1 HIPFIRE_LAB_INKLING2_OWNED_LEDGER=1 \
      INKLING2_MQ4=$W_MODEL INKLING2_KV=$kv HALO_OWNED_CORPUS=$corpus HALO_OWNED_N=${HALO_OWNED_N:-12} \
      "$bin" --ignored --nocapture --test-threads=1 --exact halo_owned_serve_smoke \
      > "$O/smoke-$kv.log" 2>&1
  r=$?; echo "[smoke-$kv] rc=$r" | tee -a "$O/steps.txt"; [ $r -ne 0 ] && rc=$r
done
date -u > "$O/end.txt"
exit $rc
