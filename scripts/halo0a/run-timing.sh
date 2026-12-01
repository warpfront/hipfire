#!/bin/bash
# Halo0a timing reservation (ONE fabric timing-class job on hipx). Fixed sequence:
#  (i) optional served-ref (SERVED_REF=1), (ii) exactly 2 A/A processes, gate on out/<tag>/GO-CANDIDATE,
#  (iv) exactly 4 candidate processes. usage: run-timing.sh <tag>
# env: H_ROOT, H_DATA, H_MODEL, H_REF, H_KLD, SERVED_REF, GO_TIMEOUT_S (1200), HALO0A_NO_D, HEAD
set -u
tag=$1
H_ROOT=${H_ROOT:-$HOME/qcal/release-0.5.0/inkling/halo-pm/halo0a-run}
H_DATA=${H_DATA:-$H_ROOT/data}
H_MODEL=${H_MODEL:-$HOME/qcal/models/inkling2/inkling2-mini.mq4-xts}
H_REF=${H_REF:-$HOME/qcal/release-0.5.0/inkling/cards/stage/refs/inkling2-src-wt2-24x2048.kldref}
H_KLD=${H_KLD:-$HOME/qcal/release-0.5.0/inkling/pmrg-m4aflip-run/bin/inkling_kld}
cd "$H_ROOT" || exit 2
for v in $(env | grep -oE "^(HIPFIRE_[A-Z0-9_]+)"); do case $v in HIPFIRE_DEVICES|HIPFIRE_FABRIC_ADMISSION|HIPFIRE_LOCK_DIR) ;; *) unset $v;; esac; done
. "$H_ROOT/scripts/halo-only.sh" || exit 4
T=$H_ROOT/bin/halo0a_transport
O=$H_ROOT/out/$tag
rm -rf "$O" "$H_ROOT/home-$tag" "$H_ROOT/kc/$tag"; mkdir -p "$O"
sha256sum "$T" > "$O/halo0a_transport.sha256"
env | grep -E "HIPFIRE|HIP_VIS|ROCR|FABRIC|HALO0A" > "$O/env.txt"
date -u > "$O/start.txt"; uname -a > "$O/host.txt"
mark() { { echo "== $1 $(date -u +%FT%TZ)"; uptime; echo -n "PROMOTE-PENDING: "; if [ -e /mnt/nas/kaden/lane/PROMOTE-PENDING ]; then cat /mnt/nas/kaden/lane/PROMOTE-PENDING; else echo absent; fi; } >> "$O/end.txt"; }
mark start
export HALO0A_DATA=$H_DATA HALO0A_STANDINS_DIR=$H_DATA HALO0A_CTXS=128,2048 HALO0A_SIZES=1,64,full \
  HALO0A_TOKENS=64 HALO0A_BLOCKS=3 HALO0A_HEAD=${HEAD:-unknown} \
  HIPFIRE_HOME=$H_ROOT/home-$tag HIPFIRE_KERNEL_CACHE=$H_ROOT/kc/$tag/main
[ -n "${HALO0A_NO_D:-}" ] && export HALO0A_NO_D
logrc() { echo "[$1] rc=$2" | tee -a "$O/steps.txt"; }

if [ "${SERVED_REF:-0}" = 1 ]; then
  for ctx in 128 2048; do
    HIPFIRE_GRAPH=0 "$H_KLD" bench-decode --body stock --model "$H_MODEL" --ref "$H_REF" --ctx $ctx --steps 64 --reps 3 --kv f16 \
      --output "$O/served-ref-$ctx.json" > "$O/served-ref-$ctx.log" 2>&1
    logrc served-ref-$ctx $?
  done
fi

rcs=()
for p in 1 2; do
  HALO0A_SEED=$p "$T" aa "$O/aa$p.json" > "$O/aa$p.log" 2>&1
  rc=$?; rcs+=($rc); logrc aa$p $rc
done
python3 - "$O" "${rcs[0]}" "${rcs[1]}" <<'PY'
import json, statistics, sys
o, r1, r2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
probes = []
for n in ("aa1.json", "aa2.json"):
    try:
        probes.append(json.load(open(f"{o}/{n}"))["serve_gap_probe_us"])
    except Exception:
        pass
agg = {"processes": ["aa1.json", "aa2.json"],
       "serve_gap_us": statistics.median(probes) if probes else None, "rc": [r1, r2]}
json.dump(agg, open(f"{o}/aa.json", "w"), indent=1)
print(json.dumps(agg))
PY
mark after-aa

waited=0; lim=${GO_TIMEOUT_S:-1200}
while [ ! -e "$O/GO-CANDIDATE" ]; do
  if [ $waited -ge $lim ]; then
    echo "go timeout after ${waited}s" > "$O/NO-GO-TIMEOUT"; mark no-go-timeout; date -u > "$O/stop.txt"; exit 75
  fi
  sleep 2; waited=$((waited+2))
done
gap=$(python3 -c "import json;print(json.load(open('$O/aa.json'))['serve_gap_us'])")
x=$(sed -n 's/^serve_gap_us=//p' "$O/GO-CANDIDATE" | head -1)
[ -n "$x" ] && gap=$x
echo "serve_gap_us used: $gap" | tee -a "$O/steps.txt"

rc_all=0
for p in 1 2 3 4; do
  HALO0A_PROC=$p HALO0A_SEED=$((10+p)) HALO0A_SERVE_GAP_US=$gap "$T" time "$O/time$p.json" > "$O/time$p.log" 2>&1
  rc=$?; logrc time$p $rc; [ $rc -eq 0 ] || rc_all=$rc
done
mark end
date -u > "$O/stop.txt"
exit $rc_all
