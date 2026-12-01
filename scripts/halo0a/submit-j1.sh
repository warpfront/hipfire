#!/bin/bash
# usage: submit-j1.sh <tag> <max-secs> <mem-gb> <hostmem-gb>   (Halo = hipx card halo; correct class)
# env: J1_BIN = staged copy of inkling_halo_ledger to copy to hipx (required)
set -u
tag=$1; secs=$2; MEM=$3; HOST=$4
: "${J1_BIN:?set J1_BIN to the inkling_halo_ledger binary}"
[ -f "$J1_BIN" ] || { echo "J1_BIN not a file: $J1_BIN"; exit 2; }
S=/home/kaden/qcal/release-0.5.0/inkling/halo-pm/receipts/halo0a
R=qcal/release-0.5.0/inkling/halo-pm/halo0a-run
L=$S/jobs/$tag
mkdir -p "$L"
ssh hipx "mkdir -p ~/$R/bin ~/$R/scripts ~/$R/jobs" || exit 3
scp -q "$S"/scripts/j1-capture.sh "$S"/scripts/census_join.py "$S"/scripts/family_trace.py hipx:$R/scripts/ || exit 3
scp -q "$J1_BIN" hipx:$R/bin/inkling_halo_ledger || exit 3
ssh hipx "chmod +x ~/$R/bin/inkling_halo_ledger; sha256sum ~/$R/bin/inkling_halo_ledger"
sha256sum "$J1_BIN"
why="Halo slice-0a J1 capture: ledgers+census+family trace+served-ref ($tag)"
ssh hipx "cd ~/$R && export FABRIC_LEVER=inkling FABRIC_CAMPAIGN=upward-default-fast H_ROOT=\$HOME/$R H_MODEL=\$HOME/qcal/models/inkling2/inkling2-mini.mq4-xts H_REF=\$HOME/qcal/release-0.5.0/inkling/cards/stage/refs/inkling2-src-wt2-24x2048.kldref && ~/qcal/locks/fabric/fabric-run.sh --class correct --card halo --mem-gb $MEM --hostmem-gb $HOST --owner InkOwnedHR.HaloSlice0a --priority P2 --max-secs $secs --wait-secs 7200 --why '$why' -- bash scripts/j1-capture.sh $tag > jobs/$tag.out 2>&1; echo rc=\$? >> jobs/$tag.out"
echo "ssh rc=$?"
scp -q hipx:$R/jobs/$tag.out "$L/"
scp -q -r hipx:$R/out/$tag/. "$L/"
tail -3 "$L/$tag.out"
