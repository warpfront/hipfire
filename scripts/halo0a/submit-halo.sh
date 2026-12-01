#!/bin/bash
# usage: submit-halo.sh <class correct|timing> <tag> <script (e.g. j2-calibrate.sh)> <secs> <mem-gb> <hostmem-gb> <why>
# Expects the data bundle and bin/halo0a_transport (and inkling_halo_ledger for j2) already staged on hipx under
# ~/qcal/release-0.5.0/inkling/halo-pm/halo0a-run/{data,bin}. Passes through (if set): HEAD SERVED_REF SERVED_MS_128
# SERVED_MS_2048 GO_TIMEOUT_S HALO0A_NO_D. Results are copied back at the end; use fetch-halo.sh <tag> any time.
set -u
cls=$1; tag=$2; sc=$3; secs=$4; MEM=$5; HOST=$6; why=$7
if [ "$cls" = timing ]; then
  if [ -e /mnt/nas/kaden/lane/PROMOTE-PENDING ]; then echo "PROMOTE-PENDING: not submitting timing job $tag"; exit 75; fi
  [ "$secs" -le 1800 ] || { echo "timing max-secs must be <= 1800"; exit 2; }
fi
S=/home/kaden/qcal/release-0.5.0/inkling/halo-pm/receipts/halo0a
R=qcal/release-0.5.0/inkling/halo-pm/halo0a-run
L=$S/jobs/$tag
mkdir -p "$L"
ssh hipx "mkdir -p ~/$R/scripts ~/$R/jobs" || exit 3
scp -q "$S"/scripts/*.sh "$S"/scripts/*.py hipx:$R/scripts/ || exit 3
pass=""
for v in HEAD SERVED_REF SERVED_MS_128 SERVED_MS_2048 GO_TIMEOUT_S HALO0A_NO_D; do
  [ -n "${!v:-}" ] && pass="$pass $v=$(printf %q "${!v}")"
done
ssh hipx "cd ~/$R && export FABRIC_LEVER=inkling FABRIC_CAMPAIGN=upward-default-fast H_ROOT=\$HOME/$R $pass && ~/qcal/locks/fabric/fabric-run.sh --class $cls --card ${CARDS:-halo} --mem-gb $MEM --hostmem-gb $HOST --owner InkOwnedHR.HaloSlice0a --priority P2 --max-secs $secs --wait-secs 7200 --why '$why' -- bash scripts/$sc $tag > jobs/$tag.out 2>&1; echo rc=\$? >> jobs/$tag.out"
echo "ssh rc=$?"
bash "$S/scripts/fetch-halo.sh" "$tag"
tail -3 "$L/$tag.out"
