#!/bin/bash
# usage: fetch-halo.sh <tag> : copy out/<tag>/ and jobs/<tag>.out from hipx to .../receipts/halo0a/jobs/<tag>/ (any time)
set -u
tag=$1
S=/home/kaden/qcal/release-0.5.0/inkling/halo-pm/receipts/halo0a
R=qcal/release-0.5.0/inkling/halo-pm/halo0a-run
L=$S/jobs/$tag
mkdir -p "$L"
scp -q hipx:$R/jobs/$tag.out "$L/" 2>/dev/null
scp -q -r hipx:$R/out/$tag/. "$L/"
