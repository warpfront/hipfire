#!/usr/bin/env bash
# D1 KLD re-pin (WT2): mq3-xt, core OFF vs core ON, same flags as the
# d6-xt receipt (route prefill, F16 KV, max_seq default, HIPFIRE_LLOYD_MMQ_A4=1,
# chunks-per-process 1 => 24 fresh processes each).
# Usage: ./scripts/d1-xt-kld-repin.sh [off|on|pair]   (default: off, then on, then pair)
set -u
EXE="target/release/examples/inkling_kld.exe"
MODEL="D:/hipfire-models/inkling2-mini-mq3-xt.hfq"
REF="D:/hipfire-models/inkling2-evalwork/teacher-wt2-24x2048.kldref"
WORK="D:/hipfire-models/inkling2-evalwork"
MODE="${1:-all}"

run_arm() {
  local name="$1" home="$2" grouped="$3"
  mkdir -p "$home"
  echo "=== d1-xt KLD arm: $name (HIPFIRE_INKLING2_QT49_GROUPED=$grouped, HOME=$home)"
  if [ "$grouped" = "1" ]; then export HIPFIRE_INKLING2_QT49_GROUPED=1; else unset HIPFIRE_INKLING2_QT49_GROUPED; fi
  HIPFIRE_LLOYD_MMQ_A4=1 HIPFIRE_HOME="$home" \
    "$EXE" eval --model "$MODEL" --ref "$REF" \
      --output "$WORK/d1-xt-prefill-$name.kldseq" \
      --route prefill --max-chunks 24 --chunks-per-process 1
}

if [ "$MODE" = "all" ] || [ "$MODE" = "off" ]; then
  run_arm off "$WORK/d1-xt-home-off" 0
fi
if [ "$MODE" = "all" ] || [ "$MODE" = "on" ]; then
  run_arm on "$WORK/d1-xt-home-on" 1
fi
if [ "$MODE" = "all" ] || [ "$MODE" = "pair" ]; then
  "$EXE" pair --base "$WORK/d1-xt-prefill-off.kldseq" \
    --cand "$WORK/d1-xt-prefill-on.kldseq" \
    --output "$WORK/d1-xt-prefill-on-vs-off.json"
fi
