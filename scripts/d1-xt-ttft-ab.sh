#!/usr/bin/env bash
# D1 TTFT A/B: fresh-process ABBA (throwaway first, then 4 OFF + 4 ON
# interleaved) per prompt file. Each load is one standard `hipfire bench`
# process with --max-tokens 2 (the TTFT probe shape --max-tokens 1 streams no
# content token on this thinking-native model: the single budget is consumed
# by the forced think slot; with 2 the daemon reports server-side ttft_ms and
# the think step is an identical constant in both arms). The scored metric is
# the daemon-side ttft_ms per run; samples are pooled per arm and scored by
# d1-xt-ttft-ci.py.
# Usage: ./scripts/d1-xt-ttft-ab.sh <prompt-file> <out-dir> [runs] [warmups]
set -u
PROMPT="$1"; OUT="$2"; RUNS="${3:-5}"; WARMUPS="${4:-3}"
MODEL="D:/hipfire-models/inkling2-mini-mq3-xt.hfq"
BIN="target/release/hipfire.exe"
MAXSEQ="${5:-0}"
if [ "$MAXSEQ" != "0" ]; then SEQFLAG="--max-seq $MAXSEQ"; else SEQFLAG=""; fi
mkdir -p "$OUT"
{
  echo "model_md5=$(md5sum "$MODEL" | cut -d' ' -f1)"
  echo "hipfire_md5=$(md5sum "$BIN" | cut -d' ' -f1)"
  echo "daemon_md5=$(md5sum target/release/daemon.exe | cut -d' ' -f1)"
  echo "prompt_md5=$(md5sum "$PROMPT" | cut -d' ' -f1)"
  echo "runs=$RUNS warmups=$WARMUPS"
} > "$OUT/manifest.txt"

# throwaway (ON) + ABBA: OFF ON | ON OFF | ON OFF | OFF ON
declare -a SEQ=("ON:throwaway" "OFF:a1" "ON:b1" "ON:b2" "OFF:a2" "ON:b3" "OFF:a3" "OFF:a4" "ON:b4")
for cell in "${SEQ[@]}"; do
  arm="${cell%%:*}"; tag="${cell##*:}"
  if [ "$arm" = "ON" ]; then export HIPFIRE_INKLING2_QT49_GROUPED=1; else unset HIPFIRE_INKLING2_QT49_GROUPED; fi
  echo "=== load $tag arm=$arm"
  "$BIN" bench "$MODEL" --prompt-file "$PROMPT" \
    --runs "$RUNS" --warmups "$WARMUPS" --max-tokens 2 $SEQFLAG --json \
    > "$OUT/${tag}.json" 2> "$OUT/${tag}.stderr" || echo "LOAD $tag FAILED exit=$?"
done
python3 scripts/d1-xt-ttft-ci.py "$OUT"
