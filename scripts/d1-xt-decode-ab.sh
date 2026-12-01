#!/usr/bin/env bash
# D1 decode A/B: M1 twin ON vs incumbent OFF, fast prefill in both arms.
# Fresh-process ABBA (throwaway first, then 4 OFF + 4 ON interleaved) per
# prompt file. Each load is one standard `hipfire bench` process with
# --reasoning-on --max-tokens 512 (think closes; decode phase dominates).
# Both arms set HIPFIRE_INKLING2_QT49_GROUPED=1 (fast prefill isolate).
# Historical: the ON arm added the one-row-decode-twin opt-in; that gate was
# removed (admitted product-default on exact gfx1100), so the export is gone
# and both arms now run the same route. Retained as the A/B harness record.
# Scored metric: per-load median decode_tok_s; samples pooled per arm and
# scored by d1-xt-decode-ci.py (seeded bootstrap 95% CI of ON-OFF).
# Usage: ./scripts/d1-xt-decode-ab.sh <prompt-file> <out-dir> [runs] [warmups]
set -u
PROMPT="$1"; OUT="$2"; RUNS="${3:-3}"; WARMUPS="${4:-2}"
MODEL="D:/hipfire-models/inkling2-mini-mq3-xt.hfq"
BIN="target/release/hipfire.exe"
mkdir -p "$OUT"
{
  echo "model_md5=$(md5sum "$MODEL" | cut -d' ' -f1)"
  echo "hipfire_md5=$(md5sum "$BIN" | cut -d' ' -f1)"
  echo "daemon_md5=$(md5sum target/release/daemon.exe | cut -d' ' -f1)"
  echo "prompt_md5=$(md5sum "$PROMPT" | cut -d' ' -f1)"
  echo "runs=$RUNS warmups=$WARMUPS max_tokens=512 reasoning_on=1 backend=noslots workload=stateless grouped=1 both_arms"
} > "$OUT/manifest.txt"

# throwaway (ON) + ABBA: OFF ON | ON OFF | ON OFF | OFF ON
declare -a SEQ=("ON:throwaway" "OFF:a1" "ON:b1" "ON:b2" "OFF:a2" "ON:b3" "OFF:a3" "OFF:a4" "ON:b4")
for cell in "${SEQ[@]}"; do
  arm="${cell%%:*}"; tag="${cell##*:}"
  export HIPFIRE_INKLING2_QT49_GROUPED=1
  echo "=== load $tag arm=$arm"
  "$BIN" bench "$MODEL" --prompt-file "$PROMPT" \
    --runs "$RUNS" --warmups "$WARMUPS" --max-tokens 512 --reasoning-on \
    --backend noslots --workload stateless --json \
    > "$OUT/${tag}.json" 2> "$OUT/${tag}.stderr" || echo "LOAD $tag FAILED exit=$?"
done
python3 scripts/d1-xt-decode-ci.py "$OUT"
