#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
#
# B3 inventory of the exact-gfx1201 Q8 owned decode program: one command that captures the mixed-profile digest
# of every bucket of every (route-row mode, max_seq) cell from device-prepared programs, compares the fresh
# processes and prints the list. It is also the re-pin procedure: any change to a kernel of the Q8 decode
# program changes every digest, so re-run `run`, write the new record, then pin from `list`.
#
#   b3-inventory.sh run     --bin <b3_inventory_hw test binary> --art <typed-XTS .hfq> --out <dir>
#                           [--modes split,fused] [--caps 2053,4100,8200,4096,32768] [--procs 4] [--head <rev>]
#                           [--no-witness]
#                           capture + compare + report; exit 0 only when every row of every cell is stable
#   b3-inventory.sh capture (same options)  one fresh process per (mode, cap, proc); writes <dir>/b3-*.json
#   b3-inventory.sh compare <dir> [--procs 4] [--caps ...] [--modes ...]
#                           verifies the files of <dir> and writes <dir>/inventory.json; prints one line per row
#   b3-inventory.sh report  <dir>            markdown of the rows and of the distinct digests
#   b3-inventory.sh list    <dir> <record-sha256>   the `(digest, record)` entries a pin commit adds
#   b3-inventory.sh check   <record.md> <g4.rs>     the compiled list equals the record (see below)
#   b3-inventory.sh classes <dir>           per (mode, cap class, split caps) the distinct digests across caps; exit 1 when a
#                                           class holds more than one digest (the digest follows the cap beyond its class)
#
# `capture` needs the GPU: run it under whatever admits the card (the fabric wrapper in the lane); it launches
# every process itself, each with its own HOME, HIPFIRE_HOME and kernel cache, deleted after the process. The
# test binary needs the corpus tool `railgun-jit-corpus` beside it. Nothing is timed and no packet is submitted.
# `B3_DETAIL=1` makes every row carry the per-node and per-boundary components the digest covers (the diff of two
# digests by component). `B3_EXTRA_ENV="VAR=value ..."` adds environment variables to every captured process
# (the script clears every other HIPFIRE_* variable; example: HIPFIRE_INK_PF_DN_V2=0, which keeps the v1 SiTU
# down producer in the warm prefill so that the module the receipt corpus resolves is in the hot cache).
#
# What `compare` requires (each failure names the cell and exits 1):
#  - for each (mode, cap) at least --procs fresh-process files, each with the three rounds `first`,
#    `reset_reprepare`, `reallocated`, every row of every round `ok`;
#  - the rows are exactly the buckets the cut rule gives (cuts 128 192 2048 4096 8192 clipped to the cap, the cap
#    as the last bound: 4 / 5 / 6 rows at caps 2053 / 4100 / 8200), with equal split caps in every file;
#  - ONE digest per row across every round of every process; the program has the mode's node count (split 1120,
#    fused 1072), 48 isolated gaps, and every other boundary accounted for (InterNode or the System rung).
#  - the witness: in the first round of every process each row's digest equals the digest the real owned host
#    names when it refuses the attach of that bucket (a served run to the bucket; the profile must be unpinned
#    while it is inventoried, `--no-witness` skips this for a re-run against a build that already pins it).
#
# `check <record.md> <g4.rs>`: the record carries a fenced block opened by ```b3-digests with one `<digest> ...`
# line per distinct digest. Every digest of the block must be compiled in LAB_MIXED_PROFILES (or
# PRODUCT_MIXED_PROFILES) with the sha256 of the record file as its second half, and every compiled entry that
# carries that sha256 must be in the block. Exit 0 only when the two sets are equal.
set -u

CUTS='[128,192,2048,4096,8192]'
DEFAULT_CAPS=2053,4100,8200,4096,32768
SPLIT_NODES=1120
FUSED_NODES=1072

die() { echo "b3-inventory: $*" >&2; exit 2; }
command -v jq >/dev/null 2>&1 || die "needs jq"

opts() { # parse --flag value into globals
  BIN=; ART=; OUT=; MODES=split,fused; CAPS=$DEFAULT_CAPS; PROCS=4; HEAD=unknown; WITNESS=1; POS=()
  while [ $# -gt 0 ]; do
    case $1 in
      --bin) BIN=${2:-}; shift 2 ;;
      --art) ART=${2:-}; shift 2 ;;
      --out) OUT=${2:-}; shift 2 ;;
      --modes) MODES=${2:-}; shift 2 ;;
      --caps) CAPS=${2:-}; shift 2 ;;
      --procs) PROCS=${2:-}; shift 2 ;;
      --head) HEAD=${2:-}; shift 2 ;;
      --no-witness) WITNESS=0; shift ;;
      --*) die "unknown option $1" ;;
      *) POS+=("$1"); shift ;;
    esac
  done
}

# ------------------------------------------------------------------------------------------------ capture
capture() {
  [ -x "$BIN" ] || die "--bin: no executable $BIN"
  [ -f "$ART" ] || die "--art: no file $ART"
  [ -n "$OUT" ] || die "--out is required"
  [ -x "$(dirname "$BIN")/railgun-jit-corpus" ] || die "railgun-jit-corpus must sit beside $BIN"
  mkdir -p "$OUT" || die "cannot create $OUT"
  OUT=$(cd "$OUT" && pwd)
  local work="$OUT/work" mode cap p fu rc v tag h s rc_all=0
  : > "$OUT/steps.txt"
  rm -rf "$work"; mkdir -p "$work"
  for v in $(env | grep -oE "^(HIPFIRE_[A-Z0-9_]+)"); do
    case $v in HIPFIRE_DEVICES|HIPFIRE_FABRIC_ADMISSION|HIPFIRE_LOCK_DIR) ;; *) unset "$v" ;; esac
  done
  for mode in ${MODES//,/ }; do
    case $mode in split) fu=0 ;; fused) fu=1 ;; *) die "mode $mode: split or fused" ;; esac
    for cap in ${CAPS//,/ }; do
      for p in $(seq 1 "$PROCS"); do
        tag="$mode-c$cap-p$p"; h="$work/home-$tag"
        rm -rf "$h"; mkdir -p "$h"
        s=$(date +%s)
        env HOME="$h" HIPFIRE_HOME="$h" HIPFIRE_KERNEL_CACHE="$h/kc" \
          HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 \
          HIPFIRE_LAB_INKLING2_OWNED_GFX1201=1 HIPFIRE_LAB_INKLING2_ROUTE_ROW_FUSED=$fu \
          INKLING2_MQ4="$ART" INKLING2_KV=q8 B3_CAP="$cap" B3_PROC="$p" B3_HEAD="$HEAD" \
          B3_OUT="$OUT/b3-$tag.json" B3_DETAIL="${B3_DETAIL:-0}" ${B3_EXTRA_ENV:-} \
          "$BIN" --ignored --nocapture --test-threads=1 --exact b3_inventory_capture \
          > "$OUT/b3-$tag.out" 2> "$OUT/b3-$tag.err"
        rc=$?
        echo "$tag rc=$rc $(( $(date +%s) - s ))s" | tee -a "$OUT/steps.txt"
        [ $rc -eq 0 ] || rc_all=1
        rm -rf "$h"
      done
    done
  done
  rm -rf "$work"
  return $rc_all
}

# ------------------------------------------------------------------------------------------------ compare
# The buckets the cut rule gives for a cap, as a JSON array of [lo, hi].
expected_buckets() {
  jq -nc --argjson cuts "$CUTS" --argjson cap "$1" '
    ([$cuts[] | if . > $cap then $cap else . end] + [$cap] | unique) as $his
    | reduce $his[] as $hi ({lo: 1, out: []}; .out += [[.lo, $hi]] | .lo = $hi + 1) | .out'
}

fail=0
bad() { echo "FAIL $*"; fail=1; }

compare() {
  local dir=$1
  [ -d "$dir" ] || die "no directory $dir"
  fail=0
  local rows='[]' mode cap files nfiles want_nodes want cell alien rounds_ok refused buckets_ok variants
  local r nr row nd lo hi f
  for mode in ${MODES//,/ }; do
    case $mode in split) want_nodes=$SPLIT_NODES ;; fused) want_nodes=$FUSED_NODES ;; *) die "mode $mode" ;; esac
    for cap in ${CAPS//,/ }; do
      files=$(ls "$dir"/b3-"$mode"-c"$cap"-p*.json 2>/dev/null)
      nfiles=$(echo "$files" | grep -c .)
      if [ "$nfiles" -lt "$PROCS" ]; then bad "$mode cap $cap: $nfiles process file(s), want $PROCS"; continue; fi
      want=$(expected_buckets "$cap")
      # shellcheck disable=SC2086
      cell=$(jq -s --arg mode "$mode" --argjson cap "$cap" --argjson want "$want" --argjson nodes "$want_nodes" '
        . as $files
        | ["first", "reset_reprepare", "reallocated"] as $rounds
        | ([$files[] | select(.mode != $mode or .cap != $cap or .schema != "b3-inventory-v1" or .codec != "q8")] | length) as $alien
        | ([$files[] | .rounds | map(.round)] | map(. == $rounds) | all) as $rounds_ok
        | [$files[] | .rounds[] | .rows[]] as $all
        | ($all | map(select(.ok != true)) | length) as $refused
        | ([$files[] | .rounds[] | (.rows | map([.lo, .hi]))] | map(. == $want) | all) as $buckets_ok
        | ([$files[] | .rounds[] | (.rows | map(.split_cap))] | unique | length) as $split_variants
        | ([$files[] | .rounds[] | select(.round == "first") | .rows[] | select(.ok == true)
            | select(.witness_digest != .digest or ((.smoke_order_digest // .digest) != .digest))] | length) as $witness_bad
        | ($want | map(. as [$lo, $hi]
            | [$all[] | select(.ok == true and .lo == $lo and .hi == $hi)] as $r
            | { lo: $lo, hi: $hi,
                split_cap: ($r[0].split_cap // []),
                digests: ($r | map(.digest) | unique),
                observations: ($r | length),
                nodes: ($r | map(.nodes) | unique),
                gaps: ($r | map(.gaps) | unique),
                shape_ok: ($r | map(.nodes == $nodes and .other == 0 and (.gaps | length) == 48
                                    and ((.gaps | length) + .inter_node + (.system_positions | length)) == .internal
                                    and .internal == ($nodes - 1)) | all),
                symbols: ($r | map(.symbols_sha256) | unique),
                launch: ($r | map(.launch_sha256) | unique),
                head_sites: ($r | map(.head_sites) | unique) })) as $rows
        | { alien: $alien, rounds_ok: $rounds_ok, refused: $refused, buckets_ok: $buckets_ok,
            split_variants: $split_variants, witness_bad: $witness_bad, procs: ($files | length), rows: $rows }' $files 2>&1) \
        || { bad "$mode cap $cap: unreadable result files: $cell"; continue; }
      alien=$(jq -r .alien <<<"$cell"); rounds_ok=$(jq -r .rounds_ok <<<"$cell")
      refused=$(jq -r .refused <<<"$cell"); buckets_ok=$(jq -r .buckets_ok <<<"$cell")
      variants=$(jq -r .split_variants <<<"$cell"); witness_bad=$(jq -r .witness_bad <<<"$cell")
      [ "$alien" = 0 ] || bad "$mode cap $cap: $alien file(s) of another mode, cap or codec"
      [ "$rounds_ok" = true ] || bad "$mode cap $cap: a process lacks one of the rounds first, reset_reprepare, reallocated"
      [ "$refused" = 0 ] || bad "$mode cap $cap: $refused row observation(s) refused or failed"
      if [ "$WITNESS" = 1 ] && [ "$witness_bad" != 0 ]; then
        bad "$mode cap $cap: $witness_bad first-round row(s) whose digest is not the one the real owned host's refused attach names (witness)"
      fi
      [ "$buckets_ok" = true ] || bad "$mode cap $cap: a round does not hold exactly the buckets $want"
      [ "$variants" = 1 ] || bad "$mode cap $cap: the per-visit split caps differ between rounds or processes"
      nr=$(jq -r '.rows | length' <<<"$cell")
      for r in $(seq 0 $((nr - 1))); do
        row=$(jq -c ".rows[$r]" <<<"$cell")
        lo=$(jq -r .lo <<<"$row"); hi=$(jq -r .hi <<<"$row")
        nd=$(jq -r '.digests | length' <<<"$row")
        [ "$nd" = 1 ] || bad "$mode cap $cap bucket $lo..$hi: $nd distinct digests across rounds and processes"
        [ "$(jq -r .observations <<<"$row")" -ge $((PROCS * 3)) ] \
          || bad "$mode cap $cap bucket $lo..$hi: fewer than $((PROCS * 3)) observations"
        for f in symbols launch head_sites nodes gaps; do
          [ "$(jq -r ".$f | length" <<<"$row")" = 1 ] || bad "$mode cap $cap bucket $lo..$hi: $f differs between observations"
        done
        [ "$(jq -r .shape_ok <<<"$row")" = true ] \
          || bad "$mode cap $cap bucket $lo..$hi: the program is not $want_nodes nodes with 48 gaps and every other boundary InterNode or System"
        rows=$(jq -c --argjson row "$row" --arg mode "$mode" --argjson cap "$cap" \
          '. + [{mode: $mode, cap: $cap, lo: $row.lo, hi: $row.hi, split_cap: $row.split_cap,
                 digest: ($row.digests[0] // null), observations: $row.observations,
                 nodes: ($row.nodes[0] // null), gaps: ($row.gaps[0] // []),
                 head_sites: ($row.head_sites[0] // []),
                 symbols_sha256: ($row.symbols[0] // null), launch_sha256: ($row.launch[0] // null)}]' <<<"$rows")
      done
    done
  done
  jq -n --argjson rows "$rows" --arg procs "$PROCS" --arg ok "$([ $fail = 0 ] && echo true || echo false)" '
    {schema: "b3-inventory-record-v1", complete: ($ok == "true"), procs: ($procs | tonumber), rows: $rows,
     digests: ($rows | map(select(.digest != null)) | group_by(.digest)
               | map({digest: .[0].digest, rows: map({mode, cap, lo, hi})}))}' > "$dir/inventory.json"
  jq -r '.rows[] | "\(.mode) cap \(.cap) \(.lo)..\(.hi) \(.digest) obs=\(.observations)"' "$dir/inventory.json"
  echo "rows $(jq -r '.rows | length' "$dir/inventory.json") distinct digests $(jq -r '.digests | length' "$dir/inventory.json") complete=$([ $fail = 0 ] && echo true || echo false)"
  return $fail
}

# ------------------------------------------------------------------------------------------------ report / list
report() {
  local f="$1/inventory.json"
  [ -f "$f" ] || die "no $f (run compare first)"
  echo '### Rows'
  echo
  echo '| mode | cap | bucket | split caps (distinct) | nodes | gaps | head sites | digest |'
  echo '|---|---|---|---|---|---|---|---|'
  jq -r '.rows[] | "| \(.mode) | \(.cap) | \(.lo)..\(.hi) | \(.split_cap | unique | map(tostring) | join(",")) | \(.nodes) | \(.gaps | length) | \(.head_sites | map(tostring) | join(",")) | `\(.digest)` |"' "$f"
  echo
  echo '### Distinct digests'
  echo
  jq -r '.digests[] | "- `\(.digest)`: \(.rows | map("\(.mode):\(.cap):\(.lo)-\(.hi)") | join(" "))"' "$f"
}

list() {
  local f="$1/inventory.json" sha=$2
  [ -f "$f" ] || die "no $f (run compare first)"
  [[ $sha =~ ^[0-9a-f]{64}$ ]] || die "the record sha256 must be 64 lowercase hex digits"
  [ "$(jq -r .complete "$f")" = true ] || die "the inventory is not complete: nothing to pin"
  jq -r --arg sha "$sha" '.digests[] | "    // " + (.rows | map("\(.mode) cap \(.cap) \(.lo)..\(.hi)") | join("; ")) + "\n    (\n        \"" + .digest + "\",\n        \"" + $sha + "\",\n    ),"' "$f"
}

# ------------------------------------------------------------------------------------------------ check
# The entries `("digest", second)` of g4.rs, one per line `digest second-half`, the second half resolved through
# a `const NAME: &str = "hex";` when it is a name.
compiled_entries() {
  local src=$1 flat e d s
  flat=$(tr -d ' \n\t' < "$src")
  echo "$flat" | grep -oE '\("[0-9a-f]{64}",[A-Za-z0-9_"]+,?\)' | while IFS= read -r e; do
    d=$(echo "$e" | grep -oE '[0-9a-f]{64}' | head -1)
    s=$(echo "$e" | sed -E 's/^\("[0-9a-f]{64}",//; s/,?\)$//')
    case $s in
      \"*) s=${s//\"/} ;;
      *) s=$(grep -E "const[[:space:]]+$s[[:space:]]*:" -A1 "$src" | grep -oE '"[0-9a-f]{64}"' | head -1 | tr -d '"') ;;
    esac
    echo "$d $s"
  done
}

check() {
  local rec=$1 src=$2 sha want have missing extra rc=0
  [ -f "$rec" ] && [ -f "$src" ] || die "check <record.md> <g4.rs>"
  sha=$(sha256sum "$rec" | cut -d' ' -f1)
  want=$(awk '/^```b3-digests/{f=1;next} /^```/{f=0} f && NF {print $1}' "$rec" | sort -u)
  [ -n "$want" ] || { echo "FAIL the record has no b3-digests block"; return 1; }
  have=$(compiled_entries "$src" | awk -v s="$sha" '$2 == s {print $1}' | sort -u)
  missing=$(comm -23 <(echo "$want") <(echo "$have") | grep .)
  extra=$(comm -13 <(echo "$want") <(echo "$have") | grep .)
  if [ -n "$missing" ]; then echo "FAIL in the record, not compiled with its sha256 ($sha):"; echo "$missing" | sed 's/^/  /'; rc=1; fi
  if [ -n "$extra" ]; then echo "FAIL compiled with this record's sha256, not in the record:"; echo "$extra" | sed 's/^/  /'; rc=1; fi
  [ $rc = 0 ] && echo "ok: $(echo "$want" | wc -l) digest(s), record sha256 $sha"
  return $rc
}

# ------------------------------------------------------------------------------------------------ classes
# The cap class of a load (`hipfire_arch_inkling2::gpu::owned_cap_class`): `above-floor` when the load has a tau table,
# i.e. `cap > log_floor`, else `at-or-below-floor`. FLOOR is `log_scaling_n_floor` of the model (8192 for
# Inkling-2-Mini, the same constant the cut rule above stops at).
FLOOR=8192

# Per (mode, cap class, per-visit split caps): the distinct digests over every cap of the inventory. One digest per
# group is the cap-independence of the program digest within a class; two caps of one class with two digests is
# the digest following the cap (exit 1). Reads <dir>/inventory.json (compare first).
classes() {
  local f="$1/inventory.json"
  [ -f "$f" ] || die "no $f (run compare first)"
  jq -r --argjson floor "$FLOOR" '
    .rows | map(. + {cls: (if .cap > $floor then "above-floor" else "at-or-below-floor" end), sc: (.split_cap | tostring)})
    | group_by([.mode, .cls, .sc])
    | map({mode: .[0].mode, cls: .[0].cls, sc: .[0].sc, digests: (map(.digest) | unique), caps: (map(.cap) | unique)})
    | .[] | "\(.mode) \(.cls) split_cap \(.sc) caps \(.caps | map(tostring) | join(",")) digests \(.digests | length) \(.digests | join(","))"' "$f"
  local n
  n=$(jq -r --argjson floor "$FLOOR" '
    .rows | map(. + {cls: (if .cap > $floor then "above-floor" else "at-or-below-floor" end), sc: (.split_cap | tostring)})
    | group_by([.mode, .cls, .sc]) | map(select((map(.digest) | unique | length) != 1)) | length' "$f")
  if [ "$n" != 0 ]; then echo "FAIL $n group(s) hold more than one digest"; return 1; fi
  echo "ok: every (mode, cap class, split caps) group holds one digest"
}

# ------------------------------------------------------------------------------------------------ main
cmd=${1:-}; [ $# -gt 0 ] && shift
case $cmd in
  capture) opts "$@"; capture ;;
  compare) opts "$@"; [ ${#POS[@]} -eq 1 ] || die "compare <dir>"; compare "${POS[0]}" ;;
  report) opts "$@"; [ ${#POS[@]} -eq 1 ] || die "report <dir>"; report "${POS[0]}" ;;
  list) opts "$@"; [ ${#POS[@]} -eq 2 ] || die "list <dir> <record-sha256>"; list "${POS[0]}" "${POS[1]}" ;;
  check) opts "$@"; [ ${#POS[@]} -eq 2 ] || die "check <record.md> <g4.rs>"; check "${POS[0]}" "${POS[1]}" ;;
  classes) opts "$@"; [ ${#POS[@]} -eq 1 ] || die "classes <dir>"; classes "${POS[0]}" ;;
  run)
    opts "$@"
    capture; rc_cap=$?
    compare "$OUT"; rc_cmp=$?
    report "$OUT" > "$OUT/report.md"
    rc_cls=0
    if [ $rc_cmp -eq 0 ]; then classes "$OUT" | tee "$OUT/classes.txt"; rc_cls=${PIPESTATUS[0]}; fi
    echo "capture rc=$rc_cap compare rc=$rc_cmp classes rc=$rc_cls; report in $OUT/report.md"
    [ $rc_cap -eq 0 ] && [ $rc_cmp -eq 0 ] && [ $rc_cls -eq 0 ] ;;
  *) sed -n '5,25p' "$0"; exit 2 ;;
esac
