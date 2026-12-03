#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
#
# Test of scripts/railgun/b3-inventory.sh on synthetic capture files (no GPU): `compare` accepts a complete, stable
# inventory and refuses each way a capture can be short or unstable; `list` prints the pin entries; `check` finds
# the compiled list equal to the record only when the two sets are equal and the sha256 is the record's.
# usage: scripts/railgun/test-b3-inventory.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
B3=$HERE/b3-inventory.sh
T=$(mktemp -d) || exit 2
trap 'rm -rf "$T"' EXIT
fails=0
ok() { echo "ok   $*"; }
no() { echo "FAIL $*"; fails=$((fails + 1)); }

# One capture file: mode cap proc [mutation]. Digests depend on (mode, split caps), as the real ones are
# expected to; the mutation is a jq filter applied to the document.
mk() {
  local mode=$1 cap=$2 proc=$3 mut=${4:-.} nodes=1120
  [ "$mode" = fused ] && nodes=1072
  jq -n --arg mode "$mode" --argjson cap "$cap" --argjson proc "$proc" --argjson nodes "$nodes" --argjson cuts '[128,192,2048,4096,8192]' '
    ([$cuts[] | if . > $cap then $cap else . end] + [$cap] | unique) as $his
    | (reduce $his[] as $hi ({lo: 1, out: []}; .out += [[.lo, $hi]] | .lo = $hi + 1) | .out) as $b
    | def row($lo; $hi):
        (if $hi <= 128 then 2 elif $hi <= 192 then 4 elif $hi <= 2048 then 8 elif $hi <= 4096 then 16 else 8 end) as $s
        | { lo: $lo, hi: $hi, split_cap: [range(0; 48) | $s], ok: true,
            digest: ((if $mode == "fused" then {"2": "1", "4": "2", "8": "3", "16": "4"} else {"2": "a", "4": "b", "8": "c", "16": "d"} end)[$s | tostring] * 64),
            nodes: $nodes, internal: ($nodes - 1), gaps: [range(0; 48)], inter_node: ($nodes - 1 - 48 - 1),
            system_positions: [1], other: 0, head_sites: [1069],
            symbols_sha256: ("a" * 64), launch_sha256: ("b" * 64) };
      { schema: "b3-inventory-v1", mode: $mode, codec: "q8", cap: $cap, proc: $proc, head: "test",
        rounds: ["first", "reset_reprepare", "reallocated"] | map({round: ., k_plane0_base: "0x1", rows: [$b[] | row(.[0]; .[1])]}) }
    ' | jq '.rounds[0].rows |= map(. + {witness_digest: .digest, witness_note: "declined BucketSticky"})' | jq "$mut"
}

fixture() { # dir [procs] : the complete inventory of two caps in both modes
  local d=$1 procs=${2:-4} mode cap p
  rm -rf "$d"; mkdir -p "$d"
  for mode in split fused; do for cap in 2053 4100; do for p in $(seq 1 "$procs"); do
    mk $mode $cap $p > "$d/b3-$mode-c$cap-p$p.json"
  done; done; done
}
run_compare() { "$B3" compare "$1" --caps 2053,4100 --procs 4 "${@:2}"; }

# 1. complete and stable: exit 0, 4 + 5 rows per mode, buckets 2049..2053 and 4097..4100 own the high digests.
fixture $T/good
out=$(run_compare $T/good); rc=$?
[ $rc = 0 ] && ok "a complete stable inventory passes" || { no "a complete stable inventory passes (rc $rc)"; echo "$out"; }
[ "$(jq -r '.rows | length' $T/good/inventory.json)" = 18 ] && ok "18 rows (2 modes x (4 + 5))" || no "row count $(jq -r '.rows | length' $T/good/inventory.json)"
[ "$(jq -r '.complete' $T/good/inventory.json)" = true ] && ok "the record is marked complete" || no "complete flag"
# Rows with equal split caps share a digest across caps: dedupe is by exact digest.
nd=$(jq -r '.digests | length' $T/good/inventory.json)
[ "$nd" = 8 ] && ok "8 distinct digests (4 split widths x 2 modes: 2, 4, 8, 16 at cap 2053; 8 again at 4097..4100)" || no "distinct digests $nd"

# 2. one observation differs in the reallocated round of one process: unstable.
fixture $T/unstable
mk split 4100 3 '.rounds[2].rows[1].digest = ("f" * 64)' > $T/unstable/b3-split-c4100-p3.json
out=$(run_compare $T/unstable); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "split cap 4100 bucket 129..192: 2 distinct digests" && ok "an unstable digest is refused and named" || { no "unstable digest (rc $rc)"; echo "$out"; }

# 3. a missing process.
fixture $T/missing
rm $T/missing/b3-fused-c2053-p4.json
out=$(run_compare $T/missing); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "fused cap 2053: 3 process file" && ok "a missing process is refused" || { no "missing process (rc $rc)"; echo "$out"; }

# 4. a missing bucket row (the last bucket of one round).
fixture $T/short
mk split 2053 2 '.rounds[1].rows |= .[0:3]' > $T/short/b3-split-c2053-p2.json
out=$(run_compare $T/short); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "split cap 2053: a round does not hold exactly the buckets" && ok "a missing bucket is refused" || { no "missing bucket (rc $rc)"; echo "$out"; }

# 5. a refused row.
fixture $T/refused
mk fused 4100 1 '.rounds[0].rows[2] = {ok: false, error: "boundary 7"}' > $T/refused/b3-fused-c4100-p1.json
out=$(run_compare $T/refused); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "fused cap 4100: 1 row observation(s) refused" && ok "a refused row is refused" || { no "refused row (rc $rc)"; echo "$out"; }

# 6. a missing round.
fixture $T/round
mk split 4100 4 '.rounds |= .[0:2]' > $T/round/b3-split-c4100-p4.json
out=$(run_compare $T/round); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "lacks one of the rounds" && ok "a missing round is refused" || { no "missing round (rc $rc)"; echo "$out"; }

# 7. a wrong program shape (a split program in the fused cell).
fixture $T/shape
mk fused 2053 1 '.rounds[].rows[] |= (.nodes = 1120 | .internal = 1119)' > $T/shape/b3-fused-c2053-p1.json
out=$(run_compare $T/shape); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "fused cap 2053 bucket 1..128: the program is not 1072 nodes" && ok "a wrong node count is refused" || { no "wrong shape (rc $rc)"; echo "$out"; }

# 7b. the witness: the real owned host's refused attach must name the captured digest in every first-round row.
fixture $T/witness
mk split 2053 2 '.rounds[0].rows[1].witness_digest = ("e" * 64)' > $T/witness/b3-split-c2053-p2.json
out=$(run_compare $T/witness); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "split cap 2053: 1 first-round row(s) whose digest is not the one the real owned host" && ok "a witness that disagrees is refused" || { no "witness mismatch (rc $rc)"; echo "$out"; }
mk split 2053 2 '.rounds[0].rows[0].smoke_order_digest = ("e" * 64)' > $T/witness/b3-split-c2053-p2.json
out=$(run_compare $T/witness); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "split cap 2053: 1 first-round row(s)" && ok "a smoke-order digest that differs is refused" || { no "smoke order mismatch (rc $rc)"; echo "$out"; }
mk split 2053 2 '.rounds[0].rows[1].witness_digest = null' > $T/witness/b3-split-c2053-p2.json
out=$(run_compare $T/witness --no-witness); rc=$?
[ $rc = 0 ] && ok "--no-witness accepts a capture with no witness digest (a pinned profile attaches)" || { no "no-witness (rc $rc)"; echo "$out"; }

# 8. list: one entry per distinct digest with the record's sha256, refused on an incomplete inventory.
sha=$(printf 'record' | sha256sum | cut -d' ' -f1)
$B3 list $T/good $sha > $T/list.txt; rc=$?
[ $rc = 0 ] && [ "$(grep -c '^        "' $T/list.txt)" = 16 ] && grep -q "\"$sha\"," $T/list.txt && ok "list prints (digest, record sha256) per distinct digest" || { no "list (rc $rc)"; cat $T/list.txt; }
$B3 list $T/unstable $sha > /dev/null 2>&1
[ $? = 2 ] && ok "list refuses an incomplete inventory" || no "list on an incomplete inventory"

# 9. check: the compiled list equals the record.
cat > $T/record.md <<'E'
# record
```b3-digests
1111111111111111111111111111111111111111111111111111111111111111 split:2053:1-128
2222222222222222222222222222222222222222222222222222222222222222 split:2053:129-192
```
E
rsha=$(sha256sum $T/record.md | cut -d' ' -f1)
cat > $T/g4.rs <<E
const LAB_MIXED_PROFILES: &[(&str, &str)] = &[
    (
        "1111111111111111111111111111111111111111111111111111111111111111",
        LAB_B3_RECORD,
    ),
    (
        "2222222222222222222222222222222222222222222222222222222222222222",
        "$rsha",
    ),
    (
        "3333333333333333333333333333333333333333333333333333333333333333",
        LAB_OTHER_RECORD,
    ),
];
const LAB_B3_RECORD: &str = "$rsha";
const LAB_OTHER_RECORD: &str = "$sha";
E
out=$($B3 check $T/record.md $T/g4.rs); rc=$?
[ $rc = 0 ] && ok "check: the compiled list equals the record" || { no "check equal (rc $rc)"; echo "$out"; }
# a digest of the record that is not compiled
sed -i 's/^```$/3333333333333333333333333333333333333333333333333333333333333333 split:2053:193-2048\n```/' $T/record.md
out=$($B3 check $T/record.md $T/g4.rs); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "in the record, not compiled" && ok "check: a missing pin is refused" || { no "check missing (rc $rc)"; echo "$out"; }
# a compiled digest that carries the record's sha256 and is not in the record
cat > $T/record2.md <<'E'
```b3-digests
1111111111111111111111111111111111111111111111111111111111111111 x
```
E
r2=$(sha256sum $T/record2.md | cut -d' ' -f1)
cat > $T/g4b.rs <<E
const LAB_MIXED_PROFILES: &[(&str, &str)] = &[
    ("1111111111111111111111111111111111111111111111111111111111111111", "$r2"),
    ("4444444444444444444444444444444444444444444444444444444444444444", "$r2"),
];
E
out=$($B3 check $T/record2.md $T/g4b.rs); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "compiled with this record's sha256, not in the record" && ok "check: an extra pin with the record's sha256 is refused" || { no "check extra (rc $rc)"; echo "$out"; }
# a pin with the right digest and another record's sha256 does not count
cat > $T/g4c.rs <<E
const LAB_MIXED_PROFILES: &[(&str, &str)] = &[
    ("1111111111111111111111111111111111111111111111111111111111111111", "$sha"),
];
E
out=$($B3 check $T/record2.md $T/g4c.rs); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "not compiled" && ok "check: a pin of another record's sha256 is refused" || { no "check other sha (rc $rc)"; echo "$out"; }

# 10. classes: within a cap class (at-or-below the 8192 floor / above it) the digest is one per (mode, split caps);
# the two classes may differ from each other, and a cap whose digest differs from its class is named.
above='.rounds[].rows[] |= (.digest = ("e" + .digest[1:]) | if .witness_digest != null then .witness_digest = .digest else . end | if .smoke_order_digest != null then .smoke_order_digest = .digest else . end)'
classes_fixture() { # dir
  local d=$1 cap
  rm -rf "$d"; mkdir -p "$d"
  for cap in 2053 4100; do mk split $cap 1 > "$d/b3-split-c$cap-p1.json"; done
  for cap in 8200 32768; do mk split $cap 1 "$above" > "$d/b3-split-c$cap-p1.json"; done
}
classes_fixture $T/cls
out=$($B3 compare $T/cls --caps 2053,4100,8200,32768 --modes split --procs 1); rc=$?
[ $rc = 0 ] && ok "classes fixture: compare passes" || { no "classes fixture compare (rc $rc)"; echo "$out"; }
out=$($B3 classes $T/cls); rc=$?
[ $rc = 0 ] && echo "$out" | grep -q "split above-floor split_cap .* caps 8200,32768 digests 1 " \
  && echo "$out" | grep -q "split at-or-below-floor split_cap .* caps 2053,4100 digests 1 " \
  && ok "classes: one digest per (mode, cap class, split caps); the classes differ from each other" || { no "classes (rc $rc)"; echo "$out"; }
# the digest follows the cap inside one class (one row of cap 32768 differs, consistently in every round and process)
mk split 32768 1 "$above | .rounds[].rows[1] |= (.digest = (\"c\" * 64) | if .witness_digest != null then .witness_digest = .digest else . end)" > $T/cls/b3-split-c32768-p1.json
$B3 compare $T/cls --caps 2053,4100,8200,32768 --modes split --procs 1 > /dev/null
out=$($B3 classes $T/cls); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "FAIL 1 group(s) hold more than one digest" && echo "$out" | grep -q "caps 8200,32768 digests 2 " \
  && ok "classes: a cap whose digest differs from its class is refused" || { no "classes divergence (rc $rc)"; echo "$out"; }
out=$($B3 classes $T/nonexistent 2>&1); rc=$?
[ $rc = 2 ] && ok "classes refuses a directory with no inventory.json" || { no "classes without inventory (rc $rc)"; echo "$out"; }

rm -rf "$T"
echo "failures: $fails"
[ $fails = 0 ]
