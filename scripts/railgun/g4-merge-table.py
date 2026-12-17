#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
"""Merge g4_probe invocation receipts into one pinned G4 cache table.

usage: g4-merge-table.py ARCH DEST NAME=DIR [NAME=DIR ...]

Each DIR is the --out directory of one `g4_probe` invocation (it holds one
`receipt.<arch>.<row>.json` per probed row). The invocation receipts are
redacted and written to DEST/invocations/NAME.<row>.json, and the table to
DEST/cache-table.<arch>.json, with `merged_from` naming every receipt by
sha256 (railgun::g4 authenticates the table against exactly these bytes).
The table identity and compile record come from the invocation named
`hip-backing`, which must exist. Every invocation must have run under the same
live stack (the pinned attach requires it); that is checked here too.

Redaction (the pinned tables carry no probe-host name or absolute path):
the `host` identity field is dropped and `compile.code_object` becomes a
file name. Nothing measured is changed. The script then refuses any output
that still contains an absolute path or a host name.

Signing is a separate, explicit step (see docs/design/2026-11-02-railgun-gfx1100.md):
  ssh-keygen -Y sign -f <railgun-g4 key> -n railgun-g4 DEST/cache-table.<arch>.json
which writes DEST/cache-table.<arch>.json.sig.
"""
import getpass
import hashlib
import json
import os
import re
import socket
import sys

LADDER = ["none", "wait", "wait_vmem", "wait_inter_node", "wait_l1", "wait_global", "wait_system"]


def dump(doc):
    return (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode()


def redact(receipt):
    ident = receipt["identity"]
    ident.pop("host", None)
    comp = receipt["compile"]
    if "code_object" in comp:
        comp["code_object"] = os.path.basename(comp["code_object"])
    return receipt


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    arch, dest = sys.argv[1], sys.argv[2]
    groups = {}
    for spec in sys.argv[3:]:
        name, _, d = spec.partition("=")
        groups[name] = d
    if "hip-backing" not in groups:
        sys.exit("an invocation named `hip-backing` is required")
    inv_dir = os.path.join(dest, "invocations")
    os.makedirs(inv_dir, exist_ok=True)

    merged, rows, rungs_seen, stack, table_head, by_row = [], [], {}, None, None, {}
    for name, d in groups.items():
        files = sorted(f for f in os.listdir(d) if f.startswith(f"receipt.{arch}.") and f.endswith(".json"))
        if not files:
            sys.exit(f"{d}: no receipt.{arch}.*.json")
        for f in files:
            r = redact(json.load(open(os.path.join(d, f))))
            if r["identity"]["stack"] != (stack or r["identity"]["stack"]):
                sys.exit(f"{d}/{f}: ran under another live stack")
            stack = r["identity"]["stack"]
            row = r["row"]["row"]
            blob = dump(r)
            rel = f"invocations/{name}.{row}.json"
            with open(os.path.join(dest, rel), "wb") as out:
                out.write(blob)
            merged.append({"row": row, "receipt": rel, "sha256": hashlib.sha256(blob).hexdigest()})
            rr = r["row"]
            by_row.setdefault(row, []).extend(
                {"rung": x["rung"], "trials": x["trials"], "stale_trials": x["stale_trials"]} for x in rr["rungs"]
            )
            for x in rr["rungs"]:
                rungs_seen.setdefault(x["rung"], x["emits"])
            if name == "hip-backing" and table_head is None:
                table_head = (r["identity"], r["compile"])
    for row, trials in by_row.items():
        trials.sort(key=lambda t: LADDER.index(t["rung"]))
        clean = [t["stale_trials"] == 0 for t in trials]
        i = next((i for i in range(len(clean)) if all(clean[i:])), None)
        rows.append({
            "row": row,
            "weakest_safe_rung": trials[i]["rung"] if i is not None else None,
            "next_weaker_rung_shown_stale": (i > 0 and not clean[i - 1]) if i is not None else None,
            "trials": trials,
        })
    rows.sort(key=lambda r: r["row"])
    merged.sort(key=lambda m: m["row"])
    ident, comp = table_head
    table = {
        "schema": "railgun.g4.cache_table.v1",
        "identity": ident,
        "compile": comp,
        "ladder": [{"rung": k, "emits": rungs_seen[k]} for k in LADDER if k in rungs_seen],
        "rows": rows,
        "merged_from": merged,
        "verdict": {"outcome": "PASS", "data_class": ident["data_class"]},
    }
    blob = dump(table)
    path = os.path.join(dest, f"cache-table.{arch}.json")
    with open(path, "wb") as out:
        out.write(blob)

    names = [socket.gethostname(), getpass.getuser()]
    bad = re.compile(rb"/(home|mnt|tmp|root)/|" + b"|".join(re.escape(n.encode()) for n in names))
    for p in [path] + [os.path.join(dest, m["receipt"]) for m in merged]:
        hit = bad.search(open(p, "rb").read())
        if hit:
            sys.exit(f"{p}: unredacted content near {hit.group(0)!r}")
    print(f"table sha256 {hashlib.sha256(blob).hexdigest()}  ({len(merged)} invocation receipts)")


if __name__ == "__main__":
    main()
