#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
"""G4 parity census over REAL gfx1100 command streams (lab tool, offline, no device).

Parses the submitted gfx11 PM4 dwords of (a) the retained Redline tape and (b) the served owned program IB,
dispatch-indexed: slot 0 is everything before dispatch 0 (the entry), slot j the packets between dispatch j-1
and dispatch j, slot n the packets after the last dispatch (the exit). Per slot it keeps
  wait    = an EVENT_WRITE CS_PARTIAL_FLUSH (event 0x407) is present,
  acquire = the GCR dword of the ACQUIRE_MEM (0x380 InterNode, 0x1c3f1 System, none),
and refuses (exit 2) a truncated packet, a second wait or acquire in a slot, an unknown acquire GCR, any packet
other than register writes / wait / acquire / dispatch.

Inputs
  --redline FILE.u32   little-endian dwords as written by m4b_serve_hw.rs (`ib-A_R-*.u32`, `xtx-redline-*.u32`)
  --owned   FILE.u32   optional; `xtx-owned-*.u32` from the `xtx_g4_parity_capture` test
  --parity-json FILE   optional; the capture's `xtx-parity-*.json` (served owned digest from railgun::parity)
  --out DIR --tag TAG  writes DIR/TAG.redline.tsv, and with --owned TAG.owned.tsv TAG.align.tsv TAG.pairs.tsv
                       TAG.weaker.tsv TAG.stronger.tsv; prints a summary

Strength: key 3*acquire + wait (acquire none<InterNode<System); weaker-than is the PRODUCT order (owned waits
wherever Redline waits AND acquires at least Redline's rung). Digests: `redline_digest` is the byte layout of
railgun::parity::redline_table_digest over boundaries 0..n-1 (boundary 0 = the entry word as observed, wait no /
System / site yes); the owned digest is computed by Rust (`owned_table_digest`) and read from --parity-json.
"""
import argparse
import collections
import hashlib
import json
import os
import struct
import sys

OP_SET_SH_REG = 0x76
OP_SET_CONTEXT_REG = 0x69
OP_DISPATCH_DIRECT = 0x15
OP_EVENT_WRITE = 0x46
OP_ACQUIRE_MEM = 0x58
EVENT_CS_PARTIAL_FLUSH = 0x407
GCR_RUNG = {0x380: 1, 0x1C3F1: 2}  # gfx1100 ACQUIRE_MEM GCR -> rung (railgun plan.rs table)
RUNG = {0: "none", 1: "InterNode", 2: "System"}
REG_OPS = (OP_SET_SH_REG, 0x79, OP_SET_CONTEXT_REG)  # SET_SH_REG, SET_SH_REG_INDEX, SET_CONTEXT_REG


def die(msg):
    print("g4-ib-census: " + msg, file=sys.stderr)
    sys.exit(2)


def load(path):
    b = open(path, "rb").read()
    if len(b) % 4:
        die(f"{path}: size {len(b)} is not a multiple of 4")
    return struct.unpack("<%dI" % (len(b) // 4), b)


def slots(w, name):
    """Return (dispatch count, [(wait, gcr_or_None)] x (dispatches + 1))."""
    out = [[None, None]]
    nd = 0
    i = 0
    while i < len(w):
        h = w[i]
        if h >> 30 != 3:
            die(f"{name}: dword {i} 0x{h:08x} is not a type-3 header")
        total = ((h >> 16) & 0x3FFF) + 2
        op = (h >> 8) & 0xFF
        if i + total > len(w):
            die(f"{name}: packet at {i} (op 0x{op:x}) runs past the stream")
        body = w[i + 1 : i + total]
        s = out[-1]
        if op == OP_DISPATCH_DIRECT:
            nd += 1
            out.append([None, None])
        elif op in REG_OPS:
            pass
        elif op == OP_EVENT_WRITE:
            if body[0] != EVENT_CS_PARTIAL_FLUSH:
                die(f"{name}: EVENT_WRITE 0x{body[0]:x} at {i} is not CS_PARTIAL_FLUSH")
            if s[0] is not None:
                die(f"{name}: two waits in slot {nd} (dword {i})")
            s[0] = True
        elif op == OP_ACQUIRE_MEM:
            gcr = body[-1]
            if gcr not in GCR_RUNG:
                die(f"{name}: ACQUIRE_MEM GCR 0x{gcr:x} at {i} is not a known gfx1100 rung")
            if s[1] is not None:
                die(f"{name}: two acquires in slot {nd} (dword {i})")
            s[1] = gcr
        else:
            die(f"{name}: unexpected packet op 0x{op:x} at dword {i} (slot {nd})")
        i += total
    return nd, [(bool(s[0]), s[1]) for s in out]


def rung(g):
    return 0 if g is None else GCR_RUNG[g]


def key(w, a):
    return 3 * a + (1 if w else 0)


def label(w, a):
    return ("wait+" if w else "nowait+") + RUNG[a]


def lp(h, b):
    h.update(struct.pack("<Q", len(b)))
    h.update(b)


def redline_digest(arch, rows):
    """railgun/src/parity.rs `redline_table_digest`: rows = [(wait, acquire 0..2, has_site)]."""
    h = hashlib.sha256()
    lp(h, b"railgun-g4-parity-redline-v1")
    lp(h, arch.encode())
    lp(h, struct.pack("<Q", len(rows)))
    for w, a, site in rows:
        lp(h, bytes([1 if w else 0, a, 1 if site else 0]))
    return h.hexdigest()


def write_table(path, nd, sl, name):
    with open(path, "w") as f:
        f.write("boundary\twait\tgcr\trung\tlabel\n")
        for j, (w, g) in enumerate(sl):
            tag = "entry" if j == 0 else ("exit" if j == nd else str(j))
            f.write(f"{tag}\t{int(w)}\t{'-' if g is None else hex(g)}\t{RUNG[rung(g)]}\t{label(w, rung(g))}\n")


def sha_words(w):
    h = hashlib.sha256()
    for v in w:
        h.update(struct.pack("<I", v))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redline", required=True)
    ap.add_argument("--owned")
    ap.add_argument("--parity-json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, a.tag)

    rw = load(a.redline)
    rn, rs = slots(rw, "redline")
    write_table(base + ".redline.tsv", rn, rs, "redline")
    rrows = [(False, 2, True) if j == 0 else (w, rung(g), True) for j, (w, g) in enumerate(rs[:rn])]
    # an un-fenced internal boundary is still a Redline site (it exists, it carries no packets): site=1, wait=0, none.
    summary = {
        "tag": a.tag,
        "redline_file": a.redline,
        "redline_sha256": sha_words(rw),
        "redline_dwords": len(rw),
        "redline_dispatches": rn,
        "redline_entry": label(rs[0][0], rung(rs[0][1])),
        "redline_exit": label(rs[rn][0], rung(rs[rn][1])),
        "redline_internal_counts": dict(
            collections.Counter(label(w, rung(g)) for w, g in rs[1:rn])
        ),
        "redline_digest_gfx1100": redline_digest("gfx1100", rrows),
    }
    if a.owned:
        ow = load(a.owned)
        on, os_ = slots(ow, "owned")
        write_table(base + ".owned.tsv", on, os_, "owned")
        summary.update(
            owned_file=a.owned,
            owned_sha256=sha_words(ow),
            owned_dwords=len(ow),
            owned_dispatches=on,
            owned_entry=label(os_[0][0], rung(os_[0][1])),
            owned_exit=label(os_[on][0], rung(os_[on][1])),
            owned_internal_counts=dict(collections.Counter(label(w, rung(g)) for w, g in os_[1:on])),
        )
        if on != rn:
            summary["dispatch_count_mismatch"] = [rn, on]
        n = min(on, rn)
        pairs = collections.Counter()
        weaker, stronger = [], []
        with open(base + ".align.tsv", "w") as f:
            f.write("boundary\towned\tredline\trelation\n")
            for j in range(0, n + 1):  # 0 = entry, n = exit (both streams' own last slot when counts agree)
                ow_ = (os_[j][0], rung(os_[j][1]))
                rd_ = (rs[j][0], rung(rs[j][1]))
                geq = (ow_[0] or not rd_[0]) and ow_[1] >= rd_[1]
                rel = "equal" if ow_ == rd_ else ("owned_stronger" if geq else "OWNED_WEAKER")
                tag = "entry" if j == 0 else ("exit" if j == n else str(j))
                f.write(f"{tag}\t{label(*ow_)}\t{label(*rd_)}\t{rel}\n")
                if 0 < j < n:
                    pairs[(label(*ow_), label(*rd_))] += 1
                if rel == "OWNED_WEAKER":
                    weaker.append((tag, label(*ow_), label(*rd_)))
                elif rel == "owned_stronger":
                    stronger.append((tag, label(*ow_), label(*rd_)))
        with open(base + ".pairs.tsv", "w") as f:
            f.write("owned\tredline\tcount\n")
            for (o, r), c in sorted(pairs.items()):
                f.write(f"{o}\t{r}\t{c}\n")
        for nm, lst in (("weaker", weaker), ("stronger", stronger)):
            with open(f"{base}.{nm}.tsv", "w") as f:
                f.write("boundary\towned\tredline\n")
                for r in lst:
                    f.write("\t".join(r) + "\n")
        summary.update(
            pairs={f"{o} / {r}": c for (o, r), c in sorted(pairs.items())},
            owned_weaker=len(weaker),
            owned_weaker_list=[w[0] for w in weaker],
            owned_stronger=len(stronger),
        )
        if a.parity_json:
            pj = json.load(open(a.parity_json))
            summary["owned_parity_digest"] = pj.get("parity_digest")
            summary["owned_nodes_json"] = pj.get("nodes")
            summary["owned_dispatch_count_matches_nodes"] = pj.get("nodes") == on
    json.dump(summary, open(base + ".summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    if a.owned and summary["owned_weaker"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
