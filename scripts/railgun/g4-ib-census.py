#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
"""G4 parity census over REAL gfx1100 / gfx1201 command streams (lab tool, offline, no device).

`--arch gfx1100` (default) parses gfx11 PM4, `--arch gfx1201` gfx12 PM4 (GCR 0x10180 InterNode, 0xc3b1 System; the
owned IB is the queue's lowered gfx12 stream, not address-normalized; the Redline entry/exit and its name-keyed
pre-dispatch System are read from the tape, a mid-tape wait+System boundary is a `system` site of the pin profile).

Parses the submitted PM4 dwords of (a) the retained Redline tape and (b) the served owned program IB,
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

TOPK = "inkling2_fz_route_topk_own"
PROD = "inkling2_fz_route_prod_own"
OP_SET_SH_REG = 0x76
OP_SET_CONTEXT_REG = 0x69
OP_DISPATCH_DIRECT = 0x15
OP_EVENT_WRITE = 0x46
OP_ACQUIRE_MEM = 0x58
EVENT_CS_PARTIAL_FLUSH = 0x407
GCR_RUNG = {0x380: 1, 0x1C3F1: 2}  # gfx1100 ACQUIRE_MEM GCR -> rung (railgun plan.rs table)
GCR_RUNG_GFX12 = {0x10180: 1, 0xC3B1: 2}  # gfx1201 (railgun plan.rs: acquire_inter_node_gfx12, acquire_system_gfx12)
# gfx12 packets that are neither a boundary nor a dispatch: dispatch pacing NOP and the register-state packets
GFX12_SETUP_OPS = {0x10, 0x76}  # NOP (dispatch pacing), SET_SH_REG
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


def slots(w, name, normalized=False, gfx12=False, hist=None):
    """Return (dispatch count, [(wait, gcr_or_None)] x (dispatches + 1), [dispatch dims] x dispatches).

    `normalized` is the owned queue's lab form (`normalized_command_dwords`): every packet but SET_SH_REG verbatim,
    and before each DISPATCH_DIRECT the full SH state as bare (register, value) pairs instead of SET_SH_REG packets.
    A register offset is below 0x400, so a word without the type-3 bits at a packet boundary starts a pair.
    """
    out = [[None, None]]
    dims = []
    nd = 0
    i = 0
    while i < len(w):
        h = w[i]
        if h >> 30 != 3:
            if normalized and i + 1 < len(w) and h < 0x400:
                i += 2
                continue
            die(f"{name}: dword {i} 0x{h:08x} is not a type-3 header")
        total = ((h >> 16) & 0x3FFF) + 2
        op = (h >> 8) & 0xFF
        if hist is not None:
            hist[op] += 1
        if i + total > len(w):
            die(f"{name}: packet at {i} (op 0x{op:x}) runs past the stream")
        body = w[i + 1 : i + total]
        s = out[-1]
        if op == OP_DISPATCH_DIRECT:
            nd += 1
            dims.append(tuple(body[:3]))
            out.append([None, None])
        elif op in REG_OPS or (gfx12 and op in GFX12_SETUP_OPS):
            pass
        elif op == OP_EVENT_WRITE:
            if body[0] != EVENT_CS_PARTIAL_FLUSH:
                die(f"{name}: EVENT_WRITE 0x{body[0]:x} at {i} is not CS_PARTIAL_FLUSH")
            if s[0] is not None:
                die(f"{name}: two waits in slot {nd} (dword {i})")
            s[0] = True
        elif op == OP_ACQUIRE_MEM:
            gcr = body[-1]
            if gcr not in (GCR_RUNG_GFX12 if gfx12 else GCR_RUNG):
                die(f"{name}: ACQUIRE_MEM GCR 0x{gcr:x} at {i} is not a known {'gfx1201' if gfx12 else 'gfx1100'} rung")
            if s[1] is not None:
                die(f"{name}: two acquires in slot {nd} (dword {i})")
            s[1] = gcr
        else:
            die(f"{name}: unexpected packet op 0x{op:x} at dword {i} (slot {nd})")
        i += total
    return nd, [(bool(s[0]), s[1]) for s in out], dims


def rung(g):
    return 0 if g is None else {**GCR_RUNG, **GCR_RUNG_GFX12}[g]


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
    ap.add_argument("--arch", choices=("gfx1100", "gfx1201"), default="gfx1100")
    a = ap.parse_args()
    g12 = a.arch == "gfx1201"
    rh, oh = collections.Counter(), collections.Counter()
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, a.tag)

    rw = load(a.redline)
    rn, rs, rdims = slots(rw, "redline", gfx12=g12, hist=rh)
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
        "arch": a.arch,
        "redline_digest_" + a.arch: redline_digest(a.arch, rrows),
        "redline_opcode_histogram": {hex(k): v for k, v in sorted(rh.items())},
    }
    if a.owned:
        ow = load(a.owned)
        on, os_, odims = slots(ow, "owned", normalized=not g12, gfx12=g12, hist=oh)
        write_table(base + ".owned.tsv", on, os_, "owned")
        summary.update(
            owned_file=a.owned,
            owned_sha256=sha_words(ow),
            owned_dwords=len(ow),
            owned_dispatches=on,
            owned_entry=label(os_[0][0], rung(os_[0][1])),
            owned_exit=label(os_[on][0], rung(os_[on][1])),
            owned_internal_counts=dict(collections.Counter(label(w, rung(g)) for w, g in os_[1:on])),
            owned_opcode_histogram={hex(k): v for k, v in sorted(oh.items())},
        )
        pj = json.load(open(a.parity_json)) if a.parity_json else {}
        syms = pj.get("symbols")
        # Alignment. The owned route-split program runs `route_topk_own` -> `route_prod_own` where Redline runs one
        # fused route row: the boundary between the two has no Redline site (railgun parity.rs OWNED_ONLY_PAIRS,
        # RouteTopkProd). Dropping those boundaries must leave exactly Redline's boundary sequence; otherwise
        # dispatch-index alignment is invalid and nothing is compared.
        ROUTER = "inkling2_router_f16_set_pm"  # the router convert + SET twin node (symbol prefix, any arch)
        skip = []
        if syms:
            if len(syms) != on:
                die(f"owned: the capture lists {len(syms)} node symbols, the IB has {on} dispatches")
            skip = [j for j in range(1, on) if syms[j - 1].startswith(TOPK) and syms[j].startswith(PROD)]
        dropped = set(skip)  # boundary j precedes node j: node j is the `route_prod_own`
        # The router twin is one owned node for Redline's `convert_f32_to_f16` + `gemm_mw16_set_wmma` dispatch pair: the
        # Redline boundary between the two has no owned counterpart (it is inside one kernel), the twin's own two
        # boundaries are Redline's boundary before the convert and the one after the SET.
        rwidth = [0 if i in dropped else (2 if (syms and syms[i].startswith(ROUTER)) else 1) for i in range(on)]
        rpos = [sum(rwidth[:j]) for j in range(on + 1)]  # Redline boundary of owned boundary j
        kobs = {rpos[j]: j for j in range(on) if j not in dropped}
        kobs[rpos[on]] = on
        summary["owned_nosite_boundaries"] = len(skip)
        summary["owned_router_twin_nodes"] = sum(1 for w in rwidth if w == 2)
        if rpos[on] != rn:
            summary["dispatch_count_mismatch"] = {"redline": rn, "owned": on, "owned_as_redline_dispatches": rpos[on]}
            json.dump(summary, open(base + ".summary.json", "w"), indent=2)
            print(json.dumps(summary, indent=2))
            die("the owned program (route-split boundaries dropped, router twins counted twice) is not Redline's boundary sequence")
        # Dispatch geometry as an independent check of the alignment: owned node i against Redline dispatch r, in
        # order (not the `prod` half of a split pair; not a router twin, whose geometry is one kernel for two).
        geo_bad, r = [], 0
        for i in range(on):
            if rwidth[i] == 1 and rdims[r] != odims[i]:
                geo_bad.append((r, i))
            r += rwidth[i]
        summary["geometry_mismatches"] = len(geo_bad)
        summary["geometry_mismatch_symbols"] = dict(
            collections.Counter((syms[i] if syms else str(i)) for _, i in geo_bad)
        )
        pairs = collections.Counter()
        weaker, stronger = [], []
        with open(base + ".align.tsv", "w") as f:
            f.write("boundary\towned_boundary\towned\tredline\trelation\n")
            for k in sorted(kobs):  # 0 = entry, rn = exit; a Redline boundary inside a router twin has no owned one
                oj = kobs[k]
                ow_ = (os_[oj][0], rung(os_[oj][1]))
                rd_ = (rs[k][0], rung(rs[k][1]))
                geq = (ow_[0] or not rd_[0]) and ow_[1] >= rd_[1]
                rel = "equal" if ow_ == rd_ else ("owned_stronger" if geq else "OWNED_WEAKER")
                tag = "entry" if k == 0 else ("exit" if k == rn else str(k))
                f.write(f"{tag}\t{oj}\t{label(*ow_)}\t{label(*rd_)}\t{rel}\n")
                if 0 < k < rn:
                    pairs[(label(*ow_), label(*rd_))] += 1
                if rel == "OWNED_WEAKER":
                    weaker.append((tag, label(*ow_), label(*rd_)))
                elif rel == "owned_stronger":
                    stronger.append((tag, label(*ow_), label(*rd_)))
        with open(base + ".nosite.tsv", "w") as f:
            f.write("owned_boundary\towned\n")
            for j in skip:
                f.write(f"{j}\t{label(os_[j][0], rung(os_[j][1]))}\n")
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
            owned_nosite_labels=dict(collections.Counter(label(os_[j][0], rung(os_[j][1])) for j in skip)),
        )
        # The RedlineProfile of this cell in the OWNED index domain (railgun parity.rs `RedlineProfile`), and its
        # `redline_table_digest`: boundary 0 the entry System, internal WaitIdle + InterNode except `empty`.
        words, empty, system = [], [], []
        for j in range(on):
            if j == 0:
                words.append((False, 2, True))
            elif j in dropped:
                words.append((False, 0, False))
            else:
                k = rpos[j]
                w, g = rs[k]
                words.append((w, rung(g), True))
                if not w and rung(g) == 0:
                    empty.append(j)
                elif g12 and w and rung(g) == 2:
                    system.append(j)
                elif not (w and rung(g) == 1):
                    summary.setdefault("profile_other_boundaries", []).append(j)
        summary["pin_profile"] = {"nodes": on, "system": system, "empty": empty, "no_site": skip}
        summary["pin_redline_digest_" + a.arch] = redline_digest(a.arch, words)
        if a.parity_json:
            summary["owned_parity_digest"] = pj.get("parity_digest")
            summary["owned_nodes_json"] = pj.get("nodes")
            summary["owned_dispatch_count_matches_nodes"] = pj.get("nodes") == on
    json.dump(summary, open(base + ".summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    if a.owned and (summary["owned_weaker"] or summary.get("profile_other_boundaries")):
        sys.exit(1)


if __name__ == "__main__":
    main()
