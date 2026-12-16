#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
"""G4 RedlineParity census (CPU only, lab tool): owned admitted plan vs shipped Redline retained PM4.

Inputs (all files, nothing is read from a device):
  --r1  DIR   r1_census outputs `DIR/{fused,split}/{f16,q8}-ctx{128,2048}.boundaries.tsv`, produced with
              `r1_census --base inter-node --policy tier` (the admission table at TierD, true effects, one segment,
              equal to the plan `railgun::g4::plan_with_pinned_g4` returns where it admits) plus the Redline recorder's
              per-boundary decisions replicated from `replay.rs::prepare_pm4_prefix_inner`.
  --b3  DIR   B3 capture JSONs taken with B3_DETAIL=1 (real device-prepared exact-gfx1201 Q8 owned programs: per-node
              symbol, kref digests and region effects, per-boundary wait / acquire / edges of the G4 candidate plan).
  --out DIR   output directory.

Writes, under --out:
  gfx1201.boundaries.tsv   one row per boundary of every (codec, route, bucket) cell: owned (pre / served) vs Redline
  gfx1201.pairs.tsv        counts by (owned rung, Redline rung) per cell
  gfx1201.weaker.tsv       every boundary where the owned (served) pair is not >= Redline's (product order)
  gfx1201.added.tsv        owned boundaries with no Redline site (route-row split)
  gfx1201.smem-raw.tsv     real owned Q8 program: RAW edges whose consumer reads the resource through SMEM
  gfx1201.validation.tsv   CPU model vs the real device-prepared Q8 plans, boundary by boundary
  gfx1201.digests.tsv      the proposed parity census digests of the real Q8 programs (every capture row)

Strength: a boundary is (wait, acquire) with wait in {no, yes} and acquire in {none, InterNode, System}. Total sort key
`3 * acquire + wait` (acquire dominates); the weaker-than test uses the PRODUCT order (wait >= wait and acquire >= acquire),
so an incomparable pair counts as weaker (fail closed).
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
import struct
import sys

HEAD_SYMBOLS = ("mq_rotate_x", "fused_silu_mul_mq_rotate")  # railgun/src/parity.rs HEAD_OBLIGATION_SYMBOLS
ACQ = {"None": 0, "none": 0, "-": 0, "InterNode": 1, "inter_node": 1, "System": 2, "system": 2}
ACQ_NAME = {0: "none", 1: "InterNode", 2: "System"}
BUCKET = {"128": "<=128", "2048": "129+"}
HAZ_BIT = {"Raw": 1, "War": 2, "Waw": 4, "WarPreWriter": 8}


def key(w, a):
    return 3 * a + (1 if w else 0)


def label(w, a):
    return ("wait+" if w else "nowait+") + ACQ_NAME[a]


def geq(o, r):
    """product order: owned >= redline"""
    return (o[0] or not r[0]) and o[1] >= r[1]


def lp(h, b):
    h.update(struct.pack("<Q", len(b)))
    h.update(b)


def owned_digest(arch, nodes, bounds):
    """The proposed parity census digest of one served plan (railgun/src/parity.rs `owned_table_digest`).

    nodes: [(symbol, artifact_sha256)], bounds: [(wait, acquire 0..2, split, hazard_mask)]."""
    h = hashlib.sha256()
    lp(h, b"railgun-g4-parity-census-v1")
    lp(h, arch.encode())
    lp(h, struct.pack("<Q", len(nodes)))
    for sym, art in nodes:
        lp(h, sym.encode())
        lp(h, art.encode())
    for w, a, s, m in bounds:
        lp(h, bytes([1 if w else 0, a, 1 if s else 0, m]))
    return h.hexdigest()


def redline_digest(arch, rows):
    """railgun/src/parity.rs `redline_table_digest`: rows = [(wait, acquire 0..2, has_site)] per boundary 0..N."""
    h = hashlib.sha256()
    lp(h, b"railgun-g4-parity-redline-v1")
    lp(h, arch.encode())
    lp(h, struct.pack("<Q", len(rows)))
    for w, a, site in rows:
        lp(h, bytes([1 if w else 0, a, 1 if site else 0]))
    return h.hexdigest()


def tf(s):
    return {"true": True, "false": False}.get(s)


def cell_rows(path):
    out = []
    for r in csv.DictReader(open(path), delimiter="\t"):
        j = int(r["j"])
        pw, pa = tf(r["planner_wait"]), ACQ[r["planner_rung"]]
        site = r["redline_wait"] != "-"
        rw, ra = (tf(r["redline_wait"]), ACQ[r["redline_rung"]]) if site else (None, None)
        head = r["kernel"] in HEAD_SYMBOLS
        sw, sa = (True, 2) if head else (pw, pa)
        out.append(dict(j=j, prev=r["prev"], kernel=r["kernel"], pre=(pw, pa), served=(sw, sa),
                        redline=(rw, ra) if site else None, hazards=r["planner_hazards"], reason=r["redline_reason"]))
    return out


def parse_b3(det):
    nodes, bounds = {}, {}
    for s in det:
        t = s.split()
        i = int(t[1])
        if t[0] == "N":
            art = re.search(r"art=(\w+)", s).group(1)
            fx = re.search(r"fx=\[(.*)\]$", s).group(1)
            eff = [(int(m.group(1)), int(m.group(2)), [c.strip() for c in m.group(3).split(",")])
                   for m in re.finditer(r"(\d+):r(\d+):\[([^\]]*)\]", fx)]
            nodes[i] = (t[2], art, eff)
        else:
            m = re.match(r"B (\d+) wait=(\w+) pre=(\w+) split=(\w+) acq=(\w+) edges=\[(.*)\]", s)
            ed = []
            for e in m.group(6).split():
                a, b = e.split(">")
                c, h, r = b.split(":")
                ed.append((int(a), int(c), h, int(r[1:])))
            bounds[i] = (m.group(2) == "true", ACQ[m.group(5)], m.group(4) == "true", ed)
    return nodes, bounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", required=True)
    ap.add_argument("--b3", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ---- gfx1201 cells from the CPU model ------------------------------------------------------------------------
    allrows, pairs, weaker, added = [], collections.OrderedDict(), [], []
    cells = {}
    for mode in ("fused", "split"):
        for codec in ("f16", "q8"):
            for ctx in ("128", "2048"):
                cell = f"{codec.upper()}/{mode}/{BUCKET[ctx]}"
                rows = cell_rows(f"{a.r1}/{mode}/{codec}-ctx{ctx}.boundaries.tsv")
                cells[cell] = rows
                pc = collections.Counter()
                for r in rows:
                    o, rl = r["served"], r["redline"]
                    pre_o = r["pre"]
                    if rl is None:
                        cls = "added(no_redline_site)"
                        pc[(label(*o), "no-site")] += 1
                        added.append((cell, r))
                    else:
                        pc[(label(*o), label(*rl))] += 1
                        if not geq(o, rl):
                            cls = "OWNED_WEAKER"
                            weaker.append((cell, r, "served"))
                        elif o == rl:
                            cls = "equal"
                        else:
                            cls = "owned_stronger"
                        if not geq(pre_o, rl) and cls != "OWNED_WEAKER":
                            pass
                    r["class"] = cls
                    r["pre_weaker"] = rl is not None and not geq(r["pre"], rl)
                    allrows.append((cell, r))
                pairs[cell] = pc

    with open(f"{a.out}/gfx1201.boundaries.tsv", "w") as f:
        f.write("cell\tj\tprev\tkernel\towned_pre\towned_served\tredline\tclass\tpre_head_weaker\towned_hazards\tredline_reason\n")
        for cell, r in allrows:
            rl = r["redline"]
            f.write("\t".join([cell, str(r["j"]), r["prev"], r["kernel"], label(*r["pre"]), label(*r["served"]),
                               label(*rl) if rl else "-", r["class"], "yes" if r["pre_weaker"] else "no", r["hazards"],
                               r["reason"]]) + "\n")
    with open(f"{a.out}/gfx1201.pairs.tsv", "w") as f:
        f.write("cell\towned_served\tredline\tcount\n")
        for cell, pc in pairs.items():
            for (o, rl), n in sorted(pc.items(), key=lambda x: (-x[1], x[0])):
                f.write(f"{cell}\t{o}\t{rl}\t{n}\n")
    with open(f"{a.out}/gfx1201.weaker.tsv", "w") as f:
        f.write("cell\tj\tprev\tkernel\towned_served\tredline\n")
        for cell, r, _ in weaker:
            f.write(f"{cell}\t{r['j']}\t{r['prev']}\t{r['kernel']}\t{label(*r['served'])}\t{label(*r['redline'])}\n")
    pre_weaker = [(c, r) for c, r in allrows if r["pre_weaker"]]
    with open(f"{a.out}/gfx1201.pre-head-weaker.tsv", "w") as f:
        f.write("cell\tj\tprev\tkernel\towned_pre_head\tredline\n")
        for cell, r in pre_weaker:
            f.write(f"{cell}\t{r['j']}\t{r['prev']}\t{r['kernel']}\t{label(*r['pre'])}\t{label(*r['redline'])}\n")
    with open(f"{a.out}/gfx1201.added.tsv", "w") as f:
        f.write("cell\tj\tprev\tkernel\towned_served\towned_hazards\n")
        for cell, r in added:
            f.write(f"{cell}\t{r['j']}\t{r['prev']}\t{r['kernel']}\t{label(*r['served'])}\t{r['hazards']}\n")

    # ---- the real device-prepared Q8 programs: validation, SMEM RAW, digests --------------------------------------
    val = []
    smem = collections.Counter()
    smem_modes = set()
    consumers = collections.Counter()
    dig_rows = []
    files = []
    for root, _, fs in os.walk(a.b3):
        for fn in fs:
            if fn.startswith("b3-") and fn.endswith(".json"):
                files.append(os.path.join(root, fn))
    for p in sorted(files):
        d = json.load(open(p))
        for rd in d["rounds"]:
            for row in rd["rows"]:
                det = row.get("detail")
                if not det:
                    continue
                nodes, bounds = parse_b3(det)
                n = len(nodes)
                served = []
                for j in range(n):
                    w, acq, sp, ed = bounds[j]
                    sym = nodes[j][0]
                    if j > 0 and sym in HEAD_SYMBOLS:
                        w, acq = True, 2
                    mask = 0
                    for e in ed:
                        mask |= HAZ_BIT[e[2]]
                    served.append((w, acq, sp, mask))
                dg = owned_digest("gfx1201", [(nodes[j][0], nodes[j][1]) for j in range(n)], served)
                rel = os.path.relpath(p, a.b3)
                dig_rows.append((d["mode"], d["cap"], row["lo"], row["hi"], n, dg, row["digest"], rel))
                if d["mode"] and row["lo"] == 1 and rd["round"] in (0, "first", 1) and rel not in {x[0] for x in val}:
                    # validation against the CPU model (ctx128 cell), once per file
                    cell = f"Q8/{d['mode']}/<=128"
                    model = cells[cell]
                    mism = 0
                    for r in model:
                        w, acq, sp, ed = bounds[r["j"]]
                        if (w != r["pre"][0]) or (w and acq != r["pre"][1]) or (not w and acq != 0):
                            mism += 1
                    val.append((rel, d["mode"], d["cap"], n, len(model) + 1, mism))
                    first = d["mode"] not in smem_modes
                    smem_modes.add(d["mode"])
                    if first:
                        for j, (w, acq, sp, ed) in bounds.items():
                            for (pn, cn, h, rid) in ed:
                                if h != "Raw":
                                    continue
                                cl = {c for off, r2, cs in nodes[cn][2] if r2 == rid for c in cs}
                                if "SmemLoad" in cl:
                                    kind = "smem-only" if "VmemLoad" not in cl else "vmem+smem"
                                    smem[(d["mode"], kind, nodes[pn][0], nodes[cn][0])] += 1
    with open(f"{a.out}/gfx1201.validation.tsv", "w") as f:
        f.write("capture\tmode\tcap\tnodes\tmodel_nodes\tboundary_mismatches_vs_cpu_model\n")
        for v in val:
            f.write("\t".join(map(str, v)) + "\n")
    rl_kernels = {r["kernel"] for rows in cells.values() for r in rows} | {r["prev"] for rows in cells.values() for r in rows}
    with open(f"{a.out}/gfx1201.smem-raw.tsv", "w") as f:
        f.write("mode\tconsumer_reads_resource\tproducer\tconsumer\tedges\tproducer_symbol_in_redline_body\tconsumer_symbol_in_redline_body\n")
        for (mode, kind, pn, cn), n in sorted(smem.items()):
            f.write(f"{mode}\t{kind}\t{pn}\t{cn}\t{n}\t{'yes' if pn in rl_kernels else 'no(twin)'}\t{'yes' if cn in rl_kernels else 'no(twin)'}\n")
    with open(f"{a.out}/gfx1201.digests.tsv", "w") as f:
        f.write("mode\tcap\tlo\thi\tnodes\tparity_census_digest\tmixed_profile_digest\tcapture\n")
        for r in dig_rows:
            f.write("\t".join(map(str, r)) + "\n")

    # Redline reference digests of the CPU model (served-plan index domain, Redline words)
    with open(f"{a.out}/gfx1201.redline-digests.tsv", "w") as f:
        f.write("cell\tnodes\tredline_table_digest\n")
        for cell, rows in cells.items():
            words = [(True, 2, False)]  # boundary 0: the entry System, no wait (recorded as wait=false below)
            words = [(False, 2, True)]
            for r in rows:
                rl = r["redline"]
                words.append((rl[0], rl[1], True) if rl else (False, 0, False))
            f.write(f"{cell}\t{len(rows) + 1}\t{redline_digest('gfx1201', words)}\n")

    # ---- console summary -----------------------------------------------------------------------------------------
    print("cells:", len(cells))
    for cell, pc in pairs.items():
        tot = sum(pc.values())
        print(cell, tot, dict(pc))
    print("owned(served) < Redline:", len(weaker))
    print("owned(pre-head) < Redline:", [(c, r["j"], r["kernel"]) for c, r in pre_weaker])
    print("validation:", val)
    dset = collections.defaultdict(set)
    for mode, cap, lo, hi, n, dg, mp, rel in dig_rows:
        dset[mode].add(dg)
    print("parity digests per mode over", len(dig_rows), "rows:", {m: sorted(s) for m, s in dset.items()})


if __name__ == "__main__":
    sys.exit(main())
