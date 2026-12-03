#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
"""The parity census digest of the NON-ORIGIN gfx1201 route-split plan, from the real device-prepared Q8 captures.

Off the origin card `RedlineParity` lowers every `route_topk_own` -> `route_prod_own` boundary that carries a
writer-side WAR (`WarPreWriter`) from `WaitIdle + InterNode` to `WaitIdle + System` (47 of the 48 in a split
program; the 48th carries only a RAW edge): those boundaries have no Redline site, so "Redline already emits
InterNode here" does not cover the relaxed writer-side row. The digest is `owned_table_digest` of the served
plan with that lowering applied (railgun/src/parity.rs; layout shared with g4-parity-census.py).

usage: g4-parity-nonorigin-digest.py <b3 jobs dir>      (the same --b3 directory g4-parity-census.py reads)
Prints one `mode  nodes  sites  digest` line per distinct non-origin digest over every capture row.
"""
import collections
import importlib.util
import json
import os
import sys

spec = importlib.util.spec_from_file_location(
    "census", os.path.join(os.path.dirname(os.path.abspath(__file__)), "g4-parity-census.py")
)
census = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census)

# railgun/src/parity.rs `OWNED_ONLY_PAIRS`, class RouteTopkProd.
PAIR = ("inkling2_fz_route_topk_own_gfx11", "inkling2_fz_route_prod_own_gfx11")


def main():
    found = collections.defaultdict(set)
    for root, _, fs in os.walk(sys.argv[1]):
        for fn in fs:
            if not (fn.startswith("b3-") and fn.endswith(".json")):
                continue
            d = json.load(open(os.path.join(root, fn)))
            for rd in d["rounds"]:
                for row in rd["rows"]:
                    det = row.get("detail")
                    if not det:
                        continue
                    nodes, bounds = census.parse_b3(det)
                    n = len(nodes)
                    served, sites = [], 0
                    for j in range(n):
                        w, acq, sp, ed = bounds[j]
                        if j > 0 and nodes[j][0] in census.HEAD_SYMBOLS:
                            w, acq = True, 2
                        mask = 0
                        for e in ed:
                            mask |= census.HAZ_BIT[e[2]]
                        if (
                            j > 0
                            and (nodes[j - 1][0], nodes[j][0]) == PAIR
                            and mask & census.HAZ_BIT["WarPreWriter"]
                        ):
                            w, acq = True, 2
                            sites += 1
                        served.append((w, acq, sp, mask))
                    dg = census.owned_digest(
                        "gfx1201", [(nodes[j][0], nodes[j][1]) for j in range(n)], served
                    )
                    found[(d["mode"], n, sites)].add(dg)
    for (mode, n, sites), dgs in sorted(found.items()):
        for dg in sorted(dgs):
            print(f"{mode}\t{n}\t{sites}\t{dg}")


if __name__ == "__main__":
    main()
