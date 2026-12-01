#!/usr/bin/env python3
"""Synthetic inputs for analyze.py: planted overheads must come out at the planted values and the gates must follow.
usage: selftest_analyze.py <scratch dir>"""
import json, os, random, subprocess, sys

d = sys.argv[1]
os.makedirs(d, exist_ok=True)
rnd = random.Random(7)


def tokens(base_ms, n, jitter=0.02, spikes=0):
    v = [(base_ms + rnd.gauss(0, jitter)) * 1e3 for _ in range(n)]
    for i in range(spikes):
        v[i * 7] *= 4
    return v


def cell(ctx, n, kind, base, ou, od, aa=False):
    arms = {}
    if aa:
        arms["B_a"] = {"tokens_us": tokens(base, 192)}
        arms["B_b"] = {"tokens_us": tokens(base, 192)}
    else:
        arms["B"] = {"tokens_us": tokens(base, 384)}
        arms["U"] = {"tokens_us": tokens(base + ou, 384)}
        arms["D"] = {"tokens_us": tokens(base + od, 384)}
    return {"ctx": ctx, "n": n, "gap_kind": kind, "arms": arms, "census_U": {}, "census_D": {}}


def proc(mode, ou, od, base128=21.49, base2048=23.89, p=1):
    cells = []
    for ctx, base in ((128, base128), (2048, base2048)):
        for n in (1, 64, 1024):
            for kind in ("served", "zero"):
                o_u = ou if n == 1024 else (0.0 if n == 1 else ou / 16)
                o_d = od if n == 1024 else (0.0 if n == 1 else od / 16)
                cells.append(cell(ctx, n, kind, base if n == 1024 else 0.2, o_u, o_d, aa=(mode == "aa")))
    return {"mode": mode, "proc": p, "cells": cells, "no_d": False}


def run(name, ou, od):
    aa = [proc("aa", 0, 0, p=i) for i in (1, 2)]
    tm = [proc("time", ou + 0.01 * i, od + 0.01 * i, p=i + 1) for i in range(4)]
    fa = [f"{d}/{name}-aa{i}.json" for i in (1, 2)]
    ft = [f"{d}/{name}-t{i}.json" for i in (1, 2, 3, 4)]
    for f, j in zip(fa + ft, aa + tm):
        json.dump(j, open(f, "w"))
    out = f"{d}/{name}-gate.json"
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "analyze.py"), "--aa", *fa, "--time", *ft,
                        "--out", out], capture_output=True, text=True)
    g = json.load(open(out))
    return g, r


# U saves 0.6 ms (ADVANCE), D saves 0.9
g, _ = run("adv", -0.6, -0.9)
assert g["outcome_served_gap_PRIMARY"]["outcome"].startswith("ADVANCE"), g["outcome_served_gap_PRIMARY"]["outcome"]
o = g["ctx"]["128"]["O_lo_hi_ms"]["served"]["U"]["median"]
assert abs(o["lo"] + 0.6) < 0.05 and abs(o["hi"] + 0.57) < 0.05, o
# U saves nothing, D saves 0.6 -> COMMISSION
g, _ = run("com", 0.0, -0.6)
assert g["outcome_served_gap_PRIMARY"]["outcome"].startswith("COMMISSION"), g["outcome_served_gap_PRIMARY"]["outcome"]
# D saves 0.05 -> KILL
g, _ = run("kill", 0.0, -0.05)
assert g["outcome_served_gap_PRIMARY"]["outcome"] == "KILL Halo", g["outcome_served_gap_PRIMARY"]["outcome"]
# D saves 0.3 (between -T and -2T on both) -> PARK
g, _ = run("park", 0.0, -0.3)
assert g["outcome_served_gap_PRIMARY"]["outcome"] == "PARK", g["outcome_served_gap_PRIMARY"]["outcome"]
print("analyze.py selftest PASS")
