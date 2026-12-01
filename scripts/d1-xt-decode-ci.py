#!/usr/bin/env python3
"""D1 decode A/B scorer: pool per-load medians per arm, report medians and a
seeded bootstrap 95% CI of the (ON - OFF) median difference. Stdlib only.
Usage: d1-xt-decode-ci.py <out-dir>  (reads a*.json / b*.json bench outputs)
"""
import json, random, statistics, sys, glob, os

def samples(path):
    try:
        d = json.load(open(path))
    except Exception as e:
        raise SystemExit(f"EVIDENCE-GAP: cannot parse {path}: {e}")
    s = d.get("samples", {}).get("decode")
    if isinstance(s, dict):
        s = s.get("samples", [])
    vals = [float(x) for x in s]
    if not vals:
        raise SystemExit(f"EVIDENCE-GAP: no decode samples in {path}")
    return vals

def main():
    out = sys.argv[1]
    off_files = sorted(glob.glob(os.path.join(out, "a*.json")))
    on_files = sorted(glob.glob(os.path.join(out, "b*.json")))
    if len(off_files) < 4 or len(on_files) < 4:
        raise SystemExit(f"EVIDENCE-GAP: need 4+4 loads, got {len(off_files)} OFF + {len(on_files)} ON")
    off = [statistics.median(samples(f)) for f in off_files]
    on = [statistics.median(samples(f)) for f in on_files]
    print(f"OFF load medians (tok/s): {[round(x,2) for x in off]}")
    print(f"ON  load medians (tok/s): {[round(x,2) for x in on]}")
    med_off, med_on = statistics.median(off), statistics.median(on)
    print(f"median OFF={med_off:.2f}tok/s ON={med_on:.2f}tok/s ratio={med_on/med_off:.4f}")
    rng = random.Random(1)
    diffs = []
    for _ in range(20000):
        a = statistics.median(rng.choices(on, k=len(on)))
        b = statistics.median(rng.choices(off, k=len(off)))
        diffs.append(a - b)
    diffs.sort()
    lo, hi = diffs[int(0.025*len(diffs))], diffs[int(0.975*len(diffs))]
    print(f"ON-OFF median diff: {med_on-med_off:.2f}tok/s 95% bootstrap CI [{lo:.2f}, {hi:.2f}]")

main()
