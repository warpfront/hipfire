#!/usr/bin/env python3
"""Halo slice-0a analysis (halo-pm/STATUS.md, "Halo slice 0a", pre-registered 2026-12-01).

usage: analyze.py --aa aa1.json aa2.json --time time1.json ... time4.json
                  [--served128 21.4875] [--served2048 23.892] [--T128 x --T2048 y] [--C128 0 --C2048 0]
                  [--out gate.json]

Per process and per cell (ctx, depth N, serve-gap kind) the token series of every arm give median / mean / p90 /
p99 and the count of tokens over 3x the arm's own p50. O_U = U - B and O_D = D - B are WITHIN-PROCESS
differences of those statistics (microseconds in the files, milliseconds here).

Gate cells (primary): full depth, serve gap measured on the host from the served incumbent. The gap-0 cells are
the sensitivity and are evaluated the same way and printed separately. Nothing here changes the registered rules:

  T      = max(0.01 * served incumbent median, A/A band), A/A band = |median(B of A/A proc 1) - median(B of A/A proc 2)|
  window = B full-depth wall within +-2% of the served median at each ctx, else VOID (fixture-caused)
  KILL   iff O_D,lo + C >= -T at either ctx on median or mean (D not run: O_U,lo + C)
  ADV    (strict) iff O_U,hi + C < -2T at BOTH ctx on median, mean AND p90
  COMMISSION iff U fails ADV and O_D,hi + C < -2T at both ctx on median, mean and p90
  else PARK.   lo = best (most negative) process, hi = worst (most positive) process.
  N=1: U ~= D (no internal edge). The registered text gives no number for 'significant'; this script flags
  |U - D| at N=1 above T/2 (median or mean) and prints the raw values for the shepherd.
"""
import argparse, json, statistics, sys


def q(v, p):
    s = sorted(v)
    return s[int(round((len(s) - 1) * p))]


def stat(tokens_us):
    if not tokens_us:
        return None
    p50 = q(tokens_us, 0.5)
    return {"n": len(tokens_us), "median": p50 / 1e3, "mean": statistics.fmean(tokens_us) / 1e3,
            "p90": q(tokens_us, 0.9) / 1e3, "p99": q(tokens_us, 0.99) / 1e3,
            "max": max(tokens_us) / 1e3, "min": min(tokens_us) / 1e3,
            "over_3x_p50": sum(1 for x in tokens_us if x > 3 * p50),
            "spread_p90_p10": (q(tokens_us, 0.9) - q(tokens_us, 0.1)) / 1e3}


def arm_tokens(cell, arm):
    arms = cell["arms"]
    if arm == "B" and "B" not in arms:       # A/A: pool both labels
        return arms.get("B_a", {}).get("tokens_us", []) + arms.get("B_b", {}).get("tokens_us", [])
    a = arms.get(arm)
    return a["tokens_us"] if a else []


def load(path):
    return json.load(open(path))


def cells_of(proc):
    out = {}
    for c in proc["cells"]:
        out[(c["ctx"], c["n"], c["gap_kind"])] = c
    return out


def full_n(proc, ctx):
    return max(c["n"] for c in proc["cells"] if c["ctx"] == ctx)


def diffs(proc, ctx, n, kind, arm):
    c = cells_of(proc).get((ctx, n, kind))
    if c is None:
        return None
    b, a = stat(arm_tokens(c, "B")), stat(arm_tokens(c, arm))
    if not b or not a:
        return None
    return {k: a[k] - b[k] for k in ("median", "mean", "p90", "p99")} | {
        "arm_over_3x_p50": a["over_3x_p50"], "B_over_3x_p50": b["over_3x_p50"],
        "arm_spread": a["spread_p90_p10"], "B_spread": b["spread_p90_p10"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aa", nargs="+", required=True)
    ap.add_argument("--time", nargs="+", required=True)
    ap.add_argument("--served128", type=float, default=21.4875)
    ap.add_argument("--served2048", type=float, default=23.892)
    ap.add_argument("--T128", type=float)
    ap.add_argument("--T2048", type=float)
    ap.add_argument("--C128", type=float, default=0.0)
    ap.add_argument("--C2048", type=float, default=0.0)
    ap.add_argument("--out", default="gate.json")
    a = ap.parse_args()
    served = {128: a.served128, 2048: a.served2048}
    C = {128: a.C128, 2048: a.C2048}
    aas = [load(p) for p in a.aa]
    procs = [load(p) for p in a.time]
    res = {"served_ms": served, "C_ms": C, "aa_files": a.aa, "time_files": a.time, "ctx": {}}
    if len(aas) != 2 or len(procs) != 4:
        res["process_count_violation"] = f"{len(aas)} A/A and {len(procs)} candidate processes (registered: exactly 2 and 4)"
    d_run = all(not p.get("no_d") for p in procs)
    res["d_run"] = d_run
    verdict_inputs = {}
    void = []
    for ctx in (128, 2048):
        r = {}
        # A/A band and T
        bm = []
        for p in aas:
            n = full_n(p, ctx)
            c = cells_of(p)[(ctx, n, "served")]
            bm.append(stat(arm_tokens(c, "B")))
        band = abs(bm[0]["median"] - bm[1]["median"]) if len(bm) == 2 else None
        T_ref = 0.01 * served[ctx]
        T = a.T128 if ctx == 128 and a.T128 is not None else a.T2048 if ctx == 2048 and a.T2048 is not None else \
            max(T_ref, band or 0.0)
        r["aa_B_median_ms"] = [x["median"] for x in bm]
        r["aa_band_ms"] = band
        r["T_ms"] = T
        r["T_1pct_ms"] = T_ref
        if band is not None and band > 2 * T_ref:
            r["aa_band_over_2x_T_reference"] = True
        # fixture window
        win = (served[ctx] * 0.98, served[ctx] * 1.02)
        wins = []
        for name, p in [(f"aa{i + 1}", p) for i, p in enumerate(aas)] + [(f"time{i + 1}", p) for i, p in enumerate(procs)]:
            n = full_n(p, ctx)
            c = cells_of(p)[(ctx, n, "served")]
            s = stat(arm_tokens(c, "B"))
            wins.append({"proc": name, "B_median_ms": s["median"], "in_window": win[0] <= s["median"] <= win[1]})
        pooled = statistics.median(w["B_median_ms"] for w in wins)
        r["window_ms"] = list(win)
        r["B_full_depth_by_process"] = wins
        r["B_full_depth_median_of_processes_ms"] = pooled
        r["window_ok"] = win[0] <= pooled <= win[1]
        if not r["window_ok"]:
            void.append(f"ctx{ctx}: B full-depth median {pooled:.4f} outside the +-2% window {win[0]:.4f}-{win[1]:.4f} (fixture VOID)")
        # per-process O
        per = {}
        for kind in ("served", "zero"):
            rows = []
            for i, p in enumerate(procs):
                n = full_n(p, ctx)
                row = {"proc": f"time{i + 1}", "n": n}
                row["O_U"] = diffs(p, ctx, n, kind, "U")
                row["O_D"] = diffs(p, ctx, n, kind, "D") if d_run else None
                cell = cells_of(p).get((ctx, n, kind))
                if cell:
                    row["census_U"] = cell.get("census_U")
                    row["census_D"] = cell.get("census_D")
                    row["stats"] = {arm: stat(arm_tokens(cell, arm)) for arm in ("B", "U", "D")}
                rows.append(row)
            per[kind] = rows
        r["per_process"] = per
        # N=1 check
        n1 = []
        for kind in ("served", "zero"):
            for i, p in enumerate(procs):
                cu = cells_of(p).get((ctx, 1, kind))
                if not cu:
                    continue
                u, d = stat(arm_tokens(cu, "U")), stat(arm_tokens(cu, "D"))
                if u and d:
                    dm, dn = u["median"] - d["median"], u["mean"] - d["mean"]
                    n1.append({"proc": f"time{i + 1}", "gap": kind, "U_minus_D_median_ms": dm,
                               "U_minus_D_mean_ms": dn, "flag": abs(dm) > T / 2 or abs(dn) > T / 2})
        r["n1_U_vs_D"] = n1
        r["n1_flagged"] = any(x["flag"] for x in n1)
        if r["n1_flagged"]:
            void.append(f"ctx{ctx}: N=1 U differs from D by more than T/2 (isolation invalid, fixture VOID)")
        # lo / hi
        gates = {}
        for kind in ("served", "zero"):
            g = {}
            for arm in ("U", "D"):
                key = "O_" + arm
                rows = [x[key] for x in per[kind] if x[key]]
                if not rows:
                    continue
                g[arm] = {s: {"lo": min(x[s] for x in rows), "hi": max(x[s] for x in rows)}
                          for s in ("median", "mean", "p90", "p99")}
            gates[kind] = g
        r["O_lo_hi_ms"] = gates
        verdict_inputs[ctx] = {"T": T, "g": gates}
        res["ctx"][ctx] = r

    def outcome(kind):
        v = {}
        arm_kill = "D" if d_run else "U"
        kill_stats = []
        for ctx in (128, 2048):
            T, g = verdict_inputs[ctx]["T"], verdict_inputs[ctx]["g"][kind]
            o = g[arm_kill]
            for s in ("median", "mean"):
                kill_stats.append((ctx, s, o[s]["lo"] + C[ctx], o[s]["lo"] + C[ctx] >= -T))
        v["kill_arm"] = arm_kill
        v["kill_checks"] = [{"ctx": c, "stat": s, "O_lo_plus_C": x, "ge_minus_T": f} for c, s, x, f in kill_stats]
        kill = any(f for *_, f in kill_stats)

        def advances(arm):
            ok = True
            rows = []
            for ctx in (128, 2048):
                T, g = verdict_inputs[ctx]["T"], verdict_inputs[ctx]["g"][kind]
                if arm not in g:
                    return False, rows
                for s in ("median", "mean", "p90"):
                    x = g[arm][s]["hi"] + C[ctx]
                    passed = x < -2 * T
                    ok &= passed
                    rows.append({"ctx": ctx, "stat": s, "O_hi_plus_C": x, "lt_minus_2T": passed,
                                 "headroom_H_ms": -2 * T - g[arm][s]["hi"]})
            return ok, rows
        adv_u, rows_u = advances("U")
        adv_d, rows_d = advances("D") if d_run else (False, [])
        v["advance_strict_U"] = {"pass": adv_u, "checks": rows_u}
        v["advance_D_for_commission"] = {"pass": adv_d, "checks": rows_d}
        if kill:
            v["outcome"] = "KILL Halo"
        elif adv_u:
            v["outcome"] = "ADVANCE on strict (coverage, slice D on strict)"
        elif d_run and adv_d:
            v["outcome"] = "COMMISSION Halo G4 qualification + 0b"
            # expected value printed: U - D at the hi corners
            v["expected_value_U_minus_D_ms"] = {
                str(ctx): {s: verdict_inputs[ctx]["g"][kind]["U"][s]["hi"] - verdict_inputs[ctx]["g"][kind]["D"][s]["hi"]
                           for s in ("median", "mean", "p90")} for ctx in (128, 2048)}
        else:
            v["outcome"] = "PARK"
        return v

    res["outcome_served_gap_PRIMARY"] = outcome("served")
    res["outcome_zero_gap_SENSITIVITY"] = outcome("zero")
    res["void_conditions"] = void
    res["VOID"] = bool(void)
    json.dump(res, open(a.out, "w"), indent=1)
    # printed summary
    for ctx in (128, 2048):
        r = res["ctx"][ctx]
        print(f"ctx{ctx}: T {r['T_ms']:.4f} ms (1% {r['T_1pct_ms']:.4f}, A/A band {r['aa_band_ms']:.4f}); "
              f"B full-depth median {r['B_full_depth_median_of_processes_ms']:.4f} vs window "
              f"{r['window_ms'][0]:.3f}-{r['window_ms'][1]:.3f}: {'ok' if r['window_ok'] else 'OUT'}")
        for kind in ("served", "zero"):
            for arm, g in r["O_lo_hi_ms"][kind].items():
                print(f"  gap {kind:6} O_{arm}  median lo {g['median']['lo']:+.4f} hi {g['median']['hi']:+.4f} | mean lo "
                      f"{g['mean']['lo']:+.4f} hi {g['mean']['hi']:+.4f} | p90 hi {g['p90']['hi']:+.4f} | p99 hi {g['p99']['hi']:+.4f}")
    print("PRIMARY (served gap):", res["outcome_served_gap_PRIMARY"]["outcome"])
    print("SENSITIVITY (gap 0):", res["outcome_zero_gap_SENSITIVITY"]["outcome"])
    if void:
        print("VOID:", *void, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
