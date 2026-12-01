#!/usr/bin/env python3
"""Per-site / per-family kernel durations of the timed eager decode steps of one rocprofv3 trace,
aligned to the FROZEN ledger.
usage: family_trace2.py <bd_kernel_trace.csv> <ledger-frozen-ctxN.jsonl> <steps K> <out.json>
ROCclr blit kernels are dropped, the last K*N rows (N = frozen ledger length) are the K steps.
Reports name_mismatches_vs_frozen (never a non-zero exit for it), the family_trace.py fields, plus
  targets: [{symbol, grid, median_us, launches_per_step}]  grouped by (symbol, ledger grid)
  site_median_us: per ledger position, median over the K steps. Durations in us."""
import collections, csv, json, statistics, sys

trace, ledger, steps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]


def short(n):
    return n.split('(')[0].replace('void ', '').strip()


led = [json.loads(l) for l in open(ledger)]
N = len(led)
rows = sorted(csv.DictReader(open(trace)), key=lambda r: int(r['Start_Timestamp']))
rows = [r for r in rows if 'rocclr' not in r['Kernel_Name']]
res = {"ledger": ledger, "ledger_launches_per_step": N, "steps": steps,
       "rows_total_after_rocclr_filter": len(rows)}
if len(rows) < steps * N:
    res["error"] = "fewer trace rows than steps*launches"
    json.dump(res, open(out, "w"), indent=1)
    sys.exit(1)
tail = rows[len(rows) - steps * N:]
names = [short(r['Kernel_Name']) for r in tail]
res["name_mismatches_vs_frozen"] = sum(1 for i in range(len(names)) if names[i] != short(led[i % N]["k"]))
dur = lambda r: (int(r['End_Timestamp']) - int(r['Start_Timestamp'])) / 1e3
site = [[dur(tail[s * N + k]) for s in range(steps)] for k in range(N)]
res["site_median_us"] = [statistics.median(v) for v in site]
per = collections.defaultdict(list)
per_step = collections.defaultdict(lambda: [0.0] * steps)
grp = collections.defaultdict(list)           # (ledger symbol, grid) -> all durations
grp_sites = collections.defaultdict(set)
for k in range(N):
    sym = short(led[k]["k"])
    key = (sym, tuple(led[k]["g"]))
    grp_sites[key].add(k)
    for s in range(steps):
        d = site[k][s]
        per[sym].append(d)
        per_step[sym][s] += d
        grp[key].append(d)
res["targets"] = [{"symbol": k[0], "grid": list(k[1]), "median_us": statistics.median(v),
                   "launches_per_step": len(grp_sites[k])} for k, v in sorted(grp.items())]
walls = [(int(tail[s * N + N - 1]['End_Timestamp']) - int(tail[s * N]['Start_Timestamp'])) / 1e3 for s in range(steps)]
res["step_span_us_median"] = statistics.median(walls)
res["step_kernel_sum_us_median"] = statistics.median(sum(per_step[k][s] for k in per_step) for s in range(steps))
res["symbols"] = {k: {"launches_per_step": len(v) // steps, "launches_total": len(v),
                      "median_us": statistics.median(v), "min_us": min(v), "max_us": max(v),
                      "sum_us_per_step_median": statistics.median(per_step[k])}
                  for k, v in sorted(per.items())}
json.dump(res, open(out, "w"), indent=1)
print(f'N={N} steps={steps} mismatches_vs_frozen={res["name_mismatches_vs_frozen"]} '
      f'span_med={res["step_span_us_median"]:.1f}us ksum_med={res["step_kernel_sum_us_median"]:.1f}us')
