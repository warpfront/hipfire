#!/usr/bin/env python3
"""Per-symbol kernel durations of the timed eager decode steps of one rocprofv3 trace.
usage: family_trace.py <bd_kernel_trace.csv> <ledger-stock-ctxN.jsonl> <steps K> <out.json>
Rows are ordered by start time, ROCclr blit kernels (H2D/D2D copies) are dropped (as the I0
analyzer), and the last K*N rows (N = launches of one stock step in the ledger) are the K timed
steps. The row names are checked against the ledger order step by step. Durations in us."""
import collections, csv, json, statistics, sys

trace, ledger, steps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]


def short(n):
    return n.split('(')[0].replace('void ', '').strip()


led = [json.loads(l)["k"] for l in open(ledger)]
N = len(led)
rows = sorted(csv.DictReader(open(trace)), key=lambda r: int(r['Start_Timestamp']))
rows = [r for r in rows if 'rocclr' not in r['Kernel_Name']]
res = {"ledger_launches_per_step": N, "steps": steps, "rows_total_after_rocclr_filter": len(rows)}
if len(rows) < steps * N:
    res["error"] = "fewer trace rows than steps*launches"
    json.dump(res, open(out, "w"), indent=1)
    sys.exit(1)
tail = rows[len(rows) - steps * N:]
names = [short(r['Kernel_Name']) for r in tail]
mism = sum(1 for i in range(len(names)) if names[i] != short(led[i % N]))
res["name_mismatches_vs_ledger"] = mism
dur = lambda r: (int(r['End_Timestamp']) - int(r['Start_Timestamp'])) / 1e3
per = collections.defaultdict(list)           # symbol -> all durations
per_step = collections.defaultdict(lambda: [0.0] * steps)
for s in range(steps):
    for k in range(N):
        r = tail[s * N + k]
        d = dur(r)
        per[names[s * N + k]].append(d)
        per_step[names[s * N + k]][s] += d
walls = []
for s in range(steps):
    a, b = tail[s * N], tail[s * N + N - 1]
    walls.append((int(b['End_Timestamp']) - int(a['Start_Timestamp'])) / 1e3)
res["step_span_us_median"] = statistics.median(walls)
res["step_kernel_sum_us_median"] = statistics.median(sum(per_step[k][s] for k in per_step) for s in range(steps))
res["symbols"] = {
    k: {"launches_per_step": len(v) // steps,
        "launches_total": len(v),
        "median_us": statistics.median(v),
        "min_us": min(v), "max_us": max(v),
        "sum_us_per_step_median": statistics.median(per_step[k])}
    for k, v in sorted(per.items())
}
json.dump(res, open(out, "w"), indent=1)
print(f'N={N} steps={steps} mismatches={mism} span_med={res["step_span_us_median"]:.1f}us '
      f'ksum_med={res["step_kernel_sum_us_median"]:.1f}us')
for k, v in sorted(res["symbols"].items(), key=lambda x: -x[1]["sum_us_per_step_median"])[:25]:
    print(f'{v["launches_per_step"]:4} x {v["median_us"]:9.2f}us  sum {v["sum_us_per_step_median"]:9.1f}  {k}')
