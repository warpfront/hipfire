# Maple engine lanes: few-row MQ2G256LloydU GEMV + routed-only batched decode MoE (HIPF-1297)

**2026-12-30 · Lifecycle: historical · Disposition: measured candidate, not a product baseline.**

The Maple engine-lane forward (`forward_lane_rows`) now batches every projection and the
routed decode MoE over all rows of a lane epoch (2..=8 rows), so each weight is read once
per lane epoch instead of once per row. This checkpoint records the bitwise parity proof
and the lane-step A/B bench on halo gfx1151.

## Fixture and method

- halo gfx1151 (device index 1, 130.4 GB VRAM, HIP 7.2), one device, via
  `halo-gpu-run --issue HIPF-1297 --device gfx1151` (FIFO lock; both arms in one hold).
- Fixture `~/.hipfire/models/maple-preview.mq2lloydu`, SHA-256
  `7fb52fe72c1a0a4455d0fe3a8109b0df66fa53782f41d8b257140d3e966645db` (the HIPF-1297 issue
  fixture; a preview model, not a pinned production model — numbers are not transferable
  to other models or cards).
- Source commit `8389442dcb` (branch `agent/hephaestus/5bc1e2b7e32a`, base
  `origin/beta` `57f499c853`); example binaries rebuilt from that exact source before the
  run. GPU log: task workdir `hipf-1297-gpu-log.txt` (written 2026-12-30T01:16Z; 02:16
  local CET); excerpts
  committed as `receipts/selectors/evidence/maple_lane_max_rows.txt`.
- Parity: `maple_lane_parity` compares the full lane step (logits + KV bytes + a cold
  prefill over stale KV) against the one-row reference route, per row. Three arms:
  batched trunk q8 KV rows 2..=8, batched trunk bf16 KV rows 2..4, per-row trunk
  (`HIPFIRE_MAPLE_LANE_BATCHED=0`) q8 rows 2..4 — plus a `--control` run that additionally
  poisons the committed KV rows of lane set A and must fail.
- Bench: `maple_lane_bench` times the full `forward_lane_rows` lane step **including the
  shared head** (24 timed steps after 4 warmups, median ms per lane step, default-stream
  synchronize after each call), each row count prefilled with distinct pseudo-random
  prompts (7 + 5r tokens). Two fresh processes under the same lock hold: batched trunk
  (default) and per-row trunk (`HIPFIRE_MAPLE_LANE_BATCHED=0`).

## Correctness result

All three parity arms print `PASS: bitwise`: 0 logit words differ and 0 KV bytes differ at
every row count (batched q8 rows 2..=8: 2,430,976..9,723,904 logit words per row count;
bf16 rows 2..4; per-row q8 rows 2..4; cold prefill 1,367,424 words, 0 differ in every arm).
The control run differs on all 1,215,488 logit words (689,605 KV bytes) and exits 1 —
the parity check has teeth. The batched trunk is therefore row-exact against both the
one-row reference and the per-row trunk; no state drift.

## Lane-step bench (median ms per lane step, full forward_lane_rows incl. shared head)

| rows | batched trunk | per-row trunk (env=0) | issue table: per-row trunk+head | issue table: per-row attn+batched MoE+head |
|---|---|---|---|---|
| 2 | **6.68** | 7.87 | 9.59 | 10.47 |
| 3 | **9.07** | 10.79 | 13.62 | 12.36 |
| 4 | **10.26** | 14.46 | 17.64 | 14.16 |
| 5 | **12.13** | 16.73 | — | — |
| 6 | **13.78** | 19.78 | — | — |
| 7 | **15.62** | 22.91 | — | — |
| 8 | **17.72** | 26.60 | — | — |

Singleton (1 row) reference from the issue: 5.54 ms. The two issue-table columns were
measured in a different setup and are **not a valid comparison** (HIPF-2156 N4); they are
kept here only as the historical record of the HIPF-1297 acceptance bar, which this run
met as measured (6.68 < 9.59 and < 10.47; 9.07 < 13.62 and < 12.36; 10.26 < 17.64 and
< 14.16). The valid comparison is the same-session A/B — the same-log per-row trunk
column above, and the re-measured A/B on the reviewed head below. The single-session
speedups vs the same-log per-row trunk (1.18x at 2 rows, 1.19x at 3, 1.41x at 4, growing
to 1.50x at 8 rows) are **indicative only, not a gate** (HIPF-2156 N7).

## Same-session A/B on the reviewed head (HIPF-2144 head hold, 2026-12-30 10:39-10:47Z)

Re-measured by the HIPF-2144 review on the reviewed head `00fbcdcfac` (halo gfx1151, one
lock hold, both arms interleaved A B / B A / A B / B A, `maple_lane_bench --rows 2..8
--steps 24 --warmup 4 --kv q8`). Medians of the four pairs per arm, ms per lane step:

| rows | batched (A) median | per-row (B) median | B/A median ratio | pair ratios (B/A) |
|---|---|---|---|---|
| 2 | 8.18 | 8.72 | 1.07x | 1.09 1.13 1.28 0.93 |
| 3 | 10.50 | 12.04 | 1.15x | 1.17 1.26 1.41 1.04 |
| 4 | 13.35 | 15.05 | 1.13x | 1.19 1.25 1.45 1.03 |
| 5 | 15.52 | 18.96 | 1.22x | 1.20 1.39 1.45 1.22 |
| 6 | 16.38 | 21.89 | 1.34x | 1.03 1.39 1.71 1.41 |
| 7 | 17.27 | 24.91 | 1.44x | 1.15 1.45 2.22 1.44 |
| 8 | 18.05 | 31.59 | 1.75x | 1.12 1.73 2.12 1.78 |

Direction holds (batched faster in 27 of 28 pair-cells; the one exception is a 2-row
pair at 0.93), but the pair spread reaches 30% for the same arm, so **no single number
here is a gate** — quote the direction and the spread, not one speedup (HIPF-2156 N7).
Evidence: the HIPF-2144 review issue's Pele EVIDENCE.md.

## Caveats

- Preview fixture, stateless micro-bench of the lane step (not a served end-to-end
  measurement); per `docs/methodology/lessons-0.4.5.md` an isolated lane-step win is not
  by itself a served win. Prompts are the parity example's embedded pseudo-random prompts
  (deterministic, distinct per row), not committed prompt files.
- Both arms ran in one lock hold back-to-back; host load was not independently recorded.
- Only gfx1151 is measured. The batched trunk is gated to gfx1151 in
  `lane_batched_admitted` (HIPF-2156 N6); other gfx11/gfx12 cards keep the per-row
  trunk until they are measured.
- The per-row trunk arm is this branch's own fallback path (bitwise-identical to beta's
  per-row route by the parity arm), so the A/B isolates the batched trunk only.
