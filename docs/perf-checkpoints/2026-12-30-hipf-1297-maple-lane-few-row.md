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
  run. GPU log: task workdir `hipf-1297-gpu-log.txt` (written 2026-12-30T02:16Z); excerpts
  committed as `receipts/selectors/evidence/maple_lane_max_rows.txt`.
- Parity: `maple_lane_parity` compares the full lane step (logits + KV bytes + a cold
  prefill over stale KV) against the one-row reference route, per row. Three arms:
  batched trunk q8 KV rows 2..=8, batched trunk bf16 KV rows 2..4, per-row trunk
  (`HIPFIRE_MAPLE_LANE_BATCHED=0`) q8 rows 2..4 — plus a `--control` run with a deliberately
  corrupted weight that must fail.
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

Singleton (1 row) reference from the issue: 5.54 ms. Acceptance bar (HIPF-1297): the lane
step at 2, 3 and 4 rows faster than the issue table — met against both table rows
(6.68 < 9.59 and < 10.47; 9.07 < 13.62 and < 12.36; 10.26 < 17.64 and < 14.16) and against
the same-log per-row trunk at every row count 2..=8. Speedup vs the same-log per-row
trunk: 1.18x at 2 rows, 1.19x at 3, 1.41x at 4, growing to 1.50x at 8 rows.

## Caveats

- Preview fixture, stateless micro-bench of the lane step (not a served end-to-end
  measurement); per `docs/methodology/lessons-0.4.5.md` an isolated lane-step win is not
  by itself a served win. Prompts are the parity example's embedded pseudo-random prompts
  (deterministic, distinct per row), not committed prompt files.
- Both arms ran in one lock hold back-to-back; host load was not independently recorded.
- The per-row trunk arm is this branch's own fallback path (bitwise-identical to beta's
  per-row route by the parity arm), so the A/B isolates the batched trunk only.
