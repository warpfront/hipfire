# gfx1151 DFlash block-16 verify: 32-row chunk cap on BT2-admitted targets (HIPF-1670)

**2026-12-30 · Lifecycle: historical · Disposition: measured candidate — served A/B evidence for capping verify chunk row sums at the BT2 window end (32 rows); measurement is not admission.**

On a BT2-admitted target (all-MQ4G256V2 projections, exact gfx1151, 4-bit,
policy on) a verify chunk of 33..=63 rows costs ceil(n/16) weight passes while
chunks of <=32 rows cost ceil(n/32) via the BT2 tiles. First-fit packing at the
63-row cap leaves k=3 at [48] and k=4 at [48,16] — no chunk inside the 17..=32
BT2 window. Capping each chunk's row SUM at the window end (32) repacks k=3 to
[32,16] and k=4 to [32,32]. The lane bound keeps the full pack cap (a lane over
32 rows gets its own chunk); block admission, scratch sizing, other targets and
the wide 64..=128 route are untouched.

## Scope

- Exact gfx1151 only, via the shared `rdna_compute::gemm::mq4v2_bt2_window`
  predicate (same condition as the BT2 route in `gemm.rs`; `HIPFIRE_MQ4V2_GFX1151_BT2=0`
  opt-out keeps the 63 cap). Commit `a6de84cb6d` on top of the BT2 default-on
  admission `08f28a6da5`.
- Served gate: DFlash block-16 multi-lane verify (`HIPFIRE_DFLASH_BLOCK=16`,
  `HIPFIRE_DFLASH_LOOKUP=0`), engine-batch vs legacy-noslots arms, route
  `qwen38-27b-dflash-b16-k1234.json` (k=1,2,3,4, stateless, 16 prompts,
  `--max-tokens 128 --max-seq 8192 --spec dflash`, runs 3 per cell, no
  CB_PHASES).

## Fixture and method

- Model `~/.hipfire/models/qwen3.8-27b.mq4-xts`, draft
  `~/.hipfire/models/qwen38-27b-dflash-mq4.hfq` (fixture sha256 in the conc
  JSON: `3e38ccbae3776470eb5a89344d300e9279d6b9ab6c31fd40ca1758c4f7c6f8ae`).
- Control bins `_bins/08f28a6da5` (BT2 default-on, first-fit 63-cap; daemon
  MD5 `c037ad026769d5634a6753164b95be1e`) vs candidate bins `_bins/a6de84cb6d`
  (32-row chunk cap; daemon MD5 `40bc0fb6226d5846c248993808a31f8d`, hipfire
  MD5 `08401eebd93ae5b8c1974e808f41b49f`), one halo gfx1151 lock hold per
  session, control first.
- Session history (host load from other tenants made this measurement hard):
  session 1 (04:28–05:24Z) control clean, candidate invalidated by a load
  spike to 61; session 2 (07:34–08:37Z) control confounded (loadavg 15→25),
  candidate's legacy arm ran degraded (loadavg 25 at start) while its engine
  arm ran after the load decayed (loadavg 4.3 at end). All confounded outputs
  archived under `validate/archive-cap32-session*/`.

## Served results (engine-batch arm, out tok/s)

Clean control (session 1, loadavg 6.6→1.9) vs candidate (session 2 engine arm):

| cell | control (first-fit 63-cap) | candidate (32-row cap) | legacy-noslots (fast baseline) |
|---|---|---|---|
| k=1 | 41.24 | 41.01 | 42.22 |
| k=2 | 43.80 (target true) | 43.39 | 42.23 |
| k=3 | 33.78 | **42.83** | 42.25 |
| k=4 | 34.06 | **43.40** | 42.23 |

- Canary validation of the candidate's engine arm: k=1 and k=2 pack
  identically under both commits ([16] and [32] — the cap cannot affect
  them), and their candidate cells match the clean control within ~1%
  (41.01 vs 41.24, 43.39 vs 43.80), so the engine arm ran under conditions
  equivalent to the clean session — not inflated by the mid-run load decay.
- Attributable deltas: k=3 +26.8% (33.78 → 42.83, [48] → [32,16]), k=4
  +27.4% (34.06 → 43.40, [48,16] → [32,32]). Every k>1 cell clears the fast
  legacy baseline (~42.2, stable across clean sessions) in absolute terms.
- TTFT p50: k=2 306.6 → 311.7 ms, k=3 391.0 → 395.4 ms, k=4 598.5 → 493.7 ms.
- Correctness on the candidate run: tau exact at every k (engine_mean ==
  ref_mean = 3.7633), g_spec pass, zero drift, greedy exact (`ok: true`,
  `fails: []`).
- Caveat: the candidate session's in-run legacy arm was degraded at k=1–3
  (33.59/33.64/36.07; k=4 recovered to 41.65) because the load spike decayed
  mid-run, so the in-run target margins at k=2/k=3 overstate the win; the
  verdict above rests on the canary-validated absolute comparison against the
  fast legacy baseline. An unimpeachable same-session control+candidate pair
  in a quiet window remains desirable but was not obtainable under the
  sustained host load.
- Intermediate data point (superseded): balanced whole-lane packing
  (commit `2e6eea891e`, dropped per direction) reached k=4 38.35 in a clean
  load-matched session — the cap goes further because it also splits the
  single 48-row k=3 chunk and the 48-row k=4 chunk.

Evidence: HIPF-1670 issue comments (2026-12-30) with the conc JSONs; workdir
`validate/out-cap32-control/` (clean session-1 control, archived in
`validate/archive-cap32-session1-confounded/`), `validate/out-cap32-candidate/`
(archived in `validate/archive-cap32-session2-candidate/`), launch log
`validate/cap32-conc-launch.log`.
