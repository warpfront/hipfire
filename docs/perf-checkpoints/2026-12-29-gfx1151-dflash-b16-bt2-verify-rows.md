# gfx1151 DFlash block-16 verify: BT2 projection tiles for 17..=32-row chunks (HIPF-1670)

**2026-12-29 · Lifecycle: historical · Disposition: measured candidate — BT2 A/B evidence for the 17..=32-row admission; measurement is not admission.**

A speculative-verify chunk of 17..=32 rows on exact gfx1151 falls between the
X-LDS route (<=16 rows) and the production weight-reuse BT rows (>=96), so
every 16-row batch tile re-reads the weights. The HIPF-1670 BT2 tiles take one
weight pass over two 16-row tiles at those rows. This record holds the A/B
evidence: kernel-level bit-equality plus a served block-16 conc gate, and the
per-component trunk breakdown that scopes the remaining k=4 gap.

## Scope

- Exact gfx1151 only (Strix Halo, HIP 7.2, one device). MQ4V2 (qt44) prefill
  projections: qkvza, qkv, gate_up, residual. Row window 17..=32; 33..=95 keep
  the base one-tile route, >=96 keeps the production table. Capture/replay
  keep the historical base launch contract (they bypass the policy).
- Served gate: DFlash block-16 multi-lane verify (`HIPFIRE_DFLASH_BLOCK=16`,
  `HIPFIRE_DFLASH_LOOKUP=0`), engine-batch vs legacy-noslots arms.

## Fixture and method

- Model `pin:model/qwen3.8-27b.mq4-xts`, draft
  `pin:draft/qwen38-27b-dflash-mq4.hfq` (fixture sha256 recorded in the conc
  JSON: `3e38ccbae3776470eb5a89344d300e9279d6b9ab6c31fd40ca1758c4f7c6f8ae`).
- Bins (both arms same build, flag differs only):
  `_bins/7fdf35494` — daemon MD5 `151bcbcdf708629fe64a2b19f5fa76fd`,
  hipfire MD5 `3c08bd2ca808e3c3fcbb7a43ddf05c36`; source beta `be76865b82` +
  `32810ea2ba` (CB_PHASES=2 diagnostic) + `7fdf35494` (BT2 tiles, flag-gated).
  Breakdown run: `_bins/32810ea2b` — daemon MD5
  `d7833631a4e6fef5924001f0e3b83774`.
- Conc protocol: `engine_loop_ab.py --conc-only`, route
  `qwen38-27b-dflash-b16-plain.json` / `...-b16-bt2.json` (the latter sets
  `HIPFIRE_MQ4V2_GFX1151_BT2=1`), k=1,2,4, stateless, 16 prompts,
  `--max-tokens 128 --max-seq 8192 --spec dflash`, runs 3 per cell.
  Prompt stream byte-identical across arms after request-id normalization
  (normalized stream MD5 `63203f9e5e0768745982339f09545874`); the raw wire
  `.in` files differ only in the configure line (flag propagation) and
  request ids. KV cache mode as configured: `memory.kv_cache=auto` (the
  Q8 configuration qualified on this route in HIPF-1781).
- Caveats: one 3-run sample per cell; host loadavg differed between the base
  (0.39/2.27/14.66) and BT2 (2.29/2.51/5.72) runs and gfxclk varied
  (935–1839 MHz). Run-to-run spread on this route was previously ~10%
  (legacy 37.4–42.2 tok/s); the k=2 delta below is far above that, and a
  default-on confirmation run is queued separately.

## Served results (engine-batch arm, out tok/s)

| cell | base (flag off) | BT2 (flag on) | legacy-noslots |
|---|---|---|---|
| k=1 | 41.09 | 41.13 | 42.13–42.15 |
| k=2 | 33.10 | **43.64** | 42.14 (serialized) |
| k=4 | 33.36 | 33.97 | 42.01–42.16 (serialized) |

- k=2: +31.8% vs base, above engine k=1 and above legacy — the route's k=2
  target cell passes (`target: {stateless/2: true}`; TTFT p50/p99 also within
  tolerance). k=1 unchanged (16-row chunks never enter the window). k=4
  ~neutral (+1.8%, within noise): chunks pack [48,16], neither enters the
  17..=32 window; the k=4 target cell still fails.
- Correctness on all runs: tau exact at every k (engine_mean == ref_mean =
  3.7633), g_spec pass, zero drift, zero miscounts. The earlier
  `tokens != ref` drift does not reproduce with explicit block 16 (it came
  from `dflash_block=auto` resolving to 8).

## Kernel-level evidence (parity harness, same bins)

`test_mq4v2_bt2_verify_rows_gfx1151`: all four families bit-equal
base-vs-bt2 at N={17,32,48,63} (small + realistic-27B shapes) and
singleton-equal on rows 0..16 — PASS. Realistic-27B wall-clock (ms,
min-of-3 after 2 warmups), base → bt2: qkvza N=17 0.56→0.42, N=32
0.62→0.44; qkv 0.21→0.18 / 0.27→0.20; gate_up 1.50→0.87 / 1.55→0.93;
residual 0.45→0.33 / 0.49→0.35. At N=48/63 (outside the window) BT2 is
neutral-to-slightly-worse (e.g. qkvza 0.98→1.10, gate_up 2.46→2.40).

## Trunk breakdown (HIPFIRE_CB_PHASES=2, per verify call, steady state)

save 2.2 ms · la_proj_in 29.5 ms · la_gdn 9.7 ms · **la_out 111.5 ms** ·
fa 47.0 ms · logits 0.03 ms (~200 ms total). la_out (output proj + FFN +
capture) dominates at ~56%, fa ~23%, la_proj_in ~15%, la_gdn ~5% — the
remaining k=4 gap lives in la_out/fa on 48-row chunks, where BT2 is neutral;
lane-batched GDN is not supported as the next lever by these numbers.

Evidence: HIPF-1670 issue comments (2026-12-29) with the conc JSONs, harness
log, and `[trunk-phases]` lines; workdir `validate/out-bt2/`,
`validate/out-b16-base/`, `validate/out-b16-bt2/`, `validate/out-b16/`.
