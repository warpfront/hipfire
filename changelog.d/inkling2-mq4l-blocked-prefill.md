### New: Inkling-2-Mini MQ4L-experts blocked prefill (weight Lever 2, gfx1100)

- **Added: grouped/blocked prefill route for qt52 experts on exact gfx1100 (uncommitted supervisor review).** A host `certify_mq4l` census (dense qt44, all experts qt52 with valid codebooks, F16 routers — no symmetry read anywhere) admits the file; the load attaches all-ones F32
sidecars to the dense projections (dividing by 1.0 is bitwise a no-op, so the
asymmetric uniform dense runs the exact XTS producers and GEMMs) and then runs
the blocked prefill at the F16 control with Lloyd grouped expert GEMMs. The new F32-datapath grouped core (`gemm_mq4g256v2l_moe_grouped_f32`, one per-launch centered codebook, the scalar loop's `experts[0]`-LUT convention) transcribes the uniform grouped kernel's gather/tiling/output contract with LUT decode over an LDS-staged dequantized tile. Requested A8/A4/FP8 expert tiers fail closed (F16 only — no quantized Lloyd core exists); every other file, card, or KV codec keeps the scalar loop, and Q4/fwht4/F16 paths are byte-identical. New `ink_pf_rotate_lloyd_slots` producer (the AWQ producer minus the divide, bitwise the scalar `rotate_x_mq` rows; the row-exact arm, whose indexed gate_up reads `x` per token, rotates the rows once with `rotate_x_mq_batched` instead). **HW gates (gfx1100, `dense=f16,experts=f16`):** `mq4l_grouped_parity` PASS; `blocked_prefill_mq4l_oracle_rungs` row-exact bitwise PASS at the 1024 and 2048 rungs; the gated blocked arms land at pooled mean KL 1.12-1.21e-3 against a 1.08e-3 bar (pooled max KL passes with 13% margin, all three rungs agree to 3.8e-5, argmax 2589-2591/2600). **Perf: the seat gate is not held** — 29-35 production `prefill_tok_s` on `ttft_511` against ≥500, 35-38 oracle rows/s against 717-897 for the base XTS file at the same routes, the whole gap in the F32 SIMT grouped core (~0.2 TFLOP/s). Owed before promotion: `mq4l_grouped_parity` (grouped-vs-scalar ≤1e-4) + `blocked_prefill_mq4l_oracle_rungs` (row-exact bitwise + blocked 512/1024/2048 envelope) + serve smoke + ABBA ≥500 tok/s hold with no XTS regression + the Lever-1 KLD pin rows re-scored on the blocked route. Known tension for HW to rule on: the F32 datapath the 1e-4 bar mandates is compute-bound where the seat gate wants quantized experts — if the ≥500 tok/s hold misses, the named follow-up is an A8 Lloyd core with relaxed (envelope) bars, not a reopening of this lever. Lever 3 (MQ6-experts wiring: quantizer arm, padded-K confirm, call-site dispatch, corpus KLD) stays parked behind Lever 1's landing.

**Update (C1 small-block dispatch, supervisor-ruled 2026-11-30):** blocks below
256 rows (8·rows < 128 experts × block 16) run the indexed chain instead of the
grouped core — the grouped padding waste (241x at one row) made served decode
2.4 tok/s; served decode now runs indexed at 35-36 tok/s and short-prompt
prefill at 149 tok/s (ctx 46, was 12.4). The indexed arm is arithmetically exact
(bitwise anchors hold in 3 regimes), but under blocked co-runners chaotic
routing amplification reaches pooled max KL 1.31e-2 / mean 1.63e-3 at block 64
(rows 301/1325/2349, visit-47-heavy) against the relative envelope the grouped
arms meet — ruled envelope-class chaos (same family as the accepted
decode-2-DIFF), pinned as its own rung (`blocked_prefill_mq4l_small_block`,
bars 1.4e-2/1.7e-3). Receipt: `docs/plans/local/inkling2-mq4l-c1-2026-11-30.md`.
