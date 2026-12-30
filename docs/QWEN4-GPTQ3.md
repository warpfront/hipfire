# Qwen4 routed-expert `gptq3`: solve and apply

Qwen4-35B-A3B (arch 16) routed experts, solved from captured Hessians and packed
into the production layout (gate/up qt44 `MQ4G256V2`, down qt53 `MQ4G128V2`,
symmetric grid `z = f16(-8 s)`). Nothing about the artifact format changes: a
solved expert is the same bytes the producer writes, only the codes and the
per-128 scales are better.

```
qwen4_kld hessian   ->   hipfire-quantize qwen4-gptq3 solve   ->   hipfire-quantize --qwen4-flash-next --qwen4-expert-codes
(p2 Hessians, GPU)       (per layer, CPU, records + receipt)       (packs records, RTN for anything unsolved)
```

## Method

The `gptq3` arm of the Flash-Next requant kill screen, per expert, in the FWHT
basis the encoder rotates into (gate/up FWHT-256 seeds 42/1042, down FWHT-128
seeds 43/1043):

1. **AWQ fold on the routed hidden.** `sd = awq_scales(Σ p² h², alpha)`, folded
   into the up rows (`/ sd`) and the down columns (`* sd`); there is no input-side
   sidecar. `alpha` comes from the grid `0, .1, .15, .2, .25, .3, .35, .4, .45, .55`
   (override with `--alphas`) and is chosen on the **train** Hessian.
2. **Hessian GPTQ** per matrix, f64: symmetric per-128 grid of the rotated
   weights, descending-diagonal permutation, damping `1.0 * mean(diag H)`
   (H2's), 128-column blocks with the lazy trailing update.
3. **Scale refit**, at most three rounds: per group `s = <w, H_b c> / <c, H_b c>`
   over the group's 128x128 diagonal Hessian block for the current codes `c`,
   truncated to f16; a round is kept only if the whole-matrix objective improves.
4. **RTN fallback**: an expert with fewer than `--min-tokens` (128) routed tokens
   on *either* window-parity half (`count_even` / `count_odd` of the capture)
   gets symmetric RTN with no fold. Its record is byte-identical to what the
   production symmetric encoder writes.

### What differs from the kill screen

The screen scored a candidate by running the expert on the routed activation
rows. The capture keeps Hessians, not rows, so every objective is the quadratic
form `tr((Wq - W) H (Wq - W)^T) / n` (`H = Σ p² x xᵀ`, `n` = routed tokens of that
Hessian's windows), the exact p²-weighted squared output error of one matrix with
the other held exact.

* The AWQ `alpha` is the argmin of the **down** quadratic form of the folded
  weights, `H' = D⁻¹ H D⁻¹`. The gate/up side does not depend on alpha: a folded
  up row quantizes exactly like the unfolded row divided by its `sd` (the grid
  candidates scale with the row's `amax`), so the fold changes it only through
  f16 scale truncation. The screen's per-group alpha search (5 groups, +0.34 %
  median objective) is available as `--awq-groups`, off by default.
* The held-out objective is the same form on the odd-window Hessian. Capture the
  train half with `--hess-split even` and the held-out half with `--hess-split odd`
  (same `--n-ctx`, same token stream) and pass the latter as `--test-capture`.
  A `--hess-split all` capture solves fine and has no `test` block.
* The reported `rtn` / `final` objectives are in the unfolded weight domain (up
  rows rescaled back by `sd`), so they compare directly; `ratio = final / rtn`.

## Solve one layer

```bash
hipfire-quantize qwen4-gptq3 solve \
  --layer 24 \
  --model /path/to/Qwen4-35B-A3B \
  --capture /path/to/hess-even \
  --test-capture /path/to/hess-odd \
  --out /path/to/codes \
  --workers 16
```

* `--capture DIR` holds `L{LL}.json` + `L{LL}.p2.hfhs` (the train Hessians);
  `--test-capture DIR` the same for the odd half (optional). With a test capture
  the train capture must be split `even` and the test one `odd`: a window in both
  would leak into the held-out number, so the solver refuses anything else.
* `--model DIR` is the BF16 checkpoint (`model.safetensors.index.json` + shards);
  only the shard(s) holding that layer's two expert tensors are opened.
* `--workers N` threads, one expert at a time each, single-threaded numerics.
* `--experts 0-31,100` solves a subset; the layer receipt is written once every
  expert has a record, so an interrupted or partial run resumes with the same
  command (finished experts are skipped). `--force` re-solves a finished layer.
* Output, shared by all layers of `--out`:

  ```
  DIR/L{LL}/E{EEE}.qxc          expert record (QXC1; format in qwen4_expert_codes.rs)
  DIR/L{LL}/E{EEE}.json         that expert's receipt row
  DIR/L{LL}.receipt.json        written last; marks the layer complete
  ```

The layer receipt records, per expert: `status` (`measured` | `rtn_fallback` with
a `reason`), `alpha` (and per-group alphas with `--awq-groups`), the whole alpha
objective curve, refit rounds accepted per matrix, the four token counts, the
`train` / `test` objectives (`rtn`, `final`, `ratio` for gate_up and down) and
seconds; and in `summary` the pooled train / test ratios. The Hessian capture's
own receipt hash and run block are copied into `capture`.

The capture pipeline is per layer: capture (`qwen4_kld hessian --layers L
--hess-weights p2 --hess-split even|odd`) → solve → delete the Hessians. A solved
layer needs only its records.

## Apply

```bash
hipfire-quantize --qwen4-flash-next \
  --input /path/to/Qwen4-35B-A3B \
  --output qwen4-35b-a3b-gptq3.hfq \
  --qwen4-expert-codes /path/to/codes
```

Routed experts of every layer that has a receipt are packed from the records, with
no further rounding. Any other routed expert (an unsolved layer, an expert a
receipt does not list, the native MTP experts) is encoded here by the symmetric RTN
encoder and counted. The record set must describe the checkpoint exactly: a layer
receipt whose expert count or matrix shape differs from the tensor's, a layer the
checkpoint lacks, or a record whose bytes no longer match its receipt hash is a
hard error, and nothing is published.

The summary line reports expert matrices (one gate/up and one down per expert) from
`measured` records, from solver `rtn_fallback` records, and without a record. The
provenance is stamped into the artifact metadata under
`hipfire_qwen4_expert_calibration` (`calibration: gptq3-v1`, `record_set_sha256`
over every record's hash, record and fallback counts, solved layers). Without
`--qwen4-expert-codes` the producer is unchanged (asymmetric RTN experts).

## Symmetric RTN control (no records)

```bash
hipfire-quantize --qwen4-flash-next --input /path/to/Qwen4-35B-A3B \
  --output qwen4-35b-a3b-rtn-sym.hfq --qwen4-expert-grid symmetric
```

`--qwen4-expert-grid symmetric` writes every routed expert (trunk and native MTP)
with the symmetric RTN encoder and stamps `hipfire_qwen4_expert_calibration` with
`calibration: rtn-sym`. Its expert bytes are exactly the fallback bytes of the
records route. `asymmetric` (the default) is the unchanged production encoder;
`--qwen4-expert-codes` implies `symmetric` and refuses `asymmetric`.

## Mixed-width (`QXC1` v5), `--down-bits`, `--reuse-gate-up`, and RCO layer maps

`hipfire-quantize qwen4-gptq3 solve` supports symmetric 2-bit (`W2G256`/`W2G128`),
3-bit (`W3G256`/`W3G128`), 4-bit (`MQ4G256V2`/`MQ4G128V2`), 5-bit (`W5G256`/`W5G128`,
`z = f16(-16 s)`), and 6-bit (`W6G256`/`W6G128`, `z = f16(-32 s)`) routed experts,
as well as asymmetric `gate_up` vs `down` bit widths via `--bits B_GU --down-bits B_DN`.
Non-MQ4 routed-expert codecs (`W2`/`W3`/`W5`/`W6`) run only on exact `gfx1201` with
**all 40 routed expert layers device-resident in VRAM** (no host-mapped offload), so
16 GB cards refuse W2/W3 35B-A3B files at load time:

* **Record format (`QXC1` v5):** when `gate_up` and `down` have the same bit width, records
  stay `QXC1` v1 (4-bit), v2 (6-bit), or v3 (5-bit). When `down_bits != bits`, records use
  `QXC1` v5 (`RECORD_VERSION_MIXED = 5`) with a 2-byte `[gu_codec_tag, down_codec_tag]` header
  extension (`0 = 4-bit`, `1 = W6`, `2 = W5`).
* **Asymmetric AWQ alpha scoring:** when `down_bits != bits`, alpha selection minimizes the
  combined unfolded gate/up + down objective normalized to each matrix's `alpha = 0` baseline
  (`up_loss / base_up + down_loss / base_down`, not weighted per bit width), and records
  `method.down_bits`, `method.awq`, `method.awq_score`, and both matrix formats in
  `L{LL}.receipt.json`.
* **`--reuse-gate-up DIR`:** reuses `alpha` and solved `gate_up` codes from an existing
  record directory (rebuilding `sd` from the stored `f32` `alpha` and train Hessian) and
  re-solves only `down_proj` at `--down-bits` (recording `0/0` for the unchanged `gate_up`
  objectives and `test: null` in the reuse report). Refuses if `--awq-groups` was set on the
  prior run or current run (per-group `sd` is not stored in `QXC1`), if `--force` is used with
  `--out` pointing to the same directory as `--reuse-gate-up`, if the prior layer receipt's
  `capture.train_receipt_sha256` disagrees with the current `--capture`, or if the prior
  `gate_up` bit width disagrees with `--bits`.
* **RCO layer maps & per-grid code directories:** `hipfire-quantize --qwen4-flash-next`
  accepts `--qwen4-layer-map FILE` (`<layers>: <gate_up> <down> [codes_dir]`),
  `--qwen4-grid-codes <grid>[_gu|_down]=<dir>`, and `--qwen4-expert-down-grid symmetric|w5|w6`.
  Layers omitted from `--qwen4-layer-map` keep the default MQ4 symmetric grid and fall back to
  symmetric RTN unless covered by `--qwen4-expert-codes` or `--qwen4-grid-codes`. An explicitly
  bound per-line `codes_dir` that lacks a receipt for that layer is a hard error.
  Loading layers whose `gate_up` and `down` bit widths differ requires the asymmetric expert
  runtime dispatch in PR #1456 (the `#1449` runtime refuses mismatched pairs at load).
  Provenance in `hipfire_qwen4_expert_calibration` counts each selected record once and hashes
  `(layer, matrix, expert, record_sha256)`.
* **1-pass MoE activation capture (`--hess-weights acts`):** `qwen4_kld hessian` can capture
  per-layer F16 routed hidden inputs, top-k IDs, and router weights (`L{LL}.acts`, magic `Q4AC`,
  plus `L{LL}.json` written last with `files.acts.{file,bytes,sha256}`), using
  `--layers-per-pass 40` to capture all 40 layers in one forward pass. Capture checks up front
  for existing outputs and leftover `.lock` / `.partial` files, acquires an exclusive per-layer
  lock, refuses empty splits, validates routing and finite/F16 values, writes atomically via
  `.partial`, and produces ~0.507 GiB payload per layer (~20.29 GiB payload across all 40
  layers of 35B-A3B for 131,072 tokens, or ~40.6 GiB payload for 262,144 tokens).

## Reproducing the published `qwen4-35b-a3b.mq4-xts`

The published Qwen4-35B-A3B file (`hipfire-models/qwen4-35b-a3b`,
`qwen4-35b-a3b.mq4-xts`, 42,370,588,696 B, sha256
`820bbad2a8641813551a459c351238823bbd58f81f92b85a42a189aaee9a10c6`) is one producer
run over the upstream checkpoint at revision
`c93e56b887…` (`Qwen/Qwen4-35B-A3B`) with the gptq3 record set applied, and the
default manifest: the 35B profile declares its rank-2 trunk attention/GDN
projections at MQ6G256V2 (qt 47), so no `HIPFIRE_QWEN4_TRUNK_TIER` is set.

```bash
hipfire-quantize --qwen4-flash-next --threads 16 \
  --input /path/to/Qwen4-35B-A3B@c93e56b8 \
  --qwen4-expert-codes /path/to/codes \
  --output qwen4-35b-a3b.mq4-xts
```

The summary line reads `20480 expert matrices from records (20090 measured, 390
rtn_fallback), 512 symmetric-RTN fallback without a record` (the 512 are the native
MTP experts), and the artifact metadata stamps `record_set_sha256`
`24ba1050afb9d0d10a5dc5619b20d78abfd39d5a662760b8760d05ad2c0e26f1`. With that record
set the output is byte-identical to the published file.

The record set is the only calibrated input. It was solved layer by layer
(L00-L39) with the commands above:

* capture model: the symmetric RTN control (`--qwen4-expert-grid symmetric`) with
  the eight-bit trunk (`HIPFIRE_QWEN4_TRUNK_TIER=q8`, the tier at capture time),
  produced from the earlier upstream revision `c06f0c19`, whose layers 0-39 are
  identical to `c93e56b8` (the revisions differ only in the MTP head);
* tokens: a 262,144-token `u32` stream of bartowski's `calibration_datav5` text
  (sha256 `06631f5d84c51a0b2b7e0216d3e99e5cb478bea8c94cdb288361e7890b8f533a`);
* capture: `qwen4_kld hessian --n-ctx 512 --hess-weights p2`, `--hess-split even`
  (train) and `--hess-split odd` (held out), two layers per pass;
* solve: `hipfire-quantize qwen4-gptq3 solve --workers 16` with the defaults above.

The Hessians are deleted after each layer's solve. A fresh capture accumulates on the
GPU, so a re-solved record set is a valid gptq3 artifact but is not claimed to match
the published bytes; only the published record set reproduces the published hash.
