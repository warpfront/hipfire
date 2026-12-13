# Qwen4 routed-expert Hessian capture

`qwen4_kld hessian` accumulates, on the GPU and inside the production chunk forward, the
per-expert Hessians a GPTQ-style requantizer of the Qwen4 MoE routed experts solves from.
It replaces dumping every routed activation row to disk (about 123 GiB for 262,144 tokens
at the Flash-Next geometry) with one dense matrix per expert and input.

## What is captured

For every selected MoE layer and every expert `e`, over all tokens routed to `e`:

| matrix | input `x` | K |
|---|---|---|
| `gate_up_proj` | the MoE input row (`scratch.hc_mixed`, RMS-normalized, **before** any FWHT) | `hidden_size` |
| `down_proj` | the raw SwiGLU `silu(gate) * up` of the routed slot (**before** the down FWHT), F32 with the recipe's BF16 round trips | `moe_intermediate_size` |

in two weightings, chosen with `--hess-weights`:

* `unit`: `Σ x xᵀ` (unnormalized).
* `p2`: `Σ p² x xᵀ`, `p` the entry's routing probability (`moe_topk_weights`, after any
  top-k normalization). This is the objective of the Flash-Next requant solver, which
  forms `H = (x·p)ᵀ(x·p) / n_e`, so its `H` is `p2 / count[e]`; its AWQ statistic
  `Σ (p·h)²` is the diagonal of the down `p2` matrix.

Accumulation is F32 on the device (one batched launch per layer and chunk,
`Gpu::calib_hessian_routed_f32`: a tiled `K × K` upper-triangle accumulation for all
experts at once), stored F32. Values are **unnormalized sums**.

The down input comes from the capture model's own forward through a typed observer seam
of the sealed grouped MoE chain (`hipfire_dispatch::pipeline::moe_capture::SwigluTap`):
one extra read-only unscatter of the grouped gate/up rows; the call's own launches are
unchanged. Only the incumbent F32 grouped chain exposes those rows. The tool switches
the symmetric-IU4 MoE route off for its process; a layer whose MoE call still takes a
route that does not materialize them (slab, SiLU-epilogue, BF16 grouped gate/up, exact
few-row chain) fails the run with the route's name instead of skipping rows. The down
input is therefore the capture model's activation, not an independent BF16 reference;
capture from the highest-fidelity artifact available.

## Output

One layer at a time, into `--output DIR` (never overwriting an existing `L{LL}.json`):

* `L{LL}.p2.hfhs`, `L{LL}.unit.hfhs`: **HFHS v1**, the `hipfire-quantize::hessian_io`
  sidecar format: header `"HFHS"`, `u32 version = 1`, `u64 n_records`, `u64 reserved`;
  then per record `u32 name_len`, name, `u32 expert_idx`, `u32 K`, `u32 dtype = 1 (F32)`,
  and `K × K` little-endian F32, row-major, **full symmetric** (the lower triangle is
  mirrored at write time). `2 × experts` records, `gate_up` then `down` per expert, named
  `model.language_model.layers.{L}.mlp.experts.gate_up_proj` / `…down_proj`
  with `expert_idx = e`. Open them with `HessianSidecar::open(path)?.get(name, e)`.
* `L{LL}.json` (written last; its presence marks the layer complete, the `.hfhs` files are
  renamed into place from `*.partial`): schema `hipfire.qwen4.hessian_capture.layer.v1`,
  file sizes and SHA-256, geometry, capture settings, window counts, and per expert
  - `count`: routed tokens of the accumulated windows (divide the matrices by it),
  - `sum_p`, `sum_p2`: sums over the accumulated entries,
  - `count_even`, `count_odd`: routed tokens of even / odd window indices of the windows
    that were run (the solver's "≥ 128 routed tokens per half" admission test of its
    chunk-parity train/test split). With `--hess-split even|odd` the other parity's windows
    are skipped, so its count is 0 here and the sidecar carries `windows_skipped` and
    `parity_counts_complete: false`; take each parity's count from the run that accumulated it,
  - a `run` block with the model and token-file SHA-256 and the engine commit.

### Size per layer: 256 experts, `K = 2048` (gate/up) and `K = 512` (down)

Per variant: `256 × (2048² + 512²) × 4 B = 4,563,402,752 B` of payload. The file adds a
24 B header and `16 + len(name)` per record: 4,563,437,848 B for layers 0–9 and
4,563,438,360 B for layers 10–39 (two-digit layer numbers lengthen the names):
**4.250 GiB per variant per layer**, **8.500 GiB** per layer for `both`. All 40 layers:
about 170 GiB (`p2` or `unit`), 340 GiB (`both`). The device accumulators are the same
payload (`--layers-per-pass` layers at a time) plus a small scratch.

## Running it

```bash
qwen4_kld hessian --model MODEL.hfq --tokens CALIB.u32 --output DIR \
  --layers 4,24,40-44 --n-ctx 512 \
  [--max-chunks N] [--hess-weights p2|unit|both] [--hess-split all|even|odd] \
  [--layers-per-pass 1]
```

* `--tokens`: little-endian `u32` token ids (or `--slice TEXT`, tokenized by the model;
  exactly one of the two). Windows are consecutive `--n-ctx` slices, each prefilled from a
  fresh state; a tail shorter than a window is dropped.
* `--layers`: comma list with inclusive ranges, MoE layers only.
* `--hess-weights`: `p2`, `unit` or `both` (default `both`).
* `--hess-split`: which window parities are accumulated (default `all`).
* `--layers-per-pass`: layers captured per replay of the token stream (default 1).

`qwen4_kld` is an `example` of `hipfire-arch-qwen4` behind the `lab` feature:
`cargo build --release -p hipfire-arch-qwen4 --features lab --example qwen4_kld`.

* Layers are captured `--layers-per-pass` at a time; each pass replays the window stream,
  writes its layers, and frees their accumulators, so a caller can run
  capture → solve → delete per layer (`--layers-per-pass 1`, the default, holds one layer's
  accumulators). The tool refuses a pass whose accumulators do not fit the card's free
  memory; use `--hess-weights p2` to halve them.
* The solver's chunk-parity split: `--hess-split even --n-ctx 512` accumulates the even
  windows (the solver's train half) and does not run the odd ones, so that run's
  `count_odd` is zero and its sidecar says `parity_counts_complete: false` (with
  `windows_skipped`). The two parity counts of a layer come from the even run
  (`count_even`) and the odd run (`count_odd`); run `--hess-split odd` for the held-out half.
* Run it where the model is resident enough to run the chunk-major prefill; the capture
  asserts every selected layer saw exactly `--n-ctx` routed rows per window, which also
  catches a prefill that bypassed the hook (the S1 layer-major route — set the S1 prefill
  selector off — or a non-MoE layer index).
* The capture is eager (no retained replay) and synchronizes the device at every selected
  MoE layer of every chunk, so it is a calibration run, not a speed measurement.
* Two pure skips keep a pass cheap (the captured bytes are unchanged): with
  `--hess-split even|odd` the windows of the other parity are not run at all, and each
  window's forward stops right after the MoE step of the pass's last layer (no later
  layers, no final hyper, no LM head). The cost of a window is therefore proportional to
  the pass's last layer index. The truncation is off with a staged (non-resident) expert set.
