### Features: Qwen4 routed-expert GPTQ requant

- **Added: `hipfire-quantize qwen4-gptq3 solve`, a per-layer CPU solver for the
  Qwen4-35B-A3B routed experts.** From one layer's captured p2 Hessians
  (`qwen4_kld hessian`) and the BF16 checkpoint it solves every expert with an
  AWQ fold on the routed hidden, Hessian GPTQ (descending-diagonal order, H2
  damping, 128-column blocks) and up to three scale-refit rounds on the production
  symmetric grid, falls back to symmetric RTN below a per-half token floor, and
  writes one record per expert plus a layer receipt (status, alpha, refit rounds,
  train and held-out quadratic-form objective against RTN). `--workers` solves
  experts in parallel; an interrupted layer resumes. See `docs/QWEN4-GPTQ3.md`.
- **Added: `hipfire-quantize --qwen4-flash-next --qwen4-expert-codes DIR`.** The
  producer packs the routed experts from the solved records (qt44 gate/up, qt53
  down, layout unchanged) with no further rounding, encodes any expert without a
  record with the symmetric RTN encoder and counts it in the summary, and records
  the calibration provenance in the artifact metadata. Records that do not match
  the checkpoint's expert count or shape, or a record that no longer matches its
  receipt hash, are refused. Without the flag the producer is unchanged.
