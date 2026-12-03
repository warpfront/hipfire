### Inkling-2-Mini MQ5 symmetric+AWQ slow rungs (D5)

- **Added (experimental, no card): the MQ5 symmetric+AWQ `base`
  rung for Inkling-2-Mini (arch 24).** `--tier base
  --mq5v2-symmetric --format mq5v2` builds the `qt48-padded-awq-v1` body:
  dense/attn + routed experts as qt48 symmetric + AWQ (168 B container,
  mid-16 grid, unit sidecars), routers F16, embed and unembed qt48 symmetric
  (`embed+lm_head`). There is no `xt` rung at qt48: the keeper rule (head =
  max(body, 44)) refuses the below-width-head shape at write time, so only
  `base` mints. Stamped `hipfire_product_tier=base`,
  `hipfire_base_format=mq5v2`, `mq5v2.symmetric=1`; the loader cert enforces
  the per-rung census (168 B groups, `-16*d` headers, down tail 1.0).
  `--tier pro` with the flag is refused (waits on the MoE `pro` decision,
  #1251). `--tier xt` with the flag encodes but is refused at the census
  gate (below-width head); the on-disk `mq5-xt` file is not a rung and
  nothing builds, measures, or admits it.
- **F16-control execution only (ruling 2).** A qt48 load resolves every
  activation route to F16/F16 by capability; the blocked prefill runs the
  rungs ladder with weight-only dense GEMV/GEMM (existing qt48 kernels) and
  per-slot expert GEMVs over the packed buffers (host-driven, no new
  kernels). Any quantized route pinned on top (A8/A4/FP8) is refused by name
  in `prefill_impl`, never silently downgraded. The scalar decode runs the
  same slow expert loop; the embed takes the host `row_f32` fallback (no
  qt48 device row kernel).
- **Deferred (named, not silent): the fast grouped GEMM/GEMV core for 168 B
  groups is a required follow-up, not this rung.** `admit_row` refuses qt48
  loads for retained/graph serve with the deferral reason, so D5 serves
  eager only. Ladder position: the fast core promotes the rung; D6 (MQ3
  symmetric) and the D2 pro decision build on it.
