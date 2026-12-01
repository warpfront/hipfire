### Inkling-2-Mini MQ3 symmetric+AWQ slow rungs (D6)

- **Added (experimental, no card): the MQ3 symmetric+AWQ `xt` and `base`
  rungs for Inkling-2-Mini (arch 24).** `--tier {xt,base}
  --mq3v2-symmetric --format mq3v2` builds the `qt49-padded-awq-v1` body:
  dense/attn + routed experts as qt49 symmetric + AWQ (104 B container,
  mid-4 grid, unit sidecars; the existing encoder is reused, with a new CPU
  codec round-trip test through `weight_backend`), routers F16, embed qt49
  symmetric at every rung. The rung delta is the unembed width: `xt` retains
  the qt44 symmetric RTN (embed-only lift), `base` lifts it to qt49
  (embed+lm_head). Stamped `hipfire_product_tier={xt,base}`,
  `hipfire_base_format=mq3v2`, `mq3v2.symmetric=1`; the loader cert enforces
  the per-rung census (104 B groups, `-4*d` headers, down tail 1.0).
  Keeper rule (D1 slice 1, shared census): no new below-width-head file
  mints — `base` is the only mintable rung going forward; the on-disk
  `mq3-xt` grandfathered artifact still loads and its admitted proofs stand.
  `--tier pro` with the flag is refused (waits on the MoE `pro` decision,
  #1251).
- **F16-control execution only (ruling 2).** A qt49 load resolves every
  activation route to F16/F16 by capability; the blocked prefill runs the
  rungs ladder with weight-only dense GEMV/GEMM (existing qt49 kernels) and
  per-slot expert GEMVs over the packed buffers (host-driven, no new
  kernels). Any quantized route pinned on top (A8/A4/FP8) is refused by name
  in `prefill_impl`, never silently downgraded. The scalar decode runs the
  same slow expert loop; the embed takes the host `row_f32` fallback (no
  qt49 device row kernel). The qt44-only fast paths (gfx11 dense WMMA
  residual, fused one-row projections, `fold_o`) stay gated on qt44, so the
  qt49 body takes the width-selected batched key / generic path by
  construction. `DType::row_bytes` gains the `MQ3G256V2 => grouped(256,
  104)` arm the loader's stride accounting needs.
- **Deferred (named, not silent): the fast grouped GEMM/GEMV core for 104 B
  groups is a required follow-up, not this rung.** `admit_row` refuses qt49
  loads for retained/graph serve with the deferral reason, so D6 serves
  eager only. Ladder position: the fast core promotes the rung; the D2 pro
  decision builds on it.
