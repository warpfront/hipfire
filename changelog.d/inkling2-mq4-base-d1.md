### Inkling-2-Mini MQ4 symmetric base rung (D1)

- **Added (experimental, no card): the MQ4 symmetric+AWQ `base` rung for
  Inkling-2-Mini (arch 24).** `--tier base --mq4v2-symmetric --format mq4v2`
  builds the same `qt44-padded-awq-v1` body as the `xt` rung (symmetric qt44
  dense/experts with unit AWQ sidecars, F16 routers, symmetric unembed) with
  one delta: the embed is encoded symmetric instead of affine. `xt` and `base`
  therefore differ only in the embed container and ride the identical
  loader/prefill/decode fast path — no new kernels, no serve-admission change.
  Stamped `hipfire_product_tier="base"`; the loader cert requires a symmetric
  embed on `base` files. `base` is the matched-tier symmetric control for the
  Lloyd-vs-symmetric KLD gate (tiers plan §6-E): same role map as the
  `mq4l-experts` base-tier file, symmetric+AWQ body in place of affine-dense +
  Lloyd experts.
- **Stubbed: `--tier pro --mq4v2-symmetric` is refused.** The MoE `pro` role
  is a maintainer decision (tiers plan §5.4 draft PR); the quantizer refuses
  instead of guessing.
- **Deferred (named, not silent): Q8 lifts.** The embed stays qt44 because the
  packed embed row path decodes qt44 only; the `base` rung's remaining Q8 step
  waits on an embed row path that supports it.
