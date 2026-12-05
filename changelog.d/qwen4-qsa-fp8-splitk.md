### Changed: Qwen4 QSA decode attention splits the selected list on RDNA4 (fp8 K/V)

- **Changed: decode attention of the Qwen4-35B QSA layers is split across the selected
  list on gfx1201.** One workgroup per query head walked the whole selected list
  (up to 2051 tokens) serially, so decode slowed with context (the attention kernel
  took 14 us per layer at 128 tokens and 125 us at 2048). The fp8 K/V, head_dim 256,
  eight-query-heads-per-KV-head shape now takes a split-K route: 32 slices per KV
  head, each scoring its eight query heads from one K/V read, merged by an
  LDS-staged combine kernel. Inside a slice the scores, weights and accumulation
  are the per-head kernel's; only the cross-slice merge association differs (the
  route is not bit-exact; one slice is). The route is the same arithmetic recorded
  (retained PM4 tape), captured and eager: the slice bounds derive from the declared
  position kernarg, the LDS from the position-independent shape bound, and the
  partials live in the selector's score slot.
- **Changed: QSA lane grouping declines for that shape.** The multi-lane QSA core
  requires the per-lane attention to be the per-head kernel, so eight query heads per
  KV head now run the lanes one by one (other shapes keep lane grouping). No served
  load takes this path today: the lane store stages only the Flash-Next profile, so a
  Qwen4-35B-A3B load queues concurrent requests on the single-stream route, which the
  split-K attention speeds up.
- **Measured (R9700, 35B-A3B MQ6 trunk, retained PM4 decode):** decode at a 2048-token
  context rises from 101.9 to 113.4 tokens/s (+11%); decode at 128 tokens and prefill
  at 2048 tokens are unchanged within run-to-run noise.
