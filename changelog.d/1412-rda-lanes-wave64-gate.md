### Changed: RDA lane steps refuse archs without a wave32 path

- **Changed: the RDA lane scan and rollback steps refuse every non-wave32
  arch before any launch (#1412).** On gfx906 the lane recurrent state is
  not byte-equal to the one-lane route (HIPF-942 MI50 oracle; cause open),
  so `RdaLanesOp` and `RdaRollbackOp` now fail fast with the typed error
  `unsupported rda.lanes_wave32_only for non-wave32/fp32` on gfx906, gfx908,
  gfx90c, gfx900, gfx90a, gfx950, CDNA and unknown archs. The one-lane RDA
  route is unchanged on every arch. Raon DFlash2 partial-accept rollback
  reaches the same refusal on those archs until it selects the one-lane
  replay route (follow-up). `rda_lanes_oracle` prints `REFUSED` and exits 0
  on a refused arch instead of panicking.
