### Changed: RDA lane steps refuse archs without a wave32 path

- **Changed: the RDA lane scan and rollback steps refuse every non-wave32
  arch before any launch (#1412).** On gfx906 the lane recurrent state is
  not byte-equal to the one-lane route (HIPF-942 MI50 oracle; cause open),
  so `RdaLanesOp` and `RdaRollbackOp` now fail fast with the typed error
  `unsupported rda.lanes_wave32_only for non-wave32/fp32` on gfx906, gfx908,
  gfx90c, gfx900, gfx90a, gfx950, CDNA and unknown archs. The one-lane RDA
  route is unchanged on every arch. On those archs, Raon DFlash2
  partial-accept rollback resolves the default `recurrence` mode to
  `replay` (`RollbackMode::on_arch`, HIPF-1643) for the verify (the ring is
  not armed) and for the commit, so a partial accept does not fail. Wave32
  archs are unchanged. `rda_lanes_oracle` and `raon_dflash_oracle rollback`
  print `REFUSED` and exit 0 on a refused arch (HIPF-1683).
