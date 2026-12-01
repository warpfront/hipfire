### Inkling-2-Mini MQ5 prefill admission (D1)

- **Admitted (prefill only): the qt48 fast grouped prefill core.**
  `XtsRouteCapability::qt48_prefill_core_admitted` records the D1 proof as a
  load fact (qt48 width, every layer's experts symmetric, exact gfx1100 or
  gfx1201) and is now the single source of truth behind the
  `HIPFIRE_INKLING2_QT48_GROUPED=1` prefill re-route (it replaces the inline
  capability check; evidence: KLD WT2 ON 0.011171 vs OFF 0.011277 with the
  ON-OFF delta bootstrap CI [-0.000339, +0.000123] containing 0, served TTFT
  13.7x at 689 tokens (OFF 14957.9ms vs ON 1088.8ms, ON-OFF CI excludes 0),
  `serve_harness` battery 5/5 and chain 5/5 `stop` with no
  attractor/runaway/empty on the ON route, text eyeballed coherent including
  the longest-substring canonicals — the `�` glyph class is the pre-existing
  OFF-control one; decode ran eager, graph off in this Windows env).
  Default behaviour unchanged (opt-in off: byte-identical F16-control).
