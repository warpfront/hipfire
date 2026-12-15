### Changed: the 35B sampled chooser prices the row-exact windows

- **Changed: a sampled request on a Qwen4-35B-A3B row-exact cell chooses its draft depth with the row-exact window costs.**
  The row-exact verify runs each row's MoE as the AR decode call, so a row costs about twice the grouped verify's
  marginal row. The deterministic sampled chooser (the AR floor is off for sampled requests so seeded text never
  depends on wall time) now adds the measured per-arch window delta (gfx1201 and gfx1151, replayed windows) to the
  shared window-cost table instead of pricing those windows as grouped ones, so it drafts shallower where the
  steeper rows lose. Greedy requests keep the grouped table. No cell is qualified yet, so behavior is unchanged.
