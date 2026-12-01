### Inkling-2-Mini MQ3 decode admission (D1 step 4)

- **Root-caused and admitted: the EXPERT-M1-qt49 one-row decode twin.**
  The twin diverged (twin `1.874704` vs incumbent/CPU `0.387569` at
  gate_up pos=0 row=0) on a single swapped byte pair in the CTA prologue's
  X un-permute: `lb2` took `lo>>16` and `lb4` took `lo>>8`, swapping
  logical positions 2 and 4 in both nibble planes (all four in-kernel dots
  disagreed by exactly the swap delta). Raw weight/X bytes, nibble-expand,
  `sudot8` semantics and the DPP reduce all verified individually; the
  composed twin diverged only here (fix: `lb2 = lo>>8`, `lb4 = lo>>16`,
  plus the inverted comment). The twin is now bitwise exact and
  product-default on exact gfx1100 (the `HIPFIRE_INKLING2_QT49_M1` gate is
  removed, as prescribed): `M1-qt49 oracle: PASS` (twin == incumbent ==
  CPU, 128/128 exact both projections, all planted-defect controls differ).
- **Admitted (decode serve): qt49 retained/graph on exact gfx1100.**
  `XtsRouteCapability::qt49_decode_core_admitted` (qt49 width, every
  layer's experts symmetric, exact gfx1100) lifts the `admit_row` refusal
  for that shape only; qt48 and non-gfx1100 qt49 stay refused, and the
  twin binds only the registered decode tuple (every other shape runs the
  incumbent grouped entry). Evidence: served decode A/B (fast prefill in
  both arms, `noslots`/`stateless`, 689-token prose prompt, `--max-tokens
  512 --reasoning-on`, 4+4 fresh loads ABBA) medians OFF 67.65 vs ON 72.30
  tok/s (ratio 1.069, ON-OFF bootstrap CI [4.10, 4.80] excludes 0);
  `serve_harness` battery 5/5 and chain 5/5 `stop` with no
  attractor/runaway/empty, text eyeballed coherent (the `�` glyph class is
  the pre-existing OFF-control one). Also repaired two latent oracle
  harness bugs exposed by the first pass (poisoned plant Y so the p5
  control is live; per-projection bind-count expectation).
