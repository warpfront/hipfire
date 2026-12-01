### Inkling-2-Mini MQ5 decode admission (D1)

- **Admitted: the EXPERT-M1-qt48 one-row decode twin.**
  New `kernels/src/moe_grouped_qt48_a8_sym_m1.hip`: an exact mirror of the
  proven qt49 M1 at the qt48 width (same ABI/tiling/LDS/chain-seed; only
  width-derived deltas: 168 B groups, K256-unit loads, 10-byte lane shares,
  5-bit LSB-first packs expanded to full bytes, byte-domain `sudot4`
  dots — `sdot4` does not compile on RDNA3, and the tree-proven
  `sudot4(true, true)` signed×signed form is the same exact dot — and the
  re-derived single-plane `-16*s` seed; the fixed X un-permute order copied
  verbatim). The twin is now bitwise exact and product-default on exact
  gfx1100 (the `HIPFIRE_INKLING2_QT48_GROUPED` gate is removed from the
  twin's selector, as prescribed): `M1-qt48 oracle: PASS` (twin ==
  incumbent `nt2r1` == CPU, 128/128 exact both projections, all
  planted-defect controls differ). Gate_up twin med 47.3us vs incumbent
  53.8us; down twin med 26.1us vs 41.0us (RX 7900 XTX, HIP 7.16; oracle
  binary md5 `5d608787c182de965d90b872329dd807`).
- **Admitted (decode serve): qt48 retained/graph on exact gfx1100.**
  `XtsRouteCapability::qt48_decode_core_admitted` (qt48 width, every
  layer's experts symmetric, exact gfx1100) lifts the `admit_row` refusal
  for that shape only, behind the decode-specific `expert_m1_qt48_attested`
  attestation (the loader pins symmetric qt48 bodies; width-free
  `experts_symmetric` alone never arms the qt48 twin). gfx1201/gfx1151
  stay refused. Evidence: served decode A/B (`noslots`/`stateless`,
  `benchmarks/prompts/prose_river_short.txt` md5
  `07a7880965142971dbb3cc7493f8fb94`, `--max-tokens 512 --reasoning-on`,
  4+4 fresh loads ABBA, model md5 `ec428771e79e91140e361ff4be940908`,
  binaries `5694220f…`/`b3f7db5d…`) medians OFF 36.70 vs ON 67.30 tok/s
  (ratio 1.834, ON−OFF bootstrap CI [29.50, 32.40] excludes 0; ON is the
  fast route — prefill core + M1 twin — OFF is the F16-control slow rung);
  `serve_harness` battery 5/5 and chain 5/5 `stop` with no
  attractor/runaway/empty (avg decode 65.8 tok/s both), text eyeballed
  coherent (sliding-window longest-substring implementation correct on all
  three canonical examples; prose/factual/instruct turns coherent).
- **Not in this commit: the prefill lift.** The fast grouped prefill stays
  opt-in (`HIPFIRE_INKLING2_QT48_GROUPED=1`) — a sibling lane owns the
  prefill harness (KLD re-pin and TTFT A/B artefacts observed under
  `D:/hipfire-models/inkling2-evalwork/d5-base-core-*` and
  `tmp-d1/ttft-mq5-long`, uncommitted; no prefill admission claimed here).
  `admit_row` still refuses qt48 prefill-only shapes exactly as before.
