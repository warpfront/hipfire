### Inkling-2-Mini MQ3 prefill admission, decode still refused (D1 step 3)

- **Admitted (prefill only): the qt49 fast grouped prefill core.**
  `XtsRouteCapability::qt49_prefill_core_admitted` records the D1 proof as a
  load fact (qt49 width, every layer's experts symmetric, exact gfx1100 or
  gfx1201) and is now the single source of truth behind the
  `HIPFIRE_INKLING2_QT49_GROUPED=1` prefill re-route (it replaces the inline
  capability check; evidence: KLD WT2 ON 0.107422 vs OFF 0.107450 with the
  delta CI containing 0, served TTFT 11.6x at 689 tokens and 11.8x at 5302
  tokens with CIs excluding 0, `serve_harness` battery+chain eyeballed
  clean). `admit_row` still refuses qt48/qt49 for the decode serve
  (retained/graph): the refusal now names the fast grouped *decode* core
  (EXPERT-M1) as the outstanding item. Default behaviour unchanged
  (opt-in off: byte-identical F16-control).
