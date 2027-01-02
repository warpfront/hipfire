### G12 engine loop

- **`auto` runs Raon-1-mini AR and DFlash2 on the engine loop on gfx1151** (HIPF-1293).
  With `generation.engine_loop = auto` (the default), a single-device
  Raon-1-mini load (arch 19) now selects the engine loop on gfx1151: the AR
  route without a speculator, and the DFlash2 route with its speculator.
  The lane gate passed on gfx1151 (HIPF-973, HIPF-1293). A load with another
  speculator, a load on another GPU arch and a multi-device load keep the
  legacy loop: no lane receipt covers those routes. Explicit `engine` and
  `legacy` are unchanged.
- **Accepted regression (HIPF-2265, Fix A ruling): concurrent multiturn AR
  prefix reuse at k>1 on gfx1151 regresses under the new default.** On the
  engine loop, AR follow-ups at k=2..4 restore 0 cached tokens where the
  legacy loop restores 1536 (chain3 receipts, daemon md5 `e9d2aa65…`), so
  every concurrent multiturn AR follow-up pays a full cold prefill
  (~2070 tokens instead of 535). The cause is a pre-existing engine-loop
  snapshot-publish gap, byte-identical on beta — tracked in HIPF-2267 with
  the repro routes and acceptance rows. k=1 and DFlash2 are unaffected
  (DFlash2 k>1 reuse is already ~0 on legacy). Workaround until HIPF-2267
  lands: explicit `generation.engine_loop = "legacy"`.
