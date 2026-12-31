### G12 engine loop

- **`auto` runs Raon-1-mini AR and DFlash2 on the engine loop on gfx1151** (HIPF-1293).
  With `generation.engine_loop = auto` (the default), a single-device
  Raon-1-mini load (arch 19) now selects the engine loop on gfx1151: the AR
  route without a speculator, and the DFlash2 route with its speculator.
  The lane gate passed on gfx1151 (HIPF-973, HIPF-1293). A load with another
  speculator, a load on another GPU arch and a multi-device load keep the
  legacy loop: no lane receipt covers those routes. Explicit `engine` and
  `legacy` are unchanged.
