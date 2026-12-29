### G12 engine loop

- **`auto` runs Muse Glimmer AR on the engine loop on gfx1151** (HIPF-1287).
  With `generation.engine_loop = auto` (the default), a single-device Muse
  Glimmer load (arch 14) without a DFlash drafter now selects the engine loop
  on gfx1151, where its lane gate passed (HIPF-1363, HIPF-1395). A load with
  the 1.0 DFlash drafter or the 1.5 DFlash-2 drafter, a load on another GPU
  arch and a multi-device load keep the legacy loop: the Glimmer DFlash
  window lanes have not passed the lane gate (HIPF-1364). Explicit `engine`
  and `legacy` are unchanged.
