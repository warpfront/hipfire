### G12 engine loop

- **`auto` runs Muse Glimmer AR on the engine loop on gfx1151** (HIPF-1287).
  With `generation.engine_loop = auto` (the default), a single-device Muse
  Glimmer load (arch 14) without a DFlash drafter now selects the engine loop
  on gfx1151, where its lane gate passed (HIPF-1363, HIPF-1395). A load with
  a DFlash drafter, a load on another GPU arch and a multi-device load do not
  select it: the Glimmer DFlash window lanes have not passed the lane gate
  (HIPF-1364). On such a load the 1.0 DFlash drafter keeps the legacy loop;
  the 1.5 DFlash-2 speculative turns still run the engine spec loop under
  every `generation.engine_loop` value (unchanged since HIPF-1623), and its
  AR turns keep the legacy loop. Explicit `engine` and `legacy` are
  unchanged.
