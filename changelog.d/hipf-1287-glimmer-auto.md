### G12 engine loop

- **`auto` runs Muse Glimmer AR on the engine loop on gfx1151** (HIPF-1287).
  With `generation.engine_loop = auto` (the default), a single-device Muse
  Glimmer load (arch 14) without a DFlash drafter now selects the engine loop
  on gfx1151, where its lane gate passed (HIPF-1363, HIPF-1395). These loads
  do not select it, each for its own reason:
  - a load with the 1.0 DFlash drafter: it stays singleton only by decision
    (D37g10, HIPF-2078), and its turns keep the legacy loop;
  - a load with the 1.5 DFlash-2 drafter: its window lanes have not passed
    the lane gate (HIPF-1364). Its speculative turns still run the engine
    spec loop under every `generation.engine_loop` value (unchanged since
    HIPF-1623), and its AR turns keep the legacy loop;
  - a load on another GPU arch or on several devices: no Glimmer lane
    receipt exists there.

  Explicit `engine` and `legacy` are unchanged.
