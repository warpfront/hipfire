### G12 engine loop

- **Inkling-2-Mini DFlash 2 and DSpark run on the engine loop** (HIPF-1294).
  With `generation.engine_loop = engine`, a speculative Inkling-2 turn (the
  DFlash 2 draft, the paired DSpark head or the copy-only lane, arch 24) runs
  through the engine's shared speculative loop on one device. It no longer
  reports `engine_to_legacy`. The verifier is the legacy target over the bundle
  in place (`ArchModel::with_spec_target`). The window, AR fallback, terminal
  repair and rollback are the shared ones. The engine keeps the route's
  retirement rule: without `HIPFIRE_SPEC_RETIRE` or a measured line, a DSpark
  turn never retires to AR (`Speculator::retires_on_default_line`). Each turn
  still prefills cold. A turn that runs plain AR on a draft-attached load (a
  penalized greedy turn) reports `spec_to_ar` and keeps the legacy AR loop, as
  on Gemma 4. The `done` of a speculative Inkling-2 turn now has
  `cycles`, `accepted` and `tau` on both loops. Concurrent speculative
  requests still run one after the other: speculative window lanes are a
  follow-up. The default `generation.engine_loop` does not change.
