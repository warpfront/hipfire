### Added: the row-exact verify window for Qwen4-35B-A3B native MTP

- **Added: a native verify window can run the AR model's MoE row by row.**
  On the production single-GPU 35B load on gfx1201 and gfx1151 (resident
  immutable expert tables, no expert or pipeline parallelism, staging, CPU
  experts or taps) the load qualifies `Moe35bVerifyPlan::DecodeRows`, up to
  `min(8, allocated)` rows. A window flagged `Qwen4TargetIntent::NativeExact`
  by the target intent latch then clears its routed accumulator once and runs
  one single-row indexed-decode MoE call per row, each sealed exactly as the AR
  forward seals its one row, so each row of the window is the AR row. The load
  refuses the plan if a many-row binding of any layer would differ from its
  one-row binding.
- **Changed: the retained wide-hidden key carries the recipe of the program the
  window builds.** A grouped body never replays for a per-row window or the
  reverse. A native-exact window that violates the plan after entry fails with
  an error; it never falls back to the grouped MoE. The per-row program's step
  bound is the existing bound plus `(rows - 1) * moe_layers`.
- **Added: a per-cell qualification table** (architecture by GDN state format),
  empty until a cell passes its gates, with `Qwen4Bundle::moe35b_cell_qualified()`.
  Nothing consumes it yet, and no request sets the intent, so every window still
  runs the grouped recipe.
