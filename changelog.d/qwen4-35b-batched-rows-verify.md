### Changed: the 35B row-exact verify window batches its row-independent MoE stages

- **Changed: the load now qualifies `Moe35bVerifyPlan::BatchedRows` instead of
  `DecodeRows`, and a native-exact window runs the batched-rows MoE program.**
  Per MoE layer the window clears its routed accumulator, runs one all-row
  FWHT256 rotation and one all-row `gemv_q8g_multi` (router, selector, shared
  gate and shared up), then for each row in order the AR singleton's own router
  top-k, paired indexed gate/up, routed activation, routed down and combine on
  row views, then one shared activation, one `gemv_q8g_rows` shared down and one
  `bf16_scaled_add_batched` for all rows. The routed gate/up stays one launch per
  row: the split indexed kernel is not the singleton's export. The window is the
  same bits as the per-row recipe with fewer launches and one step per layer
  instead of one per row. `DecodeRows` stays as the unbatched comparison plan;
  no load selects it.
- **Added: `VerifyRecipe::BatchedRows`** is a third retained-key identity beside
  `Grouped` and `DecodeRows`, so a body recorded under one recipe never replays
  for another. A native-exact window that violates the plan still fails with an
  error; there is no grouped fallback.
- **Added: seal-time proof of the singleton export.** The batched program is
  refused unless every row call is a one-row indexed decode call whose lowered
  stages are exactly the singleton's, whose gate side, shared tail and rotation
  are the Q8G256 natural-activation shapes the three batched launches replace,
  and whose row views are those of the all-row scratch.
