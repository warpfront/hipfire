### G12 engine loop

- **Inkling-2-Mini AR runs on the engine loop** (HIPF-574). With
  `generation.engine_loop = engine`, a plain AR Inkling-2 turn (arch 24,
  `inkling_ar`) runs through the engine's `MeshFamily` runner on a one-owner
  mesh. The family runs the legacy forwards unchanged: the blocked prefill in
  the load's chunk rows and the served one-row decode. The wire protocol keeps
  the legacy message-frame router, EOS stop and tool-call terminal. A turn that
  takes the DFlash 2 or DSpark route stays on its legacy loop and reports
  `engine_to_legacy`. The default `generation.engine_loop` stays `legacy`.
- **Inkling-2 prompt snapshots on the engine loop** (HIPF-574). A follow-up
  turn restores a snapshot of its prefix and prefills only the rest. The
  blocked prefill gives the bytes of a cold prefill only when a chunk starts
  on a 64-row edge, so snapshots sit on the 2048-row stride and at the prompt
  length rounded down to 64. A snapshot keeps the whole written SWA ring, so a
  restore past the 1024-row wrap is exact. Decode rows are not prefill rows,
  so a turn never continues the live state.
- **Inkling-2 engine lanes** (HIPF-574). With `serve_vmm_batch` on the engine
  loop, each request holds its own lane state (per-visit KV, conv and cursors).
  An epoch with two or more eligible rows runs one forward over all of them.
  That forward reads the model weights once, while each lane updates its own
  conv and attends its own KV at its own position. `serve.batch_exact = off`
  (default) shares greedy, seeded and sampled rows; `greedy` and
  `greedy_seeded` keep exact-class rows on the one-row eager forward
  (`C1 == CN`). A load with a speculator stages no lanes.
