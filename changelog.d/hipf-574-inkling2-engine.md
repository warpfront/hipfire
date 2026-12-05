### G12 engine loop

- **Inkling-2-Mini AR runs on the engine loop** (HIPF-574). With
  `generation.engine_loop = engine`, a plain AR Inkling-2 turn (arch 24,
  `inkling_ar`) runs through the engine's `MeshFamily` runner on a one-owner
  mesh. The family runs the legacy forwards unchanged: the blocked prefill in
  the load's chunk rows and the served one-row decode. The wire protocol keeps
  the legacy message-frame router, EOS stop and tool-call terminal. Turns stay
  stateless (no session reuse, no lanes yet). A turn that takes the DFlash 2 or
  DSpark route stays on its legacy loop and reports `engine_to_legacy`. The
  default `generation.engine_loop` stays `legacy`.
