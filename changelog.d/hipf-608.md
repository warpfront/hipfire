### Fixes: G12 engine loop, resident cancels

- **A resident Qwen4 MTP turn keeps its conversation as a lane record (HIPF-608; `generation.engine_loop = engine` with `serve.vmm_batch`).** A committed turn moves into a window lane with the drafter state. A decode cancel or terminal rejection parks the same way. On reuse, the lane rewinds to the turn's mark. A cancel caught inside MTP prefill can still lose the previous turn. If the drafter reset fails after the state moves, the commit returns an error and generation requires a reload.
