### Fixes: G12 engine loop, resident cancels

- **A resident Qwen4 MTP turn keeps its conversation as a lane record (HIPF-608; `generation.engine_loop = engine` with `serve.vmm_batch`).** A committed turn moves into a window lane with the drafter state. A decode cancel or terminal rejection parks the same way. On reuse, the lane rewinds to the turn's mark. A cancel caught inside MTP prefill can still lose the previous turn. If the drafter reset fails after the state moves, the commit returns an error and generation requires a reload.
- **A poisoned batch no longer drops the terminal response for a request in the daemon inbox (HIPF-721, HIPF-723).** The daemon sends the error through the request's current terminal owner, even after a transfer to the singleton.
- **A client can reuse a request key as soon as it receives an admission refusal because the batch or GPU is already poisoned (HIPF-725).** The daemon releases the key before it writes the refusal.
