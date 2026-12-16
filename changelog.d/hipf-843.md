### Changes

- **Changed:** With `generation.engine_loop = engine`, a Qwen4-35B-A3B load without a drafter (`speculation.mtp = off`) runs its AR requests on the engine loop. The load ack marks `ar` as `engine: true`. A 35B-A3B load with its MTP head keeps the `legacy` loop for AR and speculative requests, because no receipt covers the 35B verify window on the engine. Flash-Next admission does not change. 35B-A3B engine requests run one at a time: the Qwen4 lane store stays Flash-Next only.
