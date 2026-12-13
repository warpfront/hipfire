### Fixes

- **Fixed:** With `generation.engine_loop = engine`, the Qwen4 engine admits only the Flash-Next profiles, the same rule as the Qwen4 lane store. A Qwen4-35B-A3B load (AR or MTP) now stays on the `legacy` loop: the load ack marks the routes `engine: false`, and a request that falls back lists `engine_to_legacy` with the decline reason. No receipt covers the 35B-A3B engine routes. The legacy loop, including `topology.pp`, is not changed.
