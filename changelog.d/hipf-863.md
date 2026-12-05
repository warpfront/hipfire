### Fixes

- **Fixed:** On Qwen3.5 EP continuous batch and Muse Glimmer lanes, a client can immediately reuse the same request ID and attempt ID after the daemon cancels a request before it enters the batch. This applies to the first request and to requests that arrive while the batch runs. The same applies to a batch admission error that the daemon writes before the batch driver starts. The daemon now retires the old admission before the first byte of the `aborted` or `error` line.
