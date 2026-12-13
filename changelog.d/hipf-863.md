### Fixes

- **Fixed:** On Qwen3.5 EP continuous batch and Muse Glimmer lanes, a client can immediately reuse the same request ID and attempt ID after the daemon cancels a request before it enters the batch. This applies to the first request and to requests that arrive while the batch runs. The daemon now retires the old admission before the first byte of the `aborted` line.
- **Fixed:** On all continuous-batch loads, a client can immediately reuse the same request ID and attempt ID after the daemon refuses a generate request with a seed that is not valid, a render error, an empty prompt or a prompt longer than the lane capacity, or no loaded model. The daemon now retires the old admission before the first byte of the `error` line.
