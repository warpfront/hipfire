### Fixes

- **Fixed:** On continuous-batch loads other than Qwen3.5 EP (Qwen4 lanes, Gemma 4 engine lanes, single-device Qwen3.5 and Muse Glimmer lanes), a client can immediately reuse the same request ID and attempt ID after the daemon cancels the first request before it enters the batch driver.
