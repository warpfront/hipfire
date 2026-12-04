### Fixes

- **Fixed:** On Qwen4 lane and Gemma 4 engine-lane loads, a client can immediately reuse the same request ID and attempt ID after the daemon cancels the first request before it enters the continuous-batch driver.
