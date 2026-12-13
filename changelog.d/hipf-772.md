### Fixes: G12 engine loop

- **Fixed Qwen4 draft admission.** Each request reserves its own draft block after the generation budget. A request that does not fit decodes without speculation.
- An incompatible MTP lane record no longer quarantines the load when a request falls back to autoregressive decode.
- Speculative prefill, forced advance, and prefix realignment check cancellation for the active batch attempt.
