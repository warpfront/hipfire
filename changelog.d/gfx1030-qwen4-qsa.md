### Changes

- Speed up Qwen4 singleton autoregressive indexed attention on gfx1030 for visible lengths 128 through 4096. Portable batched indexed attention and Q8 LDS prefill projections remain opt-in; unsupported shapes, graph capture, and recorded verification keep their existing routes.
