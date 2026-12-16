### Fixes

- On one gfx1151 device, the legacy Qwen4 batch starts eligible sampled AR requests in lanes even when no peer is ready. Later requests can join without a singleton promotion.
