### Documentation

- **Documentation: the PeaceMaker GDN chunk-prep twin is not a default route.** Since `3f4ae83087` the canonical GDN stream path launches the hipcc `gdn_chunk_prep` for every model, so `gdn_chunk_prep_pm_gfx1201` has no caller. The twin is kept with its byte oracle (`gdn_chunk_prep_pm_oracle`). Re-wired into the stream prep it was byte-identical and speed-neutral on 2026-12-15 (35B pp2048 0.997, pp32768 1.001, A3B pp16000 1.000), so it stays unrouted. The retired-key row in `docs/CONFIG.md` and the qwen35 and dispatch crate maps no longer call it a qualified default.
