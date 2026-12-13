### Changes

- **The owned singleton decode attention epilogue (`inkling2_fz_attn_post_decode_f32_own_gfx11`) is admitted on the exact gfx1201 and joins the R9700 owned scope.** The kernel is the gfx11 source unchanged, recompiled for gfx1201: it certifies Proven (332 B kernarg, sixteen constant-offset written plane roots, no guards or witnesses), its object is pinned by SHA-256, and `Gpu::inkling2_fz_attn_post_decode_owned` now accepts gfx1100, gfx1151 and gfx1201. The hardware oracle against the incumbent kernel is written and runs on a gfx1201 card only.
