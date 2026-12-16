### Performance: Gemma 4 EAGLE on gfx1151

- **Changed: Strict Gemma 4 EAGLE batches fuse the Q/K/V norms and the post-norm residual adds.** The fusions keep the same reduction order and F32 rounding as the separate kernels (HIPF-695).
