### Fixes: Q8_0 few-row dispatch

- Use one gfx1151 route for K = 2560 across projections and F32 batched GEMM. Verify rows remain bitwise equal to decode GEMV.
