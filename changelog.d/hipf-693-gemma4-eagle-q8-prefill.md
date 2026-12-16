### Performance: Gemma 4 EAGLE on gfx1151

- **Changed: Strict Gemma 4 EAGLE prefill uses the exact Q8_0 row tile for eligible projections above eight rows.** The tile preserves every F32 output bit from the scalar GEMM. The small-K, few-row, and other-architecture routes do not change (HIPF-693).
