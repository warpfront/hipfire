### Performance: gfx1151 Q8_0 few-row verify at K = 2560

- **Changed: `gemm_q8_0_batched_f32_chunked` at K = 2560 on gfx1151 runs the `gemv_q8_0_rows` tile for 3 to 8 rows.** The tile is 2-45% faster there (M 8192 r8: 202 -> 127 us; M 248320 r8: 6.0 -> 3.4 ms). The staged `gemv_q8_0_k2560_staged_rows` kernel stays for 1 or 2 rows and for wide verify past 8 rows. Every row stays bitwise `gemv_q8_0`. The exactness test now also covers M = 3, a 2-byte weight base and the few-row arms of `gemm_q8_0_batched_f32_chunked` (HIPF-681).
