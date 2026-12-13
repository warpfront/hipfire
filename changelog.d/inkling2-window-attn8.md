### Changes

- **Inkling-2-Mini's batched verify window now runs each attention layer with two kernels instead of one launch per row (explicit `--spec` routes only; nothing else changes).** The new window attention (`inkling2_attn_fa2_window`, gfx1201 and gfx11) does two things for each layer:
  - The partial pass reads cached positions `t < P` from the KV cache and the window's own rows from the staged K/V.
  - The fused merge+store pass combines the partials and writes the output rows.

  The window uploads its positions once per window instead of once per row as row maps. Attention launches per 8-row window drop from 1152 to 96, and output IDs match the per-row path bit for bit on F16 and Q8 KV. That includes windows that straddle a 64-row tile or the end of the cache.
