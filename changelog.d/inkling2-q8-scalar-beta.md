### Fixes: Inkling-2-Mini gfx1100 Q8 scalar KV

- **Added an opt-in Q8_0 scalar KV route for Inkling-2-Mini on gfx1100.** F16 remains the default and correctness reference. The new route packs each 128-value head row into 136 bytes, writes K/V in one batched launch per token, and reads the same Q8_0 bytes in the scalar decode-attention fallback. Out-of-range physical slots are absent keys and never read. The gfx1100 codec, scalar-attention, and bad-slot oracle passes with max diff `1.192e-7`. Other architectures and the gfx1201 blocked/frozen routes fail closed.
