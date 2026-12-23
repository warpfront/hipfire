### Multi-GPU

- **Uneven dense TP on the mesh executor.** `HIPFIRE_DENSE_TP_ROUTE=mesh`
  accepts uneven Qwen3.5/3.6/3.8 shard layouts, including replicated KV heads.
  The automatic route still uses the hand implementation for these layouts.
  The verify API checks that each rank owns its capture buffers. It refuses
  overlap between the post-norm output and a GDN tape. A verify epoch advances
  all rows. After a rejection, reset the ranks and replay the accepted prefix.
  On gfx1201, both TP routes use the same GDN preamble for verify with
  and without a tape. Ordinary prefill keeps the fused kernel.
  The TP oracle now seals the single-card GDN stream before decode.
