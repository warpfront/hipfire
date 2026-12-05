### Multi-GPU

- **Uneven dense TP on the mesh executor.** `HIPFIRE_DENSE_TP_ROUTE=mesh`
  accepts uneven Qwen3.5/3.6/3.8 shard layouts, including replicated KV heads.
  The automatic route still uses the hand implementation for these layouts.
