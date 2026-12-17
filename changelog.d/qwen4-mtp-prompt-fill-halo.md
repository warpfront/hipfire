### Batched native MTP prompt fill for Qwen4-35B-A3B on Strix Halo

- On gfx1151, reuse the 35B head's existing Q8G256 decode copies to fill prompt rows in groups of up to 64. The 2048 × 2048 embedding and hidden projections now process 64 or 256 activation rows in one kernel launch per projection, preserving the per-row reduction order. Single rows, decode catch-up and heads without the copies keep their original paths. Setting `HIPFIRE_QWEN4_MTP_BATCHED_FILL=0` restores per-row prompt fill for this head. Flash-Next keeps its staged DET path.
