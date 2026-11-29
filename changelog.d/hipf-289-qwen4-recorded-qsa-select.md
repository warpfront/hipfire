### Changes

- **Qwen4 retained replay uses live QSA selection on gfx1151 (HIPF-289).** The score/select pair declares the live block count and position for both launches. With `HIPFIRE_REPLAY_PM4_DYNAMIC_GRID`, PM4 also narrows the score grid. A tape reads the pooled keys, not the derived BF16 mirror, because the mirror converter does not run under a recorder. The selector reserve covers both the recorded pair and fused global scoring at the load's pooled capacity. This keeps the recorded score address valid when an eager call takes the fused route. Eligible loads reserve at least 80 MiB even with no tape. The gfx11 Qwen4 AR transport gate is unchanged.
  A native MTP head must fit both the current trunk allocation and the selector reserve, even after a state replacement.
