### Changed: Qwen4-35B-A3B prefill on gfx1201 (R9700): launch geometry and host overlap

- **Changed: the 35B fused HC-down launch takes a whole-M 512-thread tile from 2049 rows.**
  The fused HC-down + activation kernel ran four M groups of 64 threads at every row count,
  so its 128-workgroup grid went past one wave at 2049 rows and a 4096-row chunk cost 354 us per
  call. A second module of the same kernel source (`HD_MSPLIT` 1, `HD_NWN` 4: one 512-thread
  workgroup over the whole low rank, 128 tokens per workgroup) costs 184-188 us at 4096 rows
  and 136 us at 2049 rows; 2048 rows and below keep the four-group entry (116 vs 139 us). Every
  output keeps its accumulator chain, so the packed BF16 bytes are unchanged (hash-equal per-call
  sweep at 512-4608 rows; the fused-vs-chain byte test walks both entries). The selector is
  `HC_DOWN_FUSED_35B_WIDE_MIN_ROWS` with a selector receipt.
