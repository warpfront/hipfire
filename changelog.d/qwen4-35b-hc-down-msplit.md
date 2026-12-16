### Changed: the Qwen4-35B-A3B fused HC down projection spreads over all CUs

- **Changed: the fused HC down + activation launch of the Qwen4-35B-A3B prefill
  (gfx1201) is split along the low rank.** One workgroup used to own the whole
  low rank (256) for 64 tokens, so a 2048-token pass ran 32 workgroups on a
  64-CU part and each workgroup's X loads sat one DRAM latency ahead of use. The
  35B entry now runs four workgroups along the low rank, one 64-row wave by two
  32-token waves each; every output keeps its accumulator chain, so the bytes are
  unchanged. The Flash-Next entry and its code object are unchanged.
