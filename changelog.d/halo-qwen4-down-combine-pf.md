### Faster routed expert down + combine on Strix Halo (gfx1151)

- **Changed: the Qwen4 35B-A3B decode's fused routed down + combine
  (`gemv_mq4g128v2_moe_ninepath_d4_bf16rt`) runs as a prefetching twin on exact
  gfx1151** (`gemv_mq4g128v2_moe_ninepath_d4_pf_bf16rt`). The incumbent resolved the
  expert pointer and loaded its weight rows only after the activation prologue and
  typed the pointer flat, so every row paid a full memory round trip; the twin types
  it global, resolves the route first and loads the first rows ahead of the
  prologue. Output is bit-identical to the plain kernel. `kernel.mq4g128v2_ninepath_pf = false`
  keeps the plain kernel; other architectures are unchanged. Numbers are in
  `qwen4/HALO-DOWN-COMBINE.md`.
