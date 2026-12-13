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
- **Changed: the PLE row store keeps its reader threads and decodes cached pages in parallel.**
  The first prefill chunk of a request has no earlier chunk to hide its per-token embedding fetch
  behind. That fetch spawned and joined up to 250 reader threads per call (4.8-11 ms on a 64-thread
  host), took a state lock and a recency-tree move per cached page (3.5-6.5 ms for 16K pages), decoded
  the cached rows on one thread and copied the lease into pinned staging on one thread. A production
  store now starts a persistent reader pool at construction, a warm fetch decodes its cached pages
  in parallel slices under one lock hold, a cache hit only stamps the page (eviction refiles a page
  used since it was indexed, which is exact LRU), and a lease of 4 MiB or more is staged in 1 MiB
  pieces on the reader threads. The rows, their order and the cache's eviction order are unchanged.
- Measured against the base it was rebased on (R9700, GPTQ3-MQ6T 35B, spec off, ABBAABBAABBA with six
  fresh processes per arm, no lazy compiles inside any arm): pp2048 165.07 to 161.10 ms (12,407 to
  12,713 tok/s, +2.5%), pp18432 1505.59 to 1496.72 ms (12,242 to 12,315 tok/s, +0.6%). Measured per lever
  on the previous base, the HC-down tile is -5.6 to -7.2 ms at pp18432 (unchanged at pp2048) and the
  PLE reader change is -4.3 ms at pp2048 and -5.7 ms at pp18432. The logits (self-teacher KLD eval at 2048
  and 18432, code and WikiText-2) and the greedy text of three prompts, default and HIP replay, are
  byte-identical to the base.
