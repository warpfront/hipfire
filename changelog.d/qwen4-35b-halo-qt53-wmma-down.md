### Qwen4-35B-A3B: F16 WMMA routed down on gfx11 prefill

- The generic grouped k8 route's qt53 routed down at the 35B geometry (hidden 2048, intermediate 512, top-8) now takes the existing gfx11 F16 WMMA grouped down (`gemm_mq4g128v2_moe_grouped_wmma_gfx1151`, F32 grouped rows) for prefill chunks of at least 512 tokens, instead of the portable `gemm_mq4g128v2_moe_grouped_top10_multirow` kernel. No new kernel: the existing entry already takes `M` and `K` as arguments. Smaller batches, planar experts and non-gfx11 targets keep the multirow kernel.
- Numerics: F16 dequant and F16 activations with F32 accumulation (the same family as Flash-Next's down and the 35B's gate/up), so rows differ from the multirow F32 rows by F16 rounding. Speedup pending measurement.
- Flash-Next and A3B routes and entries are unchanged.
