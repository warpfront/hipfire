### Changes

- **Qwen4 expert placement on an exact gfx1100 charges the measured HIP runtime overhead instead of the historical reserve floor.**
  The auto placement reserve was `max(historical floor, census)` on every card but the exact-gfx1201 single-device and EP2 loads, where a measured
  runtime term retires the floor. The floor is an R9700 figure and dominates the census on a 24 GiB 7900 XTX. The runtime overhead of an exact
  discrete single-device gfx1100 load is now measured the same way as gfx1201's (device-wide `mem_info_vram_used` minus every live allocation
  `rocprofv3 --memory-allocation-trace` reports, beyond the idle baseline) on Qwen4-35B-A3B and on Flash-Next: 341-595 MiB at the peak on the
  35B at 2K, 16K and 32K contexts and 641-661 MiB on Flash-Next. The largest peak, rounded up to 64 MiB, is
  `QWEN4_RUNTIME_OVERHEAD_GFX1100_BYTES` = 704 MiB. The census carries it and the floor is retired on that route. Qwen4-35B-A3B at the bench context
  (2,208 tokens) now places every routed expert in VRAM by default (it host-mapped three layers): pp2048 556.9 -> 1696.5 tok/s, decode
  42.6 -> 69.0 tok/s at 128 and 34.1 -> 49.3 tok/s at 2048 tokens of context. At 16,640 tokens of context it places 31 layers instead of 26, and at
  the 32,768-token serve default the placement is unchanged (36 layers, the slow-link plan decides). Flash-Next's placement is unchanged on this
  card. Expert-parallel loads, gfx1100 with more than one rank, unified-memory parts and every other arch keep their previous reserve.
