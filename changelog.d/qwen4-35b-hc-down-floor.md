### Fixed: the Qwen4-35B-A3B fused HC down projection has its own row floor

- **Fixed: short prompts on the Qwen4-35B-A3B no longer take the fused HC down
  projection.** The fused down + activation launch was gated on the route-row
  count, which under the canonical prefill recipe is the bulk chunk whatever the
  prompt length, so a 32-token prompt ran one 64-token tile walking K serially
  (about 200 us per HC read, about four times the split-K chain). At the 35B shape
  (low rank 256, K = 8192) the launch now reads the physical row count and takes
  it from 512 rows; the Flash-Next floor and kernel are unchanged.
