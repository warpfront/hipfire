### Changed: vec4 down-combine default on for gfx1100 (Qwen4 35B decode)

- **Changed: `HIPFIRE_MOE_DOWN_COMBINE_VEC4` now defaults on for exact
  gfx1100 (`=0` is the kill switch); other arches stay opt-in with `=1`.**
  The vec4 twin (`moe_down_combine_k8_batched_vec4`) preserves the scalar
  kernel's k=0..7 accumulation order per column (launcher admits it only
  for K_TOP=8 and M%4==0, aligned float4), so the flip is a sub-% launch
  change with no arithmetic change. On the 35B decode the fused ninepath
  arm skips the separate combine, so the twin fires on the expanded
  fallback and other K_TOP=8 models; served validation runs once over the
  finished lever stack.
