### Fixes

- **Fixed: Gemma 4 zero logits on gfx1036.** On Linux, hipfire requests system-scope HIP fences when the KFD topology lists this GPU. An explicit `AMD_OPT_FLUSH` value still takes precedence.
