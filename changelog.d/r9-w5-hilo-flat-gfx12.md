### Added: flat hi/lo decode kernels for the exact-gfx1201 owned Inkling-2 program

- **Added: `inkling2_gemm_hilo_f32_r1_flat_gfx12` and `inkling2_control_up_blend_hilo_flat_gfx12`.**
  The stock gfx12 hi/lo one-row projection and controller up+blend with their by-value
  pointer tables passed as separate kernel parameters, so the owned decode program can
  bind every root. Arithmetic, grid, block, dynamic LDS and kernarg bytes equal the
  incumbent's; the decode shapes (controller down, dynamic tap, attention sink, blend)
  select the flat kernels only inside the exact-gfx1201 owned scope, every other shape
  and every other card keeps its existing path. Default decode is unchanged.
