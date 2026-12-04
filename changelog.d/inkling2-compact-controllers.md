### Performance: Inkling-2-Mini loop controllers stay F16 in VRAM (one compact backing, every consumer widens in register)

- **Changed: the 144 loop-controller tensors (layers 6-17: the 4x`down [64, 4608]`
  and 8x`gain` / `forget [2304, 64]` per layer) now live in VRAM as their on-disk
  F16 halves, one buffer per tensor, instead of being widened to F32 at load.**
  This halves the controllers' resident bytes and the weight bytes every controller
  step streams. Every route reads the one backing and widens in register: blocked
  prefill (hi/lo WMMA GEMMs and the row-exact GEMV mode), the eager decode body, the
  retained Redline decode tape (hipcc kernels) and the owned PeaceMaker decode
  programs. Each half is fed as the high operand with a zero low plane, which is
  exactly what the F32 kernels' hi/lo split of the widened half yields for every
  finite half (negative zero and the subnormals included), and the three WMMAs,
  split-K order and epilogue are unchanged, so every output is bit-identical to the
  F32-weight path on every card and KV codec.
- A controller tensor must be stored F16 and all-finite. An ineligible tensor fails
  the model load with its name and the offending half; there is no F32 fallback.
- The PeaceMaker `inkling2_hilo_blend_pm_gfx1100` object is regenerated for the F16
  weights and a new `inkling2_hilo_down_h_pm_gfx1100` object carries the controller
  down projection; the F32 `inkling2_hilo_down_pm_gfx1100` object (unchanged) now serves
  only the dynamic conv taps. The hipcc kernels `inkling2_gemm_hilo_h16*` (new) and
  `inkling2_control_up_blend_hilo` (F16 gain / forget) read the compact backing; the sinks
  and dynamic taps stay F32.
- On exact gfx1151 the owned decode program's flat hi/lo objects read the compact backing too: the new
  `inkling2_gemm_hilo_h16_r1_flat_gfx11` carries the controller down projection and
  `inkling2_control_up_blend_hilo_flat_gfx11` reads the F16 gain / forget; the F32 flat object serves only
  the dynamic conv taps. Outputs stay bit-identical to the F32-weight formulation.
- On exact gfx1201 (R9700) the owned decode program's flat hi/lo objects read the compact backing as well: the new
  `inkling2_gemm_hilo_h16_r1_flat_gfx12` carries the controller down projection and
  `inkling2_control_up_blend_hilo_flat_gfx12` reads the F16 gain / forget; the F32 flat object serves only the
  attention sinks and the dynamic conv taps. The flat module's loaded object, its certification fixture and the
  owned-program corpus lists change accordingly. Outputs stay bit-identical to the F32-weight formulation.
