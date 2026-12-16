### Changed: the Qwen4-35B-A3B prefill runs its shared expert on the INT8 route

- **Changed: on gfx1201 the 35B prefill's shared expert takes the Flash-Next INT8 route.**
  The BF16 shared expert (hidden 2048, intermediate 512) ran three F16 WMMA GEMMs, the SwiGLU
  activation and an F16 conversion of its hidden per layer. It now runs the INT8 gate/up GEMM with the
  SwiGLU in its epilogue (`qwen4_shared_i8_gate_up_silu_bf16`), the FWHT-128 + A8 quantization of the
  hidden (`qwen4_shared_rot128_i8`, which also applies the selector's sigmoid) and the INT8 down GEMM
  (`qwen4_shared_i8_down_set_f32`) into the same F32 rows the F16 down produced, so the HC row fold and
  the scaled add consume them unchanged. The router and the selector still read the F16 copy of the MoE
  input. Numeric rather than byte-identical: the weights and the activations are int8 with per-128
  scales, so the prompt route's KLD against the BF16 reference moves; the route needs at least 512 route
  rows (decode and the MTP verify window keep the F16 shared expert). The shared-expert INT8 shadows were
  already part of the load-time VRAM census on every gfx1201 load; a unit test now pins the 35B's charge.
