### Changed: the Qwen4-35B-A3B prefill stops converting the MoE input to F16

- **Changed: on gfx1201 the 35B prefill's HC read tail stores the MoE input's F16 copy itself.**
  The router stage converted the F32 MoE input (the HC read's `mixed` rows) to F16 with a separate
  `convert_f32_to_f16` launch in every layer. The persistent HC read-up kernel
  (`hyper_read_up_wmma_bf16_gfx1201_v2_k256_x16`) now writes that F16 row next to the F32 row it
  already stores, as the same `(_Float16)` cast of the same float, so the F16 copy is bit-for-bit
  what the convert produced and the router, the selector and the shared gate/up read it unchanged.
  `HIPFIRE_QWEN4_HC_ROW_FOLD=0` keeps the separate convert.
