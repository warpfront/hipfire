### Changes: the Qwen4-35B-A3B prefill converts the MoE input once per layer

- **The Qwen4-35B-A3B prefill no longer converts the MoE input to F16 three times per layer, and no longer rotates it for nothing.**
  The router, the shared selector and the shared gate/up each converted the same normalized activation to F16 (the router
  stage and two shared GEMMs, three `convert_f32_to_f16` launches); the router stage now converts it once and the shared
  gate/up stage reads that copy. The F32 FWHT rotation (`mq_rotate_x`) of the same activation had no reader on the admitted
  expert IU4 route (the routed gate/up quantizes the normalized activation itself, the router and the BF16 shared expert
  read it as is) and is skipped. Every consumed byte is unchanged; the Flash-Next and other-model routes launch what they
  launched before.
