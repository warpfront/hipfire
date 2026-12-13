### Changed: Qwen4 35B HC read, write and gate quarters fuse on exact gfx1151

- **Changed: the 2048-wide HC mixer of the Qwen4 35B runs `hyper_norm_gate_k4_outputs_h2048_f32` and
  `hyper_write_norm_h2048_f32` on exact gfx1151 as well as exact gfx1201 (bit-identical output).**
  The fused read norm, paired write gate logits, write, next read norm, next gate quarters and the
  absorbed clear replace the multi-launch chain at hidden 2048 only; the Flash-Next 2560-wide mixer
  on gfx1151 keeps its existing launches and code objects. `hc_pair_decode_oracle --hidden 2048`
  and the `qwen4_hc_h2048_hw` test compare the fused launches with the unfused chain word for word
  on either device.
