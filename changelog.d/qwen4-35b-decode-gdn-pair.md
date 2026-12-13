### Changed: the Qwen4-35B-A3B decode GDN step runs as one pair-block kernel

- **Changed: on gfx1201 the 35B single-token decode runs each layer's GDN recurrence, its
  gated RMSNorm and the output projection's rotation in one block per head pair.** The
  per-head `gated_delta_step_gate_norm128_q8` spent most of its 15.7 us on serial latency:
  the gated norm's sum of squares read one LDS value per iteration behind a wait, the
  state row was reloaded and re-dequantized in every pass, the gated norm and the
  requantization ran one after the other, and the head-pair rotation went through global
  memory, a fence and an arrival counter. `gated_delta_step_gate_norm128_q8_pair` keeps every
  float expression, fused multiply-add and serial reduction order of that kernel, so the
  Q8 state (codes and scales), the gated output and the rotation are byte-identical; only
  the schedule differs (state row and scalars loaded up front, the dequantized row held in
  registers, the norm and rotation computed by an extra wave from LDS while the row threads
  requantize). It applies only to the 16 key / 32 value head Q8 geometry on exact gfx1201;
  Flash-Next (48 value heads) and every other route keep the per-head kernel.
