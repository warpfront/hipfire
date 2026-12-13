### Changed: Qwen4 35B HC read takes its norm and the paired write's gates in one launch

- **Changed: the 2048-wide HC read (the Qwen4 35B mixer) runs `hyper_norm_gate_k4_outputs_h2048_f32`
  on exact gfx1201, one launch for the read's norm and the paired write's four gate logits (decode
  and 2..=8-row verify; bit-identical output).** The Flash-Next 2560-wide mixer has taken that
  fusion since 0.4.5; the 35B ran `hyper_norm_f32` and the k4 gate GEMV as two launches per HC
  read (160 launches per token). The new entry is the existing kernel body at width 2048, a
  separate export so the 2560-wide entry and its code object are unchanged. `hc_pair_decode_oracle
  --hidden 2048` compares it with the two-launch pair word for word across rows 1..=64.
