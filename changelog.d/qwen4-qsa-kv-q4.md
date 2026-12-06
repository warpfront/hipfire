feat(qwen4): 4-bit QSA K/V (`--kv-mode q4`) for gfx11/gfx12

A new `QsaKvFormat::Q4` (and `KvMode::Q4`) stores the QSA K/V rows as
32-element groups of one f16 scale and 32 packed 4-bit codes (18 B per
group, half the Q8_0 code width); the index keys stay BF16. On the 35B
A3B this is 8,960 B per token over the 10 QSA layers instead of
14,080. Four kernels twin the q8 ones: the gfx1100 hg4-lite prefill
attention (`indexed_attention_attention_q4_batched_hg4_lite`, plus the
generic q4 attention family), cache append, decode prologue and the
split-KV decode partial. The codec is lossy and has no KLD pin yet; it
is opt-in and never selected by `auto`.

Measured on gfx1100 (35B A3B, shipped MQ4 artifact, one fresh load
each): 1M prefill 1419 vs 980 tok/s (q8), filled 1M decode 38.0 vs
26.4 tok/s, filled 500k decode 53.7 vs 38.4 tok/s, with 23/40 expert
layers resident at 1M instead of 10/40.
