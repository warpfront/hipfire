### Changes: the Qwen4-35B-A3B producer ships the six-bit trunk

- **Changed: `hipfire-quantize --qwen4-flash-next` now declares the Qwen4-35B-A3B rank-2 trunk attention/GDN projections at MQ6G256V2 (qt 47, 6.25 bpw) instead of Q8F16 (qt 3, 8.5 bpw).** Flash-Next keeps the eight-bit default. The developer knob `HIPFIRE_QWEN4_TRUNK_TIER` gains `q8`, so `mq6` or `q8` picks either rung for any packed profile; any other value keeps the profile default. The loader admits both rungs, so existing Q8F16-trunk 35B artifacts still load unchanged. Results on the GPTQ3 `mq4-xts` artifact, R9700, spec off, alternating A/B/B/A processes with the retained decode body:
  - pp2048: 4,429 to 6,189 tok/s.
  - Decode: 109.8 to 117.4 tok/s at context 128, and 94.1 to 99.7 tok/s at context 2048.
  - Mean KLD against the BF16 checkpoint on the prompt route: code +0.0027 (0.0385 to 0.0412) and WikiText-2 +0.0022 (0.0610 to 0.0633).
  - Greedy battery and chain pass 5/5 with MTP off and auto.
