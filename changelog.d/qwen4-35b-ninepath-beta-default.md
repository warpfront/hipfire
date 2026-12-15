### Changed: BF16 ninepath follows beta default admission on gfx1100 (Qwen4 35B)

- **Changed: the BF16 ninepath routed down (`gemv_mq4g128v2_moe_ninepath_d4_bf16rt`)
  uses beta's default admission on gfx1100 in both AR decode and row-exact
  verify.** The `HIPFIRE_QWEN4_MOE_NINEPATH` opt-in added earlier in this stack
  is removed; there is no env switch for this arm. On a 7900 XTX (greedy,
  128 tokens, medians of 3) AR decode measured 96.6 tok/s with ninepath
  against 93.9 tok/s for the four-launch chain. Head-vs-beta on the same
  host and artifact (`qwen4-35b-a3b-sym.hfq`, `bench --matrix --pp 8192
  --tg 32`, medians of 3): prefill 3989 vs 3680 tok/s, tg32 decode 94.6 vs
  98.5 tok/s. The Q8 i8 prepare hoist in the trunk projection group is
  restricted to gfx1100/gfx1151; gfx1201 keeps per-call quantization until
  the reuse path is validated there.
