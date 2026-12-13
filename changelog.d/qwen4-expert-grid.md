### Features: Qwen4 symmetric RTN experts

- **Added: `hipfire-quantize --qwen4-flash-next --qwen4-expert-grid symmetric`.**
  Every routed expert is written with the symmetric RTN encoder (same qt44 /
  qt53 layout, `z = f16(-8 s)`), without needing an expert-record directory, and
  the artifact metadata records the provenance `rtn-sym`. `asymmetric` (the
  default) is the unchanged production encoder; `--qwen4-expert-codes` implies
  `symmetric`. The bytes equal the records route's no-record fallback.
