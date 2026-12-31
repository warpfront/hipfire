### Added: NemoChonk source-exact MXFP4 conversion

- **Added: `--format nemochonk` with `--trunk-quant q8f16|bf16`.** The converter writes architecture id 27, repacks source-exact MXFP4 expert pairs as HFP4G32 without changing decoded values, preserves the other text tensors, and records omitted training/vision tensors in its provenance. Unsupported tensor layouts are refused instead of silently re-quantized.
