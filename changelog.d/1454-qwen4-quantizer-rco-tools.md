### Added: Qwen4 quantizer RCO layer-map packer, asymmetric QXC1 v5 solver, and 1-pass MoE activation capture

- **Added: per-layer RCO packer flags (`--qwen4-layer-map`, `--qwen4-grid-codes`, `--qwen4-expert-down-grid`), `QXC1` v5 (`RECORD_VERSION_MIXED`) per-matrix codec tags with `--down-bits` / `--reuse-gate-up` asymmetric solving in `qwen4-gptq3`, and `--hess-weights acts` (`Q4AC`) 1-pass MoE activation capture (#1454).** Also fixes the `LayerAcc` test literal in `hessian_capture.rs:1849`.
