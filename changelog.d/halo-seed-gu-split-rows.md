### Added

- **Added (Qwen4 35B-A3B on gfx1151): a seed-matched split gate/up kernel for the few-row MoE stage.** `gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt` keeps the batched split kernel's launch shape and gives each row's gate and up values the bits of one single-row decode launch: the gate chain now starts on its first term, as the single-row kernel's does, and both stored values are rounded through BF16 in the store. The kernel is compiled before the model is ready on exact gfx1151 and is not yet selected by any route. A lab test checks it against single-row launches on the device.
