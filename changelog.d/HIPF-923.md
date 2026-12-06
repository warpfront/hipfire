### Features: Qwen4-35B-A3B DFlash2 drafter on the legacy loop

- **`--spec dflash` supports RadixArk's Qwen4-35B-A3B DFlash2 drafter on the legacy loop.** Convert the checkpoint with `dflash_convert --target-config <35B config.json>`.
- **Causal draft block attention (`is_causal: true`):** `DflashConfig::causal` passes a `causal` flag to `attention_dflash_sliding_f32`. When `causal` is true, each draft query hides later block rows. When `is_causal` is absent or false, the kernel keeps the existing bidirectional block bit for bit.
- **Mixed-read target features (`Qwen4Profile::dflash2_mixed_read`):** For Qwen4-35B-A3B, each target layer `L` captures the hyper-connection mixed read of layer `L + 1` instead of the stream mean of layer `L`. Engine lane steps refuse this mode until HIPF-926 adds lane mixed-read capture. The converted drafter stays local because the upstream repository states no license.
