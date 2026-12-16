### Fixes: DFlash2 converter with null `num_target_layers`

- **`dflash_convert` no longer panics when a DFlash2 drafter config carries `num_target_layers: null`.** The converter now takes the layer count from the target model via the new `--target-config <target dir|config.json>` option (reads `num_hidden_layers`, including under `text_config`) and stores the resolved value in the HFQ metadata as before, so the runtime loader is unchanged. If the field is null/absent and no target config is given, it exits with a message naming `--target-config`.
