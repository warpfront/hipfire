### Added

- Lab-only tiered KV experiments for dense Qwen3.5-family text (#939, #925). A fixed legacy Q8/Q8 device window stages complete blocks from pinned host history during bounded prefill. The oracles check absolute positions and byte identity of full-history controls. No serving defaults or quality guarantees change.
