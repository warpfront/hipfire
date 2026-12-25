### Engine loop: LFM2.5 dense and MoE text routes

- **Fixed: Shared LFM2 AR lane epochs use compact rows (HIPF-1620).** Each live row maps to its KV and convolution slot, even when cached turns occupy the first slots. Exact rows still run separately.
