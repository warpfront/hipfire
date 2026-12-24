### Engine loop: LFM2.5 dense and MoE text routes

- **Fixed: LFM2 AR pairs can share prefill and decode even when cached turns occupy the first slots (HIPF-1620).** With joint prefill enabled, a lone arrival can wait up to 1 ms for a peer. The shared forward maps each live row to its KV and convolution slot. Exact rows still run separately.
