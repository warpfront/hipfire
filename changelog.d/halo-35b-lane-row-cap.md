### Changed: Strix Halo (gfx1151) Qwen4-35B-A3B MTP lanes at 3 and 4 clients

- **Perf (default on; Strix Halo, gfx1151; Qwen4-35B-A3B native-MTP serve lanes): a decode step with 3 or 4 clients keeps every client's verify rows within one 8-row pass.** Before, each client drafted to its own depth. Such a step usually carried 12 to 18 rows, so it ran in two passes, which cost about twice as much. The cost also made the AR floor move clients to plain AR for the rest of the request. Measured on the 35B (greedy, 256 tokens per client, mean of 5 fresh processes, end to end):
  - 3 clients: 100.5 → 112.3 tok/s on prose-like prompts, 107.6 → 144.7 on code, JSON and math, 100.4 → 117.1 on a mix;
  - 4 clients: 115.5 → 131.0, 113.4 → 147.7 and 111.8 → 131.8;
  - steady decode with 4 clients: 130 to 132 → 139 to 159 tok/s.

  At 3 and 4 clients, MTP lanes are now at least as fast as AR lanes on every prompt set measured: within 1.1% on prose-like prompts, up to 34% faster on code. One and two clients, and five or more, are unchanged. Every client's tokens are unchanged. Flash-Next lanes keep their previous plan, because the cap was measured on the 35B only. `HIPFIRE_QWEN4_LANE_ROW_CAP=0` restores the previous plan.
