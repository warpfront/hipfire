### Added

- Lab builds can opt into single-GPU Qwen4-35B-A3B greedy AR lanes on gfx1100 with `HIPFIRE_QWEN4_GFX1100_AR_LANES=1`. The route is limited to one to four lanes with Q8 VMM QSA, Q8 GDN, and resident packed experts. Production admission and defaults are unchanged.
- When the optional store would displace resident experts, the load declines it and preserves the singleton's placement budget.
