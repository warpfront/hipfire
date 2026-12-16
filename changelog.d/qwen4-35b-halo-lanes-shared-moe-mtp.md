### Changed: Qwen4-35B-A3B gfx1151 lanes share the MoE and run native MTP again

- **Changed (Qwen4 35B-A3B on gfx1151 lanes): the MoE stage runs once over all rows again** on a single-device load whose experts are resident packed and whose router and shared expert bind BF16 / Q8G256. The lane proof table has a 35B-only row for that route: with the seed-matched few-row gate/up the shared MoE is byte-identical to the singleton's one-row MoE on both the Q8 and the F32 GDN state, 1 to 8 lanes. Any other 35B expert binding and the PP / EP topologies keep the MoE per lane (#1360).
- **Changed: the 35B's native-MTP lanes are no longer refused on gfx1151.** Their verify windows now commit the AR singleton's ids at 1, 2 and 4 lanes on every route.
- **Known, unchanged:** on the Q8 GDN state a 35B lane whose prompt is 2048 tokens long diverges from the singleton at prefill even with every lane stage per lane, so it is not caused by the shared MoE (open).
