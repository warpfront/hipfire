### Internal: owned route row

- **Added: a guarded one-launch owned route-row kernel for Inkling-2 (gfx1100, gfx1201).** `Gpu::inkling2_fz_route_row_owned_fused` runs the incumbent's routing, scatter tables and A8 producer as one launch restructured so the AWQ-table load is a wave-uniform, bound-checked entry read that railgun-cert can certify as a sealed table. The launch grid is pinned by `fz_route_row_fused_blocks`. The incumbent kernel and the two-launch owned pair are unchanged; the hardware oracles now compare all three bytewise.
