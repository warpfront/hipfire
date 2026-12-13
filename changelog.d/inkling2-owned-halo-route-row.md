### Internal: Halo owned decode closes the route row as a topk + prod pair (lab)

- **The lab-only exact-gfx1151 owned decode program now substitutes the one-launch `inkling2_fz_route_row` with the owned pair `inkling2_fz_route_topk_own_gfx11` (Proven) and `inkling2_fz_route_prod_own_gfx11` (Conditional, the per-layer AWQ scale tables sealed from the loader).** The same HIP source the gfx1100 program loads is built for gfx1151. The split adds 48 launches per token; the incumbent path and every other card are unchanged.
