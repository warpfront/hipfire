### Changes

- **PeaceMaker `inkling2_router_f16_set_pm` twin for gfx1100 and gfx1151 (`peacemaker-isa`).** One launch replaces the Inkling-2 decode router's `convert_f32_to_f16` + `gemm_mw16_set_wmma` pair at n=1 (K=2304, M a multiple of 16), with the same F16 round-to-nearest-even conversion, ascending K16 WMMA order and store. Hardware oracle: bitwise identical to the incumbent pair on both arches, including real router weights and rows. gfx1201 stays refused. Emission only; nothing is wired into a decode program yet.
