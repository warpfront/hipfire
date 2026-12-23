### Changed: Strix Halo (gfx1151) 35B exact lanes share stages under HIP 7.17

- **Changed (Strix Halo, gfx1151, ROCm 10.2.0 / HIP 7.17.26434): the 35B single-device exact lanes share the same stages as under HIP 7.16.** Before, a HIP 7.17 load ran every lane stage per lane. The lane oracle passed under HIP 7.17's own compile environment and gate/up objects for AR lanes at 1 to 8 lanes and for native-MTP lanes (cycle, floor and batched routes at 1, 2 and 4 lanes) on the F32 and Q8 GDN states. Flash-Next and multi-GPU lanes under HIP 7.17 still run every stage per lane.
- The gfx1151 35B row-exact verify cells are still not qualified under HIP 7.17, so sampled requests there keep running AR.
