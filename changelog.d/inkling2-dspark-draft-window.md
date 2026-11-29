### Changed: Inkling-2-Mini DSpark draft window

- **Changed: the packed DSpark draft runs on fused, bandwidth-bound kernels.** The tower GEMMs, the
  post-projection, add-norm, tap mix, Markov step and fold now use `rdna_compute::dspark_tower` and a
  4-bit-bounded exact pick instead of ~250 launches per window. The draft window (K=3, all-accept) goes from
  6.7 / 7.5 / 22.2 ms to 2.4 / 2.6 / 5.3 ms on gfx1201 / gfx1100 / gfx1151. Proposals are bit-identical to the
  previous launch chain, which stays as `TowerRoute::Chain` for the parity test. No speculation is enabled by
  default.
