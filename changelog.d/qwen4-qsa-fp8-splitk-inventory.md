### Fixed: the first Qwen4-35B request on RDNA4 no longer compiles kernels after ready

- **Fixed: the fp8 split-K QSA decode module is in the gfx1201 kernel inventory.** The
  module was registered for gfx1151 only, so on gfx1201 it was never compiled before
  ready: the first decode step of a Qwen4-35B-A3B request compiled it (about 0.75 s on
  an R9700) whenever the kernel cache did not hold it yet, which is every fresh install
  and every fresh `HIPFIRE_HOME`. Short greedy MTP runs paid that stall inside their
  measured decode time. The module now compiles with the rest of the inventory at load,
  on gfx1151 and gfx1201.
- **Fixed: the A8 expert chain modules (`qwen4_moe_ep_a8_gfx12`,
  `qwen4_moe_rotate128_i8_gfx12`) are in the gfx1201 kernel inventory.** They are the
  35B-A3B default prefill and MTP verify expert route on gfx1201 but were registered
  nowhere, so the first prefill of a request compiled them after ready. With these three
  modules a cold-cache 35B-A3B load on gfx1201 compiles nothing after ready (gfx1100
  and gfx1151 already did not).
