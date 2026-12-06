### Fixed: the first Qwen4-35B decode step on RDNA4 no longer compiles the split-K attention

- **Fixed: the fp8 split-K QSA decode module is in the gfx1201 kernel inventory.** The
  module was registered for gfx1151 only, so on gfx1201 it was never compiled before
  ready: the first decode step of a Qwen4-35B-A3B request compiled it (about 0.75 s on
  an R9700) whenever the kernel cache did not hold it yet, which is every fresh install
  and every fresh `HIPFIRE_HOME`. Short greedy MTP runs paid that stall inside their
  measured decode time, which read as a ~20% MTP regression. The module now compiles
  with the rest of the inventory at load, on gfx1151 and gfx1201.
