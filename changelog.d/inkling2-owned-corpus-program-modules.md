### Fixed: Inkling-2 owned decode builds its receipt corpus on a fresh kernel cache

- **Fixed: the first-load receipt-corpus build of the Inkling-2 owned decode
  program no longer depends on which kernels the warm-up token happened to
  compile.** Before spawning `railgun-jit-corpus from-cache`, the owner now
  compiles and loads every module the program's checked node list names, from
  the same registry entry the subcommand keys the hot cache by. On gfx1201 the
  expert-sorted prefill producers stopped compiling the grouped SiTU rotate
  producer during warm-up, so a fresh cache refused the Q8 program and the
  owned route declined for the load. A module no registry entry serves is now
  the decline reason, named. Kernels, programs and outputs are unchanged.
