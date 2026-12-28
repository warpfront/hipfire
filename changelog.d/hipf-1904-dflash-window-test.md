### G12 engine loop

- **DFlash window policy test on the CPU** (HIPF-1904). `DflashWindow` takes
  its device as a type parameter (`DflashDevice`, default `Gpu`), so a
  recording fake of `DflashWindowOps` runs whole steps without a GPU. The new
  tests pin the window call order, the abort of a failed step, the forward of
  the request config, the greedy probe and the greedy step past the cache, the
  request sampling after retirement and the seeded chain accept. Token streams
  do not change.
