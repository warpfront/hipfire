### Assessed: tight-grid + NOLDS already default at 35B decode dims (no change)

- **Assessed, no code change.** At the exact Qwen4-35B decode geometry on
  gfx1100 the tight-grid + NOLDS levers are already the default path: the
  routed gate/up binds the NOLDS kernel unconditionally at m==1024/k==2048
  with grid m/2 (`gemv.rs`, `use_nolds` has no env gate), the hfq4 gate/up
  tight grid already defaults on for gfx1100, and the ninepath / k512r2
  grids are tight by construction. The remaining opt-in tight flags
  (`HIPFIRE_MOE_DOWN_TIGHT_GRID`, `HIPFIRE_MQ4V2_DOWN_TIGHT_GRID`,
  `kernel.mq4v2_gate_up_tight_grid`) do not fire on this artifact's decode
  path (routed down is mq4g128v2 expanded, fused away under ninepath; the
  generic gate/up branch is dead at these dims), so no new switch was added
  and no default was flipped. Smoke with the existing flags forced on stays
  coherent; served validation runs once over the finished lever stack.
