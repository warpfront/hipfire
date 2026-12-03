### Added: Inkling-2 retained window executor (opt-in, off by default)

- **Added: the retained executor of the fixed-eight target verify window
  (`window_replay`).** It records the eight-row forward once per full-equality
  `WindowKey` and replays it as one checked, retired PM4 submission on the
  load's single prepared indirect buffer: a warm window fixes the body-only
  census, two recordings at distinct increasing positions are compared (symbol,
  owning code object, grid, block, LDS, padded kernarg bytes) and must yield
  zero position bindings before the calibrated prepare, and every warm or record
  window is a real window whose outputs are consumed. A key or layout change is a
  miss; a recording that does not qualify only declines the tape after a
  successful body. Failures after the stage began are classed by retirement
  proof (restore-capable `NeedsReset`, or `Quarantined` with no GPU rollback)
  and never re-forward the ticket. The load's PM4 slot now holds one exclusive
  owner, the one-row C1 tape or a window tape, handing over by proving the queue
  idle and re-arming the controller; the one-row C1 tape, plain AR and default
  dispatch are unchanged, and the executor is only reachable through the
  explicit `enable_window_tape` opt-in.
