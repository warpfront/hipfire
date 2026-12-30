### G12 engine loop

- **Qwen3.5 DFlash on the shared DFlash window policy** (HIPF-1900). The
  singleton Qwen3.5 `DflashSpeculator` now runs each window on
  `hipfire_runtime::dflash_window::DflashWindowPolicy`. The policy owns the
  window sequence, the verify width and emit cap (`EmitCap::Verify`: verify
  `min(adaptive block, max_emit)` rows, accept at most `max_emit - 1`
  drafts), the greedy accept and the adaptive verify block with its log line.
  The family selects its sampled accept (`WindowPick::Family`: the DFlash2
  selector's `q`-rejection). The fused `spec_step_dflash_with_railgun_parts`
  is now five typed operations in the arch crate: draft (railgun segment,
  lookup splice, n-gram override), verify (DeltaNet snapshot, GDN tape,
  retained-PM4 retry), greedy picks, sampled accept and commit (hidden
  scatter, GDN replay). `spec_step_dflash` calls the same operations. The
  sampled accept takes its cap as an explicit argument: the singleton passes
  the policy cap, the fused `spec_step_dflash` its caller's. Muse Glimmer keeps
  `DflashWindow` (`EmitCap::WholeBlock`, `ChainSampled`, producer floor);
  `DflashWindowOps` is split into `DflashWindowSteps` (the window operations)
  and `DflashWindowOps` (prefill and AR step). The Qwen3.5 driver floor
  (`DriverFloor`), the token streams, the adaptive-B log and the cycle trace
  do not change.
