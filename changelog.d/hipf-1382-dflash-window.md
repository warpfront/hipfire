### G12 engine loop

- **Shared DFlash window policy** (HIPF-1382). The engine's Muse Glimmer
  DFlash speculator is now `hipfire_runtime::dflash_window::DflashWindow`.
  The runtime owns the window sequence (draft, verify, accept, commit and
  rewind), the greedy and `ChainSampled` accept, the emit cap and the
  producer floor: the request-local profit guard (`DflashProfitGuard`, moved
  from the Glimmer crate), its probes, the retirement to AR steps and the
  greedy AR step past the cache. The Glimmer crate keeps only typed
  operations (`GlimmerDflashOps`): prefill with capture, draft, verify with
  capture, capture commit, rewind and the capture-aware AR step. Token
  streams, `cycles`, `tau` and the guard fields do not change.
