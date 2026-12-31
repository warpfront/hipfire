### Fixed: released clients keep reading the published model registry

- **Fixed: the Qwen3.8-27B DFlash VRAM floors no longer need a registry
  field.** The 18 GiB floor of the `qwen3.8:27b-mq3*` tiers and the 28 GiB
  floor of the `qwen3.8:27b-mq5*` tiers are now built into the client, so the
  registry no longer carries `dflash_min_vram_gb`. Older clients (0.4.7, 0.4.8)
  rejected the whole registry over that unknown field and stayed on their old
  copy; they can read it again once it is published. Nothing changes when you
  run these tiers: `dflash_mode auto` still pairs the draft only at or above
  the floor, `hipfire fit` reports the same, and an explicit `dflash_mode on`
  still loads it. A registry cached by an earlier build of this release still
  loads.
