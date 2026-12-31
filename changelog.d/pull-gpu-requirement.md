### Added: `hipfire pull` refuses a model your GPU cannot run, before downloading

- **Added: a model that loads only on specific GPUs is checked before it is
  downloaded.** For a tag that needs a particular GPU architecture (and, for
  some, all its experts in one card's VRAM), `hipfire pull` and the auto-pull of
  `hipfire run` compare it with the GPUs this run can use (`hardware.devices` /
  `HIPFIRE_DEVICES` applied) before any download. The architecture and the VRAM
  must both be on the same card. If the machine cannot run the model, `pull`
  stops with a message that names the GPU it needs, the GPUs found, and a model
  that fits. `hipfire pull <tag> --force` downloads it anyway. If no GPU can be
  detected, `pull` warns and continues. `hipfire registry show` prints a
  `requires:` line and `hipfire list` marks such models, for example
  `[gfx1201 only]`. The requirement is built into the client, so the published
  registry format is unchanged and older clients keep reading it.
- `hipfire fit <tag>` reports the same GPU requirement as a failed check, even when the model header cannot be fetched.
