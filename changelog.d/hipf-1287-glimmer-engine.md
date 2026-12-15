### G12 engine loop

- **Muse Glimmer AR runs on the engine loop** (HIPF-1287). With
  `generation.engine_loop = engine`, a Glimmer AR turn (arch 14,
  `glimmer_ar`) runs through the engine's `MeshFamily` runner on a one-owner
  mesh. The family runs the legacy forwards unchanged: the legacy prefill
  chunk grid and the decode step, with the legacy argmax kernel for greedy
  picks. The wire keeps the legacy Harmony channel router, stop set, ATEM
  tool-call terminal and assistant-turn cache. The sampler keeps the legacy
  AR rule: temperature, top-k and top-p, no penalty and no min_p. A turn whose
  prompt strictly extends the committed conversation continues the live
  state, as the legacy prefix reuse does. `auto` keeps Glimmer on the legacy
  loop. The legacy `done` now reports `prefill_tokens` and `cached_tokens`.
- **Muse Glimmer DFlash runs on the engine loop** (HIPF-1287). A load with
  the Glimmer DFlash drafter attaches it as the engine's speculator
  (`glimmer_spec`, drafter `dflash`). Each window is the legacy window: the
  drafter forward over the captured target rows, one verify of the seed and
  the drafts, the greedy or `ChainSampled` accept, and the commit of
  `accepted + 1` rows. The request-local profit guard keeps its probes and its
  retirement to AR inside the speculator. An AR request on a DFlash load
  (for example `min_p`) keeps the legacy loop and reports `engine_to_legacy`.
  The legacy gen_start of a greedy turn on a DFlash load now names
  `glimmer_spec`.
- **Muse Glimmer engine lanes** (HIPF-1287). With `serve_vmm_batch` on the
  engine loop, each decoding request of an AR load moves into a lane of a
  lane-major Q8 KV arena of the resident context. An epoch with two or more
  shared rows runs one forward over all of them. `serve.batch_exact = off`
  (default) shares greedy, seeded and sampled rows; `greedy` and `seeded` keep
  exact-class rows, and a lone row, on the singleton decode over the lane's
  KV. A DFlash load stages no engine lanes.
- **engine_loop_ab: Glimmer DFlash judgment** (HIPF-1363). The harness
  does not compare `dflash_profit_ratio`, because it is a wall-time ratio.
  The new route key `legacy_spec_eos` (intended diff 8) accepts the terminal
  EOS that the legacy Glimmer speculative window commits and counts. The
  legacy Glimmer AR loop and the engine do not commit it.
