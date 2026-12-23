### G12 engine loop

- **Qwen3.5 text AR runs on the engine loop** (HIPF-1286). With
  `generation.engine_loop = engine`, a single-device Qwen3.5 text AR turn
  (arch 5 dense and arch 6 MoE, `qwen_ar`) runs through the shared
  `MeshFamily` runner on a one-owner mesh. The family runs the legacy
  ordinary prefill chunking and single-token decode unchanged. It preserves
  DeltaNet resume checkpoints, adaptive KV downshift and reset, and the
  ChatML wire protocol with assistant-turn replay. Requests with logprobs,
  active budget alerts or active tool grammar keep the legacy loop and
  report `no_admission`. `auto` keeps Qwen3.5 on the legacy loop.
- **Qwen3.5 DFlash and MTP run on the engine loop** (HIPF-1286). With
  `generation.engine_loop = engine`, a single-device Qwen3.5 load with a
  DFlash drafter or MTP sidecar runs through the shared engine loop
  (`qwen_dflash`). Both drafters share target parts with `Qwen35Bundle` and
  run the legacy verify, Railgun and MTP kernels unchanged. The engine owns
  whole-prompt exact reuse, divergent-render DeltaNet checkpoint resume,
  abort-session retention and the driver-owned speculative floor (`floor`
  in `done`).
- **Qwen3.5 concurrent AR engine lanes** (HIPF-1286). With `serve.vmm_batch`
  on the engine loop, a single-device Qwen3.5 AR load stages per-lane VMM KV
  and DeltaNet owners in the shared runtime `LaneStore` (`DescriptorSwap`).
  Parking and unparking swap owners with zero GPU copies, and a turn-start
  DeltaNet snapshot lets cancelled lane turns rewind to their committed prior
  turn. `serve.batch_exact = off` (default) decodes all active rows in one
  shared `run_layers_slots` pass so weights read once per epoch. `greedy` and
  `seeded` keep exact-class rows on the singleton decode path. A load with a
  drafter stages no engine lanes in Slice 1, and it does not fall back to the
  legacy VMM lanes: its concurrent DFlash/MTP requests run one at a time until
  HIPF-1597. Only a load whose default engine route is declined keeps the
  legacy VMM lanes.
- **engine_loop_ab: Qwen3.5 load and floor judgment** (HIPF-1286). The
  harness ignores `spec_us_per_token` (a wall-time rate), `floor.source`
  (cold vs cached floor snapshot provenance) and `floor.cold_windows`
  (first-use graph/JIT/VMM timing counter) while keeping every numeric and
  decision field of `floor` strictly compared. On `load`, live free-RAM
  `card_cap` (and the `card <N>` clause of `load_summary`) is normalized so
  unified-memory page churn does not flake the comparison.
