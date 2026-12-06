### Perf: Qwen4 lane steps on gfx1151

- **Perf (exact gfx1151 Flash-Next lane steps, default on; HIPF-699): the GDN and QSA
  Cores of several one-row AR lanes run as shared launches, and the PLE key / value
  projections run once over every lane.** Byte-equal to the per-lane launches.
  - GDN: the multi-lane GDN Core admits F32 states on exact gfx1151 (the Flash-Next
    default there). `gated_delta_step_gate_norm128_f32_lanes` (module `gdn_lanes`) is the
    singleton `gated_delta_step_gate_norm128_gfx1151` body with the lane on `blockIdx.z`.
    `HIPFIRE_QWEN4_GDN_LANES=0` restores the per-lane launches. Byte oracle:
    `gdn_lanes_oracle --f32`.
  - QSA: up to 8 q8 lanes of one layer run five launches instead of six per lane
    (`qsa_core_lanes_gfx1151.rs`): decode prologue, pool and select (module
    `qsa_lanes_gfx1151`), the q8 split-KV partial (module `qsa_decode_splitkv_q8_lanes`)
    and the incumbent merge over the lanes' rows. The select lane kernel is the fused BF16
    selector, whose selection and mirror bytes equal the per-lane PM score / select pair's.
    `HIPFIRE_QWEN4_QSA_LANES` now defaults on for exact gfx1151; `=0` restores the
    per-lane launches.
  - PLE: `FeatureFlags::qwen4_lane_ple_project_enabled` includes exact gfx1151, and a
    gfx1151 single-device row-twin proof (`GFX1151_PLE_PROJECT_RECEIPT`) admits the stage,
    so a step of 2+ lanes projects the PLE key / value rows with one row-exact BF16 launch
    per weight instead of one per lane.
  - The QSA lane grouping on every arch now declines ops with an image mRoPE or a
    sequence-parallel select, which no lane kernel twins.
  - Measured on halo (Flash-Next mq4-xts, `fn_lane_oracle --bench 24` with a stage clock):
    the k=4 lane step drops from 61.3 to 57.2 ms (GDN core 5.20 to 3.89 ms, QSA core 4.62
    to 2.92 ms, PLE 1.38 to 0.54 ms); at k=8 the QSA core drops from 9.40 to 4.32 ms.
    k=1 is unchanged. Lane logits and state bytes equal the singleton forward
    (`fn_lane_oracle`, k=2/4/8).
