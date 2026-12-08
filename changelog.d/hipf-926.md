### Features: Qwen4-35B-A3B DFlash2 on the engine loop (gfx1151)

- **Qwen4-35B-A3B `--spec dflash` runs on the engine loop (HIPF-926).** `engine_profile` admits the 35B speculative route when a DFlash2 drafter is armed. Native MTP loads of the 35B stay on `legacy` (HIPF-925). The default loop stays `legacy`.
- **DFlash2 windows on the 35B engine lanes.** `admit_lane_profile` admits 35B external-verify lanes on gfx1151 single-card stores. Each lane verifies its own DFlash2 block, as Flash-Next DFlash2 does (`dflash_windows`).
- **Lane mixed-read capture.** A lane step now captures the hyper-connection mixed read of layer `L + 1` for each target layer `L`, right after that layer's attention HC read, as the singleton forward does. This removes the HIPF-923 holds in `stage_qwen4_lanes`, `stage_lanes_external`, `dflash_windows` and the lane step.
- Added `benchmarks/engine-loop-ab/qwen4-35b-a3b-dflash2.json` (`conc` k = 1, 2, 4, `stateless` and `multiturn`, `--spec dflash`).
