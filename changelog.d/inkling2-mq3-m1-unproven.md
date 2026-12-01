### Inkling-2-Mini MQ3 one-row decode twin (D1 step 4, proof FAILED)

- **Added (opt-in, default off, UNPROVEN): the EXPERT-M1-qt49 one-row decode
  twin behind `HIPFIRE_INKLING2_QT49_M1=1`.** New
  `kernels/src/moe_grouped_qt49_a8_sym_m1.hip` (SIMT twin mirroring the
  qt44 M1: same grid/ABI/tile-run/LDS shape, 104 B groups, 3-bit
  LSB-first expand to nibbles, unsigned-L + signed-Hn planes,
  `-4*s` seed), new `expert_m1_qt49` product selector in
  `moe_grouped_qt49_a8.rs` (exact gfx1100 + symmetric attestation +
  flag, with bind counters), its hook in
  `grouped_qt49_gemm_prepared`, and new oracle example
  `moe_grouped_qt49_m1_oracle` (twin vs incumbent bitwise, twin vs CPU
  recompute, per-entry planted-defect controls, bind-count proof).
- **Proof status: FAILED.** The twin runs (45-55 us vs incumbent
  ~52-83 us) and binds exactly the decode tuple, but mismatches the
  incumbent and the CPU reference bitwise (0/128 exact) on gate_up.
  Isolated this far: weight bytes, X bytes, nibble-expand, LDS split,
  `sudot8` intrinsic semantics, and the DPP reduce all check out
  individually; the composed twin still diverges. Decode stays on the
  scalar slow path (proven coherent by serve); no `admit_row` change.
  Full evidence and the precise open question are recorded in
  `docs/plans/local/inkling2-mq3-m1-review-package-2026-12-01.md`.
