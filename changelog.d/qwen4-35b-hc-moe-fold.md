### Changed: the Qwen4-35B-A3B MoE tail runs as one row kernel at prefill

- **Changed: on gfx1201 the 35B prefill folds the MoE tail into one kernel per
  token.** The combine of the routed rows (ascending-slot F32 fma), the shared
  expert's scaled add, the HC write and the next HC read's norm and gate
  projection used to be four launches and two F32 round trips of the sublayer
  output; `hc_row_fold_moe_k8_gfx1201` is the same arithmetic in the same order
  (top-8, hidden 2048), so the streams, the next F16 row and the gate logits are
  byte-equal to the chain. `HIPFIRE_QWEN4_HC_ROW_FOLD=0` keeps the unfused chain.
