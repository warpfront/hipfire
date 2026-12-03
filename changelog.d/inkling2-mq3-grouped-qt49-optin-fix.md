### Inkling-2-Mini MQ3 grouped core opt-in actually routes (D1)

- **Fixed (opt-in was dead code): the `HIPFIRE_INKLING2_QT49_GROUPED=1` prefill
  re-route never fired.** The `qt49_grouped` predicate in
  `gpu_prefill::experts_rows` required
  `gate_up.awq_scale.is_some()`, but expert `WeightTensor::awq_scale` is
  always `None` (`wt_from_raw` leaves it unset; expert AWQ rides in the
  `gu_awq_ptrs` sidecar tables), so every load silently kept the F16-control
  slow rung — the first ON-arm KLD run was bit-identical to OFF with no
  grouped kernel in the launch inventory. The predicate now gates on the
  width (`MQ3G256V2`) plus the loader's symmetric-experts attestation
  (`body_qt == 49 && expert_symmetric_layers == n_layers` on the arch
  allowlist); the launcher's own `expert_m1_attested` check stays the
  fail-closed backstop. Default behaviour unchanged (opt-in off:
  byte-identical F16-control). The identical flaw shape in the qt48
  predicate is MQ5 scope and untouched here.
