### Inkling-2-Mini Q8 decode through the KT64 FA2 kernel (exact gfx1100)

- **Q8 decode on exact gfx1100 now attends through the developer-only Q8_0 KT64
  FA2 kernel** (`inkling2_attn_decode_fa2_q8_kt64`, `Fa2Bias::Rel`) in the
  one-row blocked path (`attn_one_row`), with the scalar Q8 kernel as the
  fallback when FA2 is off. Admission is codec-aware
  (`Inkling2KvMode::decode_fa2_admitted`): F16 on every blocked-prefill card
  as before, Q4 and Q8 on exact gfx1100 only, every other packed mode scalar.
  No parser/CLI/config/registry change (Q8 keeps its existing explicit opt-in;
  Q4 still has no public selector); frozen, graph and retained-PM4 routes
  stay F16-only by their existing checks; multi-row blocked prefill and the
  scalar loop keep the scalar packed kernels (no prefill change). Row-exact
  stays scalar for every packed mode. HW gates still owed (not run here):
  the Q8 FA2 decode oracle
  (`gpu_q8_fa2_kt64_matches_scalar_q8_maps_wrap_bad_slots_and_empty_splits`),
  and model decode-continuation parity (`q8_decode_route_parity`) of the new
  route.
