### Inkling-2-Mini Q4 decode through the KT64 FA2 kernel (exact gfx1100)

- **Q4 decode on exact gfx1100 now attends through the developer-only Q4 KT64
  FA2 kernel** (`inkling2_attn_decode_fa2_q4_kt64`, `Fa2Bias::Rel`) in the
  one-row blocked path (`attn_one_row`), with the scalar Q4 kernel as the
  fallback when FA2 is off. Admission is codec-aware
  (`Inkling2KvCodec::decode_fa2_admitted`): F16 on every blocked-prefill card
  as before, Q4 on exact gfx1100 only, every other packed mode scalar. No
  parser/CLI/config/registry change (Q4 keeps no public selector); frozen,
  graph and retained-PM4 routes stay F16-only by their existing checks;
  multi-row blocked prefill is the separate packed-Q4 entry, and the scalar
  loop keeps the scalar packed kernel. HW gates still owed (not run here): the Q4 FA2 decode
  matrix, and model decode-continuation parity of the new route.
