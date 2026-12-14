### Inkling-2-Mini fwht4/lloyd4 decode through the KT64 FA2 kernel (exact gfx1100)

- **FWHT4 decode on exact gfx1100 now attends through the developer-only
  fwht4 KT64 FA2 kernel** (`inkling2_attn_decode_fa2_fwht4_kt64`,
  `Fa2Bias::Rel`) in the one-row blocked path (`attn_one_row`), with the
  scalar fwht4 kernel as the fallback when FA2 is off. The K/V records hold
  rotated coefficients, so the route rotates Q once before the kernel (the Q
  pre-convert) and inverse-rotates O once after (the O post-invert), exactly
  as the blocked fwht4 prefill arm does. Lloyd4 rides free: the V records
  share the rotated 68-byte `cnorm * TURBO_C4` codec, so no second kernel
  exists. Admission is codec-aware
  (`Inkling2KvCodec::decode_fa2_admitted`): F16 on every blocked-prefill card
  as before, Q4 and fwht4 on exact gfx1100 only, every other packed mode
  scalar (Q8 decode stays on the native FA2 stack). No
  parser/CLI/config/registry change (fwht4 keeps no public
  selector); frozen, graph and retained-PM4 routes stay F16-only by their
  existing checks; multi-row blocked prefill is the separate
  packed-fwht4 entry, and the scalar loop keeps the scalar packed kernel.
  Row-exact stays scalar for every packed mode. HW gates still owed (not run here): the fwht4 FA2 decode
  oracle
  (`gpu_fwht4_fa2_kt64_matches_scalar_fwht4_maps_wrap_bad_slots_and_empty_splits`),
  and model decode-continuation parity (`fwht4_decode_route_parity`) of the
  new route.
