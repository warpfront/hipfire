### Inkling2 gfx1100 packed-Q4 blocked prefill

- **Developer-only Inkling2 gfx1100 Q4 blocked prefill (no default change).** Multi-row Q4 staging, packed Q4 FA2 attention and delayed commit reuse the blocked body; F16 stays default, Q8 stays explicit opt-in, Q4 has no public selector, one-row Q4 decode attends through the KT64 kernel on exact gfx1100 when FA2-admitted (scalar otherwise), frozen/graph/PM4 stay F16-only. Cold-start writer ensure included; one-row packed calls take the blocked body.
