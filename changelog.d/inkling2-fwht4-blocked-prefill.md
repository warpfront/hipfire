### Inkling2 gfx1100 packed-fwht4 blocked prefill

- **Developer-only Inkling2 gfx1100 fwht4/lloyd4 blocked prefill (no default change).** Multi-row fwht4 staging writer, Q pre-convert / packed fwht4 FA2 / O post-invert attention and delayed commit reuse the blocked body; F16 stays default, Q8 stays explicit opt-in, Q4 and fwht4 have no public selector, one-row fwht4 decode attends through the KT64 kernel on exact gfx1100 when FA2-admitted (scalar otherwise), frozen/graph/PM4 stay F16-only. Cold-start writer ensure included; one-row packed calls take the blocked body.
