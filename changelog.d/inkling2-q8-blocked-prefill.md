### Inkling2 gfx1100 packed-Q8 blocked prefill

- **Developer-only Inkling2 gfx1100 Q8 blocked prefill (no default change).** Multi-row Q8 staging, packed Q8 FA2 attention and delayed commit reuse the blocked A8/A8 body; F16 stays default, Q8 stays explicit opt-in, decode stays scalar, frozen/graph/PM4 stay F16-only. Cold-start writer ensure and tail-peel trace guard included.
