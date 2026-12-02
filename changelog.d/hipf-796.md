### Fixes: Gemma 4 prefill

- Disable short Gemma 4 AR prompt reuse on gfx1151 when the legacy batched Q8 route is active. That route can produce different KV bytes after a split.
