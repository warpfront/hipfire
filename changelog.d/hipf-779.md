### Fixes: Gemma 4 prefill

- Restore short Gemma 4 MoE AR prompt reuse on gfx1151. Both loops capture prompt KV at the natural end of prefill, without a second forward. Only another short prompt with the same prefill recipe can reuse these rows.
