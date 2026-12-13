### Fixes: Gemma 4 short prompt reuse on gfx1151

- **Fixed: a short Gemma 4 AR chat turn on gfx1151 reuses the prompt prefix of
  the previous turn again (HIPF-779).** Both prefill loops capture the Q8 KV
  through the last `<turn|>` at the natural end of a prompt that the HIPF-790
  split-exact recipe admits, before decode and without a second forward. Only
  another admitted prompt restores these rows, from their own cache domain; a
  longer prompt, `HIPFIRE_Q8_BATCHED_LEGACY=1`, EAGLE prefill and decoded rows
  never use them. A restored turn gives the same KV bytes and logits as a cold
  prefill.
