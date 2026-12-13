### Fixes: Gemma 4 short prompt prefill is split-exact on gfx1151

- **Fixed: a short Gemma 4 AR prompt prefill on gfx1151 now gives the same KV
  bytes and logits when a later prompt resumes from its prefix (HIPF-790).** The
  gfx11 WMMA sums attention keys in pairs, so a prompt row at an even position
  read the value of the masked next row. The batched prefill attention has
  row-exact entries that add this diagonal key outside the WMMA. Prompts that end
  inside the first 256-row chunk (26B-A4B MQ4, Q8 KV, default width) take F16
  WMMA projections at every row count on both prefill loops. On the HIPF-791
  prompt set, cold logits are closer to the single-row path than before. Cold
  prefill time stays within ±2% for prompts of 2 or more rows. A one-row prompt
  or suffix takes the batched route too, about 26 ms against 19.5 ms for one
  decode step. `HIPFIRE_Q8_BATCHED_LEGACY=1` keeps the previous path
  (HIPF-796).
