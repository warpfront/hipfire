### Fixes: Gemma 4 prefill

- Use one numerical policy for short Gemma 4 MoE AR prefills on gfx1151. A suffix, including a one-row suffix, now matches a cold prefill under this policy. Cold logits can differ from the previous policy. The cache guard is unchanged.
