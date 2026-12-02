### Performance: chunked greedy argmax in the shared CPU sampler

- **Faster greedy token pick on the host sampler.** `llama::argmax`, the
  `temperature 0` pick and the degenerate fallback of every CPU sampling path
  (Qwen3.5/3.6/3.8, Qwen4, Inkling-2, Gemma4, and the other engines that call
  it), now scans the logits row in 256-wide chunks with 8 independent running
  maxima instead of a scalar index-carrying fold. The result is exactly the
  previous one: the first maximum among the finite logits wins, NaN and
  +-infinity are never selected, and an empty or all-non-finite row returns
  index 0. On a 200,058-logit row the pick is about 12x faster, which removes
  most of the host time between decoded tokens at `temperature 0`. Covered by
  a unit suite that compares against the old scalar fold on 6,607 adversarial
  rows, chunk-boundary ties, NaN/+-inf/signed-zero rows and every registry
  vocabulary size.
