### Qwen4-35B-A3B: rank-reduced MTP draft head

- **Changed: the Qwen4-35B-A3B native MTP draft ranks a 2-bit copy of its MQ6 `lm_head` and re-scores the copy's top 8 candidates exactly against the full head, instead of reading all 397 MB of the full head for every draft token.** This is Flash-Next's `mq2r` draft head (requantized at load from the loaded head, no sidecar) instantiated for hidden 2048: a K = 2048 MQ6G256V2 exact re-score kernel joins the K = 2560 one. Verify keeps the full head, so output text is unchanged. Flash-Next and every other path are untouched.
