### Raon engine lanes

- **Raon-1-mini on gfx1151:** The opt-in engine loop can share one target
  forward across AR requests or greedy DFlash2 windows. Each lane keeps its
  own latent cache, recurrent state and convolution history. Exact requests
  use the singleton path. The default loop stays on legacy.
- Raon stages at most `max_batch_tokens` lanes. A budget below two
  keeps requests on the single-request path.
- Raon renders queued prompts at assignment, including prompts with an
  empty `messages` array. DFlash2 fits the same token budget as a single
  request and checks the trailer separately.
- After a Raon decode, verify or trim error, the engine synchronizes the
  device without resetting a peer's prompt. A failed drain quarantines
  both the device and the runner.
- Raon and Qwen4 now discard DFlash2 feature rows past a stop before
  the next draft on that lane.
