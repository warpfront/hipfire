### Raon engine lanes

- **Raon-1-mini on gfx1151:** The opt-in engine loop can share one target
  forward across AR requests or greedy DFlash2 windows. Each lane keeps its
  own latent cache, recurrent state and convolution history. Exact requests
  use the singleton path. The default loop stays on legacy.
