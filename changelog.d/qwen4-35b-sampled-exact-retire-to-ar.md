### Added: a sampled 35B request on a row-exact cell retires to AR on counts

- **Added: deterministic retire-to-AR for sampled Qwen4-35B-A3B requests on a row-exact cell.** The AR floor stays off
  for sampled requests (their seeded text must not depend on wall time), so a request whose exact windows cannot beat
  AR would otherwise keep losing. It now retires to the sampled AR step when no draft depth's expected tokens per AR
  token (decayed acceptance counts, per-arch window-cost prior) exceeds 1, or when its committed tokens fall below the
  prior-priced break-even at an epoch checkpoint. It re-enters after a count of AR tokens (2% scout share of the
  shortfall) with a fresh epoch, and a new think block starts one. No clock enters the decision, so the same seed and
  tokens make the same choices on every run; every window, AR or native, samples the exact target. No cell is
  qualified yet, so behavior is unchanged.
