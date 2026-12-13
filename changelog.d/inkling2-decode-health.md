### Fixes: Inkling-2-Mini decode never retries a failed step on the same prefix

- **Fixed: after a Redline PM4 (or HIP graph) replay failure on Inkling-2-Mini, the
  next step no longer falls to the HIP graph or the eager decode on a
  half-written prefix.** The decode state now carries a health latch. A step
  that fails after its input was staged leaves the state `NeedsReset`, and every
  decode entry point (the served and tapped one-row steps, the eager decode,
  the prefill and the verify-window open) refuses with a typed error before it
  runs anything. Only a successful session reset, after its fills are joined,
  clears it; the host cursor now moves only after that reset succeeds. A failed
  join or release leaves the state `Quarantined`: no step, no reset, and the
  fail-closed rollback reports `rolled_back: false` without any device call. The
  served turn already aborted on such an error and reset at its next turn start,
  so a healthy run is unchanged (PM4 tape and IB digests are untouched).
