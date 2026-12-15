### Added: hardware acceptance tests for the row-exact 35B-A3B native verify

- **Added: `row_exact_verify_hw`, the bit-exactness gates of the row-exact
  native verify (developer test, `#[ignore]`d, needs a GPU).** G1 compares
  every raw logit word and every wide-hidden row of a native verify window of
  1 to 8 rows with the production AR object (`Qwen4Bundle::forward_token`,
  eager and under its retained tape, on record, replay and with the verify keys
  paused, both ring halves, the 36-token fixture and a 4096-token prefix) and
  runs the grouped recipe as a negative control. G2 checks that, after every
  window width and keep length, a rollback, the RCA window history, an unarmed
  repair and a pending EOS with terminal repair, and a greedy/sampled/greedy
  sequence at one state slot, the next one-row AR forwards equal the sequential
  AR chain. A new `Qwen4Bundle`-level oracle hook
  (`wide_verify_oracle::dev_ar_hidden_row`) reads the AR forward's wide hidden row.
- **Changed: the sampled-law test builds its drafter through the production
  admission and reports batched windows.** `sampled_mtp_distribution_hw`
  now takes its drafter from `build_qwen4_mtp_speculator` (as the loader does)
  instead of the bare drafter, so a cell the product refuses for sampled
  requests fails the test instead of being bypassed, and every arm's report
  line carries `batched_windows` and the window row histogram; a batched or
  adaptive arm with no batched window fails its coverage check.
