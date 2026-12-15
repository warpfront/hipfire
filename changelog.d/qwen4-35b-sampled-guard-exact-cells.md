### Changed: Qwen4-35B-A3B sampled native MTP is admitted per qualified cell

- **Changed: the sampled-MTP guard is one decision on (GDN format, profile, verify plan, cell qualified).**
  A Qwen4-35B-A3B load takes sampled native MTP only on a cell that passed the row-exact verify qualification;
  every other 35B-A3B load still runs sampled requests as AR, `q8_ef` stays refused and every other profile is
  unchanged. The same decision gates the drafter and prints the load line (`qwen4 native MTP sampled: on|off for the 35B-A3B profile ...`).
  No cell is qualified yet, so behavior is unchanged.
- **Added: a sampled request on a qualified cell verifies with the exact target.** Every native target forward of
  the request (window verify, kept-prefix replay, terminal repair, n-gram takeover) asks for the AR model's rows
  (`NativeExact`), and its windows never offer more rows than the plan's `max_rows`. Greedy requests keep the
  grouped rows.
- **Documented: greedy native MTP on the 35B-A3B profile is not AR-identical on gfx1201 and gfx1151.** Its verify
  rows run the grouped MoE, so tokens can differ from `--spec off` greedy output (more on gfx1201); a sampled turn
  after a greedy MTP turn of the same session is exact given the state it inherits.
