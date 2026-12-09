### Qwen4: verify tapes on by default for gfx1201 and gfx1151

- **Fixed: on exact gfx1151 the default verify keys (`HIPFIRE_QWEN4_VERIFY_TAPE_ROWS`
  unset) follow the AR launch reference (HIPF-1062).** Before, the default latched
  the recorded QSA reference on every decode tile. A recording closes the eager
  QSA split-KV decode attention, so on a load whose AR runs eager (Flash-Next
  DFlash2, engine-loop loads with the retained default withheld) the singleton
  gave other greedy ids than with the knob off, and the engine lanes did not
  match the singleton. Now such a load keeps the eager reference and admits no
  key, as with the knob off. A load whose AR runs recorded keeps the keys. An
  explicit knob value and gfx1201 are unchanged.
