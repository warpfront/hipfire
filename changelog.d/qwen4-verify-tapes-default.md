### Qwen4: verify tapes on by default for gfx1201 and gfx1151

- **Changed: the Qwen4-35B-A3B retained verify keys (`HIPFIRE_QWEN4_VERIFY_TAPE_ROWS`)
  are now armed for rows 2 to 8 by default on exact gfx1201 and exact gfx1151.**
  Measured against the knob unset, greedy text and tau are byte-identical:
  R9700 MTP mean5 169 to 197 tok/s (x1.16), DFlash x1.06, Halo MTP +8.9%. Other
  GPUs keep the keys off. An explicit value still wins, and
  `HIPFIRE_QWEN4_VERIFY_TAPE_ROWS=off` (or `0`, or empty) restores the previous
  behavior exactly, keys off and no recorded-QSA reference latched.
