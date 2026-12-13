### Qwen4: verify tapes on by default for gfx1201 and gfx1151

- **Changed: the Qwen4 retained verify keys (`HIPFIRE_QWEN4_VERIFY_TAPE_ROWS`)
  are now armed for rows 2 to 8 by default on exact gfx1201 and exact gfx1151.**
  Measured against the knob off: R9700 MTP mean5 169 to 197 tok/s (x1.16),
  DFlash x1.06, Halo MTP +8.9%. Greedy text is not byte-identical to the knob
  off on every route: the keys latch the recorded QSA reference, which closes
  the eager split-K / split-KV attention on gfx1151. On gfx1151 Flash-Next
  DFlash2, 21 of 48 k=1 requests give other ids than with the knob `0`
  (HIPF-1062). Other GPUs keep the keys off. An explicit value still wins, and
  `HIPFIRE_QWEN4_VERIFY_TAPE_ROWS=off` (or `0`, or empty) disarms the keys. The
  tile then latches the AR launch reference, which is the recorded QSA
  reference when the AR runs the retained body.
