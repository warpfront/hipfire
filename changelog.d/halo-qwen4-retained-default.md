### Qwen4 decode

- **Changed: single-GPU Flash-Next (Qwen4) plain-AR decode on gfx1151 takes the retained PM4 default again (HIPF-254 lifted for gfx1151).** Measured against the HIP route on the same binaries, AR decode is about 17% faster at 128 tokens and 13% at 2048, prompt processing is flat and greedy text differs from the HIP route. The recorded tape uses per-head QSA attention. Eager HIP uses the split QSA decode attention (HIPF-663). A load with native MTP attached keeps the retained one-row step too (see the MTP entry); gfx1100 stays on HIP. `replay.backend = "hip"` opts out.
