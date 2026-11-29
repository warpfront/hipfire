### Performance: Inkling-2-Mini on gfx1100 and gfx1151

- **Added: Inkling-2-Mini prefill and decode on the 7900 XTX (gfx1100) and Strix
  Halo (gfx1151), with per-card defaults chosen from measurements.** Both cards run
  the blocked prefill with dense A8 and expert A8 as the default tier (the F16
  tier stays as the control). pp2048 takes 491 ms on the XTX (F16: 674 ms) and
  1,234 ms on the Halo (F16: 1,666 ms). The default `inkling2:mini-mq4-xts` scores
  paired KLD 0.0203 (WikiText-2) and 0.0142 (code24) through the A8 prefill, the
  same bytes on both cards, within the noise of the scalar decode on every cell.
  The decode default is retained PM4 on gfx1100 (13.49 / 14.12 ms per token at
  context 128 / 2K, byte-identical to eager and 18% under the HIP graph's
  16.52 / 17.41 ms) and the incumbent eager decode on gfx1151 (23.54 / 25.82 ms;
  the HIP graph is byte-exact there but no faster at 23.64 / 25.84 ms, so it runs
  only on an explicit `HIPFIRE_REPLAY_BACKEND=hip`, and an explicit PM4 request on
  gfx1151 is refused by name). gfx1201 is bitwise unchanged. A gfx11 load now fails
  closed: when the free VRAM the load can see admits not even the floor
  blocked-prefill rung, it is refused with the byte count instead of serving a
  prefill that cannot hold its working set.
