### Speculative decoding: Inkling-2-Mini paired DSpark head (explicit, greedy)

- **Added: the `dspark` registry slot on `inkling2:mini-mq4-xts`, plus docs and `hipfire fit` reporting.**
  The artifact C trunk now declares its paired draft head `inkling2-mini-dspark.hfq`
  (`hipfire pull inkling2` fetches it; it is never a standalone trunk). `--spec mtp`,
  `speculation.mtp = on` and `--spec dspark` attach it through the MTP stack
  (route `mtp`, mechanism `dspark`, K<=7); the loader also accepts `<stem>-dspark.hfq`
  beside a non-`.hfq` trunk such as `inkling2-mini.mq4-xts`. `auto` and `off` stay AR (no
  measured floor, `mtp_measured_ar_floor = false`). The explicit route is exact for greedy
  and slower than AR (gfx1201 ~70 vs 108 tok/s, gfx1100 46.5 vs 72.4, gfx1151 31.8 vs
  41.9) and withholds the PM4 default while attached (logged); sampled requests are
  verified by rejection sampling (see the sampled-speculation entry). `hipfire fit` reports
  the mechanism and `mtp_measured_ar_floor`.
