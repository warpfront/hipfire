### Inkling-2-Mini MQ6 rung (qt47 experts): grouped W6A8 core, `-xts` + `-bases` files

- **MQ6 (qt47, 200 B/group) symmetric experts served through a grouped W6A8
  expert core + one-row M1 twin.** Added `quantize_mq6g256v2_symmetric`
  (mid-32 grid) with header/roundtrip unit tests, `--mq6v2-symmetric`
  (arch-24 only, requires `--dense-qt44`), `mini_mq6` layout +
  `qt47-padded-awq-v1` + write-time census carve-out, and loader
  certification (`dense_qt`, retained-unembed rule, F16-control routing +
  retained-serve refusal for qt47 bodies, dtype-gated dispatch so no qt47
  tensor can reach a width-wrong kernel). New files are base-tier only
  (`--tier xt` still refused at write by the keeper rule, as for D5/D6).
- **KLD (WT2, 24 chunks, paired CIs, same binary/toolchain): mq6-bases 0.0050
  < mq5-bases 0.0112 < mq6-xts 0.0176 < mq5-xts 0.0207 < MQ4 0.0291.**
  Uniform-vs-xts pair: Δ −0.01265, CI [−0.01340,−0.01189], 24/24 base-lower;
  xts-vs-mq5-xts pair: Δ −0.00308, CI [−0.00360,−0.00256], 24/24 lower.
  Served ABBA on gfx1100 (5302-token prompt, spec off): mq6-xts prefill 3610
  / decode 60.4 vs mq4-base 4269 / 67.1; uniform at top-up grade (not strict
  ABBA): mq6-bases prefill 3463 / decode 60.2 (decode ties xts). code24 has
  no usable ruler (on-disk v1 teacher files carry uninitialized logit
  blocks); all pins are WT2. Ship verdict: both files
  (`inkling2-mini-mq6-xts.hfq` fast, `inkling2-mini-mq6-bases.hfq` quality).
