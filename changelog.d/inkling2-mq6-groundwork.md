### Inkling-2-Mini MQ6 rung, quantizer + loader groundwork (no servable file yet)

- **MQ6 (qt47, 200 B/group) symmetric encoder, recipe, census, and loader
  admission Certify** (no grouped core yet, so nothing serves). Added
  `quantize_mq6g256v2_symmetric` (mid-32 grid) with header/roundtrip unit
  tests, `--mq6v2-symmetric` (arch-24 only, requires `--dense-qt44`),
  `mini_mq6` layout + `qt47-padded-awq-v1` + write-time census carve-out,
  and loader certification (`dense_qt`, retained-unembed rule, F16-control
  routing + retained-serve refusal for qt47 bodies, dtype-gated dispatch so
  no qt47 tensor can reach a width-wrong kernel). New files are base-tier
  only (`--tier xt` still refused at write by the keeper rule, as for
  D5/D6). Follow-up work (not in this change): the grouped W6A8 expert core
  + M1 twin and its oracle, then minting, KLD, and a served A/B.
