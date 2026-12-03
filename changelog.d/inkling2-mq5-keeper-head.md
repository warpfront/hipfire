### Inkling-2-Mini keeper head (D1 slice 1, CPU)

- **Keeper rule: the head rides at least the body width.** `check_template`
  now certifies `unembed_qt = max(body_qt, 44)`, so a below-width head is
  refused at write time and only `base` mints at a lifted width. The D5
  `mq5-xt` shape (qt48 body, retained qt44 head) is killed: the on-disk
  `mq5-xt` file is not a rung and nothing builds, measures, or admits it.
  The D6 `mq3-xt` mint is refused by the same shared rule; the on-disk
  grandfathered artifact still loads under the unchanged loader cert and
  its admitted D1 proofs stand. The on-disk `mq5-base` file already has
  the keeper shape (verified by header census, not a re-quantize: tier
  `base`, `qt48-padded-awq-v1`, 13,078 tensors, embed+unembed qt48, zero
  qt44 tensors). The CLI still resolves `--tier xt --mq5v2-symmetric`
  flags, but the census gate refuses the write.
