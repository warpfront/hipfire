### Docs: seeded requests in Flash-Next native-MTP lanes

- `docs/SERVE.md` says that at `serve.batch_exact = off` or `greedy`, a seeded sampled request sharing native-MTP lanes can give a different text each time the same requests run together, because a lane picks its draft depth from measured step times (outside the count-priced Strix Halo steps). Each token is still drawn from the target distribution. `serve.batch_exact = seeded` gives one text per seed. The `seed` request field points there.
