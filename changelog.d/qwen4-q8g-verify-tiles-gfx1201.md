### Qwen4-35B-A3B Q8G256 verify rows take wider tiles on gfx1201

- On exact gfx1201 the Q8G256 few-row GEMVs of the 35B verify (the HC mixers, shared expert and router) pick their output tile per row count from a new byte-exact sweep (`q8g_tile_oracle`): the HC up at 2..=8 rows runs one single-wave workgroup per weight row, the HC down takes the two-row pinned-x tile at 5 and 8 rows, and the four-part router / selector / shared gate / up launch takes the two-row tile at 5, 6 and 8 rows. Every tile gives the one-row launch's bits (0 mismatches over the sweep); other architectures keep their tiles.
- `q8g_tile_oracle` (lab example) checks every output tile export against the one-row decode kernel at the verify shapes and prints a device-timed table per tile and row count.
