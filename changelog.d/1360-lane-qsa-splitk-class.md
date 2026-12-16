### Fixes

- Lanes on gfx1151 now pick the QSA decode attention program class (the split-K q8 route admitted from 2048 attended KV entries) per lane by the same first-row rule as the singleton. Lane steps never set the class, so a lane at 2048 or more attended entries ran the incumbent program while the singleton ran the split, and diverged at decode step 1 (#1360). The multi-lane QSA core launch is skipped for a lane in the split class. `fn_lane_oracle` no longer panics on a failing single-context `--ks 1` run.
