### Changes

- **The exact-gfx1201 owned decode program is authored from the real effects, without the synthetic order token.** `owned_program::build_program` now returns the authored program as is on an exact R9700 (F16 and Q8); gfx1100 and gfx1151 keep the token and their program is unchanged. This lab-gated path is not reachable from a product build.
