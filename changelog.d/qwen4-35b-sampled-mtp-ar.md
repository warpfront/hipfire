### Fixes: Qwen4 35B-A3B sampled requests

- **Fixed (Qwen4 35B-A3B, native MTP): sampled (temperature > 0) requests now run plain AR on every GPU arch; greedy requests keep native MTP.** Sampled native MTP on this profile failed the AR-equivalence test on both shipped arches (25 of 60 tests rejected on gfx1201, 20 of 60 on gfx1151, 2000 trials per arm), because its multi-row verify logits are not equal to single-row decode. The load now logs that sampled native MTP is off for the 35B-A3B profile. Flash-Next sampled MTP is unchanged.
