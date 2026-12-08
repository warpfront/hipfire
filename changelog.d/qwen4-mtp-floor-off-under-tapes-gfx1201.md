### Qwen4 MTP: AR floor off on gfx1201 when the verify tapes cover the request

- On exact gfx1201, a greedy MTP request whose every verify row count (native drafts and n-gram takes) is armed by `HIPFIRE_QWEN4_VERIFY_TAPE_ROWS` now runs with the wall-clock AR floor off, as `HIPFIRE_MTP_AR_FLOOR=0` would. Measured on the R9700 (Qwen4-35B-A3B, tapes 2-8): the floor priced the keys' record windows (13-28 ms against about 10.5 ms for a replayed window), so it flipped between near-tied depths, explored deeper row counts and retired prose to AR on record-window evidence, costing about 6% of the 5-domain mean and making greedy text vary run to run.
- Tapes off, other arches, sampled requests and mesh loads are unchanged. The tapes stay default off.
