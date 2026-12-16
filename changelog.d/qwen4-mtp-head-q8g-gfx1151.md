### Qwen4-35B-A3B on gfx1151: Q8G256 decode copies for the native MTP draft head

- On exact gfx1151 (Strix Halo) the Qwen4-35B-A3B native MTP head now builds the same thirteen `Q8G256` decode copies of its BF16 GEMV weights that it already builds on exact gfx1201, instead of streaming BF16 on every draft step. The predicate is the one `arch_caps` rule `qwen4_head_decode_copies`; there is no new key. 26.2 MB of unified memory are charged by the expert-placement census (`decode_q8_copies`).
- Only the draft head changes: the verify forward and the AR trunk never bind the copies, so greedy output is unchanged. They are still not built for an expert-parallel head or when batched head rounds are loaded. The batched prompt-fill route stays exact gfx1201.
