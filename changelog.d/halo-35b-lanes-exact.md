### Changes

- Qwen4-35B-A3B on Strix Halo with lanes: every greedy client in shared lanes now gets the same tokens as plain AR decoding, whatever `serve.batch_exact` says, as on the R9700; this costs no measurable speed. A lone greedy MTP request on Halo already gave the AR text, so it is unchanged. The load ack reports greedy lanes exact at `off` too. Flash-Next and other GPUs are unchanged.
