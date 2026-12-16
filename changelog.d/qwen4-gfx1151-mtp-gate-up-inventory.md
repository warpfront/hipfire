### Fixed: the first Qwen4-35B MTP request on Strix Halo no longer compiles a kernel after ready

- **Fixed: the batched K=8 MoE gate/up GEMV is in the gfx1151 kernel inventory.** The
  35B-A3B MTP verify route launches `gemv_mq4g256v2_moe_gate_up_k8_indexed_batched`, but
  the module was registered nowhere on gfx1151, so the first verify window of every MTP
  request compiled it after ready (about 0.5 s whenever the kernel cache did not hold it
  yet, which is every fresh install and every fresh `HIPFIRE_HOME`) and the stall landed
  inside the measured first-window decode time. It now compiles with the rest of the
  inventory at load. Plain autoregressive decode never launched it and is unchanged.
