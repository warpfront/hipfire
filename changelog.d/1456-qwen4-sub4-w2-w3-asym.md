### Added: Qwen4 sub-4-bit W2/W3 codecs and asymmetric gate_up/down runtime dispatch

- **Added: sub-4-bit MoE codecs (`W2G256`/`W2G128` qt=66/67, `W3G256`/`W3G128` qt=60/61) with `gfx1201` A8 WMMA + K8 GEMV kernels, GPTQ3 W2/W3 solving/packing, and per-layer asymmetric `(gate_up, down)` runtime dispatch (#1456).** Extends load-time host-mapped refusal to W2/W3 on both `gate_up` and `down`, adds independent `gu_auto_sym` / `dn_auto_sym` handling in `verify_symmetric`, updates `weights.rs::oracle_moe`, and leaves upstream's 35B multi-lane serve policy untouched.
