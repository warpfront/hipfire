### Changed

- **Changed (default, gfx1201): `gemv_bf16_xf32` takes gfx1151's eight-loads-in-flight row body.** Same per-chain add order, so the output is bitwise the previous kernel's (9-shape byte compare on an R9700; served greedy text unchanged on the Qwen4-35B-A3B, which launches it). No speed claim: decode is neutral within noise on Flash-Next (32.20 vs 32.25 tok/s, n = 2 per arm); the change shares one row body across gfx1151 and gfx1201. Every other arch keeps the single-step kernel.
