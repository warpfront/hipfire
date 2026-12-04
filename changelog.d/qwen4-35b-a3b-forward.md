### Added: Qwen4-35B-A3B on the arch-16 GPU forward: geometry-keyed MoE route declaration

- **Added: the arch-16 MoE route is keyed on the routed-expert geometry, not on
  the Flash-Next shape.** The sealed fixed-shape QT44/QT53 grouped route (512
  experts, top-10, hidden 2560, intermediate 640: the `*_top10*` router,
  scatter, GEMM and combine kernels) is now declared only for a layer whose
  geometry those kernels serve (`sealed_grouped_route_geometry`). A QT44/QT53
  layer of any other geometry (Qwen4-35B-A3B: 256 experts, top-8, hidden 2048,
  intermediate 512) declares no route policy and lowers through the generic MoE
  route the Qwen3.5 A3B family already runs: the top-8 router, the QT44 gate/up
  plus QT53 routed-down typed fallback, BF16 recipe boundaries and the shared
  expert added after the combine, for decode, the few-row verify windows and
  prefill on gfx1201, gfx1100 and gfx1151. The default single-device
  autoregressive path (QSA FP8 K/V, GDN Q8 state) needs no other change: the
  hyper-connection, QSA and GDN routes whose kernels pin 2560 / rank 320 / 24
  heads / 48 value heads are predicate-gated tuned routes that decline the new
  dims and fall back to generic kernels. The Flash-Next-keyed routes (the CPU
  expert split, the exact expert cache, the decode replay body, lanes, the HC8
  sidecar, the NPU trunk, the trunk overlay, EP reserve sharing, the PLE hot
  store and the batched MTP append) stay off for the new profile. The Flash-Next
  route declaration, its kernels and its numerics are unchanged.

- **Added: the generic MoE route runs the BF16-recipe shared expert.** A MoE
  layer with a BF16 router and selector, BF16 or Q8_0 shared gate/up and a BF16
  or Q8_0 shared down under the `shared_after_combine` BF16 recipe now runs on the
  generic route without a sealed-route declaration: the router and shared
  projections read the natural activation, the shared activation applies the
  selector round trip and sigmoid, and the shared down folds in with the source
  BF16 scaled add after the combine, for decode and prefill. Layers on the sealed
  grouped route take the same stages as before.
