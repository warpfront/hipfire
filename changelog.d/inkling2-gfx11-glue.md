### Performance: Inkling-2-Mini one-row glue fusions on gfx1100 and gfx1151

- **Changed: the Inkling-2-Mini one-row decode runs the exact HIP glue fusions that gfx1201
  already ran, selected by exact arch (`gpu_prefill::one_row_glue`, no new knob).** gfx1100
  (7900 XTX) runs the fused routing launch (`inkling2_fz_route_row_f32`: top-k, scatter,
  per-slot producer and gate/up A8 quantization) and the fused SiTU/down producer
  (1504 -> 1264 body launches per step). gfx1151 (Strix Halo) additionally runs the one-row
  q/k/v/rel/gate projections as one launch and the o GEMV folded with the post conv and
  residual (1504 -> 1024). gfx1201 and every other card are unchanged; gfx1100 keeps the split
  projections because its fused `segs` / `conv_res` launches are not bitwise the split gfx11
  leaf. Prefill (n > 1) is unchanged. Exactness is bitwise against the previous stock path:
  a full decode-state digest (logits, every K/V plane in full including untouched rows, conv
  histories, ring tags and cursors, pass banks, over-capacity refusals; F16 and Q8 KV, caps
  2053 / 4100 / 8200, positions 1023-1025 and 8191-8193) is identical between the old and new
  binaries on both cards, and PM4 = graph = eager digests agree on gfx1100.
  Served decode, 4 fresh loads per arm, ABBA, F16 and Q8 KV, ctx 128 / 2048: gfx1100 (PM4
  default) 13.58 -> 13.26 / 14.10 -> 13.83 ms/token F16 (-2.5% / -1.8%), Q8 within 0.05 ms of
  that; gfx1151 (eager default) 23.45 -> 22.40 / 25.84 -> 24.80 ms/token F16 (-4.5% / -4.1%),
  Q8 -4.4% / -4.0%.
