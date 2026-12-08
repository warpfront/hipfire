### New model support: Qwen4-35B-A3B W3 slab and Q4 KV

- **Added: the W3 (MQ3-I4) expert slab for Qwen4-35B-A3B (256 experts, top-8).**
  The slab route admits gfx1100 for prefill K2 (grouped IU4 `qwen4_moe_iu4_sym_w3`
  kernels) and decode K1 (live-geometry `SlabDecodeDims`), with the grouped
  prefill router/combine dispatched by live geometry (`(512, 10)` keeps the
  fixed Top10 kernels, `(256, 8)` takes the shared k8 selection, anything else
  is refused fail-closed). Tier (per-expert) staging stays held on gfx1100.
  Measured (gfx1100, HIP 7.17, kv q4): chunked-prefill divergence fixed
  (worst KL 0.571 to bit-identical 0.0), teacher KLD 3.66 to 0.903, top-1 0.30
  to 0.714; decode 87-88 tok/s at 32k-512k matched context (vs 59 at the
  1M reservation, which spills experts over PCIe).
- **Added: 4-bit QSA K/V (`--kv-mode q4`) for Qwen4 on gfx11/gfx12** (~47% of
  the Q8 row bytes, BF16 index keys kept). At matched `--max-seq` Q8 costs
  0-4% vs Q4; the Q8 penalty seen at 1M (up to 45% on W3) is purely the +5 GiB
  reservation pushing experts off-card. Q4 has no slot KV layout, so
  `--multi-slot-paged` with Q4 fails closed by design; Qwen4 VMM is refused
  on Windows, so `--max-seq` is the KV reservation there.
- **Capacity rule of thumb (24 GiB card):** W3-Q4 stays fully resident to
  512k (single NIAH PASS at 411k tokens, 3073 tok/s); W3-Q8 spills at 512k
  (decode 83 to 69, prefill to ~1400); 2 and 3 batch lanes admit at the 512k
  reservation with long prefills serializing FIFO at solo speed.
