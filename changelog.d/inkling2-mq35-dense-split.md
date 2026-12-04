### Inkling-2-Mini MQ3/MQ5 dense-A8 split (`-xts` rungs)

- **Faster prefill for whole-file qt49/qt48 artifacts: dense attention stays
  qt44 while experts keep the body width.** Whole-file bodies resolved the
  entire prefill to the F16-control slow rung (`dense=F16 experts=F16`),
  ~24% below the qt44 A8 path on gfx1100. The new `-xts` files quantize dense
  at qt44-symmetric and experts at the body width; the loader certifies the
  split per tensor (`dense_qt`), the route resolver admits dense A8 while
  keeping experts F16, and the existing A8 MMQ dense path serves it — no new
  kernels. Measured on RX 7900 XTX, same 5302-token prompt: MQ3-xts prefill
  3226 → 3686 tok/s (+14.3%), MQ5-xts 3313 → 3588 (+8.3%); decode unchanged
  (68.9 / 63.2 → 65.0). Remaining gap is the intrinsic 3-/5-bit expert dequant
  cost (node-bench receipts: +37%/+53% vs qt44 at matched bound), not routing.
- **KLD (WT2, 24 chunks, paired CIs, same binary/toolchain): mq3-base 0.1187
  → mq3-xts 0.0737** (dense-qt44 is a large quality win — 3-bit dense was the
  weak link); **mq5-base 0.0112 → mq5-xts 0.0207** (uniform qt48 stays the
  quality pick, still beats MQ4 at 0.0291). Recommended lineup: ship
  `inkling2-mini-mq3-xts.hfq` alone; ship `inkling2-mini-mq5-xts.hfq`
  alongside `mq5-base.hfq` (speed vs quality, evidence above). Recipe:
  `--tier base --format mq3v2|mq5v2 --mq3v2-symmetric|--mq5v2-symmetric
  --dense-qt44` (required combination is refused otherwise, as is D1 use).
