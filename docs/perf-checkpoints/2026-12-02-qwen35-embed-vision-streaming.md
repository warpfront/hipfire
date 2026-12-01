# 2026-12-02 — Qwen3.5 embedding vision weight streaming

**Historical, measured; not an admission or a throughput claim.** W7900
(`gfx1100`, PCI `0000:9e:00.0`), HIP 7.15. Baseline is unmodified beta
`79beefc3d`, with embedding vision explicitly resident. Candidate is the
streaming patch on the same base, running with `vision.mode=auto`.
Fixture: original `perplexity-ai/pplx-embed-v2-late-0.6b` safetensors,
revision `7bba8e7cf2075dec747fa8557f41eb90e70361ed`; the three verified
artifact digests are in the run's `model.sha256`.

Native `POST /v1/embeddings` via the serve harness, with each cold process
warming every input once. Separate throwaway and A/A loads precede the
eight measured fresh loads in BAAB/ABBA order. Report median of per-load
medians and a 95% bootstrap interval on the median of four load-pair
differences. Idle memory is system VRAM after model load minus before
each fresh process; it is not peak VRAM. The first attempt on GPU0
stopped for external GPU use and contributed no numbers below.

| Measurement | Resident | Streamed | Paired change [95% CI] |
|---|---:|---:|---:|
| Idle model footprint | 968.2 MiB | 832.3 MiB | −135.9 MiB (−14.0%) |
| Short text query | 9.55 ms | 9.76 ms | +0.20 ms [0.08, 0.34] |
| Text document | 42.83 ms | 44.70 ms | +1.49 ms [0.66, 6.38] |
| `doge.jpeg` | 71.54 ms | 79.54 ms | +7.74 ms [7.36, 9.42] |
| `doge_napping.png` | 129.75 ms | 137.51 ms | +7.77 ms [4.31, 13.07] |

One A/A pair differed by +0.56/+0.02 ms for the two text inputs: this
matrix reports the text latency shift without localising its cause.
The media metric is time to the complete HTTP response, not generation
TTFT. The measured image tolerance in #988 is met on both fixtures.

Both post-merger tower dumps from the candidate are byte-identical
between `resident` and `auto`. All 376 serial responses across all
receipts match the unmodified resident reference (128-d FP32 vectors,
token count and request identity). The unmodified resident, candidate
resident and candidate streamed each show three batches of four
distinct requests in the engine trace; all 36 vectors match their
singleton references. Those batches are correctness-only. In both
ordinary and multi-slot service, `off` preserves text vectors and
reports HTTP 400 for image input.

| Input or binary | MD5 |
|---|---|
| `doge.jpeg` | `d2a2450bb4b434caf462a7dc6bd7749c` |
| `doge_napping.png` | `0ac8d05743b578bf394bdcd5a00c6f52` |
| Resident CLI / daemon | `b642b33c2ca5fb7cc1ef157191e00320` / `9e7ac3d5e6917075c3d130b97facde58` |
| Candidate CLI / daemon | `015d9f804a7be0964193c3d7ba7abe34` / `841ecc4e3c2ff65e6d97e816daaf9013` |

Local evidence: `results/issue988-dec02/run3-gpu1/` holds the measured
source patch, request identities, vectors, raw serve and host-load logs,
and `summary.json`. Run the local `results/issue988-dec02/validate.sh`
with the two prebuilt binary sets and fixed fixture to reproduce. The
generation-oriented `hipfire bench` is not the route measured here.
