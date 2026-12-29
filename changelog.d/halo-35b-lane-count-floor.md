### Changed: Strix Halo (gfx1151) Qwen4-35B-A3B MTP lanes decide from token counts

- **Perf (default on; Strix Halo, gfx1151; Qwen4-35B-A3B native-MTP serve lanes, 1-4 clients): each client's choice between drafting and plain AR no longer depends on measured step times, so repeated runs of the same requests give the same speed.** Before, the AR floor priced drafts from wall-clock step times, and runs swung by up to 29% (code, JSON and math prompts, 2 clients). Now a count-priced floor prices each client's drafts from a measured table of step cost by clients and rows, charging only the extra rows its drafts add to the shared step. A client drafts at least one token per step and moves to plain AR only when its tokens fall short of that price with 90% confidence. It then stays on AR for 8 steps, growing to 16, 32 and 50 while it keeps losing, and drafts again after that or as soon as another client leaves. Measured on the 35B (greedy, 256 tokens per client, end to end, before → after):
  - spread between runs: up to 29% → at most 0.2% over 5 fresh processes per workload;
  - prose-like prompts: 1 client on the serve lanes 57.4 → 67.7 tok/s, 2 clients 81.6 → 93.3, 3 clients 105.0 → 118.4;
  - code, JSON and math, 2 clients: 97.3 → 130.1;
  - mixed prompts, 3 clients: 117.2 → 118.4;
  - a 4K-token prompt: 2 clients 61.7 → 68.7, 3 clients 69.4 → 72.2;
  - 6 and 8 clients: within 0.5% of before.

  Greedy tokens are unchanged. Sampled clients keep their output distribution, but a seeded sampled client can produce different tokens, because its drafting route changed; at `serve.batch_exact = seeded` seeded clients still match their lone runs. 3- and 4-client steps still fit one 8-row pass. With 5 or more clients, and on other GPUs and models, the previous floor still decides.
