### Qwen4-35B-A3B MTP no longer runs slower than plain decoding on hard prose

- On R9700 and Strix Halo, greedy native MTP on the 35B with verify tapes ran without an AR floor. On prose the model's drafts are often rejected, and there it fell back to a one-token-at-a-time route that costs about 10% more per token than plain decoding. A lone 256-token prose request decoded at 0.93-0.95x of `--spec off`.
- These requests now use measured per-card window costs to decide whether drafting pays at all; the draft depth itself is chosen as before. When no depth pays, they decode plain AR for a short counted stretch (8 tokens, doubling to 50 while drafting keeps failing) and then try drafting again. The decision uses token counts only, so the same request gives the same text on every run.
- Prose at 256 tokens now matches or beats `--spec off`, and long prose gains more. Code, JSON and math keep drafting as before.
- Greedy MTP text on these cards can change where a request now switches between drafting and plain decoding. The plain-decoding stretches are ordinary AR, so the text moves toward the `--spec off` text, not away from it. Sampled requests are unchanged.
