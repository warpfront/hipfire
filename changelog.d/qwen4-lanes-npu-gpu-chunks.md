### Qwen4 lanes on gfx1151: a long prompt alone matches the same prompt in a lane

- On Strix Halo (gfx1151) with `fusions.npu_trunk = "auto"`, a prompt longer than one prefill chunk (8192 rows) ran NPU trunk pairs when it was alone. In a continuous-batching lane the same prompt ran GPU-only chunks. Its greedy output could then differ from the same request alone, from the first tokens on (seen on Qwen4-35B-A3B at 8193, 12288, 16384, 16784 and 32768 tokens; 8192 tokens and shorter were unaffected).
- Once lanes are staged on a load whose lanes are pinned exact, `auto` now schedules every prefill GPU-only. Lanes are pinned exact on Qwen4-35B-A3B, or on any load with `serve.batch_exact` greedy or seeded. A prompt alone then runs the same chunk program as in a lane, so shared greedy output equals the request alone at every length. The decode pause while a lane prompt prefills stays sliced (about 0.4 s).
- Loads without lanes keep the NPU trunk as before, and so do lane loads that are not pinned exact (Flash-Next with `serve.batch_exact` off).
- Cost: on a 35B lane server, a long prompt alone loses the NPU pair speedup (about 10 to 17% TTFT on prompts over 8192 tokens).
- An explicit `fusions.npu_trunk = "on"` or `"emulate"` keeps the pairs. On an exact lane load the load log then says that long prompts alone can differ from the same prompts in lanes.
