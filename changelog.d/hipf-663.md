### Fixes: Qwen4 retained PM4 on gfx1151

- **Qwen4 retained PM4 is available on exact gfx1151.** Set `HIPFIRE_REPLAY_BACKEND=redline` and `HIPFIRE_REPLAY_TRANSPORT=pm4` to select it. Prompt tails and decode steps before the first complete QSA pooling block stay on HIP. The automatic default stays on HIP. Greedy IDs can differ from default HIP because the recorded route uses per-head QSA attention instead of eager split-KV Q8 attention.
