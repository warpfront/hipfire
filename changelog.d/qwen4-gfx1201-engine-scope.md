### Fixes: Qwen4 engine loop on gfx1201

- **Fixed (Qwen4-35B-A3B plain AR on gfx1201 with `HIPFIRE_ENGINE_LOOP=engine`): the retained-PM4 default is no longer withheld on exact gfx1201.** The engine HIP route measured 119.0 tok/s against 151.9 tok/s for retained PM4 through the legacy fallback with identical text, so on gfx1201 the engine again refuses the retained body and the legacy loop runs. Other architectures keep the withhold, and the default legacy loop is unchanged.
