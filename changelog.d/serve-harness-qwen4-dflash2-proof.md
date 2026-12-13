### Serve harness: Qwen4 DFlash2 load line counts as DFlash path proof

- **Fixed: `scripts/serve_harness.py --dflash on` accepts the `qwen4 DFlash2 speculator:` load line as proof that the DFlash draft loaded.** Qwen4-35B-A3B logs that line instead of `DFlash draft loaded:`, so a correct DFlash2 serve run failed the request-proof check. The failure message names the new line. Harness-only; no runtime change.
