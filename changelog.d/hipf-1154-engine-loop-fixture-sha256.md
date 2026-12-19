### Fixes: engine-loop A/B fixture hashing

- **Fixed: Reuse the shared fixture SHA-256.** `scripts/engine_loop_ab.py` takes the fixture digest from `fixture-sha256` (one global cache), found on `PATH` or in `~/.local/bin`. Each new `--out` directory no longer reads the whole fixture again. A tool that fails or prints a malformed digest stops the run. The per-`--out` cache remains the fallback when the tool is not installed.
