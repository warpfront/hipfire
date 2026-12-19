### Fixes: engine-loop A/B fixture hashing

- **Fixed: Reuse the shared fixture SHA-256.** `scripts/engine_loop_ab.py` takes the fixture digest from `--fixture-sha256`, or from `fixture-sha256` on `PATH` (one global cache). Each new `--out` directory no longer reads the whole fixture again. The per-`--out` cache remains the fallback.
