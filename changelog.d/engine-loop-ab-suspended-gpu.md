### Tooling

- **Fixed:** `scripts/engine_loop_ab.py` (and its `--self-test` in `ci-gates.sh`) no longer fails with `Device or resource busy` when an idle GPU is runtime-suspended. The recorded host state shows that GPU's clock as `unreadable`.
