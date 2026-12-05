### Fixes

- **Fixed: `hipfire bench --concurrency` ignored `--min-tokens`.** The sweep now sends `min_tokens` on every generate request (warmups included), clamped to the request's `max_tokens`, as the standard bench does. Unset still sends no key. The multi-slot engine refuses `min_tokens`, so `--min-tokens` with `--backend slots` or `both` now fails at argument check, before the model loads. Use `--backend noslots` or `--backend batch`. The daemon refuses the flag on batch routes that have no gate (for example the VMM lanes) at the first warmup (HIPF-916).
