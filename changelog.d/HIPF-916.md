### Fixes

- **Fixed: `hipfire bench --concurrency` ignored `--min-tokens`.** The sweep now sends `min_tokens` on every generate request (warmups included), clamped to the request's `max_tokens`, as the standard bench does. Unset still sends no key. The daemon refuses `min_tokens` on the multi-slot engine, so a `--min-tokens` sweep needs `--backend noslots` (HIPF-916).
