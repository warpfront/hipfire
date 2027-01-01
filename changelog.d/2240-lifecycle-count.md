### Fixes: check-lifecycle validates the CONFIG.md Count line

- **Fixed: `scripts/check-lifecycle.py` checks the `**Count:**` line of `docs/CONFIG.md`.** Check mode compared only the table rows there, so a stale schema-key count passed CI. It now fails when the count differs from the scan (HIPF-2240). The `docs/env-vars.md` count check landed in HIPF-2151.
