### Docs: why a Qwen4 follow-up turn can differ from a fresh server

- `docs/SERVE.md` now says that a Qwen4-35B-A3B follow-up message continues from the conversation state already in memory, so its greedy text can differ from the same chat sent to a fresh server, and that `memory.session_cache_bytes = 0` turns this reuse off at the cost of reading the whole chat every turn.
