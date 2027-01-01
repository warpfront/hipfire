### Added

- **Serve / Qwen4**: Wire per-lane session-cache restore and snapshot capture into single-device `fn-lanes` continuous batching via concurrency-safe pool-only `SessionCache` APIs (`plan_pool_only`, `restore_pool_into`, `capture_pool_at`), sharing device/host/disk pools with the singleton route and reporting `cached_tokens` / `prompt_len - cached_tokens`.
