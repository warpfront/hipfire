### Fixes: exact VMM continuous batch (Qwen3.5 family)

- **Fixed: a fresh lane whose singleton prefill chunk exceeds the free trunk rows is planned.** Exact-route forced chunks run off the trunk, so they are paced by the row budget rather than the rows left after decode, and at least one forced chunk runs per step even when it exceeds `serve.max_batch_tokens`.
