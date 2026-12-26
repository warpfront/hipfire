### New model: NemoChonk (arch 27)

- **Added: NemoChonk text generation (arch 27) on the `nemochonk_ar` route.**
  NemoChonk loads from HFQ and runs on the shared engine loop with
  `generation.engine_loop = engine`, one request at a time, prompt and answer
  together up to the model's `max_position_embeddings`, sparse attention index
  included. Tools, speculative decoding and the legacy loop are not supported
  yet. `reasoning_effort` takes `low`, `high` or `max`.
