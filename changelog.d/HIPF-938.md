### Engine loop: runtime lane store

- **Changed: Gemma 4 AR engine lanes use the runtime lane store (HIPF-938).** The runtime owns the lane table, KV arenas, padded tiles and AR head buffers. It selects shared and exact rows from `serve.batch_exact` and the family's allocation policy. Shared dispatch runs the family's singleton program for each exact row and returns only the requested output. Gemma 4 binds the Q8 arenas and selects the batched head only for hidden capture. EAGLE keeps its window driver until HIPF-939 and needs no AR head buffers.
