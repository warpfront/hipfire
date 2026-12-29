### Engine loop: Qwen4 Flash-Next image turns

- **Tests: a CPU test checks the context and row-width bounds of a Qwen4 engine image prompt (HIPF-1647).** The two bounds of `begin_image_prompt` moved into `image_rows_from_plan`, with no change to the checks or the error text. `engine_plan_checks_context_and_row_width` checks each bound alone. A gfx1151 run on a load with `serve.vmm_batch` showed that an image turn between two text turns does not change the lane records of other conversations: the continued turns have equal ids and equal `cached_tokens` with and without the image turn.
