### Engine loop: Qwen4 Flash-Next image turns

- **Tests: the Qwen4 image prompt refusal order and the full-context prompt have tests (HIPF-2109).** `engine_plan_checks_context_and_row_width` adds two inputs that fail a bound and also a plan check, and it checks that they get the bound error. In `image_prompt_refusals_free_the_visual_rows`, the tower-check call now uses a prompt of exactly `max_seq_len` tokens, so an off-by-one context bound at the call site fails the test.
