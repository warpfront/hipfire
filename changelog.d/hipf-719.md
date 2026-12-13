### Fixes: G12 engine loop, native MTP prefill cancels

- A resident Qwen4 native MTP request can now park the previous committed turn when a client cancels inside prefill (HIPF-719). The engine restores the trunk, MTP head, and pending hidden row to the start of the prompt before the park. The `engine_loop_ab.py --batch` gate checks reuse after an unrelated request and compares token IDs against a no-cancel control.
