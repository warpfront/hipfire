### Engine loop: Qwen3.5-VL image turns on the shared vision seam

- **Changed: one Qwen3.5-VL image gate feeds the engine lane admission and the load ack (HIPF-2281, HIPF-2270 review).** `engine_lane_request_eligible_with` takes the configured `generation.engine_loop` and calls `engine_lanes_take_images_for`, the gate of `continuous_batch_images`. Before, admission had its own copy of the gate, and `engine_lanes_take_images` had no caller. The behavior does not change.
