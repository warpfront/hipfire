### Qwen4 MQ6 four-matrix GEMV runs eight rows per block on gfx1151

- On gfx1151 `Gpu::gemv_mq6g256v2_x4` launches the new `gemv_mq6g256v2_x4_w8` (256-thread blocks, eight one-row waves, `__launch_bounds__(256)`) instead of one 32-thread block per row. It calls the same `mq6g256v2_row_dot` body, so every output keeps its summation order and the result is bit-identical. Other arches keep `gemv_mq6g256v2_x4` and its launch unchanged.
