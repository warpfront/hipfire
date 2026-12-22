### Weight loads no longer go wrong on HIP 7.17 (ROCm 10.2.0)

- With the HIP 7.17 runtime from ROCm 10.2.0, the direct (`O_DIRECT`) weight load could silently fill small device weights (norms, biases: 64 B to 16 KiB) with zeros, or stop with HIP error 700. Seen on an RX 7900 XTX and reproduced on an R9700. The loader used to create and destroy a HIP stream for every tensor; it now keeps one copy stream per GPU for the life of the process. Loads on HIP 7.16 are byte-identical and take the same time as before.
- Thanks to @HUSRCF for the report and the device readback that pinned the failure to small tensors (#1409).
- ROCm 10.2.0 is still not supported otherwise: on an R9700, Qwen4 generation on HIP 7.17 can still hang and fault after a clean load. Stay on ROCm 10.1.0 (HIP 7.16) for now.
