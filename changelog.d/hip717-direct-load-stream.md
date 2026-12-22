### Qwen4 loads and generation work on HIP 7.17 (ROCm 10.2.0)

- With the HIP 7.17 runtime from ROCm 10.2.0, a Qwen4 load could silently fill small device weights (norms, biases: 64 B to 16 KiB) with zeros or stop with HIP error 700. On an R9700, generation after a clean load stopped after a few tokens: "HSA signal did not complete within 5s", then HIP error 700.
- Cause: in a Qwen4 process hipfire sets `HSA_USERPTR_FOR_PAGED_MEM=0` to keep host memory the GPU reads out of reclaim. In ROCm 10.2.0 that setting backs host memory with SVM rather than GTT buffers. The GPU's copy kernel and command processor did not reliably read the staging buffers and the replay command buffer from that memory. hipfire now also sets `HSA_SVM_FOR_PAGED_MEM=0` wherever `HSA_USERPTR_FOR_PAGED_MEM=0` is in effect, unless you set it yourself. Earlier runtimes ignore the variable.
- The direct (`O_DIRECT`) loader also keeps one copy stream per GPU instead of creating one per tensor, which had made the failure frequent. Loads on HIP 7.16 are byte-identical and take the same time as before.
- Tested on HIP 7.17:
  - R9700: Qwen4-35B AR, MTP, DFlash, a 5-turn chat and 10 model swaps, plus Qwen3.5-9B. Output is identical to HIP 7.16.
  - RX 7900 XTX: Qwen4-35B and Qwen3.5-9B.
- Thanks to @HUSRCF for the report and the device readback that pinned the failure to small tensors (#1409).
