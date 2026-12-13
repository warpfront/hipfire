### Changed: fused HC prefill kernels for the Qwen4-35B-A3B shape

- **Changed: the Qwen4-35B-A3B prefill takes the fused HC kernels on gfx1201 and
  gfx1151.** The HC down projection with its activation (low rank 256, K = 8192),
  the persistent HC read up projection (low rank 256) and the HC mixer-tail row
  fold (hidden 2048) are new entries built from the sources the Flash-Next
  entries use, with the shape constants as template parameters; the Flash-Next
  entries are unchanged. The HC read's F16 WMMA route now admits low rank 256, so
  at 512 rows and above the up projection runs on the BF16 WMMA read tail instead
  of the SIMT chain: its F32 summation order differs, so the 35B needs a KLD pass
  before this lands. The row floors of the fused down projection and the up
  projection are the ones measured on Flash-Next; the speed effect on the 35B is
  pending measurement.
