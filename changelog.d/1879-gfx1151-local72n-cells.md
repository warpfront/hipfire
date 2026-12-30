### Added: gfx1151 35B row-exact verify cells under the local rocm-merged toolchain

- **Added: the Qwen4-35B-A3B row-exact verify cells on gfx1151 (F32 and Q8 GDN states) admit
  the local rocm-merged toolchain (`HIP version: 7.2.53211-9999`, the frozen nixpkgs ROCm
  7.2.3 wrapper on the Halo host) (#1879).** The entry binds that toolchain's own
  compile-input digest and gate/up pair (`.text` digests of
  `gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt` and
  `gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt`), both read through the real load path,
  and its gate receipts ran on the registry-pinned `qwen4-35b-a3b.mq4-xts-rtn-sym` artifact
  (sha256 `cbae21ee…`, verified through `hipfire pull` against the registry pin): G1/G2 with
  controls in both GDN modes and under both replay backends, the sampled law, and the digest
  binding of the compile inputs and the gate/up pair, each on gate binaries built from this
  entry. G1's bit-exact logits cover greedy identity; the Flash-Next-only
  `greedy_mtp_identity_hw` gate did not run for this entry. Loads whose hipcc
  objects come from any other compiler, compile environment, recipe or objects stay on the
  sampled AR guard; `auto`, Flash-Next and the other profiles are unchanged.