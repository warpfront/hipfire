### Performance: Inkling prefill expert producers, exact twins (gfx1201, A8)

- **Changed: the blocked A8 prefill's gate/up producer and SiTU down producer run cheaper exact twins.**
  The gate/up producer walks the grouped (expert-sorted) rows, so each expert's AWQ row, its correctly
  rounded reciprocal and the sign slices are formed once per tile of rows. The FWHT butterflies are one
  fused multiply-add per value on DPP / row-swap lane exchanges, and the per-128 quantizer divides through
  the correctly rounded reciprocal of its scale (a tie-distance test, then two residual corrections near a
  tie; other scales and any non-finite wave keep the IEEE path). The down producer multiplies by the exact
  reciprocal for a power-of-two gate beta, lets the two grouped rows of the half-padded last group share a
  wave, and walks the rows from the last, which the gate/up GEMM wrote most recently. Output bytes are
  unchanged: a kernel byte oracle (NaN, infinities, zeros, tiny and huge values, invalid expert ids, expert
  runs of 1, 15, 16 and 17 rows) and a digest oracle (raw logits, K/V planes, conv histories, tags, sidecar
  bytes, following decode) of two processes agree on both KV codecs. `HIPFIRE_INK_PF_GU_V2=0` and
  `HIPFIRE_INK_PF_DN_V2=0` keep the previous kernels.
