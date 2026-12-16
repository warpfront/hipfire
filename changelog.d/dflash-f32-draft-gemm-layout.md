### Fixes: DFlash F32 draft GEMM output layout

- **Fixed: DFlash drafters whose weights load as F32 wrote transposed
  projections when the draft ran more than one row.** The F32 arm of the
  DFlash draft GEMM dispatch passed the activations where the kernel expects
  the weight. Its output came back as `[out, rows]` instead of `[rows, out]`.
  That layout is only correct for a single row. Every draft projection at
  batch > 1 on an F32-weight drafter was therefore wrong, and so were its
  proposals. Verification stayed exact, so the visible effect was low
  acceptance, not wrong output. Shipped F16 and MQ draft weights take
  other arms and were not affected. One-row results are bit-identical to
  before the fix. A GPU regression test compares batch 1, 3 and 8 against a
  host reference and checks that row 0 is batch-invariant.
