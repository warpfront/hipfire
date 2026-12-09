### Added: fused routed down + combine for the Qwen4 35B decode

- **Added: `gemv_mq4g128v2_moe_ninepath_d4_bf16rt`, a BF16-recipe twin of the A3B
  nine-path routed down.** One launch replaces the Qwen4 35B decode's routed
  activation rotation, expanded down and weighted combine (including their BF16
  storage round trips), on gfx1100, gfx1151 and gfx1201. It is admitted only for
  the exact 35B routed geometry (hidden 2048, 512 intermediate, top-8, qt53 down,
  one row, shared expert added after the combine). Its output is bit-identical to
  the launch chain it replaces; speed is pending measurement. The A3B kernel
  entry and its code object are unchanged. The BF16 arm is default-on on exact
  gfx1201 (beta parity; the PR #1309 review measured AR −3% / MTP −5% decode
  from gating it there) and opt-in behind `HIPFIRE_QWEN4_MOE_NINEPATH=1` on
  gfx1100/gfx1151; the F32 A3B arm is unchanged.
