### Changed: Qwen4-35B-A3B verify keys carry the MoE recipe

- **Changed: a retained wide-hidden verify key names the MoE recipe of the
  program it records (`VerifyRecipe`).** A key recorded for one recipe never
  admits a window of the other. Every window still runs the grouped recipe, so
  behavior is unchanged.
- **Added: the interface the row-exact verifier is built on.**
  `Moe35bVerifyPlan` (the load-time verify plan, `Unqualified` everywhere) and
  `Qwen4TargetIntent` (a typed per-forward intent carried by a bundle latch,
  `Ordinary` unless a caller sets it) are added; nothing sets the latch yet.
