### Changes: the exact-gfx1201 owned decode smoke expects the Q8 attach and covers the corpus refusals

- **Changed (lab test): `r9_owned_serve_smoke` asserts the owned attach for both KV codecs, as the Q8 program's mixed profiles are now pinned per decode bucket; the `R9_OWNED_ATTACH_Q8` opt-in is removed.** `R9_OWNED_EXPECT_DECLINE=<text>` keeps the fail-closed arm of the same test for a run that must refuse (the receipt corpus cells): the first decline names the text, no owned step runs, and the route ledger, serving counters and every logits row equal the incumbent's.
