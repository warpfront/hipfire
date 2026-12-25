# hipfire-arch-nemochonk — map

> **Status:** `research` (vocabulary owned by [`docs/GLOSSARY.md`](../../docs/GLOSSARY.md)).
> **Layer:** Arch forward — new arch crate for NemoChonk Nano; typed config, CPU oracle, GPU forward chain (one token at a time), and HFQ weights/state loader with `Architecture` bring-up, not yet wired into loader/daemon.

## Purpose

Typed `params.json` config, CPU reference forward, the GPU forward chain (one token at a time), and HFQ weights/state loader with `Architecture` bring-up for NemoChonk Nano (72 sublayers, three residual streams, 512 experts top-10). Config validation mirrors Radiance `mistrallarge5.cpp` (commit 127f1647) and Crucible v0.50.0 `NEMOCHONK_DESIGN.md`; the oracle mirrors our own NemoChonk reference forward. No carrier yet, and nothing is wired into the loader or daemon.

## Gotchas

- Attention width is `n_heads` × `head_dim`; `dsa.n_heads` and `dsa.head_dim` belong to the indexer and are not used by the oracle.
- The oracle attends to all earlier positions, which equals the sparse selection only up to `dsa.topk`; positions at or beyond that limit are an error.
- The GDP output gate is applied once: `silu` of the raw gate projection (`wo_gate * x`), not a pre-activated gate.
- Expert matrices are plain `Vec<f32>` (`w1` = expert_hidden_dim × expert_latent_dim, `w2` = expert_latent_dim × expert_hidden_dim); no packed format in this crate.

## Crate map

<!-- crate-map:generated:begin -->

Modules, exported symbols and dependencies are generated, not committed: see
`map.generated.md` in this directory (`cargo xtask regen` writes it).

<!-- crate-map:generated:end -->
