# hipfire-arch-nemochonk — map

> **Status:** `research` — HFQ load + single-device engine AR up to 2,048 positions; not product-admitted.
> **Layer:** Arch forward — new arch crate for NemoChonk Nano; typed config, CPU oracle, GPU forward chain, HFQ weights/state loader with `Architecture` bring-up, and the one-owner engine-loop/`ArchModel` traits.

## Purpose

Typed `params.json` config, CPU reference forward, the GPU forward chain, and HFQ weights/state loader with `Architecture` bring-up for NemoChonk Nano (72 sublayers, three residual streams, 512 experts top-10). The bundle also supplies the one-owner engine-loop family and `ArchModel` adapter. The loader's `NemochonkCarrier` loads HFQ bundles and reports the state's actual capacity, 2,048 positions for Nano; no session cache, speculator, or vision is attached. Config validation mirrors Radiance `mistrallarge5.cpp` (commit 127f1647) and Crucible v0.50.0 `NEMOCHONK_DESIGN.md`; the oracle mirrors our own NemoChonk reference forward.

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
