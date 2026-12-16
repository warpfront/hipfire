### Internal: Halo owned decode jit-corpus programs and registry rows (lab)

- **`railgun-jit-corpus from-cache` now knows `inkling2-owned-decode-{f16,q8}-gfx1151`, the hipcc node sets of the closed exact-gfx1151 owned program (903 / 999 listed launches plus the 169 pinned mix launches: 1,072 / 1,168 per token).** The gfx1151 kernel registry lists the Inkling body modules and every closure object. A CPU test pins the loaded object digest of each closure object to its certified fixture. No runtime behaviour changes.
