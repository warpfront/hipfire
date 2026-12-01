# Inkling-2-Mini MQ3 one-row decode twin (EXPERT-M1-qt49): review package

Date: 2026-12-01. Author: D1 subagent session (branch `feat/inkling2-D1-mq4base`).
Status: **proof FAILED — decode stays scalar.** Prefill work (steps 1–3) is
green and committed (`6196d677f` admits the qt49 fast grouped prefill);
this package covers only the step-4 fast-decode twin.

## What was built (all default-off, gate-inert when off)

- `kernels/src/moe_grouped_qt49_a8_sym_m1.hip` — SIMT one-row twin mirroring
  `moe_grouped_qt44_a8_sym_m1.hip`: same grid `(144, 8, 1)`, block 128, same
  72-byte ABI, same tile/run/LDS/reduce/fold/store structure. Width-derived
  deltas only: 104 B groups (8 B dual-f16 header + 2×48 B epochs), 3-bit
  LSB-first expand to nibbles, unsigned-L + signed-Hn planes, `-4*s` seed
  (the qt44 twin's `-8*s` belongs to its nibble decomposition — re-derived,
  not copied), planted defects `_p1.._p7` with qt49-adapted meanings.
- `crates/rdna-compute/src/moe_grouped_qt49_a8.rs`: `expert_m1_qt49` module
  (`SRC`/`MODULE`/per-K `symbol` + plants/bound_shape/product_binds on
  exact gfx1100 + symmetric attestation + `HIPFIRE_INKLING2_QT49_M1=1`,
  bind counters) and `Gpu::m1_qt49_bind` (same 12-arg launch shape).
- Hook in `grouped_qt49_gemm_prepared` (`crates/hipfire-dispatch/src/pipeline/moe_program.rs`):
  twin first, incumbent entry on miss.
- `crates/rdna-compute/examples/moe_grouped_qt49_m1_oracle.rs`: twin vs
  incumbent bitwise (FNV-64), twin vs CPU recompute (128 samples, same fold
  order and rounding), per-entry plant controls (must differ), bind-count
  proof, table census + 50M-spin tripwire.
- Fixture rows (marked UNPROVEN): `all-launcher-abi/inventory.json`,
  `lazy-kernel-allowlist.tsv`. Changelog: `changelog.d/inkling2-mq3-m1-unproven.md`.

## The exact divergence (terminal run, this box RX 7900 XTX, HIP 7.16)

Command:

```sh
HIPFIRE_INKLING2_QT49_M1=1 target/release/examples/moe_grouped_qt49_m1_oracle.exe --reps 15 --warm 100
```

(binary `target/release/examples/moe_grouped_qt49_m1_oracle.exe`,
built from HEAD at commit time; evaluator binary sha recorded in the
commit message).

Observed (gate_up; down never reached — the run exits at the first FAIL).
Terminal run (`tmp-d1/m1-terminal.log`, clean tree, fresh binary + JIT):

- twin med 47.0 us, incumbent `nt2r1` med 49.4 us (twin binds and runs at
  full speed — this is a value bug, not a launch failure).
- `fnv twin=2e275b762d302e50 inc=ca462ccfbcfbd155 identical=false`
- `exact CPU 0/128` (twin vs CPU recompute; the incumbent matches the
  same CPU reference — the reference itself is proven by the passing
  `moe_grouped_qt49_gfx11_oracle` on this box).
- Table census: `live=8 m_total=128 tiles=[14, 25, ...]`, live rows at tile
  heads — the product decode tuple is correctly formed.

Sample triple (live pos=0, row=0; twin vs incumbent vs CPU):
`twin=1.874704 inc=0.387569 cpu=0.387569` (values from `tmp-d1/m1-triples.log`).
The twin is deterministically wrong (same fnv across runs), sane magnitude,
not zero/garbage — a systematic dataflow deviation, not a launch failure.

## Normalized diff vs the proven qt44 M1 twin

`diff <(sed -e 's/m1q/m1/g' -e 's/M1Q/M1/g' kernels/.../moe_grouped_qt49_a8_sym_m1.hip) kernels/.../moe_grouped_qt44_a8_sym_m1.hip`
shows ONLY these non-comment hunks (each verified deliberate):

1. Arch guard: gfx1100/gfx1151-only (`#error` otherwise); qt44 allows
   gfx1201 too. Deliberate: gfx1201 signed-code twin out of scope.
2. Weight load: 8 B header + 2×8 B epoch payloads per lane (vs b64 + 2×b64).
   Byte reads (alignment-safe) after ruling out dword-load codegen.
3. `m1q_expand_16nib`: 3-bit LSB-first packs → 16 code nibbles in 2 dwords
   (vs direct nibble reads). Verified against `expand_3` unit tests.
4. X prologue: sidecar un-permute to logical K order (nibble-pair layout),
   then split to L/Hn planes (vs qt44's direct nibble-plane split).
5. Fold: lo = Σu·L, hi = Σu·Hn, C = lo + 16·hi − 4s (vs −8s).
6. Launcher/wiring only; grid/LDS/reduce/store/pads identical.

## Ruled out (each with its ruling check)

- Stale binary/kernel cache: every verdict run shows a fresh hipcc JIT key
  (`hipcc compiled ... key <new>`) and a rebuilt example binary.
- Host/toolchain flakiness: twin fnv deterministic across runs; the
  grouped-q49 oracle and KLD re-pin reproduce on this box.
- Dead opt-in flag: `m1_qt49_bind` binds (counters `[1,0]`/`[1,1]`,
  twin timing present); flag-off runs the incumbent (gate-inert).
- RNG harness bug: oracle `Rng` had `>> 25` instead of `<< 25` (seed-77
  low bits cycled without hitting tile-head rows → 15-min sampler grind);
  fixed; census + 50M-spin tripwire added.
- X sidecar layout: LDS-split print (`M1QL`) matches hand computation
  byte-for-byte (`b=f8c1ea5cfe29edce L=ed9eca18 Hn=ce2f5ecf`).
- `sudot8` semantics: standalone probe — ones test = 60 exactly (nibble
  sum), hot-nibble mapping = [1,0,0,0,0,0,0,0] (low-to-high pairing),
  DPP reduce8 self-test = all 28. The intrinsic does what M1 assumes.
- Seed/scales/d: printed identical twin-vs-CPU (`s=49`, `sc`, `d`, `p`).
- Nibble packing of weights: kernel `w0=0x60775500 w1=0x56773424`
  matches hand computation from the same payload bytes.

## Open suspects (each with its ruling check)

1. **LDS consume mapping vs publish layout.** The publish writes per
   `(h,i)` 8 B `[L_i, Hn_i]`; the consume reads per `(h,q)` 16 B as
   `[L_a, H_a, L_b, H_b]` with `a=2q, b=2q+1`. Ruling check: print
   `xl` (4 dwords) for `(h=0,q=0)` and compare against the published
   `L`/`Hn` words (`L0=ed9ace18` etc. above) — verifies the consume
   reads the intended slots.
2. **Per-dot partials under the two-plane code.** The verified dots were
   probed standalone, not in situ. Ruling check: capture per-dot
   `lo0/lo1/hi0/hi1` in-kernel (4-line printf, already drafted once —
   see git history) and compare against hand values for lane 0
   (`lo0=347 lo1=280 hi0=-4 hi1=-47`, derived in this file's § “The
   exact divergence” thread).
3. **Weight-row or slot mis-selection in the product hook only**
   (`m1_qt49_bind` arg order vs `grouped_qt49_gemm_prepared` call site).
   The oracle calls the hook directly with the decode tuple, so a hook
   bug would also break the oracle the same way — ruling check: run the
   oracle with `m=2305`-style shape perturbation is NOT the check;
   instead byte-compare `expert_weight_ptrs[e]`/`Xq` pointers against
   the incumbent call in the same process (both printed as u64).

## Log paths (all under the worktree unless noted)

- `tmp-d1/m1-terminal.log` — terminal clean-oracle verdict run.
- `tmp-d1/m1-triples.log` — twin/inc/cpu triples + mirror (mirror==CPU).
- `tmp-d1/m1-perdot.log`, `tmp-d1/m1-words.log`, `tmp-d1/m1-dots.log`,
  `tmp-d1/m1-cpre.log`, `tmp-d1/m1-align.log`, `tmp-d1/m1-seedfix.log`,
  `tmp-d1/m1-split.log`, `tmp-d1/m1-census*.log`, `tmp-d1/m1-lohi.log`,
  `tmp-d1/m1-full16.log`, `tmp-d1/m1-nib*.log`, `tmp-d1/m1-batched*.log` —
  diagnostic progression (X-layout fix, −4s fix, Rng fix, nibble proof,
  dot/reduce probes, per-dot and word-level compares).
- `D:/hipfire-models/inkling2-evalwork/d1-xt-prefill-{off,on}.kldseq{,.json}`
  — step-1 KLD re-pin (green, committed).
- `tmp-d1/ttft-{689,5302}/` (+ `ttft-689-AA-null/`) — step-2 TTFT A/B cells.

## Repro

```sh
git checkout <this-branch>@<this-commit>   # see PR #1258
cargo build --release -p rdna-compute --example moe_grouped_qt49_m1_oracle
HIPFIRE_INKLING2_QT49_M1=1 target/release/examples/moe_grouped_qt49_m1_oracle.exe --reps 15 --warm 100
# expect: twin med ~45 us, `identical=false`, `exact CPU 0/128`, exit 1
```

## Precise question for the reviewer

Given the ruled-out list above, where does the composed twin diverge
from its (individually verified) parts? The single most informative
next measurement is the in-kernel per-dot breakdown (`lo0/lo1/hi0/hi1`,
expected `347 280 -4 -47` for lane 0, h=0) — if any dot disagrees, the
fault is in that dot's operands as consumed (not as published); if all
four agree, the fault is downstream of the dots (reduce input
assembly, seed application order, or fold) despite each piece passing
standalone.
