# Prior art: original architectural innovations in hipfire

This document records original architectural and kernel-level
innovations that originated in hipfire, with their first-public dates
and canonical commit hashes pulled from this repository's git
history. It exists so that:

1. Downstream forks and reimplementations can attribute correctly
   even when they do not copy code verbatim (see
   [AGENTS.md](AGENTS.md) for the agent-facing notice and
   [NOTICE](NOTICE) for the license-grade attribution requirements).
2. External worklogs and benchmarks that reference hipfire-originated
   optimizations have a stable, dated reference to cite.
3. Future hipfire maintainers can resolve "who invented X first"
   questions against this repository rather than against memory.

This is not an exhaustive list. It covers innovations called out
specifically in external contexts (e.g. project worklogs that
benchmark or port hipfire kernels) plus the architectural decisions
that distinguish hipfire from prior-art Rust inference engines.

All dates are local-timezone dates on the commit; commit hashes
resolve in this repository's history. Co-originators are credited
when their substantive contribution is reflected in `git blame` at
the ≥ 30 % share threshold on the canonical file (the same threshold
that drives per-file SPDX/copyright headers — see
`scripts/governance/apply_spdx_headers.py`).

---

## 1. `dlopen` of `libamdhip64` as the runtime architecture

| | |
|---|---|
| First commit | `48dc6c10` |
| Date         | 2026-03-20 |
| Originator   | Kaden Schutt |
| Canonical files | `crates/hip-bridge/src/ffi.rs`, `crates/hip-bridge/src/lib.rs`, `crates/hsa-bridge/src/lib.rs` |
| Follow-up    | `69416038` "phase 4: hip-bridge FFI layer complete and verified" (2026-03-20) |

hipfire's bridge layer loads `libamdhip64.so` (and optionally
`libhsa-runtime64.so`) at runtime via `libloading` / `dlopen`. There
is NO build-time HIP/ROCm dependency — the engine binary links only
against `libc` + `libloading` + `libdl`, and discovers AMD's
userspace runtime at startup. This pattern was lifted in spirit from
ncdrone/rustane's ANE bridge but adapted to a substantially different
target (AMD ROCm versus Apple Neural Engine) and made the load-bearing
choice for hipfire's "no ROCm install pain" deployment story.

---

## 2. HFQ4-G256 quantization format

| | |
|---|---|
| First experiment (NOT KEPT)  | `bcbc76f8` (2026-03-21) "phase5-hfq4g128: 14 VGPRs but slower than Q4K" |
| First kept variant           | `8cf834be` (2026-03-21) "phase5-hfq4g256: matches Q4K wall-clock at 18 VGPRs, 5.6% smaller" |
| End-to-end model integration | `4e9bb86e` (2026-03-21) "all-HFQ4-G256 Qwen3-8B end-to-end" |
| Originator                   | Kaden Schutt |
| Canonical files              | `crates/hipfire-quantize/src/hfq.rs`, `kernels/src/gemv_hfq4*.hip`, `kernels/src/gemm_*_hfq4g256_*.hip` |

A 4-bit weight quantization format designed to map cleanly onto RDNA
wave32 + dp4a / V_DOT2 / WMMA instruction families. Group size 256
chosen empirically to balance VGPR pressure (18 VGPRs vs Q4K's
broader footprint) against scale storage overhead. The format
matched llama.cpp Q4_K's wall-clock at introduction while shipping
5.6 % smaller; subsequent kernel work pushed it past Q4_K on per-row
multi-row schedules.

HFQ8 (8-bit sibling, same packing convention) followed the same
design pattern.

---

## 3. HFQ4 GEMV with 32-thread workgroup + `__launch_bounds__(32, 16)`

| | |
|---|---|
| First commit | `c0749eec` |
| Date         | 2026-03-22 |
| Originator   | Kaden Schutt |
| Canonical files | `kernels/src/gemv_hfq4g256*.hip` and the HFQ4 batched-GEMM family |
| Commit subject | "Batched GEMM kernel for HFQ4-G256: 2.1x on attn, 1.4x on FFN" |

The combination of:

- a 32-thread workgroup (one full RDNA wave32 = one workgroup),
- `__launch_bounds__(32, 16)` to instruct the compiler that the
  kernel runs with exactly 32 threads / WG and targets ≥ 16
  concurrent waves per CU,
- one output row per workgroup, dp4a-packed inner loop, persistent
  output accumulator in VGPRs,

is the load-bearing kernel shape that hipfire's HFQ4 GEMV family
uses across RDNA1 / RDNA2 / RDNA3 / RDNA4 and (with wave64 + MFMA
variants) across CDNA. The 32-thread WG + the specific
`__launch_bounds__` annotation are what make the occupancy story
work on RDNA's per-CU VGPR/SGPR budget; copying the kernel without
both will either spill registers or under-fill the CU.

This kernel shape is called out specifically in external project
worklogs that have either benchmarked against hipfire or attempted
to port the pattern. PRIOR-ART.md exists in part so that "where did
this shape come from" has a stable answer dated 2026-03-22.

---

## 4. MagnumQuant family — FWHT-rotated weight quantization

| | |
|---|---|
| First public commit | `246501ab` |
| Date                | 2026-04-08 |
| Originator          | Kaden Schutt |
| Research scaffold   | `e221a022` (2026-04-09) "feat(magnum): add MagnumQuant + butterfly rotation research crate" |
| MQ4 registry + .mq4 file format | `b3b7c7b8` (2026-04-10) "feat(cli): MQ4 family registry + .mq4 extension support" |
| MQ4-Lloyd extension | `5b3de4d0` (2026-05-07) "feat(mq4-lloyd): Phase 1 — quantizer + slow GEMV + 9B PPL viability" |
| Canonical files     | `crates/hipfire-quantize/src/{mq4,mq8,fwht}.rs`, `crates/magnum/`, `kernels/src/{rotate_x_mq,fused_rmsnorm_mq_rotate,gemv_mq4*}.hip` |

MagnumQuant (MQ4, MQ8) applies a FWHT (Fast Walsh-Hadamard Transform)
rotation to each weight group before quantization, redistributing
outlier magnitudes uniformly across the group and producing a tighter
post-quant distribution. The format ships with three integrated
pieces:

1. **Offline quantizer** that applies FWHT-256 (or other group sizes)
   per group and quantizes the rotated weights.
2. **Online rotator** kernels (`rotate_x_mq`, `fused_rmsnorm_mq_rotate`)
   that apply the same FWHT to the activation at GEMV / GEMM time so
   the matmul mathematically equals the unrotated product.
3. **Fused fast path**: the activation rotation is fused into rmsnorm
   so the FWHT cost amortizes against work the model was already
   doing.

The `.mq4` and `.mq8` file formats and the MagnumQuant naming are
hipfire-originated. The MQ4-Lloyd extension (Lloyd-Max codebook +
LDS-codebook GEMV) extends the family without breaking the MQ4
on-disk format.

---

## 5. HFP4 / MFP4 — RDNA-native FP4 quantization

| | |
|---|---|
| Format PRD          | `82b91b67` (2026-05-06) |
| HFP4 v1             | `bed124bb` (2026-05-09) "feat(HFP4): RDNA-optimal FP4 (E2M1 + UE8M0 g32 + FP16 row scale) v1" |
| MFP4G32 v1          | `d2462059` (2026-05-09) "feat(MFP4): MFP4G32 — HFP4G32 + offline FWHT (drop-in MQ4 replacement) v1" |
| Originator          | Kaden Schutt |
| Canonical files     | `crates/hipfire-quantize/src/hfp4.rs`, `kernels/src/gemm_hfp4g32_*.hip` |

HFP4 packs an E2M1 FP4 mantissa with a UE8M0 group-of-32 microscale
+ a FP16 per-row scale, designed for RDNA dp4a / WMMA dequant. The
format trades the wider group-size of HFQ4-G256 for a tighter
microscale at G32 that matches WMMA tile arithmetic exactly. MFP4G32
layers offline FWHT (per MagnumQuant) on top, producing a drop-in
MQ4 replacement that preserves the FP4 group structure for hardware
that has fast FP4 paths.

NOTE: HFP4 / MFP4 are not the project's recommended default format
as of 2026-05-19 — MQ4 remains canonical. The formats are catalogued
here as research artifacts and remain available behind feature flags.

---

## 6. asym{4,3,2} KV cache + asym-aware flash attention

| | |
|---|---|
| First commit | `b7e55f47` |
| Date         | 2026-04-13 |
| Originator   | Kaden Schutt |
| Canonical files | `kernels/src/attention_flash_asym3_tile.hip`, `crates/hipfire-runtime/src/kv_cache.rs` (asym mode arms), `crates/hipfire-quantize/src/asym.rs` |
| Release tag  | `13d068ab` (2026-04-13) "chore(release): 0.1.5 \"redline\"" — first shipped release with asym3 KV |

A KV cache quantization family that uses per-head, per-position
asymmetric (offset + scale) integer encoding at 4-bit, 3-bit, and
2-bit precisions, replacing an earlier Givens-rotation-based scheme.
The matching flash-attention kernel
(`attention_flash_asym3_tile.hip`) dequantizes asym3 K and V tiles
on-the-fly into the attention compute, never materializing a
full-precision KV cache, and routes through a `flash_mode` tri-state
(off / on / forced) that the runtime selects per-shape.

asym3 is the project's canonical KV mode as of 2026-04-26 (see
`CLAUDE.md` "Canonical bench config" for the bench-grade evidence
behind that default flip). The 372 B/head footprint at asym3 vs
1024 B/head at fp16 is what unlocks 27B-class models on consumer
24 GB cards with usable context.

---

## 7. DDTree-RDNA speculative decode (removed in 0.5.0)

> DDTree tree verify was removed from the tree in 0.5.0 (research-only, off
> by default, slower than the linear DFlash chain on every drafter measured).
> This section is kept as provenance for the contribution; the files named
> below exist only in git history at and before the 0.4.x line.

| | |
|---|---|
| Algorithm 1 + greedy walk + top-K extraction | `c9b1f4e8` (2026-04-14) |
| spec_step_ddtree spike                       | `27d80270` (2026-04-14) |
| linearize_tree (tokens, positions, mask)     | `62d666fc` (2026-04-14) |
| tree-attention bias for asym{3,4,2}          | `f0ee980e` (2026-04-14) |
| persistent bias + heap top-K perf            | `6a3d0d53` (2026-04-14) "perf(ddtree): persistent bias + heap top-K → 3× faster" |
| Wire-up + Path C PRD                         | `f94ed073` (2026-04-28) — **Grégory D** ([@flamme-demon](https://github.com/flamme-demon)) co-originator on the wire-up + PRD |
| Originator                                   | Kaden Schutt (algorithm + kernel side) |
| Co-originator                                | Grégory D (wire-up, Path C PRD, RDNA3 validation w/ Lucebox/buun) |
| Canonical files (history only)               | `crates/hipfire-runtime/src/ddtree.rs`, `crates/hipfire-runtime/src/speculative.rs`, kernels with tree-attention bias |

A speculative-decode tree algorithm adapted from the DDTree paper
(arXiv:2604.12989) and integrated with hipfire's flash-attention +
asym-KV kernels. The hipfire-originated pieces are:

- a pure-Rust implementation of Algorithm 1 (greedy walk + top-K
  extraction over a draft-model log-prob heap),
- `linearize_tree_with_parents` to produce a (tokens, positions,
  parent-mask) tuple consumable by a single batched target-attention
  invocation,
- tree-attention bias kernels that overlay the ancestor-only verify
  mask onto the asym{3,4,2} batched-flash and the q8_0 KV variants
  without unrolling into a separate verify pass,
- persistent-bias + heap-based top-K perf path (3× speedup over the
  initial implementation).

Grégory D (`@flamme-demon`) contributed the wire-up integration and
the Path C PRD in PR #72 (commit `f94ed073`, 2026-04-28) and
validated the result on RDNA3 via Lucebox / buun. Per the
`crates/hipfire-runtime/src/ddtree.rs` SPDX header which carries
`SPDX-License-Identifier: MIT OR Apache-2.0` with both copyright
lines preserved, Grégory D is the substantive secondary author of
the canonical file.

---

## 8. attention_dflash kernel — tiled online-softmax for DFlash

| | |
|---|---|
| First DFlash kernel       | `96781c13` (2026-04-13) — Kaden Schutt ("feat(dflash): Phase 3 — draft forward pass") |
| Tiled online-softmax port | `35c815a6` / `1083d48b` (2026-05-09) — **alpineq** primary author |
| Full-workgroup V accum    | `471446ea` / `b80e85b5` (2026-05-09) — alpineq |
| -INFINITY sentinel        | `5bf3c0c2` (2026-05-10) — alpineq |
| Parity sweep              | `2908df1f` (2026-05-10) — alpineq |
| Co-originators            | Kaden Schutt (initial kernel + RDNA lowering), alpineq (tiled online-softmax kernel rewrite) |
| Canonical file            | `kernels/src/attention_dflash.hip` |

### Priority note — the DFlash *method* is not ours

An earlier revision of this file claimed the "DFlash algorithm" as
originating in hipfire commit `96781c13`. **That claim is withdrawn.**

> Jian Chen, Yesheng Liang, Zhijian Liu.
> *DFlash: Block Diffusion for Flash Speculative Decoding.*
> arXiv:2602.06036, published **2026-02-05**.

The paper describes the same technique under the same name: a
lightweight **block diffusion** model that drafts a whole block in a
single forward pass, **conditioned on context features extracted from
the target model**. That is what hipfire's DFlash does — see
`speculative.rs`, where a block is initialised to `mask_token_id` and
denoised against a cumulative `target_hidden` buffer.

hipfire's first DFlash commits are `fac96ee8a` / `c7e31df33`
(2026-04-09, "Phase 1 dual model slot infrastructure" and "Phase 3
hidden state extraction for DFlash") with the first kernel at
`96781c13` (2026-04-13) — **two months after** the paper. Independent
arrival is plausible and no copying is asserted in either direction,
but the publication date settles priority and this repository should
not claim otherwise.

### What in this area *is* first-publish original work here

The method being prior art does not diminish the implementation, which
is not derived from any reference code:

- `kernels/src/attention_dflash.hip` — the non-causal bidirectional
  within-block attention kernel, initial form by Kaden Schutt, current
  canonical tiled online-softmax form by **alpineq** (May 2026, primary
  author per `git blame` of the pre-relicense commit).
- The RDNA/wave32 lowering of the draft path, the asym-KV integration,
  and the block/verify plumbing in `crates/hipfire-arch-qwen35/src/speculative.rs`.
- **DDTree-RDNA** (§7) — a separate contribution, unaffected by this note.

The kernel's `SPDX-License-Identifier: MIT OR Apache-2.0` header
preserves both copyright lines, with alpineq listed first per the
descending-share rule.

When attributing, treat three things as distinct: DFlash-the-method
(Chen/Liang/Liu, arXiv:2602.06036), hipfire's DFlash implementation
(Kaden Schutt), and `attention_dflash`-the-kernel in its shipping form
(alpineq).

---

## 9. Redline — bare-libdrm / direct-KMD GPU dispatch

| | |
|---|---|
| Crate scaffold              | `bad4698b` (2026-04-04) "feat: redline crate — direct-KMD GPU compute (bypasses HIP)" |
| .hsaco ELF parser           | `7b3143a4` (2026-04-04) "feat(redline): .hsaco ELF parser — extract kernel descriptors" |
| Compute queue + PM4 submit  | `8918246a` (2026-04-04) "feat(redline): compute queue + PM4 submission — GPU executes commands" |
| First working dispatch      | `951c85e4` (2026-04-04) "fix(redline): CsRequest struct layout + WRITE_DATA works" |
| Originator                  | Kaden Schutt |
| Canonical files             | `crates/redline/src/*` |

The `redline` crate is a from-scratch implementation of compute-only
GPU dispatch over the AMD KMD ioctl surface (`/dev/dri/renderD*`),
including:

- a .hsaco ELF parser that extracts kernel descriptors directly
  (skipping `hipModuleLoad`),
- compute-queue creation via `amdgpu_cs_ctx_create` ioctls,
- PM4 packet construction (WRITE_DATA, DISPATCH_DIRECT, ...) for
  dispatch + signalling,
- userspace-side compute scheduling without the HIP runtime in the
  loop.

Redline is a research/insurance-policy crate: if the userspace HIP
runtime regresses, breaks on an arch, or vanishes on a future ROCm
release, hipfire retains a route to the metal. It is not on the
default execution path. It is published under Apache-2.0 like the
rest of hipfire and exists explicitly to be a
reference implementation for anyone needing the bare-KMD pattern.

---

## 10. Recurrent-state prompt cache — LCP forward-extension for hybrid models

| | |
|---|---|
| Cumulative KV + DeltaNet recurrent state across turns | `afbaa8c5d` (2026-04-04) |
| Prefix-cache via LCP detection + `cached_tokens` usage | `ee3d02a41` (2026-05-24) |
| Per-turn token cache (kills BPE re-encode drift)      | `7d3643539` (2026-05-24) |
| Cache-under-jinja via verbatim splice                 | `2c0784bc3` (2026-06-09) |
| Originator   | Kaden Schutt |
| Canonical files | `crates/hipfire-runtime/examples/daemon.rs` (`cache_eligible` / `plan_from_rendered` / `plan_cache`), `crates/hipfire-runtime/src/cache_plan.rs` (`CachePlan` / `CachePolicy`, `5510a1600`) |

Cross-request prompt-cache reuse keyed on the **longest common token
prefix** rather than on whole-prompt equality, for models whose
resumable state is *not* just attention KV. On Qwen3.5/3.6 the
snapshot that has to survive a turn boundary includes the DeltaNet
**recurrent state** and convolution state alongside KV; restoring KV
alone silently corrupts generation. `afbaa8c5d` (2026-04-04) is the
first commit carrying recurrent state through a multi-turn boundary;
`ee3d02a41` (2026-05-24) is the first LCP-keyed cross-request prefix
cache with `cached_tokens` reported back in the usage block.

Two supporting details that are easy to miss and load-bearing in
practice:

- **BPE re-encode drift** (`7d3643539`) — re-tokenizing turn N+1's
  rendered prompt does not necessarily reproduce turn N's token ids at
  the shared prefix, so an LCP computed over freshly-encoded tokens
  can under-match or, worse, mis-match. hipfire caches the per-turn
  token ids instead of re-encoding.
- **Jinja verbatim splice** (`2c0784bc3`) — a chat template that
  re-renders the whole conversation will perturb bytes inside the
  supposedly-stable region. The cache render path splices verbatim
  rather than re-rendering, which is what keeps the prefix
  byte-identical turn over turn.

**Scope of the claim.** What is claimed here is LCP-keyed
cross-request reuse *including recurrent/conv state* for hybrid
attention+SSM models, dated above. What is **not** claimed: the
general idea of prefix caching (long prior art — vLLM automatic
prefix caching, SGLang RadixAttention, and others predate this
repository), nor a multi-slot cross-conversation snapshot store.
hipfire's cache is a **live-session forward extension**: it does not
retain N independent conversation snapshots, so interleaving two
conversations evicts rather than hits. Engines that ship a slot pool
(e.g. Lucebox `--prefix-cache-slots`, merged `c3b71e4b`,
2026-07-27) cover a case hipfire currently does not.

---

## 11. PeaceMaker — native ISA emitter and assembler

| | |
|---|---|
| First ISA-layer commit (`hipfire-isa`, predecessor crate) | `9d12600595` (2026-09-25) "Add ACO post-RA text interchange" |
| Typed AMDGPU ISA builder core                | `794f0450e4` (2026-09-25) "Add typed AMDGPU ISA builder core and fold probe" |
| Custom ISA toolchain + shape certification   | `0a673eed3a` (2026-09-25) "Add custom ISA toolchain, shape certification and cache identity" |
| Builder-emitted iu4 GEMM generators          | `9ac77ec74e` (2026-09-25) "hipfire-isa: builder-emitted iu4 GEMM generators (K128 control + T256 tile)" |
| ISA audit + scheduler sweep (`peacemaker` binary) | `83369571a3` (2026-09-25) "Add peacemaker ISA audit and scheduler sweep" |
| Crate scaffold + gfx1201 typed opcode table  | `f3af73fe45` (2026-09-26) "Scaffold peacemaker crates and gfx1201 typed opcode table" |
| gfx1201 typed machine codec                  | `6b983fd573` (2026-09-26) "Implement gfx1201 typed machine codec and KT48 snapshot" |
| lift / emit wiring                           | `d4eac35c31` (2026-09-26) "C7: lift_object/emit/lift_text wiring and KT48 T1-T9 integration suite" |
| gfx1100 / gfx1151 typed ISA census           | `256d2056bf` (2026-09-28) "peacemaker: seed gfx1100 and gfx1151 typed ISA census" |
| Typed authoring core (`peacemaker-author`)   | `e3c727c6ac` (2026-10-01) "feat(pm): M0 typed core (peacemaker-author) over the hipfire-isa builder; port iu4_v2c/iu4_v2b/iu4_gemm" |
| PM-emitted sym IU4 MoE, gfx1151 + gfx1201    | `68d3af53ec` (2026-10-01) merge of `0480d39e5` |
| First PM gfx942 (CDNA) kernels               | `d041f6ec0f` (2026-10-14) "peacemaker-isa kernels/cdna: first PM gfx942 kernels with HIP twins, Tier C in emulation" |
| CPU-emulator hardware differential           | `c93e4b3645` (2026-10-22) "feat(peacemaker-rip): hardware differential for the CPU emulator" |
| PM twin of the A3B fp8 Q-resident FA2 prefill attention | `1a17d661a3` (2026-11-06) |
| Originator                                   | Kaden Schutt |
| Contributors (below the 30 % threshold)      | Björn Bösel (`peacemaker-isa`, `peacemaker-author`) and others named in `git log` on the canonical paths |
| Canonical files                              | `crates/peacemaker-isa/`, `crates/peacemaker-author/`, `crates/peacemaker-ir/`, `crates/peacemaker-lift/`, `crates/peacemaker-rip/`, `crates/peacemaker-cdna/`, `crates/peacemaker-npu/` |

PeaceMaker is hipfire's own ISA-level kernel emitter and assembler. It
began on 2026-09-25 as a typed AMDGPU instruction builder with a
custom toolchain and per-shape certification inside `hipfire-isa`, and
was split into the `peacemaker-*` crates on 2026-09-26. The crates
contain:

- a typed opcode table, machine codec and IR for gfx1201, later
  extended with gfx1100, gfx1151 and gfx942 (CDNA) censuses and
  constructors,
- a lift path that decodes a code object into the typed IR and an emit
  path that lowers it back to machine code,
- `peacemaker-author`, a typed authoring layer (LDS region states,
  rings, barriers, wait tokens, wave and workgroup scopes) over the
  builder,
- `peacemaker-rip`, a CPU emulator for authored kernels, with a
  differential against hardware,
- hipfire kernels authored through it (for example the `fa2_*`
  attention kernels and the IU4 / MQ6 GEMM families), shipped as
  certified code-object bundles.

---

## 12. Railgun — certified typed dispatch programs

| | |
|---|---|
| First `railgun`-named commit (gfx11 boundary-cost microbenchmark) | `f6d2da4b14` (2026-09-29) |
| E0: gfx1201 bulk DeltaNet snapshot, two-launch GDN replay         | `0d47eab94a` (2026-09-29) |
| D8: DFlash rollback without the DeltaNet restore copy (default off) | `8a4ebe1f95` (2026-09-29) |
| S1: `railgun`, `railgun-cert`, `railgun-corpus`, `railgun-jitcorpus` crates | `923f0f22d3` (2026-10-01) "railgun S1: offline crates from railgun/m1p 7fda2ae81 (no runtime linkage)" |
| Runtime half (MC / MR / G0 / M1 shadow / M2 check / M1' pacing) | `3612f0b007` (2026-10-02) merge of `165f57069` |
| `railgun::npu` (XDNA2 / AIE2P stack folded in, dark)              | `c8fb82c224` (2026-10-04) |
| Explicit native MQ6 programs on gfx1151                           | `c53f5a62e8` (2026-10-25) — HUSRCF |
| Pinned PM-object registration, async submit/wait, resource kinds  | `e2ddbd1bb5` (2026-11-05) |
| Originator                                                        | Kaden Schutt |
| Contributors (below the 30 % threshold)                           | Björn Bösel (`railgun-cert`), HUSRCF (`railgun`) |
| Canonical files                                                   | `crates/railgun/`, `crates/railgun-cert/`, `crates/railgun-corpus/`, `crates/railgun-jitcorpus/` |

Railgun is a set of crates that describe a model step as a typed
dispatch program, certify that program against a recording inventory of
the launch sites it replaces, and replay it. The `railgun-cert` crate
holds the inventory and the funnel counts, `railgun-corpus` and
`railgun-jitcorpus` hold the corpus of code objects and JIT modules a
program may reference, and `railgun::npu` carries the NPU program path.
The runtime half is opt-in and covers the observation (G0), shadow
(M1), check (M2) and pacing (M1') modes. D8 and E0 are the first
program-level changes, both byte-identical to the path they replace.

Railgun is distinct from Redline (§9): Redline is the retained PM4
capture/replay layer, and Railgun is the typed program and its
certification.

---

## Provenance verification

Every commit hash above resolves in this repository. To verify:

```sh
git show --stat <hash>           # see the diff
git log -1 --format='%an %ai' <hash>   # see author + date
```

The `v-mit-final` tag marks the final commit (`d46f81b6`) before the
dual-license transition; everything in this PRIOR-ART.md is in the
pre-tag history and was published under MIT first, then dual
MIT/Apache-2.0, and is Apache-2.0 as of v0.3.0. The prior-art claims
here do
not depend on which license applies — they depend on this being the
canonical repository where the innovations first shipped.
