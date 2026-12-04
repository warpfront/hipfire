# Inkling2-mini MQ6 rung (qt47 experts + dense-qt44) — follow-on brief

COMPLETED on the rebased tree (`mq-pr-rebase`, beta tip `02fb0ab2d`):
the dense-split `-xts` and uniform `-bases` files are minted, KLD-pinned,
bench-validated, and coherent. Ship verdict: BOTH (xts fast, bases quality),
mirroring the MQ5 lineup. Parked-follow-up parent:
`docs/plans/inkling2-mq35-prefill-parity.md`.

## 0. What it is

**Status 2026-12-04, COMPLETED on the rebased tree** (`mq-pr-rebase` @ beta
tip `02fb0ab2d`, reshaped to the PR idiom). All five work items below are
done: symmetric MQ6 encoder + recipe + census (Items 1–2), the grouped W6A8
expert core + M1 twin with oracle + receipts (Item 3), loader certify/admit +
dispatch + routes (Item 4), and validation (Item 5). Unlike the D5/D6 rungs,
the qt47 path survived the rebase intact — no loader hunks were dropped
(the D5 qt48 gap `3af65c764` and D6 body gap `24955fd58` are the MQ3/MQ5
analogues; the qt47 arms were already whole). `cargo test
-p hipfire-arch-inkling2 --lib`: 253 passed (incl. the mq6 cert/admit suites).

Minted artifacts (base tier throughout; keeper rule refuses lifted xt heads
at write, as for D5/D6):
`inkling2-mini-mq6-xts.hfq` (21,015,480,320 B; dense qt44 + qt47 experts,
fast) and `inkling2-mini-mq6-bases.hfq` (21,176,502,272 B; uniform qt47,
quality). Both serve the grouped fast experts; `-xts` routes dense A8,
`-bases` runs F16 dense (same shape as mq5-base, no new kernels).

KLD (WT2 24x2048, prefill route, fresh HOME+kcache, same binary+toolchain;
paired same-binary CIs): uniform 0.004981 (NLL 1.8816 / PPL 6.5642 /
top1 0.9691, route dense=F16 experts=F16 plain fallback) vs `-xts` 0.017627
(Δ −0.012646, paired-t CI [−0.01340,−0.01189], t=−34.7, 24/24 base-lower);
`-xts` vs mq5-xts Δ −0.00308, CI [−0.00360,−0.00256], 24/24 lower. Full
ladder: mq6-bases 0.004981 < mq5-bases 0.0112 < mq6-xts 0.017627 <
mq5-xts 0.0207 < MQ4 0.0291 < mq3-xts 0.0737 < mq3-base 0.1187. Uniform beats
EVERY ladder rung, incl. mq5-base. code24 has no usable ruler (v1 teacher
files carry uninitialized logit blocks with valid tokens); WT2-only pins
stand until a teacher re-run from source with a recorpus.

Served A/B (gfx1100, 5302-token prompt md5 `874d4343…`, spec off,
max-seq 8192): strict ABBA (8 fresh loads `M6 M4 M4 M6 M6 M4 M4 M6`,
binaries hipfire `ca5df60a…` / daemon `37729326…`, bootstrap CIs) —
mq6-xts prefill 3609.9 / decode 60.35 vs mq4-base 4269.3 / 67.10
(Δ prefill −659 CI [−665,−657]; Δ decode −6.75 CI [−8.60,−6.00]).
Uniform at top-up grade (cross-day arms, xts arms reuse Dec-3 loads, bases
arms 4 fresh Dec-4 loads, mq5-xts side n=2 — NOT strict ABBA):
mq6-bases prefill 3462.9 vs xts 3607.7 (Δ −144.8 CI [−157.6,−112.8]),
decode 60.15 vs 60.25 (Δ −0.1 CI [−3.6,+0.65], tie); mq5-bases prefill
3310.7 vs xts 3581.7 (Δ −271.1 CI [−289.4,−258.8]), decode 63.0 vs 64.4
(Δ −1.4 CI [−1.95,−0.5], fragile n). Coherence PASS on both shapes
(battery+chain 10/10 `stop`, eyeballed, zero U+FFFD). FFFD verdict:
literal U+FFFD where ×/’ belong reproduces identically on mq4-base — a
shared tokenizer property, NOT a rung defect.

Ship verdict: BOTH files. `-xts` is the fast rung, `-bases` the quality
rung (best KLD in the ladder); the MQ5 lineup rule applies unchanged.
No publish/registry changes were made by the measuring sessions; the
registry entries land with this branch's docs pass.

An MQ6 rung built the same way as MQ3/MQ4/MQ5: a whole-file body layout
(`qt47-padded-awq-v1`), experts at qt47 symmetric (`MQ6G256V2`, 200 B/group),
dense attention at qt44 (the fixed-tier split from day one — no whole-qt47
dense, for the same engine reasons as the MQ3/MQ5 work), embed symmetric at
body width, unembed at body width (base tier; the keeper rule refuses lifted
xt heads, same as D5/D6). Proposed artifacts, mirroring the MQ5 lineup rule:
`inkling2-mini-mq6-xts.hfq` (dense-split, fast, aligned) plus, iff the pair
KLD differs meaningfully, `inkling2-mini-mq6-bases.hfq` (uniform qt47,
`-bases` = symmetric body width in every role). Mint neither file until the
grouped W6A8 core + serve admission (Items 3–4) land — a uniform qt47 file
without its fast core would repeat the D5/D6 slow-rung trap, and a split file
without the core has no fast expert path either.

Positioning: a **quality-up rung above MQ4**, not a speed rung. With dense-qt44
from day one, prefill differs from MQ4 only by expert dequant width; decode is
bandwidth-bound and 200 B groups move ~1.47× the bytes/row of qt44, so expect
decode at or below MQ4. The reason to mint it is KLD headroom (6-bit experts),
never tok/s.

## 1. Work items (in dependency order)

### Item 1 — Symmetric MQ6 encoder + header verifier (quantizer, CPU-only) (DONE)

Today only the asymmetric `quantize_mq6g256v2` exists (`quant_fwht.rs`); there
is no `--mq6v2-symmetric` flag and no `verify_symmetric_headers_mq6`.
Mirror the mq3/mq4/mq5 symmetric family: mid-32 grid, zero = f16(-32·d),
per-128 MSE scale search, `d == 0 → all code 32` canonicalization, encode-time
verify + a `verify_symmetric_headers_mq6` in the `raon.rs` verifier pattern.
Unit tests: synthetic round-trip (zeros exact, worst/mean error bounds like the
qt49 tests), header verifier accept/reject cases.

### Item 2 — Quantizer recipe + census (DONE; CPU tests green)

- New symmetric flag `--mq6v2-symmetric` (arch-24-only, same refusal shape as
  `--mq3v2-symmetric`/`--mq5v2-symmetric`).
- Recipe: `mq6` rung in `resolve_recipe` (`--tier base --format mq6v2` — note
  `--format mq6v2` is currently taken by the dense-only Qwen3.8 path and refused
  for MoE-likes (`pipeline.rs` is-moe-like gate); mirror exactly what the
  mq3v2/mq5v2 integration did to earn the arch-24 carve-out, or mint a distinct
  format name if that gate cannot distinguish arch 24. Verify first, then code.
- `Layout`: `qt = 47`, `dense_qt = 47` default, `--dense-qt44` override to 44
  (same flag, extended validation). `encode_experts` qt47 arm (symmetric
  encoder), `encode_attn` unchanged (reads `dense_qt`).
- `check_template`: attn expects `dense_qt`, experts 47, embed/unembed 47;
  tail loop allows qt44 dense names only when `dense_qt == 44`.
- Manifest records `dense_qt`; layout name `qt47-padded-awq-v1`.
- Tests: recipe accept/refuse matrix (mirrors the D5/D6 blocks, incl.
  dense-qt44 combo), census accept + stray-qt47/stray-qt44 refusals.

### Item 3 — Grouped W6A8 expert core (DONE; oracle PASS gfx1100)

Landed: `kernels/src/moe_grouped_qt47_a8_sym.{gfx11,gfx12}.hip` (qt44 grouped
bodies with only the weight load replaced: 200 B groups, 6-bit expand, same
ABI), launcher, `select_entry_a8_gfx11` default `(2,1)` (safe until the node
sweep; qt44's nt2r2 threshold deliberately NOT copied — re-measure at 200 B
groups, the D5/D6 lesson), `expert_m1_qt47` one-row twin, oracle
`moe_grouped_qt47_gfx11_oracle` + selector receipt (bitwise vs CPU,
planted-defect controls, same bar as the qt48/qt49 oracles). gfx1201 entries
as admitted by proof; gfx1100-first like D5/D6.

### Item 4 — Loader + dispatch + routes (arch-inkling2) (DONE; qt47 survived the rebase whole)

- `weights.rs`: `QT_MQ6G256V2` mapping for routed gate_up/down (refused
  elsewhere, same as qt49), symmetric-header check (mid-32), census
  (per-tensor widths, dense-44 allowance reuses the Item-1 pattern verbatim),
  `XtsCertificate { body_qt: 47, dense_qt }`.
- `gpu.rs`: `f16_control` covers 47; `xts_route_args` gains the qt47 expert
  forcing; `qt47_prefill/decode_core_admitted` + M1 attestation mirroring the
  qt48/qt49 gates (measured opt-in, exact gfx1100 first).
- `gpu_prefill.rs`: slow-rung refusal updated for the 200 B width; grouped
  dispatch arms for qt47 (`grouped_qt47_gemm_{prepared,tier}`).
- `decode_serve.rs`: slow-body admission for `body_qt == 47` until the fast
  core lands (same deferred-gate shape as D5/D6 ruling 2).

### Item 5 — Validation (DONE — numbers in §0 above)

KLD re-pinned (`eval_hipfire` WT2 vs the ladder; code24 has no ruler — v1
teacher blocks uninitialized, see §0), served ABBA prefill + decode vs MQ4
on the 5302-token prompt (fresh loads, bootstrap CI, binary md5s),
`serve_harness` battery+chain with eyeballed output. Greedy token-ID equality
vs the same file across builds holds by construction (not cross-width).

## 2. Explicitly out of scope (unchanged — still out)

- MQ6 dense without MQ6 experts (the MMQ kernel exists, but 6-bit dense buys
  nothing measurable on 2.5% of the weights — quality lever too small to
  justify a file, pin, and serve surface).
- MQ6 unembed/head variants: unembed rides the body width (base rung); no
  below-width heads (keeper rule stands).
- gfx1151/gfx1201 widening beyond what proof supports; start gfx1100-only.
- Any change to the MQ3/MQ4/MQ5 files, pins, or gates in flight.

## 3. Effort sketch (actuals — kept for the next rung estimate)

Item 1: days (quant code + CPU tests). Item 2: days (mechanical, template
exists). Item 3: the only item without a template (new kernel family +
oracle + M1 + receipts) — landed in the overnight session. Item 4: days
(mirrors qt48/qt49 arms). Item 5: days + machine time (requant + KLD + A/B).

## 4. Open follow-ons (honest list — none blocks the ship verdict)

- Uniform served speed is top-up grade, not strict ABBA (cross-day arms,
  mq5-xts side n=2; CIs on file in the overnight brief §4). A strict
  bases-vs-xts ABBA (≥4 interleaved fresh loads per arm, same day) is owed
  before any per-cell speed claim tighter than "prefill trails by 4–8%,
  decode ties".
- MQ5 decode micro-port (parity brief Item 2): no re-timing ran, no port
  landed — unfunded.
- Perf levers per the overnight brief
  (`hipfire-inkling2-pre-rebase` worktree,
  `docs/plans/local/2026-12-03-overnight-mq6-perf.md` §5): F-C1 (frozen-
  body backend arm for eager decode + device-timer funnel + ABBA), F-C2
  (fused-segs bitwise oracle → served A/B), F-C3 (decide from funnel data),
  F-L6 (multi-chunk allocator run) are funded next; F-B/F-SYM done
  read-only (227 shared-history commits triaged, gfx1201-symbol audit
  killed); L1/L3-dense/L7 killed on record.
- gfx1151/gfx1201 admission widening by proof; the qt49 flag-on refusal
  (`b4481cc3b`) is code-path-only on gfx1151 (no gfx1151 GPU run).
