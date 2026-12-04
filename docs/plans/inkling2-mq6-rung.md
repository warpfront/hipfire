# Inkling2-mini MQ6 rung (qt47 experts + dense-qt44) — follow-on brief

 parked follow-up to the MQ3/MQ5 dense-split work
 (`docs/plans/inkling2-mq35-prefill-parity.md`). Do not start until the
 dense-split files are built, pinned, and bench-validated: this rung reuses
 that entire mechanism (per-tensor widths, `dense_qt` certify/route/census
 pattern, `--dense-qt44` recipe shape).

## 0. What it is

**Status 2026-12-03, evening: quantizer side (Item 1 + Item 2) and loader
certify/admit (Item 4 minus the grouped-core dispatch it gates on) implemented
in the pre-rebase tree, uncommitted, all tests green
(`cargo test -p hipfire-arch-inkling2 --lib`: 120 passed;
`cargo test -p hipfire-quantize --bin hipfire-quantize` inkling2 subset: 32
passed, incl. new `mq6g256v2_symmetric_*`, `inkling2_mq6_recipe_selection`,
`inkling2_mq6_dense44_split_census`, and loader-side `mq6_*` certify/admit/
refusal tests; full quantize bin suite shows only the 11 pre-existing
environmental Temp-fsync failures). NOT started: the grouped W6A8 expert core
+ M1 twin (Item 3), any file mint, KLD. No file can serve yet, by design:
admission stays refused and prefill/dispatch have no qt47 grouped path — a
qt47 load certifies, then fails closed to scalar or refuses by name. Do not
mint files until Item 3 lands and the KLD pin passes.
**Residual:** end-to-end load of a real qt47 file is untested (no file exists
yet, deliberately); scalar-fallback fail-closed behavior is verified by unit
tests + by construction (every dispatch arm is dtype-gated, same as qt48/qt49).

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

### Item 1 — Symmetric MQ6 encoder + header verifier (quantizer, CPU-only)

Today only the asymmetric `quantize_mq6g256v2` exists (`quant_fwht.rs`); there
is no `--mq6v2-symmetric` flag and no `verify_symmetric_headers_mq6`.
Mirror the mq3/mq4/mq5 symmetric family: mid-32 grid, zero = f16(-32·d),
per-128 MSE scale search, `d == 0 → all code 32` canonicalization, encode-time
verify + a `verify_symmetric_headers_mq6` in the `raon.rs` verifier pattern.
Unit tests: synthetic round-trip (zeros exact, worst/mean error bounds like the
qt49 tests), header verifier accept/reject cases.

### Item 2 — Quantizer recipe + census (no GPU needed to validate)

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

### Item 3 — Grouped W6A8 expert core (the big one; GPU work)

Nothing exists: no `moe_grouped_qt47_a8.rs`, no kernel, no M1 twin. This is the
xlds-commit class of work, twice (prefill entries + one-row decode twin):

- `kernels/src/moe_grouped_qt47_a8_sym.{gfx11,gfx12}.hip`: qt44 grouped bodies
  with only the weight load replaced (200 B groups, 6-bit expand), same ABI.
- Launcher + `select_entry_a8_gfx11` default `(2,1)` (safe until the node sweep;
  do NOT copy qt44's nt2r2 threshold — re-measure at 200 B groups, the D5/D6
  lesson).
- `expert_m1_qt47` one-row twin (decode parity needs it; cf. M1-49 receipt).
- Oracle `moe_grouped_qt47_gfx11_oracle` + selector receipt (bitwise vs CPU,
  planted-defect controls), same bar as the qt48/qt49 oracles.
- gfx1201 entries as admitted by proof; start gfx1100-only like D5/D6 did.

### Item 4 — Loader + dispatch + routes (arch-inkling2)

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

### Item 5 — Validation (same gates as the dense-split work)

KLD re-pin (`eval_hipfire` WT2 + code24 vs the MQ4 pins), served A/B prefill +
decode vs MQ4/MQ5 on the 5302-token prompt (fresh loads, bootstrap CI, binary
md5s), `serve_harness` battery+chain with eyeballed output, greedy token-ID
equality vs the same file across builds (not cross-width).

## 2. Explicitly out of scope

- MQ6 dense without MQ6 experts (the MMQ kernel exists, but 6-bit dense buys
  nothing measurable on 2.5% of the weights — quality lever too small to
  justify a file, pin, and serve surface).
- MQ6 unembed/head variants: unembed rides the body width (base rung); no
  below-width heads (keeper rule stands).
- gfx1151/gfx1201 widening beyond what proof supports; start gfx1100-only.
- Any change to the MQ3/MQ4/MQ5 files, pins, or gates in flight.

## 3. Effort sketch

Item 1: days (quant code + CPU tests). Item 2: days (mechanical, template
exists). Item 3: weeks (new kernel family + oracle + M1 + receipts — the only
item without a template). Item 4: days (mirrors qt48/qt49 arms). Item 5: days
+ machine time (requant + KLD + A/B). Do not schedule before the dense-split
files land; do not start Item 3 without the Item 1 encoder proven on CPU.
