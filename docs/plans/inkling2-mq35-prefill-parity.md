# Inkling2-mini MQ3/MQ5 prefill & MQ5-decode parity — execution brief

COMPLETED on the rebased tree (`mq-pr-rebase`, beta tip `02fb0ab2d`).
Follow-up to PR #1258 (whole-file `qt49`/`qt48-padded-awq-v1` MQ3/MQ5 support).
Target GPU for acceptance: gfx1100 (RX 7900 XTX).

## 0. Problem statement

The same model decodes/prefills slower from whole-file qt49/qt48 artifacts than from
qt44, on the same build, same flags, same prompt:

| arm (same prompt, `--max-seq 8192`) | prefill tok/s | decode tok/s |
|---|---|---|
| D1 MQ4 (reference) | 4267.4 | 69.5 |
| pre-rebase MQ4 (infra control) | 4267.6 (+0.0%) | 69.3 (−0.3%) |
| pre-rebase MQ3 + `HIPFIRE_INKLING2_QT49_GROUPED=1` | 3225.9 (−24%) | 68.9 (−0.9%) |
| pre-rebase MQ5 + `HIPFIRE_INKLING2_QT48_GROUPED=1` | 3313.3 (−22%) | 63.2 (−9%) |

Prompt: `benchmarks/prompts/inkling2_d1_ttft_5302.txt` (md5 `874d4343f32bc4db6afc5484447814d6`,
5302 tokens). Bench: `--spec off --runs 3 --warmups 2 --max-tokens 32 --backend noslots
--workload stateless --json`. Binaries pinned: pre-rebase `hipfire.exe 839acc3f…` /
`daemon.exe 53299d39…`; D1 `hipfire.exe 07732b24…` / `daemon.exe fdea7769…`.

The MQ4 cross-build control (4267.6 vs 4267.4) proves **zero infrastructure gap**:
the deficit is route assignment for whole-file 48/49 bodies, not build age.

## 1. Root cause (measured)

Whole-file 48/49 bodies resolve prefill routes as `dense=F16 experts=F16` while qt44
resolves `dense=A8 experts=A8` (load-line `executing: blocked prefill …`). Two
independent causes, verified by kernel-bind diff on the same 5302-token prefill:

1. **Dense projections (measured: ~half the gap).** MQ4 binds
   `gemm_mq4g256v2_residual_mmq_i8_full_add[_t256]` (A8 MMQ via `gfx11_a8_prefill`);
   MQ3/MQ5 bind `gemm_mq{3,5}g256v2_residual_wmma[_gfx11_mw8_lds]` + `gemv_mq{3,5}g256v2`
   (F16). Forcing gate was: `f16_control = body_qt == 48 || body_qt == 49` in
   `crates/hipfire-arch-inkling2/src/gpu.rs (`xts_route_args`, dense now resolves separately), plus the
   slow-rung refusal in `crates/hipfire-arch-inkling2/src/gpu_prefill.rs:1149-1167`.
   There is no dense A8 kernel for 104/168 B groups — the forcing is a fail-safe
   (a 136 B-stride kernel must never read 104 B groups). Producer, scatter, router
   top-k, SiTU, FA2 attention and KV commit are identical on both arms (the fused i8
   producer is gfx1201-only for everyone: `feature_flags.rs:2188`).
2. **Expert prefill entry (investigated, already optimal — see Item 0).** MQ4 binds
   `moe_grouped_qt44_a8_sym_gfx11_nt2r2`; MQ3/MQ5 bind `nt2r1`. The node-bench
   receipts prove `nt2r1` is the measured optimum at 104/168 B groups (`nt2r2`
   is 2–4× slower there), so the entry difference is correct per-width tuning,
   not a gap. Remaining intrinsic cost: +37%/+53% vs qt44 at matched bound.
3. **MQ5 decode (−9%).** No admission difference: `m1_qt48` twins bind
   (`moe_grouped_qt48_a8_sym_m1_{gu,down}`), same F16 dense GEMV as MQ3, no
   `fz_route_row` on either slow arm. Gap = 1.6× weight bytes/row through the same
   launch structure (8 experts × rows × 168 B vs 104 B) + un-receipted M1-48 tuning
   (M1-49 is receipted at 47.3 µs median; M1-48 has no published per-byte number).

The `QT48/49_GROUPED` flag re-routes only the expert *stage* to the grouped A8 core;
it does not touch routes, dense, producers, or entries. D1 needs the same flag on
prefill (`gpu_prefill.rs:3743+` is identical there), so converting to native units
does not fix prefill — only the work below does.

## 2. Goal / non-goals

- Goal: prefill parity (±noise) for whole-file MQ3/MQ5 vs MQ4 on gfx1100, MQ5 decode
  within ~3–5% of MQ3 (bytes set the floor). Zero new kernels except where noted;
  everything reuses admitted, receipted paths.
- Non-goals: no loader redesign, no D1 rebase, no whole-file layout rename, no
  decode-path changes (M1/route_row/scatter untouched), no A4/FP8 tiers for 48/49,
  no gfx1201/gfx1151 behavior change (arch gates stay exact).
- Lineup rule (decided 2026-12-03, from the paired KLDs; applied 2026-12-04):
  ship the dense-split `-xts` file always; ship a uniform-width `-bases` file
  alongside it iff the old-vs-new pair differs meaningfully AND each variant
  wins an axis (speed vs quality). MQ3 fails the test (split wins both) so old
  whole-qt49 files retire — no `mq3-bases` exists (uniform 0.1187 vs 0.0737,
  no speed to trade back, size a wash at +80 MB for `-xts`). MQ5 passes it
  (split wins speed/prefill, uniform wins quality) so both ship. MQ6 follows
  the same rule (see the rung brief — both ship there too). This is a
  speed/quality variant pair, not a revival of the xt/base/pro tier ladder:
  both files stay base tier, and the keeper rule on heads stands.
- Rebase note (2026-12-04, `mq-pr-rebase` onto beta tip `02fb0ab2d`, reshaped
  to the PR idiom): the rebase re-created the D5/D6 commits without three
  loader hunks, found by the smoke/KLD receipts, not by inspection —
  (1) the qt48 (MQ5) load path was missing entirely (certify fell through to
  qt44, dtype map had no 48 arm; fixed `3af65c764`, mirroring the qt47 arms);
  (2) the full-qt49-body (MQ3) load path was missing (shippable full-body
  `mq3-xts` died on unknown layout; D6 was units-based only; fixed
  `24955fd58`); (3) the restored full-body path served silent garbage on the
  default path (repacked qt49p planes read as wire bytes by the F16-control
  slow GEMVs — measured multilingual word salad GROUPED=0 vs coherent text
  GROUPED=1), so it now refuses by name without the flag (`90f8ac360`) and
  where the grouped core is not admitted even with it (gfx1151 falls to the
  slow path; gated on `qt49_prefill_core_admitted`, `b4481cc3b`). The
  gfx1151 arm is code-path-only (unit tests + predicate reuse); no gfx1151
  GPU run proves the refusal fires there.

## 3. Work items (in order; each independently shippable and benchable)

Status 2026-12-04: all items below are DONE on the rebased tree except Item 2
(open, unfunded) and the explicit NOT-doing in Item 0. `cargo test
-p hipfire-arch-inkling2 --lib`: 253 passed on the rebase tip (incl. the
rebase-fix cert tests).

Status 2026-12-03, evening (pre-rebase record, kept for provenance): runtime + certifier + quantizer implemented and
measured (pre-rebase tree, uncommitted; 9 source files + 2 briefs + 2 changelog
fragments). `cargo test -p hipfire-arch-inkling2 --lib`: 120 passed (incl. 5 new
mq6 tests). `cargo test -p hipfire-quantize --bin hipfire-quantize`: inkling2
subset 32 passed (incl. new dense-split + mq6 census/recipe tests); 11 unrelated
failures are environmental (Windows Temp `fsync: Access is denied`).
Naming settled: BASE-tier rungs (keeper rule refuses lifted xt heads at write
time): `inkling2-mini-mq3-xts.hfq` + `inkling2-mini-mq5-xts.hfq`; `-xts` marks the
dense-split variant, tier recorded in metadata as before. Fresh binaries built
(`hipfire.exe d8745c38…`, `daemon.exe 21042c66…`, `hipfire-quantize.exe 9daec541…`).
Both `-xts` files quantized, load with `dense=A8 experts=F16`, and benched
(same prompt/flags): MQ3-xts prefill 3686 (+14.3%), decode 68.9 (+0%);
MQ5-xts prefill 3588 (+8.3%), decode 65.0 (+2.8%). Gap to MQ4 (4267):
MQ3 −13.6%, MQ5 −15.9% — about half the gap closed; remainder is the
intrinsic expert-width cost (Item 0) plus the F32-producer chain both arms
share. Still pending: KLD re-pin → served coherence battery.

### Item 0 — NOT doing: expert entry "port" (measured, would regress)

Checked `select_entry_a8_gfx11` for both widths against the node-bench receipts on
this box (`receipts/selectors/qt49_gfx11_a8_default.json`,
`qt48_gfx11_a8_default.json`, `gfx1100_a8_nt2r2_min_rows.json`): `nt2r1` is the
measured optimum at 104/168 B groups (`nt2r2` is 2.1–2.8× slower at 104 B,
3.7–4.3× at 168 B, every cell). Porting qt44's `(2,2)` step-up would be a large
regression, not a fix. No work here; the served binds (`…_nt2r1` in both slow arms)
are already optimal. Isolated-core cross-width cost at matched bound 4048,
same proxy shapes: qt49 GU+down 1432 µs vs qt44 1047 µs (**+37%**); qt48 1606 µs
(**+53%**). That width-dequant cost is intrinsic to the format and stays after
everything below — parity means MQ4-minus-expert-width-cost, not bit-equality.

### Item 1 — Dense A8 via dense-at-qt44 files (the big term, ~15–20 of 24 pts)

Do not write dense MMQ twins for 104/168 B groups. Instead ship dense/attn at qt44
inside MQ3/MQ5 files and scope the F16 forcing to experts. The expert core keeps
its intrinsic width cost (Item 0: +37%/+53% on the core's share), so the expected
outcome is near-parity (dense term removed), not exact equality.

Design note: this is the house fixed-tier pattern, not a one-off. Every other
MoE family already splits role codecs (Qwen fixed tier Q8F16 vs MQ4/MQ6/MQ3-Lloyd
experts; Cohere2/LFM2/MiniMax likewise; see `pipeline.rs` "fixed tier" doctrine).
Inkling2's uniform whole-file bodies were the outlier; the dense-qt44 split aligns
it. `‑xts` files are the Inkling2 fixed-tier variant: dense qt44, experts at body
width, named and logged as such.

**1a. Quantizer recipe flag** (`--dense-qt44`, arch-24-only) — implemented. In `crates/hipfire-quantize/src/inkling2_xts.rs`, encode the six
  dense attention roles (`wq_du/wk_dv/wv_dv/wr_du/gate_attn/wo_ud`) at qt44 symmetric
  while experts follow the body recipe (`resolve_recipe:1022-1223`, per-role encode
  around `quantize_padded_rows:388`). Layout name, census shape, sidecar scheme
  unchanged; `body_qt` still derives from gate_up. Manifest records
`dense_qt` for provenance. New artifacts: `inkling2-mini-mq3-xts.hfq` /
`inkling2-mini-mq5-xts.hfq` (both base tier).
**1b. Runtime scoping** — implemented. `crates/hipfire-arch-inkling2/src/gpu.rs:1270-1324`:
  keep experts forced F16 for 48/49 bodies, resolve **dense** from dense width
  (A8 iff dense is all-qt44-symmetric). Replace the `.map()` force-F16 (`:1318-1324`)
  with force-experts-F16-only. `crates/hipfire-arch-inkling2/src/gpu_prefill.rs:1149-1167`:
  permit `(dense=A8, experts=F16)` for 48/49 (keep refusing A4/FP8 and any A8-experts
  path that bypasses the flag arm). `pin_dense_route:1303` then sets
  `gfx11_a8_prefill` and the existing ladder serves dense MMQ — no new kernel.
  `iu4_prefill`/`moe_sym_iu4`/`moe_a8` stay `NotAdmitted` for 48/49.
  Decode kernel set must be identical before/after (diff the bind list).
**1c. Re-quant + re-pin.** Source `D:/hipfire-models/Inkling-2-Mini/…safetensors`;
  same base commands as `inkling2-quant-mq3-xt.log` / `inkling2-quant-mq5-base.log`
  plus the new flag. KLD re-pin required (dense grids change): `eval_hipfire` WT2 +
  code24 refs, fresh HOME, receipts recorded. Served A/B + greedy token-ID equality
  vs current files.
- Expected: ~15–20 of the 24 pts (dense is the only differing GEMM family at scale).

### Item 2 — MQ5 decode remainder (OPEN — not worked)

After Item 1: re-time `expert_m1_qt48` vs `expert_m1_qt49` on gfx1100; port any
prologue/load win into `moe_grouped_qt48_a8_sym_m1`. No admission work (M1-48 binds).
Document the remaining gap as the byte floor; do not chase with kernels.
Status 2026-12-04: untouched — no re-timing ran, no port landed. The shipped
MQ5 decode number (65.0 tok/s, −6% vs MQ4) stands as the rung's figure until
someone funds this item. It does not block the ship verdict (quality rung,
not a speed rung).

## 4. Order, gates, and what reviewers check

1. Item 1 alone (dense-44 files + scoped forcing + KLD pins + parity A/B).
2. Item 2 (timing note or micro-PR). The entry-selector port is explicitly out
   (Item 0: measured regression). Stop anywhere; each step is a win.
- Claim gates (per `docs/methodology/lessons-0.4.5.md` §4): byte-identical prompts
  (md5 recorded), ≥4 interleaved fresh loads per arm, throwaway arm first, bootstrap
  95% CI of the difference, binary md5s, claim-scoped `serve_harness` battery+chain
  with eyeballed output. Statistical check first: A/A spread on the fixture before
  calling any delta real.
- Never pool forced-A8 and F16 arms in one claim cell; never assert cross-width
  greedy equality (different grids by construction).

## 5. Accepted risks / known unknowns

- Dense/entry split measured, not estimated: the dense-A8 lift recovered ~half the 24% prefill gap (+14.3% MQ3, +8.3% MQ5); the rest is intrinsic expert-width cost plus the shared F32-producer chain. MQ3 dense grows ~80 MB,
  MQ5 dense shrinks ~80 MB (negligible on 11–18 GB files).
- Upstream `7516c55` (qt49 xlds prefill twin, gfx1201-only) does not affect gfx1100
  numbers and needs no action here.

## A. Reproduce (ROCm env first)

```bat
set HIP_PATH=C:\Users\Jan\Development\therock-dist-windows-gfx110X-all-10.2.0
set ROCM_PATH=%HIP_PATH%
set HIPFIRE_ROCM_PATH=%HIP_PATH%
set HIPFIRE_INK_PF_GU_V2=1
set HIPFIRE_INK_PF_DN_V2=1
set HIPFIRE_INKLING2_QT49_GROUPED=1
set HIPFIRE_INKLING2_QT48_GROUPED=1
```

Kill stray `hipfire`/`daemon` first (GPU lock at `C:\ProgramData\hipfire\locks`).
Bench (prompt md5 `874d4343f32bc4db6afc5484447814d6`):

```
<build>\hipfire.exe bench <model> --spec off --runs 3 --warmups 2 --max-tokens 32 \
  --max-seq 8192 --backend noslots --workload stateless \
  --prompt-file benchmarks/prompts/inkling2_d1_ttft_5302.txt --json
```

Kernel-attribution variant: same command with `--runs 1 --warmups 1 --max-tokens 8`,
keep stderr, extract `kernel <name>` lines, diff across arms.

## D. Toolchain note (KLD infrastructure, 2026-12-03)

Fresh-cache kernel compiles failed on this machine: therock 10.2.0 keeps
device bitcode at `lib/llvm/amdgcn/bitcode/` (no `amdgcn/bitcode/` at root),
and the runtime's direct-clang invocation only passes `--rocm-path`, so clang
reports "cannot find ROCm device library". The 10.1.0 dist on PATH has the
standard layout — the warm cache (Nov 5–Dec 3) was populated under it, and the
Dec-1 evals compiled against it. `HIPFIRE_HIPCC` does not reach the runtime
compile path (`probe_device_compiler` uses `rocm::tool("hipcc")`).
Workaround applied (machine-local, no repo change): copied the 3.5 MB bitcode
dir to `<10.2.0>/amdgcn/bitcode/`, the conventional location. Single-chunk
smoke eval then passed (mq3-xts chunk 0: KLD 0.070013).
Proper fix (NOT done here, belongs upstream): append
`--rocm-device-lib-path` for the first existing dir in the doctor's
`bitcode_dirs` order when the conventional dir is absent
(`rdna-compute/src/compiler.rs`, `rocm_root_flags*` — the seam is already
injectable for tests).

## B. Status 2026-12-04: COMPLETED on the rebased tree — files built, benched, coherent; KLD pinned

- `inkling2-mini-mq3-xts.hfq` (11.16 GB) + `inkling2-mini-mq5-xts.hfq` (17.73 GB),
  both base tier, dense-qt44 split, write-time census OK (MQ4:144 = 6 dense/layer).
- Served routes confirmed: `dense=A8 experts=F16`; A8 MMQ kernels bind; M1 twins bind.
- Bench (same prompt/flags, fresh binaries d8745c38/21042c66): MQ3-xts prefill 3686
  (+14.3% vs whole-qt49), decode 68.9 (+0%); MQ5-xts prefill 3588 (+8.3%), decode
  65.0 (+2.8%). Gap to MQ4 (4267/69.5) remaining: MQ3 −13.6%, MQ5 −15.9%.
- Coherence eyeball: both emit correct sliding-window Python, no degeneracy.
- KLD re-pin DONE (5-way WT2 matrix incl. MQ4 control, served routes, fresh
  HOME+kcache, same binary+toolchain throughout; receipts + pair JSONs in
  evalwork): mq5-base 0.011171 < mq5-xts 0.020707 (Δ +0.0095,
  CI [+0.0088,+0.0103], 24/24) < MQ4 0.029148 (*re-evaluated clean: identical
  to the Nov-30 pin to 6 digits — toolchain/method stable*) < mq3-xts 0.073698
  < mq3-base 0.118663 (Δ −0.0450, CI [−0.0483,−0.0416], 24/24).
  Ladder is monotonic: 0.0112 < 0.0207 < 0.0291 < 0.0737 < 0.1187.
  Recommendation: ship mq3-xts unconditionally (faster AND better);
  mq5-xts is a speed-vs-quality trade for Jan to call (faster, uniformly
  +0.0095 KLD, still > MQ4). Old-vs-new pairs are pure dense comparisons
  (both base tier; unembed/embed unchanged within each pair).
- Rebase completion (2026-12-04, `mq-pr-rebase` @ beta tip `02fb0ab2d`): the
  Item-1 mechanism (dense-qt44 split + scoped F16 forcing) survived the rebase
  intact and was re-proven by the three load-path fixes above plus the KLD
  re-run (`mq3-xts` WT2 prefill 0.073698254, kldseq byte-identical to the
  pre-rebase ladder candidate; pair vs mq3-base Δ −0.04496, 24/24 lower).
  FFFD verdict (from the overnight session): literal U+FFFD where ×/’ belong
  reproduces identically on MQ4 — a shared tokenizer property, NOT a rung
  defect. code24 has no usable ruler (v1 teacher files carry uninitialized
  logit blocks with valid tokens); all KLD pins are WT2 until a teacher
  re-run from source with a recorpus.
- Uniform served speed (top-up grade, NOT strict ABBA — cross-day arms, same
  binaries/flags/prompt, mq5-xts side n=2): mq5-bases prefill 3311 vs xts
  3582 (Δ −271, CI [−289,−259]), decode 63.0 vs 64.4 (Δ −1.4, CI [−1.95,−0.5],
  fragile n). Coherence mq5-bases-class PASS by the rung brief's harness runs.
- Still open: Item 2 above (MQ5 decode micro-port, unfunded); gfx1201/gfx1151
  admission widening by proof (not this brief); the L2/C1–C3/L4–L6 follow-ons
  in the overnight brief (`hipfire-inkling2-pre-rebase` worktree,
  `docs/plans/local/2026-12-03-overnight-mq6-perf.md` §5 — F-C1/F-C2/F-C3
  funded next, L1/L3-dense/L7 killed on record).
