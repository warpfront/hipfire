# Qwen4-35B-A3B prefill and decode perf levers on gfx1100

Status: plan. Base: origin/beta (rebase of the forward-route branch).
Scope: follow-on perf work for the Qwen4-35B-A3B MoE (hidden 2048,
intermediate 512, 256 experts, top-8) on gfx1100, after the forward
route lands. Companion to the route plan in
`docs/plans/qwen4-35b-a3b-gfx1100-forward-route.md`, which owns
bring-up order, milestones, and the correctness gates. This document
owns only the ranked lever shortlist: what runs today, what each lever
would change, and what qualification each lever owes.

Conventions follow the route doc: predicates by geometry and weight
format, never by profile or model string; every lever ships behind a
kill switch with the current behavior as default; no lever moves
Flash-Next numerics or routes.

## 1. Ground truth: what runs today

Two corrections to the earlier brief are landed and change what the
real levers are. The prefill side is further along than assumed, so the
remaining levers are precision-tier, scheduling, and GDN-route levers,
not enabling WMMA.

First, F16 WMMA Q8 trunk prefill is already armed for the 35B
geometry. `q8_trunk_prefill_wmma_declared` in
`crates/hipfire-arch-qwen4/src/gpu_forward.rs:1450` is geometry based,
not flag based, and true for the 35B MoE; it is set at load in
`gpu_forward.rs:13818`. Below it,
`gemm_q8_0_batched_chunked` (`crates/rdna-compute/src/gemm.rs:26938`)
routes to `gemm_q8_0_wmma` on any `has_wmma()` device with K % 32 == 0
(`gemm.rs:26959`), which covers RDNA3. The walked plan binds
`gemm_q8_0_wmma` in both the AR and native MTP walks.

Second, the routed-expert down fallback is gone at and above the
floor. `qwen4_moe_down_wmma_35b_applies` (`gemm.rs:728`, floor at
`gemm.rs:741`: 512 tokens times top-8 slots) feeds the gfx11 F16 WMMA
grouped down (`crates/rdna-compute/src/moe.rs:4102`). Below 512 tokens
the call still lands on the F32 scalar grouped path.

Net: trunk projections and MoE down both have WMMA arms at 2048-row
prefill on gfx1100. Section 2 assumes those as baseline.

## 2. Ranked lever shortlist

| ID | Lever | Expected gain class | Scope | Qualification owed |
|----|-------|--------------------|-------|--------------------|
| L1 | W8A8 i8-MMQ trunk prefill with one activation quantization per shared input | pp2048 about 1.3 to 1.5x on trunk GEMMs; KLD improves | M | CPU tests, KLD pin, served A/B |
| L2 | Re-measure the 512-row WMMA floors on gfx1100 | 2 to 10x on 64 to 511-row prefills; nothing at 2048 | S | Per-shape crossover sweep, then A/B |
| L3 | Admit the dense C64 GDN scan on gfx1100 | Prefill GDN 1.5 to 3x if it beats WY; upside unproven | M | Ceiling-first kill experiment, KLD, full route qualification |
| L4 | Grouped MoE scheduling: longest-expert-first order, fold scatter into the tile | MoE prefill 1.2 to 1.8x | M | Bit-identical-or-KLD plus served A/B |
| L5 | Extend the gfx1100 WMMA tile table | 1.05 to 1.25x on trunk projections | S | A/B per shape; KLD |
| L6 | Fuse the four GDN input projections into one launch | About 1.05 to 1.15x prefill | L | New kernel plus KLD |
| L7 | Admit the HC down plus activation fusion on gfx1100 | Unknown, likely modest | M | Arch port validation plus KLD |
| L8 | Spill and scratch audit of the bound prefill kernels | Unknown, cheap to find | S | Build-only resource report |

### L1. W8A8 i8-MMQ trunk prefill (top pick)

What exists already: the tiled W8A8 Q8_0 prefill GEMM for gfx11
(`crates/rdna-compute/src/gemm_q8_mmq_gfx11.rs`, admits at `:123` with
K % 128 == 0, which the 35B K=2048 satisfies); the split
produce-or-consume API (`q8_mmq_quantize_x` plus the GEMM entry) so one
quantization serves every projection sharing an input; and the tier
abstraction that wraps it (`crates/hipfire-dispatch/src/pipeline/q8_prefill.rs`,
`PrefillActTier::A8` at `:16`, admission at `:60` to `:73`).

What is missing: the route selection. The i8 tier is wired to the MLA
path and a few boundary projections, while `hipfire-arch-qwen4` calls
`gemm_q8_0_batched_chunked` and lands on F16 WMMA. The work is a new
declared predicate next to `qwen4_q8_prefill_wmma`
(`gpu_forward.rs:13818`), a call into the prepared i8 GEMM in the Q8_0
prefill arm, and hoisting the one quantization to the layer prelude so
the four GDN input projections over the same activation share it. The
fallback stays the incumbent F16 call wherever `prefill_quant_admitted`
refuses (fewer than 64 rows, graph capture, recording). Kill switch is
the existing tier enum default (`F16`).

Why it should win: integer accumulation removes the F16 truncation the
current route accepts, and the i8 tensor path is the faster dense route
on this silicon in both external measurements (about 1.3 to 1.45x over
F16 WMMA at comparable shapes) and internal ones (about 1.4 to 1.56x
over the F16 kernel at large batch on gfx1151). Qualification: not
bitwise (accumulation order changes), so CPU admission tests, then KLD
against the BF16 reference, then the served route
(`scripts/serve_harness.py` battery and chain) with interleaved fresh
loads and a bootstrap CI. Reference for the bar it must beat: the F16
route cost 0.0411 to 0.0425 (code, 512 ctx) and 0.0673 to 0.0674 (WT2,
2048 ctx) on gfx1201 (`changelog.d/qwen4-35b-q8-trunk-f16-prefill.md`).

### L2. Re-measure the 512-row floors on gfx1100

`QWEN4_F16_WMMA_MIN_TOKENS` is 512 (`gemm.rs:716`), measured on
gfx1151, and three gates inherit it: the GDN prefill route
(`crates/rdna-compute/src/tensor_ops.rs:1462`), the grouped down floor
(`gemm.rs:741`, 512 tokens times 8 slots), and the BF16 F16-WMMA
projections (`qwen4_f16_wmma_applies_for`, `gemm.rs:788`). Every 35B
prefill below 512 tokens therefore runs the slow generic arms for GDN
and MoE down. This is the cheapest lever on the list: one measured
crossover per arch and shape, following the existing precedent of
`QWEN4_APPEND_WMMA_MIN_ROWS` (`prefill_invariant.rs`), which was
measured rather than inherited. It targets short-prompt TTFT, the one
open metric in the testing playbook. External evidence says crossovers
move by an order of magnitude per arch, so inheriting 512 blindly is
the risk. Qualification: per-shape crossover sweep first, then A/B at
unchanged cells.

### L3. Dense C64 GDN scan on gfx1100

Refused by one line: `qwen4_dense_gdn_admits`
(`crates/rdna-compute/src/scratch.rs:1812`) admits only gfx1201. The
35B geometry is already in the compiled set
(`QWEN4_DENSE_GDN_GEOMETRIES` at `scratch.rs:1824` includes
`(16, 32)`), with producer entries and a 64-row floor, so the scan
would also cover the 64 to 511 band L2 fights over. The kernel source
uses plain shared arrays and launch bounds with no gfx12-specific
intrinsic, so a gfx1100 build is plausible but unproven, and upstream
declines the MMA GDN on RDNA3 entirely. Kill test first per the
methodology lessons: compile the same source as a gfx1100 module and
micro-bench producer plus scan plus gate against the WY chunk kernels
at 2048 rows and 256 rows on the card before touching admission, the
registry, or the route plan. Qualification: ceiling-first kill
experiment, then KLD, then full route qualification.

### L4. Grouped MoE scheduling

External work on the same task lists three mechanism changes: run the
experts with the most tokens first so skewed layers start long tiles
early, pick the tile by average tokens per expert, and write results
directly to each lane through a guarded view instead of a separate
unscatter pass, measuring 1.6 to 1.8x on comparable shapes. Ours runs
separate scatter and combine stages around a fixed tile with no
per-load tile choice. Adaptable in three independently kill-switched
pieces: order the tile work list by descending expert token count (a
host-side permutation, no kernel change); add a second grouped-down
tile selected by average tokens per expert; fold result placement into
the GEMM epilogue store and delete the unscatter kernel. Qualification:
bit-identical or KLD plus served A/B.

### L5. gfx1100 WMMA tile table

`lds_tile_preference` (`gemm.rs:32699`) offers gfx1100 two tiles
(`gemm.rs:32712`) while gfx1151 leads with a wider tile, and wider
tiles cut A re-streaming at 35B shapes (M=8192, batch 1536). Cheap:
extend the gfx1100 array within the 64 KB workgroup LDS budget and A/B
per shape. `HIPFIRE_FLUX_GEMM_PIPE` keeps the pipelined form one env
var away. Qualification: A/B per shape plus KLD, since accumulation
order changes with the tile. L1 and L5 both change accumulation order,
so KLD-pin them separately.

### L6. Fuse the four GDN input projections

Four Q8_0 projections per GDN layer over the same activation, the two
smallest at [32, 2048], each a whole launch for a one-row tile under a
128-row WMMA tile. Precedent exists for fused multi-weight entries in
other formats, so this is a new Q8 (or W8A8) multi-weight entry. Do it
after L1, since the split quantize-or-GEMM API makes the fused variant
mostly a batching change. Scope L. Qualification: new kernel plus KLD.

### L7. HC down plus activation fusion on gfx1100

`hc_down_fused_selected` (`gemm.rs:693`) matches gfx1201 and gfx1151;
only the gfx1100 arm is missing while the 35B shape is already in the
table. This is a port with arch-specific structure, not a table edit,
so check the kernel guards before estimating. Qualification: arch port
validation plus KLD.

### L8. Spill and scratch audit

Two signals point here: the tile table is annotated by where tiles
spill by hand, and external work shows semantically equivalent rewrites
deciding whether small local arrays live in registers or DRAM-backed
scratch. Actionable form: emit resource reports (SGPR, VGPR, scratch,
spill) for the bound prefill kernels and gate on scratch above zero in
the prefill set. Build-only, no device semantics change.

## 3. Non-goals

Already stacked and done: loader fix for the positional-read race,
walked gfx1100 route plan, ninepath decode path, k512 shared twin,
tight-grid defaults, combine vec4, symmetric IU4 expert prefill armed
on this artifact. One line each; no rehashing.

Killed, do not build: wave64 ports, prefetch, nontemporal loads, WMMA
decode, DDTree, Path C, Path D, and the DFlash draft (none exists for
the 35B; MTP is the only speculator).

Unassigned: the A8 expert-prefill port to gfx1100 (new kernel set;
IU4 is the gfx1100 vehicle).

Conditional: GPTQ3 expert codes (capture unscheduled, 170 to 340 GiB
scratch; quality tier after the RTN symmetric baseline, not a speed
lever).

## 4. Open questions for maintainers

1. W8A8 versus F16 as the default trunk-prefill vehicle: if L1 lands,
   does the i8 tier become the gfx1100 default with F16 as fallback, or
   stay opt-in behind the tier key?
2. Who owns the 512-row floor on gfx1100: is the crossover re-measure
   (L2) accepted as branch work, or held for a maintainer pass?
3. Dense C64 on gfx1100: is the kill-test-then-admit path (L3) approved
   in principle, given upstream declines the MMA GDN on RDNA3?
4. MoE scheduling (L4): is host-side expert ordering acceptable as a
   first piece without the epilogue-store fold?

## 5. Appendix: stacked-lever measurements

Fallback-plan measurements, not walked-plan numbers: all validation
loads bound the predicted-fallback plan, not the walked M3 TSV. Fixture:
symmetric RTN HFQ (sha256 prefix `a740264e`), gfx1100, HIP 7.17,
2026-12-05. Binaries: `hipfire` md5 `628f711a`, daemon md5 `618fe4e2`.

BASE versus FULL (decode levers plus IU4, 4 interleaved loads,
bootstrap 95 percent CI): decode merge sort +2.9 tok/s, CI [+2.5,
+3.6]; matrix pp2048 prefill +548 tok/s, CI [+537, +559]; tg128 at
128 ctx +3.2 tok/s; tg128 at 2048 ctx +1.2 tok/s. All CIs exclude zero
with lever-active lines confirmed.

Harness on FULL: battery 5 turns with 1 benign length-cut runaway, 0
empty, 0 attractor; chain same; session 8 turns with 7 coherent and 0
attractors plus one literal-substring retrieval miss under sampling
(recorded as-is). Ninepath oracle: 0 mismatches over 2048 rows across
7 trials. MTP paired: +52 percent decode with tau about 1.6 to 1.7 and
the recorded non-row-exact divergence caveat.

Correction, 2026-12-05: the FULL arm above ran with symmetric IU4 on, and a WT2 F32-vs-IU4 KLD pair (qwen4_kld, 24 chunks, paired bootstrap 95 percent CI) fails the runbook margin on both routes, prefill mean 0.0586 CI [0.0547, 0.0629], decode mean 0.0355 CI [0.0331, 0.0382], against +0.0035. IU4 stays opt-in diagnostic only and is excluded from every default below. The shippable stack is F32 prefill plus the decode levers plus the L1 i8-MMQ admission: re-measured pp2048 prefill +1083 tok/s, CI [+1068, +1111], +27.7 percent over BASE (4 interleaved loads per arm, same method). L1's own KLD is still owed before it can move from opt-in.
