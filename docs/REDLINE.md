# Redline Contributor Guide

Canonical **shipped / ref-pinned** procedure for Redline retained replay in
hipfire. Use it to construct, validate, measure, review, and decide whether a
retained route may be promoted. Runtime source is authoritative for executable
behavior. Dated reports are evidence for the fixtures they name only.

| Field | Value |
|---|---|
| Page state | **shipped / ref-pinned** (see [`INDEX.md`](INDEX.md)) |
| Original route inventory date | 2026-07-22 (historical provenance) |
| Original inventory source ref | `202282de8759dfa6963ea5184ad2bf2b9259cef6` (historical provenance) |
| Original comparison base | `origin/beta` @ `202282de8759dfa6963ea5184ad2bf2b9259cef6` (historical provenance) |
| Documentation audit | 2026-10-13, `origin/beta` @ `c7a732ad5`: source and documentation review only. No hardware certification was rerun and the route inventory was not remeasured. |
| Validation routes | [`VALIDATION.md`](VALIDATION.md) |
| Thin skill hook (non-normative) | [`.agents/skills/redline-retained-replay/SKILL.md`](../.agents/skills/redline-retained-replay/SKILL.md) |

This guide is normative contributor policy on the audited beta ref.

## 1. Scope, authority, and evidence classes

Use this guide when changing any of:

- model admission to retained AQL or retained PM4;
- recorder coverage, launch identity, kernarg capture, artifacts, resource
  effects, or dynamic bindings;
- retained-plan construction, PM4 lowering, queue policy, waits, fences, or
  acquire policy;
- model reset, pointer lifetime, replay failure, or fallback behavior;
- a kernel, fusion, Radiowave transformation, or scheduling overlay on a
  retained route;
- a benchmark or product claim attributed to Redline.

**In scope shape:** ordinary sequential single-token autoregressive
continuation.

**Out of scope unless separately certified:** prefill; speculative
verification; MTP reseed or proposal; mutable multi-token replay; a new model
path merely because it can be captured; the experimental direct-KMD
`crates/redline` crate as a serving transport.

### Source-of-truth order

1. Runtime source and tests — executable admission, state transitions, failure
   handling, encodings.
2. This guide — contributor workflow and certification policy before promotion
   or a Redline-attributed performance claim.
3. Dated performance checkpoints and raw reports — observations for exact
   fixtures.
4. `crates/redline-dispatch/HIPFIRE-GRAFT.md` and
   `crates/redline-rocr/PROVENANCE.md` — graft/ABI provenance only; not current
   procedure.

### Evidence classes

| Class | Meaning | Examples |
|---|---|---|
| **Runtime fact** | Defined by current source or tests. | Automatic default predicate; `ReplayState` transitions; replay failure returns an error. |
| **Certification policy** | Evidence this guide requires before promotion. May be stricter than runtime enforcement. | Multi-position shadow parity; positive timed-arm route proof; matched stationary performance. |
| **Dated evidence** | Observation tied to date, source/binary/model identity, and fixture. | A 2026-07-11 gfx1201 PM4-versus-HipGraph measurement. |

`ReplayState::Ready` is a runtime state. It is **not** repository certification.

### Capability vs admission (do not collapse)

| Classification | Meaning |
|---|---|
| **Implementation capability** | Code can lower/prepare/replay something when explicitly driven. |
| **Opt-in availability** | An explicit backend/manual path can exercise that capability. |
| **Model performance evidence** | Dated tok/s (or similar) on a fixture; route may be unspecified. |
| **Retained-route certification** | Full Section 7 ladder, including timed-arm route proof. |
| **Automatic product default** | Runtime predicate requests Auto without explicit backend/manual bypass. |
| **Registry admission** | Row in [`admissions.yml`](admissions.yml). Schema v2 holds exactly one evidence-bound record (LFM2.5-350M MQ4 gfx1201 retained-PM4); every other route stays unadmitted. |

Runtime admission ≠ guide certification ≠ product admission.

### Terms

| Term | Definition |
|---|---|
| **Recorder-aware HIP launch** | Ordinary HIP launch that also contributes exact typed launch metadata to the retained tape. Must not alter direct-HIP semantics. |
| **Retained tape** | Stable ordered launch sequence plus exact artifacts, padded kernargs, geometry, resource contracts, dependencies, and dynamic bindings. |
| **PM4 command body** | Architecture-specific indirect-buffer command stream lowered from a certified tape. |
| **PM4-IB AQL packet** | Public ROCr/HSA vendor packet that submits a retained PM4 command body. |
| **Runtime admission** | Current code deciding whether a forward may capture, prepare, or consume replay. |
| **Certification gate** | Evidence this guide requires before promotion or a Redline-attributed claim. |
| **External adapter boundary** | Work kept outside the retained body and explicitly counted (e.g. current Qwen token embedding and position preparation). |

## 2. Mental model and ownership

Active retained-PM4 path:

```text
ordinary recorder-aware HIP launches
    │  preserve the ordinary HIP call and copy exact typed launch metadata
    ▼
stable retained tape
    │  validate artifacts, ABI, geometry, effects, dependencies, bindings
    ▼
architecture-specific PM4 lowering
    │  gfx10/gfx11 and gfx12 use distinct register and acquire contracts
    ▼
retained public-HSA command memory
    │
    ▼
one PM4-IB AQL packet
    │
    ▼
public ROCr/HSA queue → release-ordered doorbell → signal → completion
```

Redline retains the real model forward. It does not inherently replace or fuse
kernels. A kernel change is a separate optimization that must be re-certified.

railgun is a different system. It authors and validates typed dispatch
programs (kernel nodes with typed arguments and resource effects, hazard edges,
a per-arch lowering plan) and checks them against the Redline tape through the
G0 recording-invariance gate, the G4 probe and the G7 shadow diff (see §5).
Redline is the retained-replay transport that actually submits the tape. By
default railgun submits nothing and the route stays plain retained PM4; the
opt-in `HIPFIRE_RAILGUN_BACKEND=railgun` executes railgun's lowering over
Redline's kernarg buffers only for the gfx12 single-IB tape and fails the
prepare closed on refusal. railgun is not a full replacement for Redline, and a
railgun result is not Redline route proof.

### Three-crate ownership

| Crate | Owns | Does not own |
|---|---|---|
| `redline` | Experimental direct-KMD/bare-libdrm device, memory, queue, PM4, sync. | Active product serving route. |
| `redline-dispatch` | Dispatch-DAG recording/validation, artifact/kernarg identity, dependency/visibility policy, plan compilation/selection, retained AQL/PM4 graph construction. | ROCr ABI lifetime mechanics or model-specific admission. |
| `redline-rocr` | Dynamically loaded public ROCr/HSA ABI; agent, queue, memory, packet, signal, doorbell, completion lifetimes; AQL encoding; architecture PM4 builders. | Model scheduling, dispatch-DAG policy, or backend admission. |

`rdna-compute::replay::ReplayController` is the product integration controller
held by `Gpu`. The model adapter owns the eligible forward boundary and
model-owned state/lifetimes; the controller records, prepares, routes, poisons,
and resets. That role does **not** make `rdna-compute` a fourth Redline
transport crate.

### Mechanisms that must remain distinct

| Mechanism | Submission shape | Proves | Does not prove |
|---|---|---|---|
| Ordinary serial HIP | One `hipModuleLaunchKernel` path per launch | Baseline model execution | Any retained route |
| HipGraph | HIP stream capture → graph launch | HIP graph capture/replay for an eligible forward | Retained AQL or PM4 |
| Per-dispatch retained AQL | Many public-HSA kernel-dispatch AQL packets | AQL preparation/replay when positively routed | Single retained PM4 submission |
| Retained PM4-IB | One vendor AQL packet → retained PM4 IB | Retained PM4 only when prep + observed replay are proven | Direct-KMD dispatch |
| Experimental `crates/redline` | Direct DRM outside HIP/ROCr serving | Direct-KMD experimentation | Current serving transport |
| Launch fusion | Fewer/different kernels under any host path | Changed device graph | Redline, route selection, or wall-time win |
| Stable partial recorder fingerprint | Repeatable recorded subsequence | Discovery progress | Complete tape or installed route |
| railgun program (`crates/railgun`, `crates/railgun-cert`) | Typed program authored, checked and lowered; shadow-diffed against the Redline tape | Program/effect/hazard facts for the tape it matches (G0/G4/G7 diagnostics) | Redline route proof, certification, admission, or that railgun replaces the retained transport |

## 3. Runtime lifecycle and the model boundary

### Model load and automatic default

After a successful model load, the daemon may request Auto via
`ReplayController::configure_model_default` when `retained_redline_default`
matches. **Current automatic runtime selection is only** the MQ4R predicate
`mq4r_redline_default` (single-GPU MQ4R SKU on the exact GPU-arch allowlist),
the gfx1100 and gfx1201 A3B MQ4RS SKU (`qwen3_5_moe`, no drafter, pp=tp=1; gfx1151 stays on HIP; gfx1100 receipts in §11.6) plus Qwen3.5 dense and Qwen4 (Flash-Next) plain-AR predicates below, the gfx1100 Qwen3.5 dense plain-AR predicate (selected by the decode weight format, never the file name), and
the gfx1151 DeepSeek4 MQ2R SKU AR predicate, and the Inkling-2-Mini admitted-row predicate described next. Existing LFM `.mq4` registry evidence is not
auto-selected because it is not an MQ4R SKU (not because LFM is categorically
model-family exempt).

Inkling-2-Mini (arch 24) has its own typed predicate, `inkling2_redline_default`
in `crates/hipfire-runtime/src/config.rs` (the generic `retained_redline_default`
rule does not match it), keyed to `retained_default_qualified` in
`crates/hipfire-arch-inkling2/src/decode_serve.rs`: the admitted row (typed-XTS
certificate, A8 experts, F16 KV, FA2 decode, one device; with an attached DSpark
drafter it also needs the qualified tapped identity, below) on **exact
gfx1201 or gfx1100** defaults to retained PM4 (gfx1201 NOP pacing is unchanged and
stays gfx1201-only). On gfx1100 PM4 is byte-identical to the eager decode and 18%
under the HIP graph on the 7900 XTX (13.49 / 14.12 ms vs 16.52 / 17.41 ms per
token at context 128 / 2K, ABBA with fresh loads per arm). **gfx1151 defaults to
eager**: the HIP graph is byte-exact there but not faster (eager 23.54 / 25.82 ms
vs graph 23.64 / 25.84 ms), so the graph runs only on an explicit
`HIPFIRE_REPLAY_BACKEND=hip`, and an explicit PM4 request on gfx1151 is refused by
name and runs the graph. `HIPFIRE_GRAPH=0` / `HIPFIRE_AR_GRAPH=0` force eager on
every card. Evidence and the oracle commands are in the Inkling-2-Mini row of
[`VALIDATION.md`](VALIDATION.md).

On **exact gfx1100, exact gfx1151 (strict, no G4) and exact gfx1201 (R9700)** the default one-row step is further replaced by the **owned whole-step program** (M4b):
frozen decode body collected under an owned-only, call-scoped substitution set into ONE certified railgun
program (one retained IB, one blocking publication per token) in place of the retained PM4 tape. A token runs it
only after a G4 admission authority attaches (below), every allocation the
program names has provenance in the allocation registry (enabled before the load's first model allocation, only
while the owned default is active and a receipt corpus resolves or can be built on first load), and the codec and bucket are in the
approved census. Any refusal routes the whole token to the retained PM4 route above before anything is staged,
sticky per load or bucket and logged once as `[inkling2] owned decode declined (...)`; the Redline recorder
refuses every owned object, so the PM4 tape and its IB are unchanged. A failure after a possible submit aborts
the token (decode health `NeedsReset` or `Quarantined`), never a retry. The decision is made by `ArchCaps`
(exact gfx1100, exact gfx1151 and exact gfx1201) and the single switch
`HIPFIRE_INKLING2_OWNED_DECODE=0` turns the owned default and its registry off together, leaving the retained PM4
route (the eager route on gfx1151) with no registry. On exact gfx1201 (R9700) the owned program is **default on** via
`RedlineParity` (`ExactOrigin` on the origin board), with the first-load self-check veto and the kill switch
`HIPFIRE_INKLING2_OWNED_DECODE=0`, for the F16 and the Q8_0 KV codec. On exact gfx1151 (Strix Halo) it is **default
on in strict mode only**: plan `UnreceiptedSystem` (WaitIdle + System at every boundary), no G4 attach, no receipt
and no device identity, the router PM twin bound, for the F16 and the Q8_0 KV codec. Halo has no PM4 tape, so the
first token of every bucket runs as a committed frozen eager warm token and every refusal runs the whole token on the
eager route with the bound PM mix, before anything is staged (`[inkling2] halo owned decode declined (...)`). The
program's receipt corpus resolves from the lab-named directory, the one beside the installed kernel pack, then the
per-user `<cache root>/railgun-corpus/inkling2-owned-decode-{f16,q8}-<arch>` (`<arch>` is `gfx1100`, `gfx1151` or `gfx1201`;
a 3-bit-GU artifact, native qt49 routed gate/up, uses `inkling2-owned-decode-{f16,q8}-gu49-<arch>`, whose gate/up
node is the certified qt49 one-row twin `moe_grouped_qt49_a8_sym_m1_gu`; the qt44 programs are untouched); with
none, the first owned attempt
(after the retained-PM4 warm token has warmed the hot cache) builds the per-user one once with the shipped
`railgun-jit-corpus from-cache` (the Raon first-load mechanism, `railgun_corpus::provision`) and prepares on the
same load. A missing tool, refusal, failure or timeout is that load's sticky decline, logged once, and the retained
PM4 route serves. Evidence
is in the owned-decode row of [`VALIDATION.md`](VALIDATION.md).

**G4 admission authority.** The owned program attaches under exactly one of three authorities, never by the
veto: `ExactOrigin` (the pinned signed G4 table authenticates and the live stack equals the stack of the one card
it was probed on), `RedlineParity` (the same arch, PCI device and PCI revision as a pinned table, without a
per-board probe: the HIP device, its one ROCr agent and its KFD unique id join; every hazard resource is
device-local and observed in VRAM; the plan to be served is no weaker, boundary by boundary, than the census of
what Redline's retained PM4 emits for the same hazard, checked by digest; Redline's retained PM4 is the active
fallback; and no local veto memo exists), and nothing else. `RedlineParity` is evaluated only after `ExactOrigin`
refuses and compares neither kernel, driver build, ROCm, firmware, serial, bus nor subsystem; they are recorded
in the attach diagnostic. The first-load 32-step self-check and the optional `hipfire qualify --g4` sentinel can
only veto: a clean result admits nothing. Currently pinned parity cells: gfx1201 with the F16 and the Q8 KV codec
(split and fused route row) and gfx1100 with the F16 and the Q8 KV codec (split route row; the fused route-row
program on gfx1100 has no pinned digest and is refused); the product default is selected by `ArchCaps` (exact
gfx1100 and exact gfx1201). A card on which no authority attaches
declines load-wide to the retained PM4/Redline route, which gives correct output without the owned program.

What is measured on a given card: the pinned tables and the parity census are evidence about the probed card(s)
and the Redline PM4 streams, not about the user's card; nothing in `RedlineParity` measures that card's silicon.
What the user's card contributes is the device join, the VRAM observation, the census digest of its served plan,
and, on request, the sentinel. The self-check compares the admitted plan against the strict plan on that card's
own logits and state, but it cannot see a failed scalar-cache invalidate (see below). No speedup is claimed for any
card beyond those measured in [`VALIDATION.md`](VALIDATION.md).

The log names which route was attempted and which served: an attach records its authority
(`[inkling2] owned G4 attach: authority=ExactOrigin`, or for `RedlineParity` the census, cell and the
recorded-not-compared stack), the first served owned token is logged as
`[inkling2] decode backend: owned whole-step railgun program`, and a refusal is logged once as
`[inkling2] owned decode declined (...)`, after which the actual route is the retained PM4 tape.


The registry does not turn weight-slab packing off: the packing override follows the environment latch (and an active plan tape) only, the 96 pointer tables the program seals are standalone exact-size allocations, and admission checks the provenance of every weight parent it reads (registry entry, kind, probed range, a live sealed slab containing the tensor) and re-checks it when an allocation is freed. A failed check routes the whole load to the retained PM4 tape above. Its capacity gate (the `slabcap` row of [`VALIDATION.md`](VALIDATION.md)) requires the same maximum full prompt as the incumbent layout. Nothing in it qualifies gfx1201 or gfx1151.

The owned program is also **self-checked, veto only** (`owned_selfcheck`). After whichever authority attached the G4 plan, and before the program's first token, the first owned-eligible load for a (device unique id, stack hash, program digest) runs 32 decode steps under the admitted plan and under the strict `WaitIdle + System` plan of the same program from the same restored state and compares every step's logits and the mutable state (written K/V rows, conv histories, decode arena, FA2 partials, host cursors, and that no other K/V row changed). A difference declines the whole load to the retained PM4 route (sticky, logged once) and records a `veto` in the local memo under `<hipfire home>/g4-veto/`; the next load declines on the memo alone with no device work. A clean full run records a `clean` note the next load skips the check on; deleting a memo re-runs the check. The check cannot admit anything, a `clean` note overrides no refusal, and `HIPFIRE_INKLING2_OWNED_DECODE=0` bypasses it with the rest of the route. It runs on the first token of each program (bucket) a load reaches that has no memo, so one load can pay it for more than one bucket.

The self-check cannot see a failed scalar-cache (K$) invalidate: the strict `WaitIdle + System` plan carries the same GCR bit 7 (the scalar-cache invalidate) as the admitted plan's acquires, so on a part where that bit does not invalidate both plans read the same stale scalar data and agree. That class is covered statically, by the pinned-boundary-bytes condition (the admitted plan's boundary dwords are the pinned ones), and the sentinel's `raw_smem` row (`hipfire qualify --g4`) is the only on-card falsifier of it. An agreeing check is therefore not evidence about K$.

An attached DSpark drafter (the explicit `--spec mtp` / `--spec dspark` route; the
only drafter the arch-24 carrier admits) keeps that default through a **tapped
one-row retained tape**, a separate identity of the same frozen C1 body
(`DecodeRecipe::taps`, route-identity suffix `;taps=1`, the load's tap row in the
layout fingerprint; four extra bank-copy launches record the streams entering
visits 5 / 23 / 41 and the final normalized hidden into a fixed row, copied to the
caller's tap buffer outside the tape). The tapped tape has its own eager warm token,
census and recording, never replaces plain AR's tape (a key change releases the held
one), and plain AR with no drafter records the same tape and runs the same launches
as before. The typed fact is `Inkling2Retained { plain_ar, tapped_dspark }`
(`retained_facts`: the plain row plus `retained_tapped_qualified`, exact gfx1201 or
gfx1100 and the single switch `PM4_TAPPED_DEFAULT_ON`), read by
`inkling2_redline_default` in place of the old no-drafter rule; every other drafter
kind is refused. gfx1151 never qualifies: its tapped rows run the stock eager tapped
decode.

The same load's PM4 slot also carries an opt-in **fixed-eight window tape** for the
DFlash 2 verify window (`window_replay`, entered only through
`enable_window_tape`; never a default). The slot has one exclusive active owner,
the one-row C1 tape or a window tape, and hands over by proving the queue idle,
shutting the prepared route down and re-arming the controller (never
`leave_pm4`); `DecodePm4::active_key` stays C1-only. A window tape is keyed by the
full-equality `WindowKey` (load generation, layout epoch, device and queue owner,
schedule, capacity, recipe, rows, sites, end bucket, tap flag; `layout_epoch`
carries the arena layout fingerprint). The first window of a key is an eager warm
window that fixes the body-only launch census; two recordings at distinct
increasing positions must compare equal (symbol, owning code object, grid, block,
LDS, padded kernarg bytes) with zero position bindings before the calibrated
prepare; later windows are one checked retired submit with no HIP body launch.
Every warm and record window is a real window. A recording that does not qualify
only declines the tape after a successful body (sticky per recipe and load
generation). A failure once the stage began is never retried: proven retirement is
`NeedsReset` after the caller's rollback, unproven retirement is `Quarantined`
with no GPU rollback. The dispatch ledger (`HIPFIRE_REDLINE_LEDGER`) is the
independent witness of node count and order in
`tests/window_replay_hw.rs`.

Since 0.5.0 the MQ4R, MQ4RS and DS4 MQ2R SKUs are the file's identity, never its
extension (`crates/hipfire-runtime/src/route_sku.rs`). The daemon resolves the
SKU before it loads: the HFQ metadata key `hipfire_route_sku` (`mq4r` | `mq4rs`
| `mq2r`, or for DeepSeek V4 the `hipfire_quant_recipe`
`deepseek4-mq2r-e8-p3-v1`), else the registry card `quant` of the installed
registry artifact (the CLI forwards it as the load parameter `route_sku`), else
for DeepSeek V4 only the MQ2R P3 tensor structure (554 MFP4G32E8SOA dense
tensors, Q8F16 embedding), else no SKU and no automatic route. The published
MQ4R and MQ4RS artifacts carry no metadata key, so they route through their
registry identity; `hipfire-quantize` stamps `hipfire_route_sku` on new
MoE-class `--no-q8-router` MQ4 writes (`mq4rs` with `--mq4v2-symmetric` and
`--moe-expert-down mq4g128v2-symmetric`), so locally quantized files stay on
Redline. An **unregistered, unstamped `.mq4r` file no longer gets the automatic
route**: select `replay.backend = "redline"` explicitly or re-quantize it. A
file whose `hipfire_route_sku` is not a known SKU, or a DeepSeek V4 file with
MFP4G32E8SOA tensors that are not the exact MQ2R recipe, is refused at load.

The drafter a load attached enters admission typed, as
`AttachedDraft::{None, Dflash, NativeMtp, Other}` (from the loaded
speculator's name), never as a yes/no: the two Qwen3.5-dense predicates admit
`None` and `Dflash` (see "AR forwards of a load with a DFlash drafter" below;
on gfx1100 a DFlash drafter is admitted for every qualified format, MQ3G256V2
included; on gfx1201 for symmetric MQ4G256V2 only, there is no gfx1201 DFlash +
MQ3G256V2 receipt), every other predicate admits `None` only, and the MQ4R SKU predicate does not
read the drafter. A DFlash load that stages the continuous-batching
speculative lanes (`continuous_batch_size > 1` with `serve_vmm_batch.spec`) is
`Other`: the gfx1201 save-free DeltaNet verify of those lanes refuses under an
enabled retained controller and exchanges the owners a tape would bake, so that
load keeps the HIP route. The daemon logs `[redline] DFlash continuous-batching
lanes requested: the retained default is withheld for this load` only when the
final admission result is false (for example, not on a load an MQ4R SKU rule
admits regardless of the drafter).

Exclusions applied by `retained_redline_default` before any predicate matches
(`crates/hipfire-runtime/src/config.rs`): expert-parallel loads (`ep` > 1)
are never admitted, because a single-device retained tape cannot record the
cross-device row gather; Muse Glimmer (arch 14) is withheld from the MQ4R
predicate until its PM4 lowering lands; Gemma 4 (arch 13, every variant) is
never admitted automatically, because its retained tape is unvalidated (the
gfx1201 E4B PM4 shadow is not exact) and Redline runs for it only when
selected explicitly; and a Qwen3.5 process configured for
CPU-executed partial offload gets no retained default, because the spilled
layers' GEMVs run on the host between GPU launches.

#### MQ4R runtime default

`mq4r_redline_default` — source:
`crates/hipfire-runtime/src/config.rs`.

```text
exact GPU arch is gfx1100 OR gfx1151 OR gfx1201
AND pipeline parallelism == 1
AND tensor parallelism == 1
AND route SKU is mq4r (HFQ metadata or registry card; never the file extension)
```

Model-family agnostic: there is no `arch_id` gate. This is a **runtime**
automatic product default only: when the predicate matches and no explicit
backend/manual bypass wins, load-time `configure_model_default` requests Auto
(retained PM4 when transport is unset). It is **not** a registry admission,
**not** Section 7 certification, and **not** a claim that every model/arch
pair has a sealed golden or `admissions.yml` row. Unsupported retained routes
still fail closed. `gfx1200` and every other GPU arch remain explicit opt-in
only.

Disable the automatic default by selecting the built-in `hip` profile in the
config wizard, choosing an explicit backend there, or setting
`HIPFIRE_REPLAY_BACKEND=hip`. That opt-out does **not** relax certification or
admission requirements for any later promotion claim.

#### gfx1201 Qwen3.5 dense plain-AR runtime default

`retained_redline_default` — source: `crates/hipfire-runtime/src/config.rs`.

```text
exact GPU arch is gfx1201
AND model_arch is qwen3_5 (dense, arch_id 5)
AND the attached drafter is none (any weight format)
    or DFlash (the file's DenseWeights is symmetric MQ4G256V2 only,
    dflash_pm4_weights_qualified)
AND pipeline parallelism == 1
AND tensor parallelism == 1
```

DFlash-attached PM4 is admitted only for symmetric MQ4V2 trunks, the measured
`qwen3.8:27b` default, on gfx1100 and gfx1201.

Plain-AR decode then runs as one retained PM4-IB submission per token (the
first eligible forward records as ordinary HIP, then the tape is prepared).
On H2 (27B, native fp8 KV) the 0.4.1 qualification run recorded a tape of 899
launches (tape size moves with decode fusions, so treat it as a dated
identity, not a current constant). The retained route was byte-identical to
the HIP AR graph for logits, final hidden, DeltaNet state and KV at ctx 512 /
8,192 / 32,768 over 256 greedy tokens and a 200-replay stress. The raw
reports from that run are not checked in. No per-token time saving is stated
here: any such figure is fixture-bound and needs its own matched measurement
(§8).

It ships together with the prefill gate in
`crates/hipfire-arch-qwen35/src/qwen35/prefill.rs`: the chunked GDN prefill
scan is withheld only while a forward is being **recorded**
(`is_recording()`), not for the whole life of a Redline-enabled process, so a
Redline process prefills exactly like the HIP-graph default. Batched prefill
(`forward_prefill_batch`'s batched path and `forward_prefill_batch_multi`)
also clears the plain-AR eligibility the previous decode forward left set
(`ReplayController::enter_batched_forward`). Otherwise, once the prepared tape
is `Ready`, `retained_body_active()` and the PM4/AQL routing predicates would
read true for the whole prefill. The MoE prefill gates (symmetric IU4 experts,
combine zinit, sealed retained admission) therefore evaluate exactly as on a
fresh load; the next plain-AR `forward_scratch` re-arms eligibility.

##### AR forwards of a load with a DFlash drafter

Since 0.5.0 a Qwen3.5-dense load with a DFlash drafter keeps this route
(`drafter=dflash` in the `[redline] enabling fail-closed retained default`
line). Every eligible single-token AR forward of the load, plain-AR requests
and spec-retired tokens alike, runs the same staged variant of
`forward_scratch`:

- `ArHiddenStaging` (`crates/hipfire-arch-qwen35/src/speculative.rs`), owned by
  `Qwen35Scratch`, holds one stable F32 row per draft extraction layer. It is
  installed once, when the DFlash sidecar is resolved at load
  (`dflash_spec::with_ar_hidden_staging`), and never replaced, so the variant
  does not flip while the drafter's lane state is attached, vacant or
  restored.
- Inside the forward each extraction layer's row goes to its staging row at
  offset zero through the one recording-aware staging write
  (`write_staging_rows`: a typed `copy_f32_buffer` launch while recording, an
  async memcpy under a HipGraph capture, a D2D copy eagerly), so the tape and
  the AR HipGraph contain the copies and bake no ring head.
- Outside the tape, after the forward returns (the PM4 replay has completed
  and been checked; a HipGraph launch is stream-synchronized first),
  `DflashSpeculator::ar_step` commits the rows to its hidden ring, advances the
  head once, scatters them into the draft's interleaved hidden and appends the
  hidden log, so a later request on the prompt cache drafts from a whole
  context. A plain-AR request ignores the staged rows.
- The AR HipGraph binding (`ar_graph_binding`) and the retained tape include
  the variant: a recording latches its identity (extraction layers, row width,
  row bases) as a route identity, and a prepared route whose latched identity
  differs from the live variant is poisoned before any retained submit and the
  forward runs on HIP.
- Every non-AR target operation of the DFlash speculator (prompt seed and
  reseed, verify, GDN replay, hidden scatter, terminal repair, rewind) and the
  per-token prefill fallback row clears the plain-AR eligibility before its
  first launch, so `retained_body_active()` is false through that work.

Retirement policy and verify defaults are unchanged. The kill switch is the
ordinary one: `HIPFIRE_REPLAY_BACKEND=hip` keeps the whole load on the HIP
route (the staged variant then runs as the AR HipGraph or eagerly).

Opt-out: `replay.backend = "hip"` (or `HIPFIRE_REPLAY_BACKEND=hip`, or the
wizard's built-in `hip` profile) restores the HIP AR graph for the process. A
failed tape preparation or PM4 replay falls back closed to the HIP graph.
Known limits: every new gfx1201 decode kernel must be covered by Radiowave
certification or by the name-keyed tables in
`crates/rdna-compute/src/replay.rs` (resource effects, kernarg sizes, acquire
and header policies); an uncovered kernel loses its typed resource binding and
can fail preparation, which silently gives the gain back to the HIP graph; in
the 0.4.1 qualification run 80 of H2's 898 boundary waits were elided by the
`resource` wait policy, proven empirically for that tape; and
`ROC_GLOBAL_CU_MASK` does not constrain the
Redline PM4 queue.

#### gfx1100 Qwen3.5 dense plain-AR runtime default (qualified weight formats)

`retained_redline_default` — source: `crates/hipfire-runtime/src/config.rs`.

```text
exact GPU arch is gfx1100
AND model_arch is qwen3_5 (dense, arch_id 5)
AND the file's DenseWeights is in gfx1100_dense_weights_qualified:
      MQ3G256V2 (qt49), symmetric or asymmetric
      MQ4G256V2 (qt44), symmetric
      (the same set with a DFlash drafter; receipt below)
AND pipeline parallelism == 1
AND tensor parallelism == 1
AND expert parallelism == 1
AND the attached drafter is none or DFlash (AttachedDraft::None | Dflash)
AND no CPU-executed partial offload
```

`DenseWeights` (`crates/hipfire-runtime/src/route_sku.rs`) is a property of the
bytes: the one quant type of every trunk projection (`*.layers.<n>.*proj*.weight`)
and the separate `lm_head`, plus the `mq3v2.symmetric` / `mq4v2.symmetric` marker.
The daemon reads it with the route SKU from one open (`identify_path`). A copy,
hard link or rename of a file takes the same route; mixed-format trunks and every
other format keep the HIP graph. Until 0.5.0 this rule selected `.mq3-xt` by file
extension, the last name-selected route.

The MQ3G256V2 decode tape contains `gemv_mq3g256v2_residual`, which has a
16-byte private segment per lane, so the route needs the GFX10/GFX11 PM4
scratch rings, which the prepare always builds (there is no opt-out). Each lane's ring is also
published in its queue's `amd_queue_t` scratch fields (`QueueSet::bind_scratch`):
the command processor reloads the scratch registers from there when KFD maps the
queue again after an eviction, and a queue without them stalls (HIPF-347). The
MQ4G256V2 tape has no scratch kernel.

Receipts per format (xtx, qwen3.8-27b, served daemon `generate`, driver
`tools/redline/serve_identity_ab.py`, which acks `commit_ready` as `serve` does and reads daemon stdout as raw bytes with its own line
buffer (no lost messages). Pass `--route-sku <sku>` (e.g. `mq4rs`) to forward `route_sku` in the load
request as the CLI does; on an unregistered model path without it the default arm never selects
SKU-keyed routes;
greedy token ids identical between the retained route and the HIP graph on
story / code / 4,519-token / repeated-story prompts x 512 tokens, with a
`HIPFIRE_REPLAY_ROUTE_PROOF ... replays=511..512` marker on every retained request):

| Format | File | Identity | Served decode, retained vs HIP graph |
|---|---|---|---|
| MQ3G256V2 asymmetric | `.mq3-xt` | j4449, j4456 (+ ring kill switch) | 62.5 vs 53.4 tok/s at ctx ~30, 58.7 vs 50.6 at ctx ~4.5K (x1.17 / x1.16, j4456) |
| MQ3G256V2 symmetric (+ AWQ sidecars: the tape runs `fused_rmsnorm_mq_rotate_awq_g12dec` / `rotate_x_mq_awq` / `fused_silu_mul_mq_rotate_awq`) | `.mq3-xts`, sha256 `68d5e6b9…bfe7` | j5269 (+ ring kill switch; the 4,519-token prompt takes the gfx1100 W3A4 prefill) | tg128@ctx128 60.9 vs 54.3 tok/s, x1.121 [1.116, 1.122] (4 fresh daemons per arm, j5270) |
| MQ4G256V2 symmetric (+ AWQ sidecars) | `.mq4-xts`, sha256 `3e38ccba…f8ae` | j5271, j5273 | 53.7 vs 50.5 tok/s at ctx ~30 (x1.063 [1.059, 1.066]), 50.95 vs 48.1 at ctx ~4.5K (x1.059 [1.056, 1.063]), 4 fresh daemons per arm, j5271; product default tg128@ctx128 54.1 vs 50.9 (x1.062 [1.061, 1.063], 4 fresh daemons per arm, j5273) |

Default selection by format (fabric j5273, no backend env): the daemon logged
`enabling fail-closed retained default`, replayed every request and matched the
HIP graph's ids for `.mq3-xts`, `.mq4-xts` and the `.mq3-xt` bytes loaded under
the name `renamed-mq3xt.bin` (same ids as the `.mq3-xt` receipts above).

DFlash + MQ3G256V2 (xtx, 2026-11-17; `qwen3.8-27b.mq3-xt` and `.mq3-xts`,
each with `qwen38-27b-dflash-mq3.hfq`; fabric j5366-j5401, all
`confounded=false`):

- Identity, 3 fresh daemons per arm, 4 prompts x 512 tokens: forced-retired
  (`HIPFIRE_SPEC_RETIRE=100`) on PM4 matches forced-retired on the HIP graph on every
  prompt and process. The PM4 arm records the tape once per process, with no refresh
  failure, and replays every retired AR token after the recording one
  (`replays=` 491/416/395/496 for `.mq3-xt`). Against `--spec off`, one prompt per file
  differs in both retired arms, PM4 and HIP alike. On `.mq3-xt` prose the AR tail after
  the speculative windows diverges; on `.mq3-xts` code the speculative route stops early
  on a stop sequence, with an equal prefix. Neither depends on the AR executor.
- State parity (in-process harness, Q8 KV, 48 AR steps + 16 one-token forced
  advances, code and prose): PM4 vs HIP 0 / 5,940 surface digests on both files;
  the sabotage control (one dropped ring-head advance) is caught with 25
  mismatches.
- Timing, 4 fresh loads per arm: the forced-retired request runs x1.096
  [1.096, 1.099] (`.mq3-xt`, 53.8 vs 49.1 tok/s) and x1.096 [1.094, 1.098]
  (`.mq3-xts`, 54.85 vs 50.05) faster than on the HIP graph. Plain AR on the drafter load is
  0.997-0.999x `--spec off` at tg128 ctx 128 and 8192 (lower CI ≥ 0.995). The
  `27b-dflash-code` lane row does not retire and is unchanged (x0.999 / x1.000
  warm decode).

Opt-out and limits are those of the gfx1201 Qwen3.5 section. A format joins the
qualified set only with its own identity and timing receipts (asymmetric
MQ4G256V2 has none yet).

#### gfx1201 Qwen4 (Flash-Next) plain-AR runtime default

The same predicate admits `model_arch` `qwen4` on exact gfx1201, any weight
format, with PP=1, TP=1 and no drafter. A native MTP head counts as a drafter,
so a default Flash-Next load (MTP `auto`, attached on gfx1201) keeps its MTP
path, and only an MTP-off load (`--spec off` / `speculation.mtp = "off"`)
replays. The load logs `[redline] enabling fail-closed retained default on
gfx1201 (model_arch=qwen4, drafter=off, transport=pm4)`. The tape is 973
launches (28 kernels) and runs unpaced; the Qwen3.5 `PostDispatchNop` pacing
does not apply. The Qwen4 PM4 replay goes through `Gpu::replay_pm4_routed`, which
is the plain PM4 replay unless `HIPFIRE_RAILGUN_CHECK` is set.

Evidence (historical 0.4.1 qualification run on an R9700, canonical
`qwen3.8-flash-next-gptq3.mq4`, `auto` placement; the raw artifacts are not
checked in): `scripts/redline_daemon_harness.py --qwen4 --pm4 --skip-prefill
--shadow-iterations 5` passed, with the capture stable and HIP, PM4 and blob
bit-exact at positions 129–133 over the recorded state surfaces. Greedy text
equalled the HIP graph and the previous binary on 8/8 prompts and on the serve
battery, and a serve durability stress (8 lengths up to 8,193 tokens, solo and
2/4-way queued) gave byte-equal responses on PM4 and HIP. railgun refused this
program in that run (`route=unmatched`), so its lowering was not a candidate.
`HIPFIRE_RAILGUN_CHECK=always` byte-compared the PM4 lowering with its HIP
twin across the decode steps of that run; the Qwen4 loader registers its
weights as `Weights` so they are digested rather than snapshotted. Reproduce
with the commands above to regenerate evidence. This guide states no Qwen4
decode speedup; any PM4-versus-HIP delta needs its own matched measurement (§8).

Opt-out and fail-closed behavior are as for Qwen3.5 above. Qwen4 plain AR
(single GPU, no drafter) takes the retained PM4 default on the RDNA3.5 APUs:
gfx1151 (`2d3444197`, matched A/B in HIPF-270), and gfx1150 and gfx1152, which
have no hardware run. On gfx1151, a load with the native MTP head attached also
takes the one-row decode tape (`190477ded`); gfx1150 and gfx1152 keep the HIP
route with MTP attached. Qwen4 on gfx1100 stays on the HIP graph, the MQ4R SKU
included (HIPF-254), and refuses a forced route before it records: decode parity
vs HIP is validated on exact gfx1151 only (HIPF-663). A forced route needs
`HIPFIRE_REPLAY_BACKEND=redline` and `HIPFIRE_REPLAY_TRANSPORT=pm4`; the backend
alone selects linear AQL, which refuses the Qwen4 tape, so decode runs on HIP.
Every other arch except gfx1201 stays on the HIP graph, the MQ4R SKU included.

#### LFM registry evidence (not a runtime default)

Registry owner: [`admissions.yml`](admissions.yml) row
`lfm25-350m-mq4-gfx1201-retained-pm4-plain-ar` (schema v2). That sealed row is
product-route / registry **evidence and admission metadata only**. It does
**not** wire automatic runtime selection, does **not** name a current source
predicate, and does **not** opt the sealed `.mq4` fixture into
`configure_model_default`. The sealed LFM artifact is **not** automatically
selected because it is not an MQ4R SKU (`.mq4` with no `hipfire_route_sku` key and
no `mq4r` registry card); model family itself no longer
blocks the MQ4R SKU. Any usable non-default retained route is **explicit opt-in**
and must still prove route support. The prior LFM screen is
relaxed-stationarity evidence until a separate 1% stationary certification
run completes (see §11.5).

Exact sealed evidence scope for that row: sealed same immutable snapshot
bytes (identity MD5 `cb5284b8ad5c6f9e4ca859c0aff0bcd0`, length 229,474,032);
gpu `gfx1201`; `arch_id` 11; weight quant MQ4; KV Q8; `max_seq` 2048; plain AR;
`pp=tp=1`; transport PM4; retained plan 161 dispatches / 15 kernels / sequence
hash `04305cf1254244f6`.

#### Shared bypass and residual HIP

An explicit `HIPFIRE_REPLAY_BACKEND` selection, config wizard / profile
backend selection (including the built-in `hip` opt-out), or enabled
`HIPFIRE_REPLAY_MANUAL_CAPTURE` bypasses every automatic runtime default.
`HIPFIRE_REPLAY_TRANSPORT` does **not**: it changes only the
transport. Therefore an eligible automatic-default model still
requests `Auto` when only the transport is explicit (using that transport);
with transport unset, it uses `Pm4Ib`. When `retained_redline_default` is
false and no backend/manual selection applies, the backend remains ordinary
HIP.

Explicit opt-in can exercise broader implementation capability (including LFM
retained routes when the implementation supports them). Opt-in availability is
not certification. Wizard/backend disable of a runtime default is also not
certification and does not create or remove a registry admission.

Model reset clears recorded launches, certified observations, prepared AQL/PM4
objects, and the fallback reason, then sets `forward_eligible = true` before
admission restarts. Allocation identity is part of the replay contract.

### Eligible forward boundary

Only an ordinary sequential single-token continuation may arm, record, or
consume the plain-AR tape. The model adapter must set a one-forward eligibility
decision before the forward body.

Must neither contaminate nor consume the plain-AR tape:

- model load and initialization;
- prefill;
- speculative reseed, proposal, or verification;
- MTP reseed, proposal, or verification;
- a graph-capture or batched path with a different mutable-state contract;
- model swap or allocation reconstruction;
- any other non-sequential call.

In the current Qwen adapter, token embedding and the position-buffer H2D update
stay outside the retained layer-stack body. That boundary is valid only because
it is explicit and counted.

HipGraph and Redline share the plain-AR eligibility decision but are separate
backends. While Redline is enabled and not in sticky fallback, the Qwen HipGraph
path is mutually excluded. After preparation failure poisons Redline, later
eligible forwards may use HIP-side policy (which can include HipGraph).

### Automatic product lifecycle

```text
successful eligible model load/default or explicit Auto
    ▼
Armed
    │ begin_auto_capture_if_armed on the first eligible continuation
    ▼
RecordingWarmup
    │ ordinary HIP layer stack + record exact launches
    │ synchronize, then finish_capture
    ▼
Captured
    │ prepare_linear_aql or prepare_pm4_prefix
    ├─ success ───────────────────────────────────────────────┐
    ▼                                                        │
Ready ◄───────────────────────────────────────────────────────┘
    │ eligible continuation + matching transport
    ▼
observed retained AQL or PM4 replay
```

The automatic MQ4R product path goes **directly** from `Captured` to `Ready`
when preparation succeeds. It does **not** traverse `ShadowValidated`, call
`observe_shadow`, or call `install_prepared_plan`.

### Manual controller and certification lifecycle

The manual controller API can collect `ShadowValidation` observations. Two
accepted observations can move it to `ShadowValidated`; `install_prepared_plan`
then moves a non-Shadow request to `Ready`. Manual capture alone ends at
`Captured` and changes no launch route.

Repository certification is stricter than either automatic transition:

```text
stable complete capture
  → artifact/ABI/guard validation
  → multi-position HIP vs PM4 vs HIP-kernarg-blob parity
  → successful preparation
  → Ready plus observed replay at multiple positions
  → production serve validation
  → matched stationary performance
  → long-context and reset/model-swap validation
  → promotion
```

The controller’s internal `1.03` shadow field is not a durable contributor
promotion threshold and is not used by the automatic MQ4R admission path. Each
campaign must state its promotion rule in advance.

### Exact fail-closed semantics

| Failure phase | What has already happened | Current forward | Later forwards | Required wording |
|---|---|---|---|---|
| Preparation after automatic warmup | Eligible ordinary-HIP warmup completed and produced output | Success for that completed HIP forward; controller poisoned | Sticky `Fallback`; retained routing disabled; HIP-side policy may include HipGraph | “Preparation failed after a successful HIP warmup; later forwards fall back.” |
| Retained replay execution | Prepared AQL/PM4 selected; execution errored | Controller poisoned; forward returns error. **No same-forward HIP retry** | Sticky `Fallback` | “Replay failed; this forward errored; later forwards fall back.” |
| Manual shadow observation | Observation failed parity, ABI, timing, or configured gate | No product-route promise | Sticky fallback | “Manual shadow validation failed.” |
| Recorder capacity or capture contract | Capture could not remain valid | Fail closed; no partial route install | Sticky fallback until reset | Name the exact capture failure |
| Successful model load/reconfiguration | New model/allocation identity | Old retained objects not reusable | Tape, prepared queues, command buffers, fallback state reset | “Model reconfiguration invalidated the old plan.” |

Never describe a replay-execution error as “the same token retried through HIP.”
That behavior does not exist.

### Bounded replay wait and KFD eviction

The retained-PM4 replay wait (`SingleQueuePm4Ib::wait_replay_checked`, behind
`replay_and_wait_checked` and the railgun lowering) has a 5 s base deadline
(`redline_rocr::DEFAULT_WAIT_TIMEOUT`; it is a compile-time constant, and
`HIPFIRE_REDLINE_QUEUE_TIMEOUT` is only the tag of the diagnostic line printed
when it expires, not an environment override). KFD evicts all of a process's
queues while it migrates or compacts host pages the runtime registered with the
GPU (kcompactd bursts on userptr BOs); a replay in flight stalls for the whole
eviction while HIP's unbounded wait just waits. Measured episodes reach 2.2 s,
and one gfx1201 lane flake hit the 5 s bound this way.

The wait is therefore eviction-aware (`redline_rocr::eviction`). Nothing changes
on the normal path: no sysfs file is read until a wait has already run 250 ms
(27 decode steps). Then the process's
`/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms` (summed over GPUs) is sampled
as a baseline, and sampled again each time a deadline expires. If it rose, the
deadline is extended by one base window and
`HIPFIRE_REDLINE_EVICT_WAIT_EXTENDED evicted_ms_delta=… extension_ms=…
deadline_ms=… ceiling_ms=…` is printed once per extension; the total never
exceeds `EVICTION_WAIT_CEILING` (60 s, 27x the longest observed episode; a
process that is evicted without end still fails in a minute with the usual
`HIPFIRE_REDLINE_QUEUE_TIMEOUT` and quiescence teardown). A flat counter, an
unreadable counter or a host without the KFD sysfs files (non-Linux, no
`/sys/class/kfd`) fails at exactly 5 s as before. A queue fault still ends the
wait immediately. Setting `HSA_USERPTR_FOR_PAGED_MEM=0` avoids the evictions
altogether (`hip-bridge/src/ffi.rs`); this wait only keeps an eviction that does
happen from becoming a failed turn. Only `wait_replay_checked` is eviction-aware;
the AQL recorded-graph waits and the multi-queue phased PM4 wait keep their
fixed bounds.

## 4. Retained tape, ABI, lifetime, and dynamic-state contract

A retained route is valid only when all of the following hold.

### Launch and kernarg identity

- Recorder copies exact naturally aligned, tail-padded kernarg bytes used by
  HIP. Never retain a pointer to a caller stack frame or temporary argument
  array.
- Loaded HSA code object that owns `{kernel}.kd` must match the captured launch
  symbol and loader metadata.
- Runtime-specialized launch names and aliases must resolve to the exact owning
  artifact. Absent or ambiguous alias blocks preparation.
- Unsupported scratch, implicit SGPR, loader-kernarg, workgroup, grid, shared
  memory, or symbol metadata blocks installation before `Ready`.
- Scratch (private segment) on gfx10/gfx11 is supported: the vendor PM4-IB packet
  skips the command processor's AQL scratch setup, so the retained route owns a
  constant `COMPUTE_TMPRING_SIZE` plan sized for the largest private segment of
  the tape and one device-memory ring per queue lane
  (`crates/redline-rocr/src/pm4_gfx10_scratch.rs`; primary sources cited there).
  The rings are always built, so a private-segment kernel no longer blocks
  installation. Dynamic-callstack kernels and gfx12 scratch remain unsupported.
- Artifact path, artifact digest, symbol, loader kernarg size/alignment, padded
  blob, grid, block, and shared memory are one identity contract. A stable
  kernel-name hash alone is insufficient.
- Retained PM4 kernarg segments live in a host-writable GPU-agent (VRAM) pool
  by default: kernels whose prologue chains dependent kernarg `s_load`s
  otherwise pay host-memory latency on every round. The per-replay binding
  patches stay plain host stores through the BAR, and one fence plus a one-byte
  readback publishes them before the doorbell. Small-BAR systems (CPU access
  never allowed) and a gfx1151 non-system entry acquire keep the CPU-agent
  fine-grained pool; `HIPFIRE_PM4_KERNARG_POOL=host` forces it. The daemon log
  records the choice as `[redline] retained PM4 kernargs: pool=…`. The indirect
  buffer, timestamps and completion words stay in the host pool.

### Geometry and dynamic bindings

- Capture-time geometry is immutable unless a named replay binding defines a
  bounded patch surface.
- Current position-derived grid narrowing uses
  `ReplayGridBinding::PositionCeilDiv`; the recorded grid remains a hard maximum.
- Dynamic scalar or pointer fields must be named, offset-bounded, type-sized,
  and associated with one owner. Hidden mutation of arbitrary kernarg bytes is
  forbidden.
- A dynamic grid can be certified through a bounded binding. A dynamic block
  dimension or changing shared-memory assumption requires a replay-stable
  fixed/tiled design.
- Multi-queue phases must not share a dynamic patch key whose meaning depends on
  one global capture order.

### Resources, dependencies, and state

- Allocation-wide reads and writes are explicit. Unknown effects remain
  serialized.
- Initial plan preserves all dependencies conservatively. Independence must be
  proven before waits or acquires are removed.
- Shadow oracle must cover logits, KV cache, recurrent state, convolution state,
  guard regions, exact captured blobs, and every other mutable model-specific
  state touched by the forward.
- Model reset, request reset, and model swap must reset or invalidate all
  retained mutable-state assumptions.
- Incomplete recorder coverage is not a smaller valid tape unless every omitted
  launch belongs to a named external adapter boundary and launch accounting
  reconciles exactly.

### Lifetime

Prepared AQL packets and PM4 commands contain device pointers. Model
allocations, scratch, KV/recurrent state, loaded code objects, kernarg storage,
queues, command memory, and completion objects must retain identity and lifetime
until the plan is destroyed. Allocation teardown, rebinding, model swap, or
incompatible topology change invalidates the plan before further replay.

## 5. Reproducible model and architecture porting recipe

Do these stages in order. Do not optimize waits or kernels while the route
contract is still moving.

| Stage | Required action | Binary exit criterion | Stop gate |
|---:|---|---|---|
| 1. Freeze the fixture | Record UTC date, branch/commit, clean state, binary digest, GPU/ROCm identity, model path/digest, architecture id, quantization, topology, KV mode, continuation API, exact prompt/token stream, baseline route | Another contributor can select the same bytes, binary, model, device, and route | Any identity field missing or baseline not coherent |
| 2. Define admission | One fail-closed predicate for an ordinary sequential generated-token forward; explicit negatives for prefill, spec/MTP, graph capture, batching, model swap, incompatible topology | Positive and every negative case observable; no ineligible call can record or consume the tape | Boundary depends on incidental call order or unrecorded heuristic |
| 3. Census the full compute body | rocprof or equivalent complete kernel trace; name launches intentionally outside the tape | `compute launches = retained dispatches + explicitly external launches` at each certified position | Counts do not reconcile or a “external” launch mutates retained state |
| 4. Migrate recorder coverage | Route every in-body raw launch through the typed recorder while preserving ordinary HIP call and result | Retained count equals reconciled target; ordinary-HIP outputs unchanged | Missing, duplicated, or reordered in-body launch |
| 5. Prove tape stability | Compare launch count, unique-kernel set, ordered sequence hash, geometry, owning artifact identity across positions and fresh processes | Immutable fields stable; every intended dynamic difference has a named binding | Stable partial subsequence, unnamed position-dependent mutation, unexplained fresh-process drift |
| 6. Bind artifact and ABI | Resolve exact loaded HSACO and symbol; validate loader metadata, padded kernargs, geometry, shared memory, resources, dynamic fields | Every launch passes ABI/artifact probe with no alias ambiguity | Missing/wrong HSACO, loader incompatibility, scratch/implicit-SGPR uncertainty, kernarg mismatch |
| 7. Stabilize geometry | Fix/tile changing block/shared-memory shapes; only certified bounded patches for dynamic grids/scalars | Supported positions fit recorded maximum and intended launch shape | Replaying capture-time block/shared-memory shape at a different context |
| 8. Build the state oracle | Reset/prime, logits, KV, recurrent/convolution, guard, snapshot/restore for multi-position comparison | HIP, exact HIP-kernarg-blob, and candidate retained execution compare every mutable state surface | Touched state surface cannot be observed or restored |
| 9. Lower conservatively | One queue, explicit dependency waits, architecture-correct register encoding, conservative acquire/fence policy | Prepared route reaches `Ready`, executes, completes, passes parity without hazard elision | Unsupported architecture, unresolved dependency, queue/completion lifetime failure, parity fault |
| 10. Certify then promote | Complete ladder in Section 7; archive benchmark record in Section 8 | Positive route proof, serve health, matched stationary performance, long-context state, reset, model-swap, failure-path gates all pass | Capture fingerprint, microbenchmark, silent fallback, or unmatched speed ratio as only positive evidence |

Diagnostic sequence for a known supported Qwen fixture (not full certification):

```bash
HIPFIRE_REPLAY_MANUAL_CAPTURE=1 \
HIPFIRE_REPLAY_BACKEND=shadow \
python3 scripts/redline_daemon_harness.py \
  --model "$MODEL" --skip-prefill --pm4 --shadow-iterations 15

python3 -m tools.redline bench \
  --model "$MODEL" \
  --daemon target/release/daemon \
  --context 128 --iterations 100 --warmups 3 --runs 10 \
  --transport pm4 --max-seq 2048 \
  --work-dir .redline-work/product \
  --out .redline-work/product/report.json
```

Set `MODEL` to the exact digested fixture. These commands are diagnostics only.
They do **not** emit the full Section 7 timed-arm route-proof ledger.

### Route-proof product harness

`python3 -m tools.redline bench` is the route-proof-capable product harness. It
records controller `Ready`, fallback reason, observed replay positions,
prepared submission identity (packets, queue_id, queues, phases, PM4 command
dwords), tape identity, and anti-fallback evidence on both timed arms. Manual
shadow/capture via `scripts/redline_daemon_harness.py --pm4` remains discovery
evidence only and still cannot be stitched into positive timed-arm proof
([`INDEX.md`](INDEX.md), [`VALIDATION.md`](VALIDATION.md)).

A candidate report is route-proof-capable only when its
`lifecycle_route_proof.valid` and `route_proof.valid` fields are true under the
Section 7 ledger. The diagnostic commands above still do **not** emit that full
ledger; use the product bench (or the Golden wrapper around it) for certification
evidence.

### Recording-invariance diagnostic (railgun G0)

A tape records the kernels chosen while `is_recording()` is true; an ordinary
forward runs the eager branch of every recording-dependent predicate. The
inventory of those predicates is `railgun-cert recording-inventory
markdown|json` (`crates/railgun-cert/src/recording.rs`); its source scan fails
`cargo test -p railgun-cert` when a new `is_recording()`/`capture_mode`-style
check has no inventory row. The G0 gate runs one forward both ways in the same
process and compares the launch sequences:

- `bench_decode` with `"g0": "observe" | "record"` (`iterations == 1`):
  `observe` brackets the token with `ReplayController::begin_g0_observation`
  (every funnel launch is copied, `is_recording()` stays false), `record`
  with a manual capture. The response's `g0` object carries the sequence
  (kernel, grid, block, shared memory, exact kernarg bytes) and the HIP
  launch/copy counter deltas, so a launch that bypasses the funnels is
  visible in either arm. DeepSeek4 supports the same field.
- `railgun_g0_dflash_cycle` with `g0` and `context_tokens`: one served DFlash
  acceptance window (`Speculator::step`: draft + verify + commit) after a
  synthetic prefill. Requires `HIPFIRE_VERIFY_GRAPH=0` and refuses
  `HIPFIRE_DFLASH_VERIFY_PM4=1`.

```bash
cargo run --release -p railgun-cert -- recording-inventory json > .redline-work/g0/inventory.json
HIPFIRE_REPLAY_BACKEND=shadow HIPFIRE_REPLAY_MANUAL_CAPTURE=1 \
python3 scripts/redline_daemon_harness.py --model "$MODEL" --max-seq 16384 \
  --g0 --g0-program h2_gfx1201 --inventory .redline-work/g0/inventory.json \
  --out .redline-work/g0/decode.json
```

Add `--dflash-cycle --draft "$DRAFT"` for the DFlash cycle. A difference passes
only when every kernel involved is attributed to a `byte_exact` inventory
decision of the matching effect; G0 is diagnostic evidence, and G2 arm 3
remains the byte-exactness proof. Both `bench_decode` arms prime from GDN
requant frame 0, so the `gated_delta_net_*` frame word is the same forward's.

HIP launches outside the recorder funnels (HIP launch counter minus funnel
launches) fail the arm unless they equal the program's declared pre-program
launches (`--g0-program`; inventory `pre_program_launches`): host-input
launches that run before the program in every lowering. The only one declared
is the Qwen3.5 token embedding (`embedding_q8`, `Gpu::embedding_lookup_q8`,
one per forward) for `h2_gfx1201`. Without `--g0-program` none are allowed.

### railgun shadow diff (M1, G7 diagnostic)

`HIPFIRE_RAILGUN_SHADOW=<corpus dir>` (a `railgun-jit-corpus` build,
`<out>/v2/<host key>`) makes every recorded launch also feed railgun
(`crates/rdna-compute/src/replay/railgun_shadow.rs`): the SHA-256 of the object
the launch ran is looked up in the corpus, the receipt's A1/A3/A4 facts type
its arguments, A1 pointer arguments are bound to their live allocations, and
launch sites declare their dynamic words (`Gpu::launch_maybe_blob_declared`;
the GDN requant frame). When the gfx12 single-IB tape is prepared, railgun
authors its program (`crates/railgun/src/kernel.rs`), derives edges and
boundaries from its gfx12 cache table (`plan.rs`; the writer-side system
acquire is the derived `WarPreWriter` rule, not a name table), lowers it
through the same command builder, kernarg pool and loaded kernels, and diffs
it against the prepared tape (`shadow.rs`): IB dwords with kernarg addresses
canonicalised, kernarg images, pointer bindings, word and grid patch lists,
per-boundary wait and acquire rung, and the post-dispatch NOP pacing. Every
difference is classified `benign_relocation`, `pacing_mismatch`,
`railgun_stronger` or `railgun_weaker`; G7 fails on any weaker one because no
G4 receipt exists, and on any pacing mismatch. Nothing railgun builds is
submitted and the route is unchanged.

Pacing is a per-arch lowering parameter (`railgun::plan::ArchLowering`), not a
kernel property: on exact gfx1201 railgun's lowering emits the same 64-body-dword
`NOP` after every `DISPATCH_DIRECT` as the Redline tape (`PostDispatchNop(64)`),
and an explicit `HIPFIRE_GFX1201_PM4_PACING` (`off`, `nop:N`) applies to both
planners. Other arches lower unpaced.

- `HIPFIRE_RAILGUN_SHADOW_OUT=<dir>`: one JSON report per prepare
  (`railgun-shadow-<pid>-<n>.json`); the `[railgun] shadow G7 …` stderr line
  summarises it.
- `HIPFIRE_RAILGUN_INVENTORY=<file>`: `railgun-cert recording-inventory json`
  output; the matched route's recording-dependent decisions go into the
  report's certificate.
- Artifact hashes match the corpus only when the runtime loads the corpus
  pack (install `pack/<arch>` as `kernels/compiled/<arch>`); locally
  JIT-compiled objects are loud `receipt_missing` nodes lowered `HipDirect`.
  On exact gfx1201 the five embedded PeaceMaker decode twins
  (`kernel.pm_decode`, default on) load instead of their hipcc objects; the
  corpus records their images too (`origin: pm_native`, `native/<arch>/`,
  keyed by image digest), so they need no install step.
  Redline reads Radiowave argument effects from `*.radiowave.json` sidecars
  beside each object; without them it falls back to its name tables and keeps
  boundaries (16 K→V `kv_cache_write_fp8_e4m3` waits on the 27B) that railgun's
  facts drop, which G7 reports as `railgun_weaker`. The corpus pack ships one
  sidecar per hipcc object (`KernelCompiler::certify_radiowave`, the
  inspection the JIT attaches to its own cache entries), and railgun-cert
  cross-checks each receipt against it.

The corpus is bound to the tree and the toolchain: every registry source,
recipe flag, cache ABI, twin image or `hipcc --version` change leaves nodes
without a record, and railgun then refuses the tape. Rebuild it on the host
that runs railgun, at the commit that built the daemon (CPU only):

```bash
cargo build --release -p railgun-jitcorpus
HIP_VISIBLE_DEVICES=-1 target/release/railgun-jit-corpus build --out "$CORPUS" --arch gfx1201
target/release/railgun-jit-corpus check --corpus "$CORPUS/v2/<host key>" --arch gfx1201   # exit 0 = every node covered
cp -a "$CORPUS/v2/<host key>/pack/gfx1201" "$HOME/.hipfire/bin/kernels/compiled/gfx1201"
```

`build` prints the corpus directory. `check` names every node without a
record and why: a changed key, or a railgun-cert rejection such as an
instruction the PeaceMaker gfx12 ISA table (`crates/peacemaker-ir/isa/gfx12.tbl`)
does not decode yet, which a new compiler can emit.

### railgun G4 probe, backend and check mode (M2)

- **G4 silicon probe** (`crates/railgun/examples/g4_probe.rs` + `.hip`, feature
  `g4-probe`): per cache-visibility row (`raw_vmem`, `raw_smem`, `war`, `waw`,
  `war_pre_writer`, `pre_writer_after_barrier`), adversarial producer→consumer
  kernels inside one retained PM4 IB, swept over the barrier rungs from none to
  the system acquire, ≥2²⁰ trials per rung split over four footprints (≤L0,
  ≤L1, ≤L2, >L2) and two write layouts, placement recorded from `HW_ID1`. Any
  stale observation disqualifies a rung; `receipt.<arch>.<row>.json` and
  `cache-table.<arch>.json` name the weakest rung never observed stale.
- `HIPFIRE_RAILGUN_CACHE_TABLE=<cache-table.<arch>.json>` attaches those
  receipts to the cache-table rows whose own rung the probe ran clean.
- `HIPFIRE_RAILGUN_BACKEND=railgun` makes the gfx12 single-IB tape execute
  railgun's lowering (over Redline's kernarg buffers, admitted only when every
  railgun kernarg image equals them); a refusal fails the prepare closed.
- `HIPFIRE_RAILGUN_CHECK=off|sample(N)|always` runs the prepared PM4 lowering
  and its HIP twin (the same nodes through `hipModuleLaunchKernel`, same
  kernarg bytes) from the same snapshot and byte-compares every live `State`
  allocation of the allocator registry (`hip_bridge::registry`), poisoning the
  route on any difference. The snapshot and the restore are each fenced with
  `hipDeviceSynchronize`: `hipMemcpy` device→device returns before the copy
  lands, and the PM4 queue is outside HIP's stream order (unfenced, the PM4
  run raced the pre-image copies). `always` digests the immutable `Weights`
  allocations before and after the first checked step of each prepared
  program, not per step. `HIPFIRE_RAILGUN_DIGEST=1` writes per-step state
  digests for the cross-process third arm; `HIPFIRE_RAILGUN_CHECK_OUT` is the
  JSON-lines log. Negative controls (`HIPFIRE_RAILGUN_NEGATIVE_CONTROL`):
  `flip_byte` XORs one byte of one surface into the PM4 arm's result (the
  step must come back unequal on exactly that byte); `drop_boundaries` lowers
  the tape without its mid-segment boundaries.

### Steady-state dispatch profiler (attribution-only diagnostic)

`python3 -m tools.redline.dispatch_profile` is a **named manual diagnostic** for
steady-state, exactly-once retained-PM4 per-dispatch span attribution on an
instrumented GFX12 tape. It is **not** route proof, **not** Section 7
certification or registry admission, and **not** absolute or pure kernel timing.

Reasons it cannot prove those claims:

- timestamp `COPY_DATA` packets change the tape (dword count and sequence hash)
  and introduce observer overhead on every dispatch;
- span *i* is every PM4 command after timestamp *i* through dispatch *i*, so
  spans include preceding boundary packets (entry acquire on span 0; waits and
  mid-tape acquires on later spans), not kernel-only time.

Use product bench / Golden for certification evidence. Use this profiler only
to attribute relative stall shape across dispatches under the instrumented tape.


## 6. PM4 lowering and hazard policy

`Pm4Architecture::from_device` selects distinct gfx10, gfx11, and gfx12
lowering. Gfx10/gfx11 and gfx12 do not share one universal register recipe.
Register addresses, dispatch setup, acquire behavior, cache policy, and
supported phase synchronization must be derived for the selected architecture
and checked against current runtime support.

First accepted route is deliberately boring:

1. one queue;
2. original launch order;
3. explicit waits for recorded dependencies;
4. conservative entry, intermediate, and terminal acquire/fence policy;
5. one clear completion boundary;
6. no CU-mask, register-policy, or phase-parallel overlay.

Remove a wait or acquire only when both hold:

- an exact resource argument proves no producer/consumer, write/write,
  cache-visibility, or completion dependency across the boundary; and
- multi-position parity, guard checks, serve behavior, and stationary
  PM4-versus-PM4-plus-change performance all pass.

Sibling kernels are not independent merely because they have different names or
output pointers. Consider allocation-wide aliasing, shared scratch, indirect
addressing, KV/recurrent state, and terminal visibility. Unknown access metadata
means serialize.

Multi-queue or phase parallelism is a later optimization. It additionally
requires a dependency-derived phase partition; explicit cross-queue fan-in
before any consumer or terminal read; completion and queue lifetimes covering
every phase; dynamic bindings with unambiguous keys per phase/queue;
architecture-supported synchronization; and PM4-base versus PM4-plus-multi-queue
evidence.

Teach the dependency argument, not a copied packet sequence. A valid gfx1201
packet trace is not automatically a valid gfx1100 or gfx1151 lowering.

## 7. Certification and route-proof ladder

Pass these gates in order. Failure at a gate blocks promotion even if a later
metric looks attractive.

| Gate | Required evidence | Rejection condition |
|---:|---|---|
| 1. Baseline correctness | Ordinary HIP produces stable, coherent output on the exact fixture | Baseline unstable, incoherent, or fixture identity incomplete |
| 2. Capture completeness | Compute count, external-launch count, retained count, unique kernels, ordered sequence hash, fresh-process stability reconcile | Missing/extra launch, partial capture, unexplained drift, unowned external boundary |
| 3. ABI/artifact validation | Every symbol resolves to the exact loaded artifact and loader metadata; padded blobs, geometry, effects, dynamic bindings validate | Wrong/missing artifact, ambiguous alias, unsupported ABI/resource contract, hidden mutation |
| 4. Multi-position shadow parity | Ordinary HIP, retained PM4, and the exact HIP-kernarg-blob oracle agree for logits, KV, recurrent/model state, guards, and captured blobs | Any unexplained state mismatch. Bit exactness required for an execution-preserving route; tolerance only for an explicitly changed numerical kernel contract with justification |
| 5. Route proof | Backend request, transport, successful preparation, `Ready`, observed replay at multiple positions, dispatch/packet/queue/dword identity, sequence hash, no replay fault, and fallback reason recorded for every arm | Timed arm may have silently used HIP/HipGraph, or reports only capture/`Ready` without observed replay |
| 6. Production serve | User-facing generation with exact model/settings has healthy decoded output, finish state, repetition/attractor behavior, and model-specific framing | Emitted tokens without semantic/framing health, runaway, empty response, or route ambiguity |
| 7. Stationary matched performance | Certified baseline and retained route use identical binary, model, prompt/token stream, settings, process policy, and clocks; tok/s and ms/token reported | Cross-harness, cross-binary, cross-prompt, nonstationary, silent-fallback, or microkernel-only comparison |
| 8. Long-context and lifecycle | Dynamic position, geometry, KV growth, recurrent/convolution state, request reset, failure behavior, and model swap pass throughout the supported range | Context drift, state leak, stale pointer, wrong reset, or same-forward fallback claim |

Automatic captures enforce the launch half of gate 2 at prepare: when the
window issued more kernel launches on the capturing thread than the tape holds
(a launcher that calls `hip.launch_kernel` directly instead of the
`Gpu::launch_maybe_blob*` funnel), prepare refuses with `unrecorded launch` and
the route falls back to HIP (sticky), because every replay would skip that
kernel. A per-token input staged before the window opens (the embedding row) is
outside the window, not an unrecorded launch.

Harness success without route proof is insufficient. A ratio from two nominal
arms that both executed ordinary HIP is invalid evidence. A stable manual-capture
fingerprint is discovery evidence; it does not install a plan or prove that a
user-facing forward selected retained AQL or PM4.

`python3 -m tools.redline bench` now emits the minimum Gate 5 ledger for
both timed arms. A candidate report is route-proof-capable only when its
`lifecycle_route_proof.valid` and `route_proof.valid` fields are true, every
required retained row reports `state=ready`, `fallback_reason=null`, a stable
prepared/tape identity, and positive replay-position deltas. Older reports
without those fields remain discovery evidence and cannot be stitched to a
separate daemon-harness fingerprint.

`python3 -m tools.redline golden` is a narrow sealed-fixture wrapper around that
product harness. It pins the MQ4R model, TG128 parameters, PM4 policy,
architecture-specific prepared/tape identity, registry sampling snapshot, and
stationary acceptance floor recorded in `registry/redline-golden-v1.json`.
Its pass means that exact existing fixture reproduced; it does not certify a
new route, replace any gate in this section, or create an admission.

### Minimum route-proof record per arm

| Field | Required content |
|---|---|
| Request and selection | Backend request, transport, exact eligibility predicate/result, negative gates active |
| Preparation | Capture summary; preparation success; controller state; fallback reason |
| Tape identity | Dispatch count, external count, unique-kernel count, ordered sequence hash, owning artifacts, geometry, dynamic bindings |
| Submission identity | Observed transport, packet count, queue identity/count, phase count, PM4 command dwords, completion |
| Observation span | Multiple generated positions, named |
| Fault evidence | Replay error/fault absence, guard status, any controller poison/reset event |
| Competing routes | Evidence the measured arm did not execute ordinary HIP or HipGraph |

## 8. Benchmark record schema and claim language

Every report supporting a retained-replay claim must contain:

| Group | Required fields |
|---|---|
| Time and source | UTC date/time; branch; source commit; clean/dirty state; exact daemon/binary digest |
| Device | GPU product; PCI identity; gfx architecture; visible-device/topology; ROCm, runtime, driver identity; clock/governor policy |
| Model | Full model path; architecture id; quantization; artifact size/digest; sidecar names and digests |
| Workload | Harness path/revision; full command; prompt bytes or deterministic token-stream path and digest; sampler and seed; KV mode; context; prefill/generated counts; parallel topology; graph/spec/MTP settings |
| Configuration | Every route-affecting `HIPFIRE_*` variable and whether unset; explicit backend and transport request |
| Sampling | Warmup policy; fresh-process or resident-daemon policy; run order; run count; per-run raw values; min/median/max; raw report path |
| Tape | Compute/external/retained counts; unique kernels; sequence hash; owning artifacts; geometry; resource effects; dynamic bindings |
| Route proof | Preparation success; `Ready`; observed replay positions; transport; packets; queues/phases; PM4 dwords; fault absence; fallback reason; proof against silent HIP/HipGraph |
| Correctness | Shadow/oracle report; logits/KV/recurrent/guard/blob results; tolerance and rationale if not bit exact; decoded-output health |
| Result | Tok/s and ms/token per arm; ratio and absolute delta; predeclared promotion rule; disposition |

### Comparison rules

- Byte-identical prompts or deterministic token streams; same binary, model,
  topology, KV mode, context, generation length, sampler, and clocks.
- State whether each sample used a fresh process or a resident daemon. Do not
  mix policies within an A/B.
- Interleave run order when practical; archive raw values; report
  min/median/max rather than one best run.
- Automatic clocks are the default unless clock policy itself is the experiment.
- Compare both tok/s and milliseconds per token.
- Numbers from different harnesses, binaries, prompts, or route-proof states are
  not one A/B.
- A dated number is evidence for its exact fixture, not a permanent minimum
  speedup or current product guarantee.
- General perf protocol:
  [`methodology/perf-benchmarking.md`](methodology/perf-benchmarking.md).
  Historical non-Redline tables:
  [`BENCHMARKS.md`](BENCHMARKS.md).

### Direct value versus enabling value

1. **Direct transport value:** one retained submission can remove variable host
   launch and packet-publication work. Measure with a matched baseline-versus-PM4
   comparison in which the device kernel stack is otherwise identical.
2. **Enabling value:** reducing the host floor and host-side variance makes later
   device-side kernel, traffic, fence, overlap, and composite transformations
   easier to resolve. Measure each later lever as base PM4 versus PM4 plus that
   one lever.

Do not merge these claims. The historical Qwen MQ4R progression from roughly 110
to 204 tok/s combined changing kernel stacks, graph shape, and Redline work. It
is useful dated engineering history, not a pure PM4 transport A/B.

## 9. Post-Redline kernel and Radiowave loop

After the conservative retained route passes Section 7:

1. Freeze a stationary retained-PM4 baseline and archive its complete record.
2. Profile the new device-bound timeline rather than assuming host launch cost
   still dominates.
3. Choose one device-side lever: kernel change, fusion, traffic reduction,
   fence/acquire policy, queue overlap, or Radiowave/composite transformation.
4. Keep the base tape, fixture, binary inputs, route proof, and all unrelated
   overlays fixed.
5. Compare **base PM4** against **PM4 plus exactly that overlay**.
6. Retain the overlay only if state parity, route proof, serve health,
   long-context behavior, and reproducible wall time all pass.
7. Compose independently proven overlays one at a time; refresh the stationary
   PM4 baseline after each accepted change.
8. Rerun the full gates after any hazard-policy, geometry, artifact,
   dynamic-binding, or mutable-state boundary change.

Launch-count reduction alone is not proof of a wall-time win. Under retained
PM4, fusion earns value by reducing device work, memory traffic, or
synchronization—not by claiming avoidance of host API calls the retained
transport already removed. Radiowave transformations belong in this
post-certification loop, not in the definition of Redline.

## 10. Failure atlas

| Symptom or mistake | Failure phase / diagnosis | Required response |
|---|---|---|
| Capture starts during model load or prefill | Admission boundary wrong | Reset; arm on first eligible continuation; recapture; rerun every gate |
| Raw in-body launch absent from recorder | Capture completeness failure | Migrate to typed recorder or formally externalize and reconcile counts |
| Recorder retains stack-backed kernargs | ABI/lifetime failure | Copy exact padded bytes into owned storage; invalidate the tape |
| HSACO missing, wrong, or loader-incompatible | Artifact/ABI preparation failure | Resolve exact owning artifact; fail before `Ready` |
| Specialized launch alias resolves to another artifact | Launch/artifact identity failure | Correct alias mapping; regenerate fingerprint and parity |
| Capture-time block/shared-memory shape replayed at new context | Geometry contract failure | Fix/tile or add bounded binding; recertify range |
| Token, KV, recurrent, or conv state absent from oracle | State-certification gap | Add snapshot/restore before interpreting parity or speed |
| Model swap retains pointer-keyed state | Lifetime/reset failure | Destroy prepared objects; reset admission on every successful reconfiguration |
| Scratch, implicit SGPR, or loader-kernarg unsupported | Preparation cannot safely lower | Reject installation until runtime validates the exact contract |
| Wait/acquire removed because launches “look independent” | Hazard-policy failure | Restore conservative ordering; exact resource argument + multi-position evidence |
| Timed `auto` and `hip` arms both execute HIP | Route-proof failure | Discard the ratio; instrument request, state, transport, packets/queues/dwords, replay positions, fallback |
| Replay execution described as same-token HIP fallback | Failure-phase misreport | Report current forward error and later sticky fallback exactly |
| Stable partial capture called a complete route | Capture classification failure | Reconcile full compute/external/retained counts |
| Launch graph shrinks but wall time does not improve | Structural result without product value | Keep experimental or reject under campaign rule |
| Results from different harnesses/binaries/prompts/clocks compared | Benchmark comparability failure | Rerun stationary matched experiment |
| Manual capture fingerprint called routed PM4 | Discovery over-promoted | Add preparation, `Ready`, observed multi-position replay, submission identity, anti-fallback proof |
| Production framing fails while numerical replay parity passes | User-facing contract failure may be framing | Diagnose framing separately; block product promotion until serve health passes |

## 11. Worked cases

Same classification fields throughout. Historical measurements are quoted only
with their dates and fixtures. None of these cases is a universal admission.

### 11.1 Qwen3.5 0.8B dense `.mq4` on gfx1201: positive explicit opt-in evidence

| Field | Evidence |
|---|---|
| Intent | Compact dense-model capture, exact-state parity, retained-PM4 example |
| Baseline route | HipGraph ordinary AR for the dated comparison |
| Candidate route | Explicitly selected retained PM4. `arch_id=5`, `.mq4` — **not** the automatic `.mq4r` product default (then and now; `.mq4` is outside `mq4r_redline_default`) |
| Fixture | Qwen3.5 0.8B dense on gfx1201; dated 2026-07-11 in `crates/redline-dispatch/HIPFIRE-GRAFT.md`. Recoverable row does not pin full model digest or daemon binary digest |
| Immutable contract | 356 retained dispatches, 21 unique kernels, ordered sequence hash `55f99a58cb4b9363` |
| Validation | Fifteen consecutive positions bit exact for logits, KV, and recurrent state vs ordinary HIP and exact HIP-kernarg-blob oracle |
| PM4 and route evidence | Dated record preserves retained-PM4 fingerprint, PM4 shadow/parity, and a nominal HipGraph-versus-PM4 product comparison. Recoverable timed-arm report **lacks** the full Section 7 ledger |
| Performance observation | 2026-07-11, automatic clocks, resident 10×100: HipGraph 363.682 tok/s vs requested PM4 392.248 tok/s (`1.07855×`). Incomplete timed-arm ledger → fixture-bound positive performance evidence, **not** fully certified direct-transport A/B |
| Serve | Five-prompt greedy battery: no runaways, avg 384.7 decode tok/s; response-framing gate failed (independent of PM4 parity; still fails full production-serve gate) |
| Disposition | Preserve as positive explicit-opt-in capture/parity/PM4/performance evidence. **Not fully certified under this guide**, not a passed full serve case, not automatic-default admission |
| Reusable lesson | Capability, positive transport evidence, guide certification, production-serve health, and product default are separate classifications |

### 11.2 Qwen3.6 35B-A3B MQ4R across gfx1100, gfx1151, and gfx1201

The MQ4R automatic predicate `mq4r_redline_default` is model-family agnostic
and narrower than full implementation capability: exact GPU arch `gfx1100`,
`gfx1151`, or `gfx1201`; single GPU (`pp=tp=1`); the MQ4R SKU (HFQ metadata or registry card, never the extension).
No `arch_id` gate, apart from the exclusions listed in §3 (expert-parallel
loads, Muse Glimmer, Gemma 4, and Qwen3.5 under CPU-executed partial offload).
`gfx1200` and every other arch remain explicit opt-in.
Separately, Qwen3.5 dense (`arch_id=5`) and Qwen4 (`arch_id=16`, Flash-Next)
plain-AR decode (any weight format, no drafter; with a DFlash drafter on Qwen3.5
dense, symmetric MQ4G256V2 only) on exact gfx1201 defaults to retained PM4 (§3).
Explicit backend selection (including the config wizard / profile backend)
can request broader implemented paths or disable the automatic default.
Explicit transport changes only the transport. Runtime default ≠ Section 7
certification ≠ registry admission; sealed golden / fixture rows are not
implied for every default-eligible arch.

| Architecture | Implementation capability | Model performance evidence | Explicit opt-in | Recoverable retained-PM4 evidence under Section 7 | Automatic default |
|---|---|---|---|---|---|
| gfx1100 | Yes: gfx11 PM4 lowering exists | Sealed fixture: HIP median 219.649 tok/s, PM4 median 251.798 tok/s (`1.146×`) | Via explicit backend request | Golden row `qwen36-a3b-mq4r-gfx1100-tg128-q8-pm4`: exact model/tool identities, retained route fingerprint, positions 128/255 observed, stationary floor | Yes when complete `mq4r_redline_default` holds and no wizard/backend/manual-capture bypass wins; measured validation is not admission |
| gfx1151 | Yes: gfx11 PM4 lowering and gfx1151 experiment knobs | Sealed fixture: HIP median 102.348 tok/s, PM4 median 115.290 tok/s (`1.126×`); coherent Silver high-water 114.209 vs Golden floor 115.021 (-0.812 tok/s, 0.71%, approximately 1 tok/s); ROCm 7.14 is only a hypothesis — neither causality nor absence of a Redline route regression is proven | Via explicit backend request | Golden row `qwen36-a3b-mq4r-gfx1151-tg128-q8-pm4`: exact model/tool identities, retained route fingerprint, positions 128/255 observed; Silver route proof valid | Yes when complete `mq4r_redline_default` holds and no wizard/backend/manual-capture bypass wins; measured validation is not admission |
| gfx1200 | Yes where gfx12 PM4 lowering applies | Model performance may exist on related RDNA4 SKUs; not this automatic row | Via explicit backend request | Not an automatic-default arch | **No** — remains opt-in only |
| gfx1201 | Yes: gfx12 PM4 lowering and Qwen adapter | Sealed fixture: HIP median 174.670 tok/s, PM4 median 202.460 tok/s (`1.159×`) | Available | Golden row `qwen36-a3b-mq4r-gfx1201-tg128-q8-pm4`: exact model/tool identities, retained route fingerprint, positions 128/255 observed, stationary floor | Yes when complete `mq4r_redline_default` holds and no wizard/backend/manual-capture bypass wins; measured validation is not admission |

Primary gfx1201 case:

| Field | Evidence |
|---|---|
| Intent | Single-GPU ordinary-AR Qwen3.6 35B-A3B MQ4R retained-PM4 route |
| Baseline route | Tuned HipGraph ordinary AR |
| Candidate route | `redline-dispatch`/`redline-rocr` PM4-IB through the Qwen adapter |
| Fixture | `qwen3.6-35b-a3b.mq4r`, `arch_id=6`, Q8 KV, no MTP/DFlash, gfx1201 Radeon AI PRO R9700; see `docs/perf-checkpoints/2026-07-11-redline-qwen36-a3b-ar.md` |
| Immutable contract | Initial tape: 833 launches, 26 kernels, sequence hash `8d5620ca2ca8a536`; PM4 body 34,563 dwords; one vendor AQL packet. Later graph reshapes have checkpoint-specific fingerprints |
| Validation | Fifteen-position bit-exact logits hash `9874244965e2c7d6`, KV `fa5f3bb2b32fffcd`, recurrent `609db41ffad8ceb6` |
| PM4 and route evidence | Dated shadow proves successful retained-PM4 execution and multi-position parity. Product benchmark records requested `transport=pm4` and throughput but **not** per-timed-arm preparation/`Ready`/fallback/observed replay/anti-fallback proof |
| Conservative PM4 observation | HipGraph 164.220 vs requested retained PM4 174.087 tok/s (`1.06009×`) — closest recoverable conservative observation; not fully certified without timed-arm ledger |
| Selective fence/wait composition | Tuned HipGraph 165.839 vs retained PM4 plus removal of one proven-independent boundary wait 178.320 tok/s (`1.07526×`) — **combined** PM4 + fence/wait observation, not direct transport alone |
| Later progression | `docs/perf-checkpoints/2026-07-13-redline-mq4r-110-to-204.md` — productized no-env campaign including TG128 median 203.93 tok/s. Changed kernel stack and graph shape; not a direct transport A/B |
| Automatic runtime selection | Runtime requests `Auto` on complete `mq4r_redline_default` (exact `gfx1100`/`gfx1151`/`gfx1201`, `pp=tp=1`, the MQ4R SKU by HFQ metadata or registry card; no `arch_id` gate) unless config wizard/backend selection or enabled manual capture bypasses. At the dated campaign the then-current predicate was A3B-only (`a3b_mq4r_redline_default`, `arch_id=6`). Runtime default ≠ guide certification ≠ registry admission |
| Disposition | Strongest recoverable gfx1201 PM4 capture/parity/submission/performance evidence. **Do not call fully certified under this guide** until a positive timed-arm route-proof ledger is archived |

### 11.3 Rejected gfx1030 Qwen3.6 MQ2 lowering

Repository-visible rejection record (performance-checkpoint tree not extended).

| Field | Evidence |
|---|---|
| Intent | Port Qwen3.6 35B-A3B MQ2G256Lloyd prefill and retained-PM4 decode to RX 6950 XT gfx1030 for a product wall-time win |
| Baseline route | Ordinary HIP decode |
| Candidate route | Product `auto` with `transport=pm4`, plus Radiowave off/on overlay |
| Source identity | Measurement workstation (gfx1030 class); branch `feat/mq2g256-gfx1030-prefill-redline`; prefill commit `0f3444f8cecf9976ced483237a8fc26028f3b94d`; measured candidate `e017f83ceb9d41d4be0d6665161615c9ae74d89b`; daemon SHA-256 `47585859295f44a5cc2aab090e7fc43ef342d2932e1d7d402a4d569cbf53acaf` |
| Model and device | `qwen3.6-35b-a3b.mq2` (local file), SHA-256 `48b3f84614c46eb8b5ffb494f7a75c15216664afcbb47c3e78dd80c4ce7eb0a3`; RX 6950 XT gfx1030; single visible device; Q8 KV; automatic clocks; dated 2026-07-18 |
| Exact PM4 evidence | Radiowave-off/on exact reports: 942 launches, 24 kernels, sequence hash `becff4a4f1849d1e`, one PM4-IB packet, queue id 2, 21,783 command dwords; bit-exact parity passed |
| Matched product result | Same e017 binary/model: Radiowave-off HIP median 101.431 vs `auto` 83.711 tok/s (`0.82529×`); Radiowave-on similar ~17.5% slower; overlay did not recover |
| Route-proof limitation | Product JSON records requested `transport=pm4` but omits controller `Ready`, fallback reason, observed multi-position replay |
| Disposition | **Rejected** as retained-route/Radiowave product promotion |
| Reusable lesson | Stable sequence + bit-exact shadow cannot replace positive product-arm route proof plus matched wall time |

Raw artifacts for the two gfx1030 Radiowave A/B campaigns (2026-07-18; the
pre-contract and post-contract runs) were produced on the measurement
workstation and are not checked in. This table is the repository-visible
record; it is not reproducible from the repository alone.

### 11.4 Rejected LFM Stage A

Repository-visible rejection record. **Not Redline** — serial-HIP fusion only.
Exact scope: **LFM2.5-350M dense MQ4** on **gfx1201**, candidate path with
explicit `HIPFIRE_LFM2_DECODE_FUSION=1`, ordinary serial HIP only (no AQL/PM4/
HipGraph product route). **Rejected / not shipped.**

> **Historical/inert flags:** `HIPFIRE_LFM2_DECODE_FUSION` and `HIPFIRE_LFM2_GFX1201_DECODE_FUSION` (here and in the reproduce commands below) have no readers in current crate sources and no effect today. They are recorded as the campaign's historical candidate-route labels; measurement evidence is unchanged.

**2026-07-19 Stage-A disposition:** LFM was not admitted to a retained route
in that campaign — no Redline admission predicate then covered `arch_id==11`.
That remains the historical Stage A rejection (serial-HIP fusion only; not an
admitted-then-rejected Redline candidate). It does **not** deny the later exact
retained-PM4 sealed registry evidence/admission record documented in §11.5 and
[`admissions.yml`](admissions.yml) (evidence only; no automatic runtime wiring).

| Field | Evidence |
|---|---|
| Intent | Reduce LFM2.5-350M dense MQ4 gfx1201 serial-HIP decode launches by fusing RMSNorm plus MQ rotation activation preparation |
| Baseline route | Serial HIP lowered decode, `HIPFIRE_LFM2_DECODE_FUSION=0`, graph off, Q8 KV |
| Candidate route | Same serial-HIP path with `HIPFIRE_LFM2_DECODE_FUSION=1`; **not** Redline, AQL, or PM4 |
| Retained-route admission (2026-07-19 Stage A) | **None — never admitted in that campaign.** The then-current Qwen automatic default (`a3b_mq4r_redline_default`) required `arch_id==6`; LFM is `arch_id==11` and was excluded from that historical predicate. (Current policy is model-family agnostic `mq4r_redline_default` on the MQ4R SKU only; this sealed LFM fixture remains `.mq4` and is still not auto-selected.) `HIPFIRE_REPLAY_MANUAL_CAPTURE=1` bypassed admission and installed no plan. The sole arch-11 predicate then in play, `plan_lfm_decode_fusion`, gated serial-HIP decode **fusion**, not a retained route. The later sealed registry evidence/admission record is §11.5 / [`admissions.yml`](admissions.yml) — it does not reopen or promote Stage A, and it does not wire automatic runtime selection. |
| Source identity | Baseline `lfm-redline` @ `e8831ae8347f04ac821077ee159c86423b4bf88a`, daemon MD5 `9ee43d2673866775786d8075fb5b6e76`; candidate `feat/lfm-gfx1201-mq4-decode-fusion` @ `518c221756a1065a7560449165bc8817c2ad6176`, daemon MD5 `07d62bbd915416b07ce7783969126dd7` |
| Fixture | `lfm2.5-350m.mq4` (dense) MD5 `cb5284b8ad5c6f9e4ca859c0aff0bcd0`; prompt fixture MD5 `18cb45e00d424bef16fa9b097d02caf3`; gfx1201; HIP/ROCm 7.2; dated 2026-07-19 |
| Correctness | Frozen twelve-step decode parity exact; Stage A negatives (default/eager-prefill/spec/graph/capture) did not admit; serve content equality passed |
| Launch reconciliation | Baseline 281 compute launches/token; Stage A 221 compute / recorder-visible 204 launches, 9 kernels, hash `67dcc9e17e00ed8f` |
| Fresh-process ABBA | Pooled tg128 medians +2.11%; tg512 +1.04% — both missed predeclared ≥5% wall gates |
| Route proof | Absent by design: no PM4 plan installed; harness stopped at Qwen-only shadow requirement |
| Disposition | **Rejected** as standalone Stage A promotion. Classified as serial-HIP activation-preparation fusion, **not** Redline. Not shipped. |
| Reusable lesson | Fewer launches are neither retained replay nor a wall-time win. **As of the 2026-07-19 Stage A campaign, LFM was never admitted to a Redline route** — "not Redline" is upstream of the then-absent PM4/shadow work. Preserve that rejection. The later exact gfx1201 retained-PM4 row in §11.5 / [`admissions.yml`](admissions.yml) is a separate sealed registry evidence/admission record without automatic runtime wiring and does not imply generic LFM Redline, automatic product default, or promotion beyond that sealed fixture. |

**Evidence availability (workstation-local; raw artifacts are not checked in):**
the phase command ledgers (preflight, serve gate, ABBA, recorder, direct
capture, rocprof), their raw output directories, and the narrative measurement
report for the 2026-07-19 Stage-A campaign were produced on a workstation and
are not part of this repository. Recorded toolchain identity for that
campaign: gfx1201; daemon HIP 7.2; `hipcc` `7.2.26015-fc0010cf6a`; ROCm clang
`roc-7.2.0 26014`.

**Locality warning:** those raw artifacts are workstation-local evidence for
the named 2026-07-19 campaign and are **not** portable repository fixtures.
Their absence on another machine does not reopen the rejection; it only means
the raw dumps are not recoverable there. Do not treat missing raw artifacts as
a missing rejection.

### 11.5 LFM2.5-350M dense MQ4 on gfx1201: positive retained-PM4 evidence

This case supersedes only the missing-retained-route conclusion in Section
11.4. It does not retroactively promote Stage A, does not wire automatic LFM
runtime selection, and does not admit another LFM size, quant, architecture,
topology, speculative route, or graph route. The sealed [`admissions.yml`](admissions.yml)
record remains registry evidence/admission only; current LFM retained replay is
explicit opt-in and must still prove route support.

| Field | Evidence |
|---|---|
| Date and fixture | 2026-07-20; `lfm2.5-350m.mq4` fixture file, 229,474,032 bytes, MD5 `cb5284b8ad5c6f9e4ca859c0aff0bcd0`, base HFQ with no REAP overlay; gfx1201; Q8 KV; `max_seq=physical_cap=2048`; context position 127; plain AR; `pp=tp=1`; graph off |
| Exact admission | On Linux, the trusted loader first rejects REAP overlays, then copies exactly 229,474,032 bytes from the already-open HFQ into an anonymous memfd while computing the content MD5 over that same stream. It applies and verifies write/grow/shrink/final seals, reparses the HFQ from the sealed fd, and rebinds later mmap, pread, and path-based reads to that immutable snapshot before minting the opaque exact-identity token. Short reads fail; non-Linux targets mint no retained provenance. The token is then combined with the frozen LFM structure. Retained replay additionally requires gfx1201, active decode fusion, lowered forward, sequential `position == n_tokens`, non-HIP replay request, plain AR, `pp=tp=1`, Q8 KV with the exact 2048-token state surface, and graph off. Any identity, overlay, route, or geometry miss selects ordinary decode. MD5 is fixture identity here, not a cryptographic authorization boundary. |
| Tape identity | 161 retained dispatches, 15 unique kernels, ordered sequence hash `04305cf1254244f6`; one PM4-IB packet on queue 2; 3,916 command dwords |
| Shadow equivalence | Artifact `.redline-work/lfm-pm4-wide-sealed-final.json` reports `backend=pm4_ib`: 161 dispatches across 15 kernel identities collapsed into one 3,916-dword IB on queue 2. The ordered dispatch sequence hash was `04305cf1254244f6`; logits, KV, recurrent state, scratch state, and cursor state were bit-exact across 4 compared decode steps. PM4-IB host time was 7,296.400 µs versus 14,283.526 µs for fresh HIP. |
| Product route proof | Fresh post-snapshot artifact `.redline-work/lfm-product-pm4-sealed-final.json`: `auto`/PM4 reached `ready`, reported no fallback, and observed retained replay on every timed row from positions 127 through 158. The timed report carries the same 161/15/`04305cf1254244f6` tape and 1/2/3916 submission identity as the shadow report; the ordinary-HIP control recorded zero retained rows. |
| Fresh product A/B | Artifact `.redline-work/lfm-product-pm4-sealed-final.json` reports ordinary HIP median `807.772834 tok/s`, retained PM4 median `1,023.616692 tok/s`, and ratio `1.267208612`. `auto.route_proof` reports `backend=auto`, `transport=pm4`, `rows=5`, `require_complete_replay=true`, and `retained_rows=5`, with observed positions `[127, 158]`; its timed rows report `redline_route.state=ready`, `retained_replay_observed=true`, and `observed.count_delta=32`. The HIP control's route proof reports `backend=hip` and `retained_rows=0`; its timed rows report `redline_route.state=hip`, `retained_replay_observed=false`, and `observed.count_delta=0`. |
| Measurement caveat | This campaign used deliberately relaxed stationarity screening (`settle_window=3`, max slope 10%, max spread 20%, max median drift 20%). The final three-row spreads were 0.555% for HIP and 0.247% for PM4, but this is a screening result, not the canonical 1% stationarity/certification floor. Do not relabel `1,023.616692 tok/s` as certified. |
| Serve health | The production server returned `Paris Berlin Rome`, `finish_reason=stop`, 3 generated tokens, with no empty-output, runaway, or repeated-attractor failure (`.redline-work/lfm-serve-health-sealed-final.json`); the matching runtime transcript is `.redline-work/lfm-serve-health-sealed-final.log`. |
| Disposition | Positive, self-contained retained-PM4 product-route evidence for the exact fixture. Gate 5 is cleared for this dated run. Full Section 7 certification remains blocked at Gate 7 until the matched automatic-clock arms satisfy the canonical stationarity contract. |

Artifact names under `.redline-work/` in this table are outputs of that
2026-07-20 run; they are not checked in. The numbers above are a dated
record, not reproducible from the repository alone; rerun the commands below
to regenerate fresh evidence.

Reproduce the exact shadow and submission proof from a release daemon (set
`MODEL` to the `lfm2.5-350m.mq4` fixture file whose MD5 is listed above):

```bash
cargo build --release -p hipfire-daemon

# HISTORICAL/INERT: HIPFIRE_LFM2_GFX1201_DECODE_FUSION and HIPFIRE_REPLAY_LOWERED_FORWARD have no reader in current sources; the exports below are retained as recorded and have no effect on the route.
HIPFIRE_LFM2_GFX1201_DECODE_FUSION=1 \
HIPFIRE_REPLAY_LOWERED_FORWARD=1 \
HIPFIRE_REPLAY_MANUAL_CAPTURE=1 \
HIPFIRE_REPLAY_BACKEND=shadow \
HIPFIRE_REPLAY_PM4_WAIT_POLICY=resource \
HIPFIRE_REPLAY_PM4_ACQUIRE_POLICY=required-only \
HIPFIRE_REPLAY_PM4_QUEUES=1 \
HIPFIRE_REPLAY_PM4_STATEFUL=stateful \
python3 scripts/redline_daemon_harness.py \
  --model "$MODEL" \
  --daemon target/release/daemon \
  --kv-mode q8 --skip-prefill --decode-context 127 \
  --capture-repeats 2 --measure-repeats 5 \
  --decode-iterations 4 --shadow-iterations 4 --pm4 \
  --out .redline-work/lfm-pm4-wide-exact.json
```

The required pass record is `sequence_stable=true`, `pass=true`,
`backend=pm4_ib`, all state/blob equality fields true, and the exact tape and
submission identity above. A different hash is not automatically a failure,
but it invalidates this dated identity and requires fresh ABI, parity, route,
and performance evidence.

Run the product arm separately; do not stitch its result to the shadow report:

```bash
# HISTORICAL/INERT: HIPFIRE_LFM2_GFX1201_DECODE_FUSION and HIPFIRE_REPLAY_LOWERED_FORWARD have no reader in current sources; the exports below are retained as recorded and have no effect on the route.
HIPFIRE_LFM2_GFX1201_DECODE_FUSION=1 \
HIPFIRE_REPLAY_LOWERED_FORWARD=1 \
HIPFIRE_REPLAY_PM4_WAIT_POLICY=resource \
HIPFIRE_REPLAY_PM4_ACQUIRE_POLICY=required-only \
HIPFIRE_REPLAY_PM4_QUEUES=1 \
HIPFIRE_REPLAY_PM4_STATEFUL=stateful \
python3 -m tools.redline bench \
  --model "$MODEL" \
  --daemon target/release/daemon \
  --context 127 --transport pm4 --kv-mode q8 \
  --dpm-warmup-secs 10 \
  --out .redline-work/lfm-product-pm4-stationary.json
```

Leave the benchmark's stationarity defaults intact for a certification claim.
The report must end with `valid=true`; the retained arm must have complete
positive `lifecycle_route_proof` and `route_proof`; and the HIP arm must show
zero retained rows. A faster row from a failed or relaxed campaign remains
screening evidence.

### 11.6 Qwen3.6 35B-A3B MQ4RS on gfx1100: retained PM4 decode default

`retained_redline_default` admits the symmetric-expert A3B SKU (`qwen3_5_moe`,
`RouteSku::Mq4rs`) on exact gfx1100 as well as gfx1201
(`A3B_MQ4RS_RETAINED_ARCHES`), on the same terms: `pp=tp=1`, `ep=1`, no
drafter, no Qwen3.5-family CPU offload. gfx1151 is not admitted (no receipts)
and keeps the HIP graph. Before 0.5.0 gfx1100 could not load the file at all
(the symmetric IU4 prefill admission came first), so this was a missing
qualification, not a rejected one.

| Field | Evidence (2026-11-16, 7900 XTX, hipx) |
|---|---|
| Fixture | `qwen3.6:35b-a3b-mq4rs` = `qwen3.6-35b-a3b-d53.mq4rs`, sha256 `8806a742…1894`; route SKU from the registry card; Q8 KV; plain AR, `--spec off` |
| Candidate | gfx1100 binary archive of the admission commit; no replay env in the default arm, `HIPFIRE_REPLAY_BACKEND=hip` in the control arm |
| Route | Default load logs `[redline] enabling fail-closed retained default on gfx1100 (model_arch=qwen3_5_moe, drafter=off, transport=pm4)`; tape `launches=683 typed=563 untyped=120`; no kernel has a private segment, so no scratch ring is needed |
| Greedy identity | `tools/redline/serve_identity_ab.py ident`, arms default vs `hip`, 4 prompts × 512 tokens (29 / 30 / 4,519 / 29 prompt tokens): token ids identical on every prompt (`a2a70f33dd28adf8`, `56c7f4eb660a460f`, `15853b9d5fbb4b17`, `a2a70f33dd28adf8`); default arm `HIPFIRE_REPLAY_ROUTE_PROOF transport=pm4 replays=511/512/512/512`; no fallback, no queue timeout |
| Decode A/B | `hipfire bench --spec off`, 4 fresh loads per arm, arm order alternating; two-level bootstrap (loads, then runs), 10,000 resamples. Default/HIP: tg128 @ ctx 128 **212.10 vs 160.77 tok/s, 1.319× [1.315, 1.324]**; @ 8,192 **199.94 vs 153.79, 1.300× [1.295, 1.303]**; @ 32,768 **147.55 vs 120.59, 1.224× [1.219, 1.226]**; served 511-token prompt **207.15 vs 158.10, 1.310× [1.307, 1.321]**; served 5,909-token prompt **200.50 vs 153.80, 1.304× [1.300, 1.306]**. TTFT unchanged (0.999× / 1.011×) |
| Soak | 30-minute served soak on the default (one daemon, one load; 663 back-to-back greedy 512-token requests cycling the story / code / 4,519-token prompts; 1,802 s): no hang, no error, no fallback, no queue timeout; every request 511–512 PM4 replays; each prompt's ids stayed identical to the identity run across all 221 repeats; decode tok/s first vs last 5 minutes 225.7 / 225.6 (story), 225.6 / 225.6 (code), 205.2 / 205.1 (long), full range 223.5–225.9 / 204.8–205.5. The decoded text was read: coherent story, a Rust CSV parser, and the note log continued with the correct entry/section arithmetic |
| Halo guard | Same candidate on gfx1151: the load resolves `route sku: mq4rs` and logs no retained-default line and no route-proof marker (HIP graph), plus the config unit test `a3b_mq4rs_stays_on_hip_on_gfx1151` |
| Opt out | `replay.backend = "hip"` / `HIPFIRE_REPLAY_BACKEND=hip` |

## 12. Copyable new-route checklist

### Admission and boundary

- [ ] Exact positive admission predicate names model, architecture, quantization, topology, continuation shape, and route
- [ ] Explicit negative gates cover prefill, spec/MTP, batching, graph/capture conflicts, model swap, and every non-sequential call
- [ ] Compute / external / retained launches reconcile exactly
- [ ] Every external adapter launch is named with state/lifetime justification

### Tape, ABI, and state

- [ ] Every in-body launch uses the typed recorder while preserving ordinary-HIP behavior
- [ ] Count, unique-kernel set, ordered sequence hash, geometry, and owning artifact identity are stable across positions and fresh processes
- [ ] Each symbol resolves to the exact loaded artifact and loader kernarg metadata
- [ ] Exact padded kernarg bytes are owned; no stack-backed argument storage survives capture
- [ ] Resource reads/writes and dependencies are conservative and explicit
- [ ] Each dynamic value uses a named, bounded binding; no hidden kernarg mutation
- [ ] Reset/prime and snapshot/restore cover logits, KV, recurrent/convolution state, guards, and all model-specific mutable state
- [ ] Model swap/allocation teardown invalidates every retained pointer and prepared object

### Lowering and certification

- [ ] PM4 register, acquire, fence, and completion policy is correct for the selected architecture
- [ ] First route is single-queue and conservatively ordered
- [ ] Ordinary HIP, exact HIP-kernarg-blob, and retained PM4 pass multi-position state parity
- [ ] Route proof records request, transport, preparation, `Ready`, observed replay positions, dispatches, packets, queues/phases, dwords, faults, and fallback reason
- [ ] Timed-arm ledger includes complete lifecycle/route-proof fields (controller, observed replay, transport, anti-fallback). Missing those fields leaves **that report** experimental / fail-closed for positive timed-arm route proof — do not stitch incomplete reports into certification
- [ ] Timed retained arm is proven not to be ordinary HIP or HipGraph
- [ ] Production serve output, finish state, repetition/attractor health, and response framing pass
- [ ] Dynamic position, growing context, request reset, failure behavior, and model swap pass
- [ ] Stationary matched performance reports tok/s, ms/token, raw samples, and the predeclared disposition rule
- [ ] Dated raw evidence has an immutable path and complete identity manifest

## 13. Copyable reviewer checklist

- [ ] I can distinguish implementation capability, model performance, opt-in availability, retained-route certification, and automatic-default admission in every claim
- [ ] I verified the current runtime predicate and state transitions against the source symbols below
- [ ] Automatic `Captured → Ready` is not mislabeled as automatic shadow certification
- [ ] Preparation failure and replay-execution failure use the exact phase-specific semantics in Section 3
- [ ] Full compute/external/retained launch equation reconciles; no stable partial tape is promoted
- [ ] Artifact, kernarg, geometry, resource, binding, lifetime, reset, and model-swap contracts are explicit
- [ ] Parity spans multiple positions and every mutable state surface, not logits alone
- [ ] Positive route proof excludes silent HIP and HipGraph for every timed arm
- [ ] Benchmark arms match binary, model, prompt/token bytes, topology, KV mode, clocks, harness, and process policy
- [ ] Direct transport A/B is separate from any changing-kernel historical progression
- [ ] Kernel/Radiowave/hazard overlays are compared as base PM4 versus PM4 plus one overlay
- [ ] Launch-count reductions are not presented as wall-time wins without stationary evidence
- [ ] Every throughput or ratio is dated and fixture-bound, never a timeless floor
- [ ] Rejected cases preserve the established falsification and do not invent a missing failure
- [ ] Raw reports and source/binary/model digests are recoverable
- [ ] No stitched product-bench + daemon-harness “route proof”
- [ ] No generic LFM promotion from Stage A alone; every current LFM claim stays inside the exact admitted fixture and carries its own route proof

## 14. Stable source-path and symbol index

Prefer paths and symbols over line numbers.

| Concern | Stable source path and symbols |
|---|---|
| Automatic product predicates | `crates/hipfire-runtime/src/config.rs` — `retained_redline_default` (the drafter typed as `AttachedDraft`): `mq4r_redline_default` (MQ4R SKU + exact `gfx1100`/`gfx1151`/`gfx1201` + `pp=tp=1`; model-family agnostic except the Muse Glimmer and Gemma 4 withholds), Qwen3.5 dense (`qwen3_5`) on exact gfx1201 with `pp=tp=1` and no drafter, or a DFlash drafter with symmetric MQ4G256V2 only (`dflash_pm4_weights_qualified`), Qwen4 (`qwen4`) on exact gfx1201 or exact gfx1151 with `pp=tp=1` and no drafter or the native MTP head, and on gfx1150/gfx1152 (`QWEN4_RETAINED_ARCHES`) with `pp=tp=1` and no drafter (never on gfx1100, the MQ4R SKU included), Qwen3.5 dense on exact gfx1100 with a qualified decode weight format (`gfx1100_dense_weights_qualified`: MQ3G256V2, symmetric MQ4G256V2), `pp=tp=1` and no drafter or a DFlash drafter, the A3B MQ4RS SKU on exact gfx1100 or gfx1201 (`A3B_MQ4RS_RETAINED_ARCHES`; gfx1151 stays on HIP) with `pp=tp=1` and no drafter, and DeepSeek4 MQ2R on gfx1151 AR (SKU and dense-weights identity: `crates/hipfire-runtime/src/route_sku.rs`, `identify_path`). Expert-parallel loads (`ep` > 1) and Qwen3.5 under CPU-executed partial offload are never admitted. Existing LFM `.mq4` sealed evidence has no automatic selector. |
| Model-load application and diagnostic handlers | `crates/hipfire-daemon/src/main.rs` — load-time `configure_model_default`; `redline_capture`; `redline_shadow_aql`; `redline_shadow_pm4` |
| Qwen model boundary and route | `crates/hipfire-arch-qwen35/src/qwen35.rs` — `forward_scratch`; `prepare_scratch_inputs`; `set_forward_eligible`; `should_route_aql`; `should_route_pm4`; `finish_capture`; `prepare_*` |
| LFM decode path and registry evidence | `crates/hipfire-arch-lfm2moe/src/forward.rs` — `decode_step`; `decode_step_with_graph`. Sealed LFM retained-PM4 evidence/admission: [`admissions.yml`](admissions.yml) row `lfm25-350m-mq4-gfx1201-retained-pm4-plain-ar` (no current runtime selector). |
| LFM generate / spec path | `crates/hipfire-daemon/src/main.rs` — `generate_lfm2moe`; `crates/hipfire-arch-lfm2moe/src/spec_impl.rs` — `Lfm2MoeBundle` / `SpecTarget` |
| Controller, tape, lifecycle, routing | `crates/rdna-compute/src/replay.rs` — `ReplayController`; `ReplayState`; `RecordedHipLaunch`; `ReplayGridBinding`; `configure_model_default`; `reset_for_model`; `begin_auto_capture_if_armed`; `finish_capture`; `prepare_linear_aql_prefix`; `prepare_pm4_prefix`; `replay_linear_aql`; `replay_pm4`; `observe_shadow`; `install_prepared_plan`; `should_route_aql`; `should_route_pm4`; `poison` |
| Central HIP recording and artifact aliases | `crates/rdna-compute/src/dispatch.rs` — `Gpu::replay`; typed HIP launch recording |
| DAG, identity, ABI, visibility | `crates/redline-dispatch/src/lib.rs` — `Recorder`; `CompiledPlan`; `KernelArtifactIdentity`; `KernargAbi`; `derive_aql_visibility` |
| Retained AQL and PM4 graph objects | `crates/redline-dispatch/src/aql/replay.rs` — `SingleQueueBatchGraph`; `SingleQueuePm4Ib`; `PhasedMultiQueuePm4Ib` |
| Public ROCr/HSA ownership | `crates/redline-rocr/src/lib.rs` |
| PM4-IB vendor packet | `crates/redline-rocr/src/packet.rs` — `PacketImage::pm4_indirect_buffer` |
| railgun program model | `crates/railgun/src/lib.rs` (program/prepare), `kernel.rs`, `plan.rs`, `shadow.rs`; `crates/railgun-cert/src/recording.rs` (recording inventory); `crates/rdna-compute/src/replay/railgun_shadow.rs`, `crates/rdna-compute/src/railgun_check.rs` |
| Architecture PM4 builders | `crates/redline-rocr/src/pm4.rs`; `crates/redline-rocr/src/pm4_gfx10.rs` |
| Manual capture/shadow diagnostic | `scripts/redline_daemon_harness.py` |
| Product stationary comparison | `python3 -m tools.redline bench` |
| Sealed MQ4R fixture reproduction | `python3 -m tools.redline golden`; `registry/redline-golden-v1.json`; `docs/GOLDEN-REDLINE.md` |
| Claim → validation route selector | [`VALIDATION.md`](VALIDATION.md) |
| Graft and ABI provenance | `crates/redline-dispatch/HIPFIRE-GRAFT.md`; `crates/redline-rocr/PROVENANCE.md` |
| Positive dated gfx1201 evidence | `docs/perf-checkpoints/2026-07-11-redline-qwen36-a3b-ar.md`; `docs/perf-checkpoints/2026-07-13-redline-mq4r-110-to-204.md` |

A change to any referenced route, state, artifact, geometry, resource, or
lifetime symbol requires rechecking the applicable certification gates. Update
this guide when contributor procedure changes; leave dated case records
immutable for their original fixtures.
