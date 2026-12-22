// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt

//! Speculative-decode build/glue that lives at the top of the DAG, where both
//! `LoadedModel` and the arch crates are in scope.
//!
//! Contents: the [`Qwen35SlotGuard`] RAII target borrow, and the generic
//! [`build_speculator`] registry that dispatches on draft kind: a loaded DFlash
//! draft → `hipfire_arch_qwen35::dflash_spec::build_dflash_speculator` (the
//! `DflashSpeculator` + `DflashState` now live in the qwen35 crate), else
//! (opt-in) the model-free n-gram drafter (`ChainSpeculator<NgramDrafter>` from
//! `spec_ngram`). The registry is what lets the loader pick a drafter at load
//! time without the daemon learning which ran.

use hipfire_arch_qwen35::dflash_spec::{build_dflash_speculator, DflashState};
use hipfire_arch_qwen35::mtp_head::Qwen35MtpHead;
use hipfire_arch_qwen35::speculative::ModelSlot;
use hipfire_arch_qwen35::Qwen35Bundle;
use hipfire_runtime::spec::{SpecTarget, SpecTargetGuard, Speculator};
use hipfire_runtime::spec_ngram::{ChainSpeculator, NgramDrafter};
use std::any::Any;

/// RAII scope that moves the live `Qwen35Bundle` out of `m.state`, lends it to
/// the spec-decode loop as a [`ModelSlot`], and — on `Drop`, via *every* exit
/// path including `?`, early return, and panic-unwind — restores it into
/// `m.state`.
///
/// This is the single chokepoint that replaces the eight hand-written
/// `m.state = Some(Box::new(..))` reconstructions in the daemon's
/// DFlash loop, structurally eliminating the "forgot to restore on early
/// return" cross-request state-bleed class (#462): there is no longer a code
/// path on which the bundle fails to return to `m.state`.
///
/// The slot is assembled from the parked bundle alone, on the first
/// [`model_slot`](Self::model_slot) call: the guard runs once per generation, so
/// it never reopens or re-validates the model file (a symmetric MQ3 open checks
/// every qt49 group, ~1 s on a 27B). An assembly refusal leaves the bundle
/// parked for `Drop` to restore — so it surfaces as `Err` without ever leaving
/// `m.state == None`.
pub struct Qwen35SlotGuard<'m> {
    state_back: &'m mut Option<Box<dyn hipfire_runtime::arch_model::ArchModel>>,
    // `Option` only so `Drop` can move the contents out; it is `Some` for the
    // guard's entire observable lifetime.
    parked: Option<Parked>,
    /// The VMM continuous-batch store parked for the guard's lifetime:
    /// `ModelSlot::from_bundle` refuses a bundle that still owns it, and the
    /// singleton spec route never touches batch request state.
    vmm_store: Option<hipfire_arch_qwen35::forward_slots::vmm::Qwen35VmmStore>,
}

// Both variants hold the same ~5.6 KB of live model state by value — that is
// the point: the guard *moves* the bundle, it does not copy it. The two differ
// by only the slot's name + slot_config, so boxing to flatten the delta would
// mean boxing BOTH variants (two ~5.8 KB heap alloc/free per generation) for no
// real saving on a short-lived stack-local guard. Keep it inline.
#[allow(clippy::large_enum_variant)]
enum Parked {
    /// The bundle as taken — fields untouched.
    Bundle(Qwen35Bundle),
    /// The bundle assembled into a `ModelSlot` for the spec helpers. `Drop`
    /// rebuilds the bundle from these fields.
    Slot(ModelSlot),
}

impl<'m> Qwen35SlotGuard<'m> {
    /// Take the `Qwen35Bundle` out of `state`. Returns `Err` (leaving `state`
    /// untouched) if the model is not a loaded Qwen3.5 bundle — note the
    /// `matches!` guard *before* `take()` so a non-Qwen35 model is never moved
    /// out and dropped.
    pub fn take(
        state: &'m mut Option<Box<dyn hipfire_runtime::arch_model::ArchModel>>,
    ) -> Result<Self, String> {
        if !state
            .as_ref()
            .is_some_and(|s| (s.as_ref() as &dyn Any).is::<Qwen35Bundle>())
        {
            return Err("Qwen35SlotGuard: model state is not a loaded Qwen3.5 bundle".into());
        }
        let Some(state_box) = state.take() else {
            unreachable!("guarded by the matches! above")
        };
        let mut bundle = *(state_box as Box<dyn Any>)
            .downcast::<Qwen35Bundle>()
            .unwrap();
        let vmm_store = bundle.vmm_store.take();
        Ok(Self {
            state_back: state,
            parked: Some(Parked::Bundle(bundle)),
            vmm_store,
        })
    }

    /// Borrow the target as a concrete [`ModelSlot`], assembling it from the
    /// parked bundle on first use. On refusal the bundle stays parked (so `Drop`
    /// still restores it) and the error is returned. The arch-erased
    /// [`SpecTargetGuard::slot`] impl upcasts this to `&mut dyn SpecTarget`.
    pub fn model_slot(&mut self) -> Result<&mut ModelSlot, String> {
        if let Some(Parked::Bundle(_)) = self.parked {
            let Some(Parked::Bundle(bundle)) = self.parked.take() else {
                unreachable!("guarded by the if-let above")
            };
            // The bundle→slot field transform is qwen35 field knowledge, owned
            // by the arch crate. It is fallible-WITHOUT-loss: on refusal the
            // bundle comes back in the `Err`, so we re-park it for `Drop` to
            // restore — never leaving `m.state == None` (#462 guard).
            match ModelSlot::from_bundle(bundle) {
                Ok(slot) => self.parked = Some(Parked::Slot(slot)),
                Err((bundle, msg)) => {
                    self.parked = Some(Parked::Bundle(bundle));
                    return Err(msg);
                }
            }
        }
        match self.parked.as_mut() {
            Some(Parked::Slot(slot)) => Ok(slot),
            _ => unreachable!("model_slot() leaves `parked` as Slot on success"),
        }
    }
}

impl Drop for Qwen35SlotGuard<'_> {
    fn drop(&mut self) {
        let mut bundle = match self.parked.take() {
            Some(Parked::Bundle(b)) => b,
            // slot.name and slot.slot_config drop inside `into_bundle`; the
            // live pieces go back into the bundle.
            Some(Parked::Slot(slot)) => slot.into_bundle(),
            None => return, // only reachable if `Drop` ran twice — it cannot.
        };
        bundle.vmm_store = self.vmm_store.take();
        *self.state_back = Some(Box::new(bundle));
    }
}

impl SpecTargetGuard for Qwen35SlotGuard<'_> {
    fn slot(&mut self) -> Result<&mut dyn SpecTarget, String> {
        Ok(self.model_slot()? as &mut dyn SpecTarget)
    }
}

/// Moves the dense-TP mesh out of `EpState` for one spec-decode request and
/// puts it back on drop: the `ep` twin of [`Qwen35SlotGuard`].
pub struct Qwen35DenseTpGuard<'m> {
    ep: &'m mut Option<crate::EpState>,
    target: Option<hipfire_arch_qwen35::mtp_dense_tp::Qwen35DenseTpTarget>,
}

/// True when `ep` holds a dense-TP Qwen trunk (the one mesh that speculates).
pub fn is_qwen35_dense_tp(ep: &Option<crate::EpState>) -> bool {
    matches!(
        ep.as_ref().map(|e| &e.inner),
        Some(crate::EpArch::Qwen35DenseTp { .. })
    )
}

impl<'m> Qwen35DenseTpGuard<'m> {
    /// Take the dense-TP mesh out of `ep`. Refuses before `take()` so a
    /// non-dense-TP state is never moved out and dropped (that would free
    /// every rank's weights and KV).
    pub fn take(ep: &'m mut Option<crate::EpState>) -> Result<Self, String> {
        if !is_qwen35_dense_tp(ep) {
            return Err("dense TP guard: model is not a dense-TP Qwen3.5 mesh".to_string());
        }
        let Some(crate::EpState { gpus, inner }) = ep.take() else {
            unreachable!("checked above");
        };
        let crate::EpArch::Qwen35DenseTp {
            shard,
            configs,
            weights,
            kv_caches,
            dn_states,
            scratches,
        } = inner
        else {
            unreachable!("variant checked before take");
        };
        let eos_token = configs[0].eos_token;
        let ctx_capacity = kv_caches[0].max_seq;
        Ok(Self {
            ep,
            target: Some(hipfire_arch_qwen35::mtp_dense_tp::Qwen35DenseTpTarget {
                gpus,
                shard,
                weights,
                configs,
                kv_caches,
                dn_states,
                scratches,
                eos_token,
                ctx_capacity,
            }),
        })
    }
}

impl SpecTargetGuard for Qwen35DenseTpGuard<'_> {
    fn slot(&mut self) -> Result<&mut dyn SpecTarget, String> {
        self.target
            .as_mut()
            .map(|t| t as &mut dyn SpecTarget)
            .ok_or_else(|| "dense TP guard: target already returned".to_string())
    }
}

impl Drop for Qwen35DenseTpGuard<'_> {
    fn drop(&mut self) {
        if let Some(t) = self.target.take() {
            *self.ep = Some(crate::EpState {
                gpus: t.gpus,
                inner: crate::EpArch::Qwen35DenseTp {
                    shard: t.shard,
                    configs: t.configs,
                    weights: t.weights,
                    kv_caches: t.kv_caches,
                    dn_states: t.dn_states,
                    scratches: t.scratches,
                },
            });
        }
    }
}

// The spec-decode target borrow is now dispatched per-arch by each carrier's
// `Carrier::spec_target_guard` (qwen35 → the move-out [`Qwen35SlotGuard`] above;
// the pure-attention arms → the generic
// `hipfire_runtime::spec::InPlaceGuard<B>`). The daemon resolves the carrier via
// `hipfire_loader::carrier_for(arch_id)` and never arch-matches itself.

/// Pick the speculative-decode drafter for a freshly-loaded model. This is the
/// single load-time registry the daemon's `generate_dflash` routes through —
/// it never learns which arm was chosen.
///
/// Dispatch:
/// 1. A loaded DFlash draft (`dflash = Some`) → [`DflashSpeculator`].
/// 2. Else, when `speculation.ngram = "on"` and the arch has a `SpecTarget` impl
///    (qwen35 5/6, llama 0/1), the model-free `ChainSpeculator<NgramDrafter>` —
///    spec-decode with no draft model. Opt-in until validated.
/// 3. Otherwise `None` (AR-only).
///
/// **Note (arch_id 0/1 — llama/qwen3):** `LlamaCarrier::load` handles the
/// DSpark sidecar arm BEFORE calling this function.  The precedence for llama
/// is: **DSpark > DFlash > n-gram**.  If a `-dspark` sidecar was loaded the
/// carrier returns early with the `DsparkDrafter` speculator and never calls
/// `build_speculator`.
///
/// The n-gram arm is arch-typeless: it builds its target-side verify scratch
/// lazily on first `prefill` via `SpecTarget::new_spec_scratch`, so this fn needs
/// only `arch_id`, the resolved policy, and the target's `ctx_capacity`. `arch_id`
/// gates which arches the model-free arm is enabled for (qwen35 5/6 today; llama
/// added with its `SpecTarget` impl).
pub fn build_speculator(
    arch_id: u32,
    dflash: Option<DflashState>,
    mtp: Option<Qwen35MtpHead>,
    ctx_capacity: usize,
    spec: hipfire_runtime::loader_api::SpecLoadCfg,
) -> Option<Box<dyn Speculator>> {
    if let Some(df) = dflash {
        // `None` = loader default (off: fixed block).
        return Some(build_dflash_speculator(
            df,
            spec.dflash_adaptive_b.unwrap_or(false),
        ));
    }
    // qwen35 MTP head (arch 5/6). MTP wins over n-gram when present; the load
    // site is authoritative for whether a head was loaded (no `&mut Gpu` here
    // to free it).
    if let Some(head) = mtp {
        if matches!(arch_id, 5 | 6) {
            let max_n = hipfire_arch_qwen35::mtp_speculator::mtp_requested_k(&spec);
            eprintln!("  qwen35 MTP speculator enabled (compressed-serial, K={max_n})");
            hipfire_config::load_summary::note(
                hipfire_config::load_summary::Facet::SpecOn,
                format!("mtp K={max_n}"),
            );
            return Some(hipfire_arch_qwen35::build_qwen35_mtp_speculator(
                head,
                max_n,
                ctx_capacity,
            ));
        }
        // Declined (arch mismatch): the load site is authoritative and
        // must NOT load a head we'd decline (no `&mut Gpu` here to free it), so
        // this is unreachable in practice — drop it rather than leak silently.
        eprintln!("  qwen35 MTP head present but arm declined (arch) — ignored");
        hipfire_config::load_summary::note(
            hipfire_config::load_summary::Facet::SpecOff,
            "MTP head present but arm declined (arch)",
        );
        let _ = head;
    }
    // The CLI resolves per-model and global TOML into this per-load policy.
    // Direct protocol clients inherit the daemon's typed process policy before
    // the carrier is invoked, so the loader never consults ambient env.
    let ngram_enabled = spec.ngram_draft.unwrap_or(false);
    // Spec-capable arches with a `SpecTarget` impl: dense LLaMA family
    // (0 = LLaMA/Mistral, 1 = plain Qwen3), qwen35 DeltaNet (5/6), Qwen2
    // (7 = VibeThinker, own `Qwen2State` KV), dots-ocr (8, VL decode-phase),
    // minimax (10), lfm2moe (11), cohere2moe (12), and Gemma 4 (13).
    if ngram_enabled && matches!(arch_id, 0 | 1 | 5 | 6 | 7 | 8 | 10 | 11 | 12 | 13) {
        // Default K=12: the batched (weight-BW-bound) verify makes wider draft
        // windows nearly free, and an n-gram K-sweep (vibethinker-3b, 2026-06-23)
        // showed acceptance saturates at K≈12 (tau ~0.38) — K=12 peaks decode
        // tok/s, K=16 ties, K≥24 regresses (wasted verify on drafts past the
        // acceptance plateau). Values are already resolved through the TOML
        // ladder. K keeps its `.max(2)` floor.
        let block_size = spec.ngram_k.unwrap_or(12usize).max(2);
        let min_count = spec.ngram_min_count.unwrap_or(2u32);
        eprintln!(
            "  n-gram speculator enabled (model-free, K={}, min_count={})",
            block_size, min_count
        );
        hipfire_config::load_summary::note(
            hipfire_config::load_summary::Facet::SpecOn,
            format!("ngram K={block_size} min={min_count}"),
        );
        // `samples` = the target arch implements `SpecTarget::verify_block_sampled`
        // (qwen35 5/6 today). It drives the n-gram speculator's `requires_greedy()`
        // so a temp>0 request only takes the sampled n-gram path where the target
        // can actually sample; elsewhere it routes to AR.
        let samples = matches!(arch_id, 5 | 6);
        let mut drafter = NgramDrafter::new(min_count, block_size);
        // Gemma 4, MiniMax and LFM2 n-gram run on engine lanes: no bigrams from
        // other requests (Björn, HIPF-1465 D9; MiniMax HIPF-1282; LFM2 HIPF-1281).
        if matches!(arch_id, 10 | 11 | 13) {
            drafter = drafter.request_local();
        }
        return Some(Box::new(ChainSpeculator::new(
            drafter,
            block_size,
            ctx_capacity,
            samples,
        )));
    }
    // Nothing armed: record the input that left the n-gram route off (the
    // daemon records the DFlash draft decision, the loader the MTP head's).
    if matches!(arch_id, 0 | 1 | 5 | 6 | 7 | 8 | 10 | 11 | 12 | 13) {
        hipfire_config::load_summary::note(
            hipfire_config::load_summary::Facet::SpecOff,
            "ngram off: speculation.ngram=off",
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipfire_runtime::loader_api::SpecLoadCfg;
    use hipfire_runtime::spec_ngram::{ChainSpeculator, NgramDrafter};

    #[test]
    fn build_speculator_lfm2_minimax_gemma4_are_request_local() {
        let cfg = SpecLoadCfg {
            ngram_draft: Some(true),
            ngram_k: Some(12),
            ngram_min_count: Some(2),
            ..SpecLoadCfg::default()
        };
        for arch_id in [10u32, 11, 13] {
            let mut spec = build_speculator(arch_id, None, None, 4096, cfg.clone())
                .expect("ngram speculator built");
            let chain = spec
                .drafter_any_mut()
                .and_then(|any| any.downcast_mut::<ChainSpeculator<NgramDrafter>>())
                .expect("ChainSpeculator<NgramDrafter>");
            assert!(
                chain.drafter().is_request_local(),
                "arch {arch_id} must isolate n-gram state per request"
            );
        }
        // Plain LLaMA (arch 0) keeps cross-request n-gram tables.
        let mut llama = build_speculator(0, None, None, 4096, cfg).expect("llama ngram built");
        let chain = llama
            .drafter_any_mut()
            .and_then(|any| any.downcast_mut::<ChainSpeculator<NgramDrafter>>())
            .expect("ChainSpeculator<NgramDrafter>");
        assert!(
            !chain.drafter().is_request_local(),
            "arch 0 must not force request_local"
        );
    }
}

/// What drafts the learned windows of the Inkling explicit route
/// ([`build_inkling2_speculator`]).
pub enum Inkling2Draft<'a> {
    /// No learned draft: the copy-only route. `copy_triple` must arm the copy
    /// lane; a window without a copy proposal is one plain target row.
    CopyOnly,
    /// The paired DSpark head's weights
    /// ([`crate::carriers::inkling2_open_dspark`] validated them against the
    /// trunk file): its packed body drafts every window the copy lane does not
    /// take; those windows verify through the lazy one-row walk.
    Dspark(&'a hipfire_arch_inkling2::InklingDsparkWeights),
    /// Inco's DFlash 2 draft, bound to the trunk by its identity manifest
    /// ([`crate::carriers::inkling2_open_dflash2`] checked both against the
    /// trunk file before any allocation; the bind checks again). Every
    /// non-copy window drafts a block and verifies it through the target's
    /// exact batched window.
    Dflash2 {
        manifest: &'a hipfire_arch_inkling2::dflash2_body::InklingDflash2Manifest,
        draft: &'a hipfire_runtime::hfq::HfqFile,
        trunk: &'a hipfire_arch_inkling2::InklingDsparkTargetIdentity,
    },
}

/// The arch-24 (Inkling-2-Mini) arm of the registry: the explicit speculation
/// route over the loaded trunk, driven by the shared committed-context driver
/// ([`hipfire_runtime::dspark_core::build_dspark_committed_speculator`]).
/// `draft` names what drafts every window the copy lane does not take
/// ([`Inkling2Draft`]). `copy` is the n-gram copy lane
/// (`hipfire_config::ngram_mod_triple_for_arch` triple, the exact batched
/// verify window attached to the trunk); a copy-only route needs it, and the
/// DFlash 2 route attaches the same window for its learned blocks whether or
/// not the copy lane is armed.
/// It cannot sit inside [`build_speculator`]: the body binds the loaded trunk's
/// device weights, so it needs the bundle and the device, which the generic
/// cascade (arch id and policy only) never holds. The carrier calls this for
/// an explicit `--spec mtp` / `--spec dspark` / `--spec dflash`, and for the
/// DFlash 2 route `speculation.dflash = auto` arms on a measured GPU.
/// `retire` is the route's measured spec → AR line for this card × KV codec
/// (`None` states none).
///
/// The body borrows the trunk's unembed, embed norm and host embedding, so it
/// must be freed before the bundle: `unload_model` frees `m.speculator` ahead of
/// `m.state`, and a failed load frees the bundle after this refusal, never the
/// other way round.
#[allow(clippy::too_many_arguments)]
pub fn build_inkling2_speculator(
    gpu: &mut rdna_compute::Gpu,
    draft: Inkling2Draft<'_>,
    bundle: &mut hipfire_arch_inkling2::Inkling2Bundle,
    ctx_capacity: usize,
    copy_triple: Option<(usize, usize, usize)>,
    window_tape: bool,
    retire: Option<hipfire_runtime::spec_retire::BreakEven>,
) -> Result<Box<dyn Speculator>, String> {
    if !hipfire_arch_inkling2::prefill_supported(bundle, gpu) {
        return Err(
            "inkling2: speculation needs the blocked prefill (the DSpark taps are captured on it), which this load does not have; turn speculation off"
                .into(),
        );
    }
    if matches!(draft, Inkling2Draft::CopyOnly) && copy_triple.is_none() {
        return Err(
            "inkling2: the copy-only route needs the n-gram copy lane armed (speculation.mtp_ngram_copy)"
                .into(),
        );
    }
    let position_capacity = bundle
        .gpu_state
        .as_ref()
        .map(|state| state.max_seq)
        .ok_or("inkling2: speculation needs the GPU state")?;
    let copy = match copy_triple {
        None => None,
        Some(triple) => {
            // The exact batched window the copy windows verify through: its
            // journal arena lives in the GPU state, freed with it.
            hipfire_arch_inkling2::spec_target::attach_copy_window(bundle, gpu, window_tape)?;
            Some(hipfire_runtime::copy_lane::CopyLane::new(
                triple,
                hipfire_runtime::copy_lane::COPY_LANE_WINDOW_ROWS,
            )?)
        }
    };
    let body: Box<dyn hipfire_runtime::dspark_core::DsparkCommittedBody> = match draft {
        Inkling2Draft::Dspark(sidecar) => {
            let weights = bundle
                .gpu_weights
                .as_ref()
                .ok_or("inkling2: speculation needs the GPU weights")?;
            // SAFETY: the body is freed before the trunk (see above) and the
            // trunk's weights are not moved or dropped while it lives: the
            // bundle is boxed into `m.state`, whose heap allocation (device
            // buffers and the host embedding vector the body points into)
            // never moves.
            let body = unsafe {
                hipfire_arch_inkling2::dspark_body::load_packed_body(
                    gpu,
                    sidecar,
                    weights,
                    position_capacity,
                )
            }?;
            Box::new(body)
        }
        Inkling2Draft::Dflash2 {
            manifest,
            draft,
            trunk,
        } => {
            // The learned blocks verify through the exact batched window; the
            // copy lane's arrangement above did not attach it when it is off.
            hipfire_arch_inkling2::spec_target::attach_copy_window(bundle, gpu, window_tape)?;
            let weights = bundle
                .gpu_weights
                .as_ref()
                .ok_or("inkling2: speculation needs the GPU weights")?;
            // SAFETY: as for the DSpark body above.
            let body = unsafe {
                hipfire_arch_inkling2::dflash2_body::load_dflash2_body(
                    gpu,
                    manifest,
                    draft,
                    trunk,
                    weights,
                    position_capacity,
                )
            }?;
            Box::new(body)
        }
        Inkling2Draft::CopyOnly => Box::new(hipfire_arch_inkling2::copy_body::CopyOnlyBody::new(
            position_capacity,
        )),
    };
    hipfire_runtime::dspark_core::build_dspark_committed_speculator(
        body,
        ctx_capacity,
        copy,
        retire,
    )
}
