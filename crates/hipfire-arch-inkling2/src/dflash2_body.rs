// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Device producer of Inkling-2-Mini's DFlash 2 draft (`incoai/Inkling-2-Mini-DFlash2`
//! at `4f9088ea`, converted by `dflash_convert` to an HFQ), bound to the
//! artifact's packed trunk.
//!
//! It is the S3b slice of the spec2 workstream: a producer and its oracle, not
//! a carrier admission. Nothing here opens a file on its own, registers a
//! speculator or touches the served route; a carrier lands it only after the
//! learned-window slice (S2) does.
//!
//! The draft tower, rings, dynamic convolutions and candidate selector are the
//! existing DFlash 2 primitives (`hipfire_runtime::dflash`: `DflashWeights`,
//! `DflashScratch`, `draft_forward_based`, the selector walk). What is
//! Inkling's:
//!
//! * **Identity.** [`InklingDflash2Manifest`] is `s3a/manifest.json` (schema
//!   `spec2-dflash2-identity/1`): draft repo/revision/file hash, target
//!   artifact and its embed / `embed_norm` / unembed digests, valid vs padded
//!   vocabulary, block width, mask id, tap ids, softcap mode. Binding refuses
//!   a draft HFQ or a trunk that differs from it.
//! * **Target head.** The draft has no embedding or head of its own. The seed
//!   and mask rows are `bf16(rmsnorm(embed[id]) · embed_norm)` through the
//!   trunk's own packed embedding ([`PackedTargetHead::anchor_embedding`]); the
//!   unaries are the trunk's pre-softcap unembed over the **200058 valid ids**
//!   only ([`PackedTargetHead`], 201024 is padding).
//! * **Selector.** [`SelectorScoring::SoftcapAfterCorrection`]: unaries stay
//!   raw, the edge correction is added, `30·tanh(x/30)` is applied once. Other
//!   models keep `SelectorScoring::Raw`; the mode is set here, from the
//!   manifest, never read from a draft's metadata by the runtime.
//! * **Context.** Committed target taps `[0, P)` only, contiguous. The seed at
//!   `P` is noise row 0 and has no feature. After a verify the `1 + a`
//!   consumed rows (seed + accepted drafts) are appended in position order;
//!   the bonus/replacement token is the next seed and is never appended.
//! * **Output.** A [`ProposalBlock`]: seven tokens and the conditional sparse
//!   `q` each was drawn from (softmax of the capped scores over the row's 16
//!   candidates when sampled, the point mass when greedy).

use crate::dspark_body::{
    InklingTargetHead, PackedTargetHead, BLOCK, HIDDEN, K_MAX, N_TAP, PADDED_VOCAB, TAP_ROW, VOCAB,
};
use crate::dspark_weights::InklingDsparkTargetIdentity;
use crate::gpu::Inkling2GpuWeights;
use hipfire_runtime::dflash::{
    draft_forward_based, propose_candidates_selector_traced_with_vocab, ring_segments,
    selector_readback_device, DflashConfig, DflashScratch, DflashWeights, ProposalBlock,
    SelectorLogits, SelectorScoring, SelectorTrace,
};
use hipfire_runtime::dspark_core::{DraftPick, DraftResult, DsparkCommittedBody, DsparkTapSchema};
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::{DType, Gpu, GpuTensor};
use serde_json::Value;
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

/// Manifest schema this producer binds.
pub const MANIFEST_SCHEMA: &str = "spec2-dflash2-identity/1";
/// Draft tower layers.
pub const N_LAYER: usize = 5;
/// The checkpoint's declared sliding window (all five layers).
pub const DECLARED_WINDOW: usize = 2048;
/// Candidates per row.
pub const TOP_K: usize = 16;
/// Selector rank.
pub const RANK: usize = 256;

fn hip<E: std::fmt::Debug>(what: &'static str) -> impl FnOnce(E) -> String {
    move |err| format!("inkling dflash2: {what}: {err:?}")
}

fn jstr(v: &Value, path: &[&str]) -> Result<String, String> {
    let mut cur = v;
    for k in path {
        cur = cur
            .get(*k)
            .ok_or_else(|| format!("inkling dflash2 manifest: missing {}", path.join(".")))?;
    }
    cur.as_str().map(str::to_string).ok_or_else(|| {
        format!(
            "inkling dflash2 manifest: {} is not a string",
            path.join(".")
        )
    })
}

fn jusize(v: &Value, path: &[&str]) -> Result<usize, String> {
    let mut cur = v;
    for k in path {
        cur = cur
            .get(*k)
            .ok_or_else(|| format!("inkling dflash2 manifest: missing {}", path.join(".")))?;
    }
    cur.as_u64().map(|x| x as usize).ok_or_else(|| {
        format!(
            "inkling dflash2 manifest: {} is not an integer",
            path.join(".")
        )
    })
}

fn jf64(v: &Value, path: &[&str]) -> Result<f64, String> {
    let mut cur = v;
    for k in path {
        cur = cur
            .get(*k)
            .ok_or_else(|| format!("inkling dflash2 manifest: missing {}", path.join(".")))?;
    }
    cur.as_f64().ok_or_else(|| {
        format!(
            "inkling dflash2 manifest: {} is not a number",
            path.join(".")
        )
    })
}

/// The fields of `s3a/manifest.json` the device producer binds and checks.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingDflash2Manifest {
    pub draft_repo: String,
    pub draft_revision: String,
    /// SHA-256 of the published `model.safetensors` (the converter's input).
    pub draft_model_sha256: String,
    pub target_artifact: String,
    pub target_sha256: String,
    pub valid_vocab: usize,
    pub padded_vocab: usize,
    pub mask_token_id: u32,
    pub block: usize,
    pub taps: Vec<usize>,
    pub rank: usize,
    pub top_k: usize,
    pub softcap: f32,
    pub softcap_mode: String,
    pub embed_sha256: String,
    pub embed_norm_sha256: String,
    pub unembed_sha256: String,
    pub sliding_window: usize,
}

impl InklingDflash2Manifest {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("inkling dflash2 manifest {}: {e}", path.display()))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let m: Value = serde_json::from_str(text)
            .map_err(|e| format!("inkling dflash2 manifest: bad JSON: {e}"))?;
        let schema = jstr(&m, &["schema"])?;
        if schema != MANIFEST_SCHEMA {
            return Err(format!(
                "inkling dflash2 manifest: schema {schema:?}, this producer binds {MANIFEST_SCHEMA:?}"
            ));
        }
        let dc = &m["draft"]["config"]["dflash_config"];
        let taps: Vec<usize> = dc["target_layer_ids"]
            .as_array()
            .ok_or("inkling dflash2 manifest: draft.config.dflash_config.target_layer_ids")?
            .iter()
            .map(|v| v.as_u64().map(|x| x as usize))
            .collect::<Option<_>>()
            .ok_or("inkling dflash2 manifest: tap ids are not integers")?;
        let digest = |name: &str| -> Result<String, String> {
            m["target"]["host_decode"]
                .as_array()
                .and_then(|a| a.iter().find(|e| e["name"] == name))
                .and_then(|e| e["hfq_bytes_sha256"].as_str())
                .map(str::to_string)
                .ok_or_else(|| {
                    format!("inkling dflash2 manifest: no host_decode digest for {name}")
                })
        };
        Ok(Self {
            draft_repo: jstr(&m, &["draft", "repo"])?,
            draft_revision: jstr(&m, &["draft", "revision"])?,
            draft_model_sha256: jstr(&m, &["draft", "model_safetensors_sha256"])?,
            target_artifact: jstr(&m, &["target", "artifact"])?,
            target_sha256: jstr(&m, &["target", "sha256"])?,
            valid_vocab: jusize(&m, &["vocab", "valid"])?,
            padded_vocab: jusize(&m, &["vocab", "padded"])?,
            mask_token_id: jusize(&m, &["block", "mask_token_id"])? as u32,
            block: jusize(&m, &["block", "size"])?,
            taps,
            rank: jusize(&m, &["selector", "rank"])?,
            top_k: jusize(&m, &["selector", "top_k"])?,
            softcap: jf64(&m, &["selector", "softcap"])? as f32,
            softcap_mode: jstr(&m, &["selector", "softcap_mode"])?,
            embed_sha256: digest("model.llm.embed.weight")?,
            embed_norm_sha256: digest("model.llm.embed_norm.weight")?,
            unembed_sha256: digest("model.llm.unembed.weight")?,
            sliding_window: jusize(&m, &["draft", "config", "sliding_window"])?,
        })
    }

    /// The scoring mode this manifest selects. Only `after_correction` is
    /// defined; anything else is refused rather than guessed.
    pub fn scoring(&self) -> Result<SelectorScoring, String> {
        match self.softcap_mode.as_str() {
            "after_correction" if self.softcap > 0.0 && self.softcap.is_finite() => {
                Ok(SelectorScoring::SoftcapAfterCorrection { cap: self.softcap })
            }
            other => Err(format!(
                "inkling dflash2 manifest: selector softcap mode {other:?} (cap {}) is not `after_correction`",
                self.softcap
            )),
        }
    }

    /// The manifest's own constants against the producer's compiled geometry.
    fn check_geometry(&self) -> Result<(), String> {
        let want = (
            self.valid_vocab == VOCAB,
            self.padded_vocab == PADDED_VOCAB,
            self.block == BLOCK,
            self.rank == RANK,
            self.top_k == TOP_K,
            self.taps == [5, 23, 41, 48],
            self.sliding_window == DECLARED_WINDOW,
        );
        if want != (true, true, true, true, true, true, true) {
            return Err(format!(
                "inkling dflash2 manifest geometry differs from the producer's: valid {} padded {} block {} rank {} top_k {} taps {:?} window {}",
                self.valid_vocab,
                self.padded_vocab,
                self.block,
                self.rank,
                self.top_k,
                self.taps,
                self.sliding_window
            ));
        }
        Ok(())
    }

    /// The trunk the producer is bound to must be the manifest's artifact:
    /// the three tensors the draft shares hash to the recorded digests.
    pub fn check_trunk(&self, id: &InklingDsparkTargetIdentity) -> Result<(), String> {
        for (what, got, want) in [
            ("embed", &id.embed.sha256, &self.embed_sha256),
            ("embed_norm", &id.embed_norm.sha256, &self.embed_norm_sha256),
            ("unembed", &id.unembed.sha256, &self.unembed_sha256),
        ] {
            if got != want {
                return Err(format!(
                    "inkling dflash2: trunk {what} digest {got} differs from the manifest's {want} \
                     (target artifact {} {})",
                    self.target_artifact, self.target_sha256
                ));
            }
        }
        Ok(())
    }

    /// The converted draft HFQ against the manifest: block width, mask id,
    /// taps, selector geometry, all-sliding window, softcap mode, codebook
    /// rows.
    pub fn check_draft(&self, cfg: &DflashConfig, hfq: &HfqFile) -> Result<(), String> {
        self.check_geometry()?;
        let meta: Value = serde_json::from_str(&hfq.metadata_json)
            .map_err(|e| format!("inkling dflash2: draft HFQ metadata: {e}"))?;
        let dc = &meta["dflash"]["dflash_config"];
        let mode = dc["selector_softcap_mode"].as_str().unwrap_or("");
        let cap = dc["final_logit_softcapping"].as_f64().unwrap_or(f64::NAN) as f32;
        if mode != self.softcap_mode || cap != self.softcap {
            return Err(format!(
                "inkling dflash2: draft HFQ softcap {mode:?}/{cap} differs from the manifest's {:?}/{}",
                self.softcap_mode, self.softcap
            ));
        }
        let ok = cfg.block_size == self.block
            && cfg.mask_token_id == self.mask_token_id
            && cfg.target_layer_ids == self.taps
            && cfg.selector_rank == Some(self.rank)
            && cfg.selector_top_k == Some(self.top_k)
            && cfg.vocab_size == self.padded_vocab
            && cfg.hidden == HIDDEN
            && cfg.n_layers == N_LAYER
            && cfg.all_layers_sliding
            && cfg.declared_window == Some(self.sliding_window)
            && cfg.feature_width() == TAP_ROW;
        if !ok {
            return Err(format!(
                "inkling dflash2: draft HFQ config differs from the manifest: block {} mask {} taps {:?} rank {:?} top_k {:?} vocab {} hidden {} layers {} all_sliding {} window {:?} feature {}",
                cfg.block_size,
                cfg.mask_token_id,
                cfg.target_layer_ids,
                cfg.selector_rank,
                cfg.selector_top_k,
                cfg.vocab_size,
                cfg.hidden,
                cfg.n_layers,
                cfg.all_layers_sliding,
                cfg.declared_window,
                cfg.feature_width()
            ));
        }
        Ok(())
    }

    /// Everything the manifest binds, checked on the host before any device
    /// allocation: the trunk's shared tensors ([`Self::check_trunk`]), the
    /// converted draft's metadata ([`Self::check_draft`]) and the selector mode
    /// ([`Self::scoring`]). Returns the draft's config and the scoring mode.
    pub fn bind_check(
        &self,
        trunk_identity: &InklingDsparkTargetIdentity,
        draft: &HfqFile,
    ) -> Result<(DflashConfig, SelectorScoring), String> {
        self.check_trunk(trunk_identity)?;
        let config = DflashConfig::from_hfq(draft)
            .ok_or("inkling dflash2: draft HFQ has no `dflash` metadata")?;
        self.check_draft(&config, draft)?;
        let scoring = self.scoring()?;
        Ok((config, scoring))
    }
}

/// How a window's seven proposals are drawn.
#[derive(Debug, Clone, Copy)]
pub enum Draw<'a> {
    /// First-maximum chain; `q` is the point mass of each token.
    Greedy,
    /// Inverse-CDF draws from `softmax(capped / temperature)` over each row's
    /// candidates with one uniform in `[0, 1)` per row.
    Sampled {
        temperature: f32,
        uniforms: &'a [f32],
    },
}

/// Oracle-only deliberate faults (negative controls). Product paths use
/// [`Control::None`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    None,
    /// Rank the candidates over the padded 201024 rows, with adversarial
    /// logits planted in the padding ids (a real padded row set is the same
    /// failure when those rows carry weight).
    PaddedVocab,
    /// Cap the unary logits as well, then cap again after the correction.
    DoubleSoftcap,
}

/// Stage outputs of one window for the oracle (`propose_traced`).
#[derive(Debug, Clone, Default)]
pub struct Dflash2Stages {
    /// `[BLOCK, HIDDEN]` block input rows (seed row 0, mask rows 1..8).
    pub noise_embedding: Vec<f32>,
    /// Per layer, the draft K / V context rings as stored: `[window, 8 * 128]`,
    /// row `r` at slot `r % window` (K normalized and rotated).
    pub ctx_k: Vec<Vec<f32>>,
    pub ctx_v: Vec<Vec<f32>>,
    /// `[BLOCK, HIDDEN]` final-norm block rows (row 0 is the seed row).
    pub hidden: Vec<f32>,
    /// `[K_MAX, logit_vocab]` raw unary logits the selector ranked.
    pub logits: Vec<f32>,
    pub logit_vocab: usize,
    /// Selector readbacks: projection, top-16 ids, raw unaries, scores.
    pub selector: SelectorTrace,
}

/// Wall-clock phases of one window with a device sync between them (diagnostic
/// breakdown; the syncs make the sum slightly larger than an unsynced window).
#[derive(Debug, Clone, Copy, Default)]
pub struct Dflash2Phases {
    pub embed_us: f64,
    pub forward_us: f64,
    pub head_us: f64,
    pub selector_us: f64,
}

/// Producer options.
#[derive(Debug, Clone, Copy)]
pub struct Dflash2Options {
    /// Exclusive bound on the positions a drafted block may occupy (the
    /// target's context capacity).
    pub position_capacity: usize,
    /// Sliding window / ring modulus. `None`: the checkpoint's declared 2048.
    /// Any other value is a test of the wrap logic, not a servable draft.
    pub window: Option<usize>,
}

/// The mask rows (one through the trunk's embedding path, replicated
/// `K_MAX` times) and the unary-logit buffer.
fn alloc_head_tensors(
    gpu: &mut Gpu,
    head: &mut PackedTargetHead,
    mask_token_id: u32,
) -> Result<(GpuTensor, GpuTensor), String> {
    let one = gpu
        .alloc_tensor(&[HIDDEN], DType::F32)
        .map_err(hip("alloc mask row"))?;
    if let Err(e) = head.anchor_embedding(gpu, mask_token_id, &one) {
        let _ = gpu.free_tensor(one);
        return Err(e);
    }
    let built = (|| -> Result<(GpuTensor, GpuTensor), String> {
        let mask_rows = gpu
            .alloc_tensor(&[K_MAX * HIDDEN], DType::F32)
            .map_err(hip("alloc mask rows"))?;
        for r in 0..K_MAX {
            gpu.memcpy_dtod_at_ordered_async(
                &mask_rows.buf,
                r * HIDDEN * 4,
                &one.buf,
                0,
                HIDDEN * 4,
            )
            .map_err(hip("replicate mask row"))?;
        }
        gpu.hip
            .device_synchronize()
            .map_err(hip("sync mask rows"))?;
        let logits = gpu
            .alloc_tensor(&[K_MAX * VOCAB], DType::F32)
            .map_err(hip("alloc logits"))?;
        Ok((mask_rows, logits))
    })();
    let _ = gpu.free_tensor(one);
    built
}

pub struct InklingDflash2SharedWeights {
    manifest: InklingDflash2Manifest,
    config: DflashConfig,
    weights: DflashWeights,
    window: usize,
    position_capacity: usize,
}

pub struct InklingDflash2State {
    shared: Arc<InklingDflash2SharedWeights>,
    scratch: DflashScratch,
    head: PackedTargetHead,
    /// `[K_MAX, HIDDEN]` mask rows (identical), copied under the seed row.
    mask_rows: GpuTensor,
    /// `[K_MAX, VOCAB]` unary logits over the valid ids.
    logits: GpuTensor,
    /// `[K_MAX, PADDED_VOCAB]`, allocated by the padded-vocab control only.
    logits_padded: Option<GpuTensor>,
    committed: usize,
    /// `0, 1, 2, …` grown on demand: the K positions of a window are a prefix.
    pos_host: Vec<i32>,
}

impl Deref for InklingDflash2State {
    type Target = InklingDflash2SharedWeights;

    fn deref(&self) -> &Self::Target {
        &self.shared
    }
}

pub struct InklingDflash2Producer {
    state: InklingDflash2State,
}

impl Deref for InklingDflash2Producer {
    type Target = InklingDflash2State;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

impl std::ops::DerefMut for InklingDflash2Producer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.state
    }
}

impl InklingDflash2Producer {
    /// Bind the DFlash 2 draft `draft` (a `dflash_convert` HFQ) to the packed
    /// trunk `trunk`, whose identity is `trunk_identity`
    /// ([`InklingDsparkTargetIdentity::from_trunk`] of the same trunk file).
    ///
    /// # Safety
    /// The producer borrows the trunk's unembed, `embed_norm` and host
    /// embedding: free it and all lane forks before the trunk and keep it unmoved.
    pub unsafe fn bind(
        gpu: &mut Gpu,
        manifest: &InklingDflash2Manifest,
        draft: &HfqFile,
        trunk_identity: &InklingDsparkTargetIdentity,
        trunk: &Inkling2GpuWeights,
        opts: Dflash2Options,
    ) -> Result<Self, String> {
        let (config, scoring) = manifest.bind_check(trunk_identity, draft)?;
        let window = opts.window.unwrap_or(DECLARED_WINDOW);
        if window < BLOCK {
            return Err(format!("inkling dflash2: window {window} < block {BLOCK}"));
        }
        let mut weights = DflashWeights::load(gpu, draft, &config).map_err(hip("load draft"))?;
        if !weights.has_candidate_selector() {
            weights.free_gpu(gpu);
            return Err("inkling dflash2: draft HFQ has no candidate selector tensors".into());
        }
        weights.selector_scoring = scoring;
        weights.selector_valid_vocab = Some(manifest.valid_vocab);
        let scratch = DflashScratch::new_windowed(
            gpu,
            &config,
            BLOCK,
            window,
            window,
            opts.position_capacity,
            weights.has_mq,
        )
        .map_err(hip("draft scratch"));
        let scratch = match scratch {
            Ok(s) => s,
            Err(e) => {
                weights.free_gpu(gpu);
                return Err(e);
            }
        };
        let mut head = match PackedTargetHead::bind(gpu, trunk) {
            Ok(h) => h,
            Err(e) => {
                scratch.free_gpu(gpu);
                weights.free_gpu(gpu);
                return Err(e);
            }
        };
        let (mask_rows, logits) = match alloc_head_tensors(gpu, &mut head, manifest.mask_token_id) {
            Ok(t) => t,
            Err(e) => {
                Box::new(head).free(gpu);
                scratch.free_gpu(gpu);
                weights.free_gpu(gpu);
                return Err(e);
            }
        };
        Ok(Self {
            state: InklingDflash2State {
                shared: Arc::new(InklingDflash2SharedWeights {
                    manifest: manifest.clone(),
                    config,
                    weights,
                    window,
                    position_capacity: opts.position_capacity,
                }),
                scratch,
                head,
                mask_rows,
                logits,
                logits_padded: None,
                committed: 0,
                pos_host: Vec::new(),
            },
        })
    }
}

impl InklingDflash2State {
    /// Committed rows ingested; the next seed sits at this position.
    pub fn committed_len(&self) -> usize {
        self.committed
    }

    /// Ring modulus and attention window.
    pub fn window(&self) -> usize {
        self.window
    }

    pub fn manifest(&self) -> &InklingDflash2Manifest {
        &self.manifest
    }

    pub fn config(&self) -> &DflashConfig {
        &self.config
    }

    /// Forget every committed row.
    pub fn reset(&mut self) {
        self.committed = 0;
        self.scratch.thlog.reset();
    }

    /// Append the committed rows `[start, start + rows)`: `taps` holds
    /// `rows × TAP_ROW` F32 (position-major, tap order 5, 23, 41, 48),
    /// device-resident. Only the last `window` rows of a long chunk can ever
    /// be read, so only those are copied into the feature ring; their
    /// projection into the per-layer K/V rings is the next window's
    /// delta fill (`draft_forward_based`).
    pub fn ingest_committed(
        &mut self,
        gpu: &mut Gpu,
        taps: &GpuTensor,
        start: usize,
        rows: usize,
    ) -> Result<(), String> {
        if start != self.committed {
            return Err(format!(
                "inkling dflash2: ingest starts at {start}, committed length is {} (context must be contiguous)",
                self.committed
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        if taps.buf.size() < rows * TAP_ROW * 4 {
            return Err(format!(
                "inkling dflash2: taps buffer holds {} bytes, {rows} rows need {}",
                taps.buf.size(),
                rows * TAP_ROW * 4
            ));
        }
        let end = start + rows;
        if end > self.position_capacity {
            return Err(format!(
                "inkling dflash2: ingest to {end} passes the position capacity {}",
                self.position_capacity
            ));
        }
        let copy_from = start.max(end.saturating_sub(self.window));
        for (row0, slot0, len) in ring_segments(copy_from, end, self.window) {
            gpu.memcpy_dtod_at_ordered_async(
                &self.scratch.target_hidden.buf,
                slot0 * TAP_ROW * 4,
                &taps.buf,
                (row0 - start) * TAP_ROW * 4,
                len * TAP_ROW * 4,
            )
            .map_err(hip("ingest taps into the feature ring"))?;
        }
        self.committed = end;
        Ok(())
    }

    /// Drop committed rows `[len, committed)`. Exact only while no row of the
    /// dropped span has overwritten a ring slot another live row still needs:
    /// `committed <= window`. A longer context needs its raw taps re-ingested
    /// (a carrier keeps the last `window + BLOCK` taps for that), so it is
    /// refused here rather than answered with stale K/V.
    pub fn truncate_committed(&mut self, len: usize) -> Result<(), String> {
        if len > self.committed {
            return Err(format!(
                "inkling dflash2: truncate to {len} past the committed length {}",
                self.committed
            ));
        }
        if len == self.committed {
            return Ok(());
        }
        if self.committed > self.window {
            return Err(format!(
                "inkling dflash2: cannot truncate a wrapped ring ({} committed rows, window {}); re-ingest the tail taps",
                self.committed, self.window
            ));
        }
        self.committed = len;
        self.scratch.thlog.set_resume_checkpoint(len);
        Ok(())
    }

    /// Timing-only: set the committed length to `len` without any state
    /// repair. The next window projects no new rows if `len` is not above the
    /// K/V watermark, so a bench can repeat a window at a fixed `P`. The ring
    /// contents are stale afterwards; never used by a product path.
    pub fn rewind_for_timing(&mut self, len: usize) {
        self.committed = len;
        self.scratch.thlog.set_resume_checkpoint(len);
    }

    /// One window's proposals for `seed` at `position == committed_len()`.
    pub fn propose(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        draw: Draw<'_>,
    ) -> Result<ProposalBlock, String> {
        self.propose_inner(gpu, seed, position, draw, Control::None, None, None)
    }

    /// [`Self::propose`] that also records every stage for the oracle (with
    /// device syncs and full downloads: not a timing path).
    pub fn propose_traced(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        draw: Draw<'_>,
        control: Control,
        stages: &mut Dflash2Stages,
    ) -> Result<ProposalBlock, String> {
        self.propose_inner(gpu, seed, position, draw, control, Some(stages), None)
    }

    /// [`Self::propose`] with a device sync between the four phases.
    pub fn propose_phased(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        draw: Draw<'_>,
        phases: &mut Dflash2Phases,
    ) -> Result<ProposalBlock, String> {
        self.propose_inner(gpu, seed, position, draw, Control::None, None, Some(phases))
    }

    #[allow(clippy::too_many_arguments)]
    fn propose_inner(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        draw: Draw<'_>,
        control: Control,
        mut stages: Option<&mut Dflash2Stages>,
        mut phases: Option<&mut Dflash2Phases>,
    ) -> Result<ProposalBlock, String> {
        self.check_window(seed, position)?;
        let (temperature, uniforms) = Self::draw_parts(draw)?;
        self.run_tower(
            gpu,
            seed,
            position,
            stages.as_deref_mut(),
            phases.as_deref_mut(),
        )?;
        let hidden_rows = self.scratch.x.sub_offset(HIDDEN, K_MAX * HIDDEN);
        self.score_rows(
            gpu,
            &hidden_rows,
            seed,
            temperature,
            uniforms,
            control,
            stages,
            phases,
        )
    }

    /// The window's preconditions: committed context present, `position` is its
    /// end, the block fits, the seed is a valid id.
    fn check_window(&self, seed: u32, position: usize) -> Result<(), String> {
        if self.committed == 0 {
            return Err(
                "inkling dflash2: no committed context (the first window needs the prompt's taps)"
                    .into(),
            );
        }
        if position != self.committed {
            return Err(format!(
                "inkling dflash2: block at position {position} but the committed context ends at {} \
                 (the block must start right after the last committed row)",
                self.committed
            ));
        }
        if position + BLOCK > self.position_capacity {
            return Err(format!(
                "inkling dflash2: block [{position}, {}) crosses the position capacity {} (run AR)",
                position + BLOCK,
                self.position_capacity
            ));
        }
        if seed as usize >= self.manifest.valid_vocab {
            return Err(format!(
                "inkling dflash2: seed {seed} outside the {} valid ids",
                self.manifest.valid_vocab
            ));
        }
        Ok(())
    }

    /// Sections 1 and 2 of a window: the noise block (seed row, mask rows) and
    /// the tower over the committed context. The block's final-norm hidden is
    /// left in `scratch.x` rows `0..BLOCK`.
    fn run_tower(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        mut stages: Option<&mut Dflash2Stages>,
        mut phases: Option<&mut Dflash2Phases>,
    ) -> Result<(), String> {
        let tracing = stages.is_some();
        let phased = phases.is_some();
        let mark = |gpu: &mut Gpu| -> Result<std::time::Instant, String> {
            gpu.hip.device_synchronize().map_err(hip("phase sync"))?;
            Ok(std::time::Instant::now())
        };

        // ── 1. Noise block: the seed row and seven mask rows, through the
        // trunk's embedding + embed_norm, BF16-rounded.
        let t0 = if phased { Some(mark(gpu)?) } else { None };
        self.head
            .anchor_embedding(gpu, seed, &self.scratch.x)
            .map_err(|e| format!("seed embedding: {e}"))?;
        gpu.memcpy_dtod_at_ordered_async(
            &self.scratch.x.buf,
            HIDDEN * 4,
            &self.mask_rows.buf,
            0,
            K_MAX * HIDDEN * 4,
        )
        .map_err(hip("mask rows"))?;
        if let (Some(st), true) = (stages.as_deref_mut(), tracing) {
            gpu.hip.device_synchronize().map_err(hip("sync"))?;
            st.noise_embedding =
                gpu.download_f32(&self.scratch.x).map_err(hip("noise"))?[..BLOCK * HIDDEN].to_vec();
        }
        if let (Some(p), Some(t)) = (phases.as_deref_mut(), t0) {
            p.embed_us = mark(gpu)?.duration_since(t).as_secs_f64() * 1e6;
        }

        // ── 2. Tower: delta-project the new context rows, then the block.
        let need = position + BLOCK;
        if self.pos_host.len() < need {
            let from = self.pos_host.len() as i32;
            self.pos_host.extend(from..need as i32);
        }
        let positions_q = &self.pos_host[position..position + BLOCK];
        let positions_k = &self.pos_host[..need];
        let t1 = if phased { Some(mark(gpu)?) } else { None };
        draft_forward_based(
            gpu,
            &self.shared.weights,
            &self.shared.config,
            None,
            None,
            0,
            positions_q,
            positions_k,
            BLOCK,
            position,
            &mut self.scratch,
            false,
        )
        .map_err(hip("draft forward"))?;
        if let (Some(st), true) = (stages.as_deref_mut(), tracing) {
            gpu.hip.device_synchronize().map_err(hip("sync"))?;
            st.hidden = gpu.download_f32(&self.scratch.x).map_err(hip("hidden"))?[..BLOCK * HIDDEN]
                .to_vec();
            st.ctx_k.clear();
            st.ctx_v.clear();
            for l in 0..N_LAYER {
                st.ctx_k.push(
                    gpu.download_f32(&self.scratch.k_ctx_cached[l])
                        .map_err(hip("ctx k"))?,
                );
                st.ctx_v.push(
                    gpu.download_f32(&self.scratch.v_ctx_cached[l])
                        .map_err(hip("ctx v"))?,
                );
            }
        }
        if let (Some(p), Some(t)) = (phases.as_deref_mut(), t1) {
            p.forward_us = mark(gpu)?.duration_since(t).as_secs_f64() * 1e6;
        }

        Ok(())
    }

    /// Tier-A oracle entry: the head, top-16, correction, cap and draw from
    /// block rows `1..8` handed in (`hidden_rows`: `K_MAX × HIDDEN` F32, e.g.
    /// the reference's), skipping the tower.
    pub fn propose_from_hidden(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        hidden_rows: &[f32],
        draw: Draw<'_>,
        control: Control,
        stages: &mut Dflash2Stages,
    ) -> Result<ProposalBlock, String> {
        if hidden_rows.len() != K_MAX * HIDDEN {
            return Err(format!(
                "inkling dflash2: {} hidden floats, a block's fill rows are {}",
                hidden_rows.len(),
                K_MAX * HIDDEN
            ));
        }
        let bytes: Vec<u8> = hidden_rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dst = self.scratch.x.sub_offset(HIDDEN, K_MAX * HIDDEN);
        gpu.memcpy_htod_auto(&dst.buf, &bytes)
            .map_err(hip("upload hidden rows"))?;
        let (temperature, uniforms) = Self::draw_parts(draw)?;
        self.score_rows(
            gpu,
            &dst,
            seed,
            temperature,
            uniforms,
            control,
            Some(stages),
            None,
        )
    }

    fn draw_parts<'a>(draw: Draw<'a>) -> Result<(f32, Option<&'a [f32]>), String> {
        match draw {
            Draw::Greedy => Ok((0.0f32, None)),
            Draw::Sampled {
                temperature,
                uniforms,
            } => {
                if !(temperature > 0.0 && temperature.is_finite()) || uniforms.len() < K_MAX {
                    return Err("inkling dflash2: a sampled window needs a positive temperature and one uniform per row".into());
                }
                Ok((temperature, Some(uniforms)))
            }
        }
    }

    /// Sections 3 and 4 of a window: the unary logits of the block's fill rows
    /// `1..8` (`hidden_rows`, `K_MAX × HIDDEN` on the device), then top-16,
    /// correction, cap and draw.
    #[allow(clippy::too_many_arguments)]
    fn score_rows(
        &mut self,
        gpu: &mut Gpu,
        hidden_rows: &GpuTensor,
        seed: u32,
        temperature: f32,
        uniforms: Option<&[f32]>,
        control: Control,
        mut stages: Option<&mut Dflash2Stages>,
        mut phases: Option<&mut Dflash2Phases>,
    ) -> Result<ProposalBlock, String> {
        let tracing = stages.is_some();
        let phased = phases.is_some();
        let mark = |gpu: &mut Gpu| -> Result<std::time::Instant, String> {
            gpu.hip.device_synchronize().map_err(hip("phase sync"))?;
            Ok(std::time::Instant::now())
        };
        // ── 3. Unary logits: the trunk's pre-softcap head over rows 1..8.
        let t2 = if phased { Some(mark(gpu)?) } else { None };
        let padded = control == Control::PaddedVocab;
        let logit_vocab;
        if padded {
            if self.logits_padded.is_none() {
                self.logits_padded = Some(
                    gpu.alloc_tensor(&[K_MAX * PADDED_VOCAB], DType::F32)
                        .map_err(hip("alloc padded logits"))?,
                );
            }
            let lp = self.logits_padded.as_ref().unwrap();
            self.head.unembed_padded(gpu, &hidden_rows, K_MAX, lp)?;
            gpu.hip.device_synchronize().map_err(hip("sync"))?;
            // Plant adversarial padding logits above each row's best valid id.
            let mut host = gpu.download_f32(lp).map_err(hip("padded logits"))?;
            for r in 0..K_MAX {
                let row = &mut host[r * PADDED_VOCAB..(r + 1) * PADDED_VOCAB];
                let best = row[..VOCAB]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                for j in 0..4 {
                    row[VOCAB + 5 * r + j] = best + 4.0 + j as f32;
                }
            }
            let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
            gpu.memcpy_htod_auto(&lp.buf, &bytes)
                .map_err(hip("plant padded logits"))?;
            logit_vocab = PADDED_VOCAB;
        } else {
            self.head
                .unembed(gpu, &hidden_rows, K_MAX, &self.logits)
                .map_err(|e| format!("unembed: {e}"))?;
            logit_vocab = VOCAB;
            if control == Control::DoubleSoftcap {
                gpu.hip.device_synchronize().map_err(hip("sync"))?;
                let mut host = gpu.download_f32(&self.logits).map_err(hip("logits"))?;
                let cap = self.manifest.softcap;
                for v in host.iter_mut() {
                    *v = cap * (*v / cap).tanh();
                }
                let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.memcpy_htod_auto(&self.logits.buf, &bytes)
                    .map_err(hip("cap unary logits"))?;
            }
        }
        if let (Some(st), true) = (stages.as_deref_mut(), tracing) {
            gpu.hip.device_synchronize().map_err(hip("sync"))?;
            let t = if padded {
                self.logits_padded.as_ref().unwrap()
            } else {
                &self.logits
            };
            st.logits = gpu.download_f32(t).map_err(hip("logits"))?;
            st.logit_vocab = logit_vocab;
        }
        if let (Some(p), Some(t)) = (phases.as_deref_mut(), t2) {
            p.head_us = mark(gpu)?.duration_since(t).as_secs_f64() * 1e6;
        }

        // ── 4. Top-16, correction, cap, draw.
        let t3 = if phased { Some(mark(gpu)?) } else { None };
        let mut trace = SelectorTrace::default();
        let logits_t = if padded {
            self.logits_padded.as_ref().unwrap()
        } else {
            &self.logits
        };
        let proposal = propose_candidates_selector_traced_with_vocab(
            gpu,
            &self.weights,
            &self.scratch,
            &hidden_rows,
            SelectorLogits::Dense(logits_t),
            K_MAX,
            seed,
            temperature,
            uniforms,
            logit_vocab,
            None,
            &mut |_| Ok(()),
            tracing.then_some(&mut trace),
        )
        .map_err(hip("selector"))?;
        if let Some(st) = stages {
            st.selector = trace;
        }
        if let (Some(p), Some(t)) = (phases.as_deref_mut(), t3) {
            p.selector_us = mark(gpu)?.duration_since(t).as_secs_f64() * 1e6;
        }
        ProposalBlock::from_selector(&proposal)
    }

    /// The product tower entry: the window's noise block and tower for `seed`
    /// at `position == committed_len()`, the block's final-norm hidden
    /// `[BLOCK, HIDDEN]` written to `x_head` for [`Self::score_chain`]. The
    /// scoring half is a separate call so a driver can time the two.
    pub fn draft_block(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        x_head: &GpuTensor,
    ) -> Result<(), String> {
        if x_head.buf.size() < BLOCK * HIDDEN * 4 {
            return Err(format!(
                "inkling dflash2: block hidden buffer holds {} bytes, a block is {}",
                x_head.buf.size(),
                BLOCK * HIDDEN * 4
            ));
        }
        self.check_window(seed, position)?;
        self.run_tower(gpu, seed, position, None, None)?;
        gpu.memcpy_dtod_at_ordered_async(&x_head.buf, 0, &self.scratch.x.buf, 0, BLOCK * HIDDEN * 4)
            .map_err(hip("block hidden"))
    }

    /// The selector chain of one window over the block hidden `x_head`
    /// ([`Self::draft_block`]): the unary logits of fill rows `1..8` through the
    /// trunk's head, the top-16 candidates and projection of each, then per step
    /// `i` in `0..k` the candidates' capped scores given `pred` (the seed for
    /// step 0, the previous step's chosen token after) and
    /// `choose(i, candidate ids, scores) -> token`. The producer's own scorer
    /// ([`DflashWeights::score_selector_row`]) does the arithmetic; only the
    /// choice is the caller's. Returns the `k` chosen tokens.
    pub fn score_chain(
        &mut self,
        gpu: &mut Gpu,
        x_head: &GpuTensor,
        seed: u32,
        k: usize,
        choose: &mut dyn FnMut(usize, &[u32], &[f32]) -> Result<u32, String>,
    ) -> Result<Vec<u32>, String> {
        if k == 0 || k > K_MAX {
            return Err(format!("inkling dflash2: k {k} outside 1..={K_MAX}"));
        }
        if x_head.buf.size() < BLOCK * HIDDEN * 4 {
            return Err("inkling dflash2: block hidden buffer shorter than a block".into());
        }
        let hidden_rows = x_head.sub_offset(HIDDEN, K_MAX * HIDDEN);
        self.head
            .unembed(gpu, &hidden_rows, K_MAX, &self.logits)
            .map_err(|e| format!("unembed: {e}"))?;
        let readback = selector_readback_device(
            gpu,
            &self.weights,
            &self.scratch,
            &hidden_rows,
            &self.logits,
            K_MAX,
        )
        .map_err(hip("selector"))?;
        let weights = &self.weights;
        walk_chain(
            k,
            seed,
            |step, pred| {
                let scores = weights
                    .score_selector_row(&readback, step, pred)
                    .map_err(hip("selector row"))?;
                let width = readback.k;
                Ok((
                    readback.ids[step * width..(step + 1) * width].to_vec(),
                    scores,
                ))
            },
            choose,
        )
    }
}

impl InklingDflash2Producer {
    fn fork_lane(&self, gpu: &mut Gpu) -> Result<Self, String> {
        Ok(Self {
            state: InklingDflash2State::fork(gpu, &self.state)?,
        })
    }

    /// Release the producer's device state (not the trunk's).
    pub fn free(self, gpu: &mut Gpu) {
        self.state.free(gpu);
    }
}

impl InklingDflash2State {
    fn fork(gpu: &mut Gpu, source: &Self) -> Result<Self, String> {
        let scratch = DflashScratch::new_windowed(
            gpu,
            &source.config,
            BLOCK,
            source.window,
            source.window,
            source.position_capacity,
            source.weights.has_mq,
        )
        .map_err(hip("fork scratch"))?;
        let head = match source.head.fork(gpu) {
            Ok(head) => head,
            Err(e) => {
                scratch.free_gpu(gpu);
                return Err(e);
            }
        };
        let mask_rows = match gpu.alloc_tensor(&[K_MAX * HIDDEN], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                Box::new(head).free(gpu);
                scratch.free_gpu(gpu);
                return Err(hip("fork mask rows")(e));
            }
        };
        if let Err(e) = gpu.memcpy_dtod_at_ordered_async(
            &mask_rows.buf,
            0,
            &source.mask_rows.buf,
            0,
            K_MAX * HIDDEN * 4,
        ) {
            let _ = gpu.free_tensor(mask_rows);
            Box::new(head).free(gpu);
            scratch.free_gpu(gpu);
            return Err(hip("fork mask rows")(e));
        }
        let logits = match gpu.alloc_tensor(&[K_MAX * VOCAB], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                let _ = gpu.free_tensor(mask_rows);
                Box::new(head).free(gpu);
                scratch.free_gpu(gpu);
                return Err(hip("fork logits")(e));
            }
        };
        let logits_padded = if source.logits_padded.is_some() {
            match gpu.alloc_tensor(&[K_MAX * PADDED_VOCAB], DType::F32) {
                Ok(t) => Some(t),
                Err(e) => {
                    let _ = gpu.free_tensor(mask_rows);
                    let _ = gpu.free_tensor(logits);
                    Box::new(head).free(gpu);
                    scratch.free_gpu(gpu);
                    return Err(hip("fork padded logits")(e));
                }
            }
        } else {
            None
        };
        Ok(Self {
            shared: Arc::clone(&source.shared),
            scratch,
            head,
            mask_rows,
            logits,
            logits_padded,
            committed: 0,
            pos_host: Vec::new(),
        })
    }

    fn free(self, gpu: &mut Gpu) {
        let Self {
            shared,
            scratch,
            head,
            mask_rows,
            logits,
            logits_padded,
            ..
        } = self;
        for t in [mask_rows, logits].into_iter().chain(logits_padded) {
            let _ = gpu.free_tensor(t);
        }
        Box::new(head).free(gpu);
        scratch.free_gpu(gpu);
        if let Ok(shared) = Arc::try_unwrap(shared) {
            shared.weights.free_gpu(gpu);
        }
    }
}

/// F32 values per committed row (4 taps × 2304).
pub const FEATURE_ROW: usize = N_TAP * HIDDEN;

/// Index of the first maximum of `scores` in candidate order: the rule the
/// producer's greedy walk applies (`s > best`, so a NaN never wins and ties
/// keep the earlier candidate).
fn first_max(scores: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &s) in scores.iter().enumerate().skip(1) {
        if s > scores[best] {
            best = i;
        }
    }
    best
}

/// The chain over `k` steps: step `i` asks `candidates(i, pred)` for the
/// step's candidate ids and capped scores (`pred` is the seed at step 0, the
/// token the previous step chose after) and `choose(i, ids, scores)` for the
/// token. The one place the predecessor is threaded.
fn walk_chain(
    k: usize,
    seed: u32,
    mut candidates: impl FnMut(usize, u32) -> Result<(Vec<u32>, Vec<f32>), String>,
    choose: &mut dyn FnMut(usize, &[u32], &[f32]) -> Result<u32, String>,
) -> Result<Vec<u32>, String> {
    let mut tokens = Vec::with_capacity(k);
    let mut pred = seed;
    for step in 0..k {
        let (ids, scores) = candidates(step, pred)?;
        if ids.is_empty() || ids.len() != scores.len() {
            return Err(format!(
                "inkling dflash2: step {step} has {} candidates and {} scores",
                ids.len(),
                scores.len()
            ));
        }
        let token = choose(step, &ids, &scores)?;
        tokens.push(token);
        pred = token;
    }
    Ok(tokens)
}

/// One step's choice over a host row of the visible vocabulary. `pick = None`
/// (greedy): the first maximum of the capped scores, candidate order. With a
/// sampler, `row` is reset to `-inf`, the candidates' capped scores are
/// written at their ids and the sampler returns the token: the law it builds
/// from the row is the sparse `q` of the producer (zero outside the top-16;
/// request truncation and penalties only ever lower entries, so `-inf` stays
/// `-inf`).
pub fn choose_candidate(
    row: &mut [f32],
    pick: &mut Option<&mut DraftPick<'_>>,
    step: usize,
    ids: &[u32],
    scores: &[f32],
) -> Result<u32, String> {
    let Some(f) = pick.as_mut() else {
        return Ok(ids[first_max(scores)]);
    };
    row.fill(f32::NEG_INFINITY);
    for (&id, &score) in ids.iter().zip(scores) {
        let len = row.len();
        *row.get_mut(id as usize).ok_or_else(|| {
            format!("inkling dflash2: candidate {id} outside the {len}-id visible row")
        })? = score;
    }
    let token = f(step, row)?;
    if token as usize >= row.len() {
        return Err(format!(
            "inkling dflash2: sampler chose {token}, outside the {}-id visible row",
            row.len()
        ));
    }
    Ok(token)
}

/// The DFlash 2 draft as a committed-context body of the shared DSpark
/// driver ([`DsparkCommittedBody`]): the driver keeps the copy lane, the exact
/// verify, the commit, the terminal repair, the sampled rejection walk and the
/// AR step; this body owns the committed context and the proposal.
///
/// Proposal law. Step `i`'s candidates are the top-16 raw unaries of fill row
/// `i + 1`; their score is `30 · tanh((unary + edge(pred, candidate)) / 30)`,
/// `pred` the previous step's chosen token (the seed at step 0). A greedy
/// window takes each step's first maximum; a sampled window hands the host
/// row (the scores at the candidates' ids, `-inf` elsewhere) to the driver's
/// sampler, whose `q` is therefore zero outside the top-16.
pub struct InklingDflash2Body {
    producer: InklingDflash2Producer,
    schema: DsparkTapSchema,
    /// The visible-vocabulary row handed to a sampler (`VOCAB` entries).
    row: Vec<f32>,
}

impl InklingDflash2Body {
    pub fn new(producer: InklingDflash2Producer) -> Self {
        let schema = DsparkTapSchema {
            taps: producer.manifest().taps.clone(),
            dim: HIDDEN,
        };
        Self {
            producer,
            schema,
            row: vec![f32::NEG_INFINITY; VOCAB],
        }
    }

    pub fn producer(&self) -> &InklingDflash2Producer {
        &self.producer
    }
}

/// Bind the DFlash 2 draft `draft` and its manifest to the packed trunk and
/// build the committed body.
///
/// # Safety
/// As [`InklingDflash2Producer::bind`], the trunk must outlive the body and all
/// lane forks, and its weights must not move.
pub unsafe fn load_dflash2_body(
    gpu: &mut Gpu,
    manifest: &InklingDflash2Manifest,
    draft: &HfqFile,
    trunk_identity: &InklingDsparkTargetIdentity,
    trunk: &Inkling2GpuWeights,
    position_capacity: usize,
) -> Result<InklingDflash2Body, String> {
    let producer = InklingDflash2Producer::bind(
        gpu,
        manifest,
        draft,
        trunk_identity,
        trunk,
        Dflash2Options {
            position_capacity,
            window: None,
        },
    )?;
    Ok(InklingDflash2Body::new(producer))
}

impl DsparkCommittedBody for InklingDflash2Body {
    fn tap_schema(&self) -> &DsparkTapSchema {
        &self.schema
    }
    fn fork_lane(&self, gpu: &mut Gpu) -> Option<Result<Box<dyn DsparkCommittedBody>, String>> {
        Some(self.producer.fork_lane(gpu).map(|producer| {
            Box::new(Self {
                producer,
                schema: self.schema.clone(),
                row: vec![f32::NEG_INFINITY; VOCAB],
            }) as Box<dyn DsparkCommittedBody>
        }))
    }

    fn block_size(&self) -> usize {
        BLOCK
    }

    fn proposal_capacity(&self) -> usize {
        K_MAX
    }

    fn mechanism(&self) -> &'static str {
        "dflash2"
    }

    /// A learned DFlash 2 block takes the target's exact batched window.
    fn verify_learned_in_window(&self) -> bool {
        true
    }

    fn committed_len(&self) -> usize {
        self.producer.committed_len()
    }

    fn position_capacity(&self) -> usize {
        self.producer.position_capacity
    }

    fn ingest_committed(
        &mut self,
        gpu: &mut Gpu,
        taps: &GpuTensor,
        start: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.producer.ingest_committed(gpu, taps, start, rows)
    }

    fn truncate_committed(&mut self, _gpu: &mut Gpu, len: usize) -> Result<(), String> {
        self.producer.truncate_committed(len)
    }

    fn draft_block(
        &mut self,
        gpu: &mut Gpu,
        seed: u32,
        position: usize,
        x_head: &GpuTensor,
    ) -> Result<(), String> {
        self.producer.draft_block(gpu, seed, position, x_head)
    }

    fn score_block_with(
        &mut self,
        gpu: &mut Gpu,
        x_head: &GpuTensor,
        seed: u32,
        k: usize,
        mut pick: Option<&mut DraftPick<'_>>,
    ) -> Result<DraftResult, String> {
        let row = &mut self.row;
        let tokens =
            self.producer
                .score_chain(gpu, x_head, seed, k, &mut |step, ids, scores| {
                    choose_candidate(row, &mut pick, step, ids, scores)
                })?;
        Ok(DraftResult {
            tokens,
            logits: Vec::new(),
            confidence: Vec::new(),
        })
    }

    fn reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.producer.reset();
        Ok(())
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        self.producer.free(gpu);
    }
}

/// One GPU the DFlash 2 route was measured to win on: its arch, the spec → AR
/// retirement line (base, per-1k-context tokens per window) per KV codec,
/// fitted from that cell's measured window and AR clocks, and whether the
/// measured configuration ran the retained window tape.
struct Dflash2MeasuredGpu {
    arch: &'static str,
    f16_line: (f64, f64),
    q8_line: (f64, f64),
    window_tape: bool,
}

/// The GPUs where served DFlash 2 (with its retirement line, and the window
/// tape on gfx1201) beat owned plain decode on both KV codecs with a paired
/// lower-95% bound of at least 1.10 (64-prompt code / math / copy / agentic /
/// prose / multilingual mix; ratios 1.21-1.40, greedy output identical to
/// plain decode).
const DFLASH2_MEASURED: &[Dflash2MeasuredGpu] = &[
    Dflash2MeasuredGpu {
        arch: "gfx1201",
        f16_line: (2.988, 0.156),
        q8_line: (2.944, 0.228),
        window_tape: true,
    },
    Dflash2MeasuredGpu {
        arch: "gfx1100",
        f16_line: (3.002, 0.068),
        q8_line: (3.087, 0.069),
        window_tape: false,
    },
    Dflash2MeasuredGpu {
        arch: "gfx1151",
        f16_line: (2.675, 0.061),
        q8_line: (2.591, 0.080),
        window_tape: false,
    },
];

fn dflash2_measured(gpu_arch: &str) -> Option<&'static Dflash2MeasuredGpu> {
    DFLASH2_MEASURED.iter().find(|cell| cell.arch == gpu_arch)
}

/// Whether `speculation.dflash = auto` arms the DFlash 2 route on `gpu_arch`
/// (exact arch only, [`DFLASH2_MEASURED`]). Every other GPU keeps plain AR
/// under `auto`.
pub fn dflash2_auto_measured(gpu_arch: &str) -> bool {
    dflash2_measured(gpu_arch).is_some()
}

/// Whether the DFlash 2 route runs the retained verify-window tape when
/// `speculation.inkling_window_tape` is `auto`: where the tape was measured
/// (gfx1201; the eager window ran on gfx1100 and gfx1151).
pub fn dflash2_window_tape_auto(gpu_arch: &str) -> bool {
    dflash2_measured(gpu_arch).is_some_and(|cell| cell.window_tape)
}

/// The measured spec → AR retirement line of the DFlash 2 route for
/// `gpu_arch` × `codec`. `None` off the measured GPUs.
/// `HIPFIRE_SPEC_RETIRE` overrides it per run.
pub fn dflash2_retire_line(
    gpu_arch: &str,
    codec: crate::Inkling2KvCodec,
) -> Option<hipfire_runtime::spec_retire::BreakEven> {
    let cell = dflash2_measured(gpu_arch)?;
    let (base, per_1k_ctx) = match codec {
        crate::Inkling2KvCodec::F16 => cell.f16_line,
        crate::Inkling2KvCodec::Q8 => cell.q8_line,
        // No measured retirement line for the packed bring-up codecs.
        crate::Inkling2KvCodec::Q4
        | crate::Inkling2KvCodec::Fwht4Lloyd4
        | crate::Inkling2KvCodec::Fwht3Lloyd3
        | crate::Inkling2KvCodec::Fwht2Lloyd2 => return None,
    };
    Some(hipfire_runtime::spec_retire::BreakEven {
        base,
        per_1k_ctx,
        per_row: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest_text() -> String {
        std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/dflash2_identity_manifest.json"
        ))
        .expect("fixture manifest")
    }

    #[test]
    fn manifest_fields_match_the_producer_geometry() {
        let m = InklingDflash2Manifest::parse(&manifest_text()).expect("parse");
        m.check_geometry().expect("geometry");
        assert_eq!(m.valid_vocab, 200_058);
        assert_eq!(m.padded_vocab, 201_024);
        assert_eq!(m.mask_token_id, 200_056);
        assert_eq!(m.taps, vec![5, 23, 41, 48]);
        assert_eq!(
            m.scoring().unwrap(),
            SelectorScoring::SoftcapAfterCorrection { cap: 30.0 }
        );
        assert_eq!(FEATURE_ROW, TAP_ROW);
    }

    #[test]
    fn a_manifest_with_another_softcap_mode_is_refused() {
        let text = manifest_text().replace("\"after_correction\"", "\"before_correction\"");
        let m = InklingDflash2Manifest::parse(&text).expect("parse");
        assert!(m.scoring().is_err());
    }

    #[test]
    fn a_manifest_with_another_schema_is_refused() {
        let text = manifest_text().replace(MANIFEST_SCHEMA, "spec2-dflash2-identity/2");
        assert!(InklingDflash2Manifest::parse(&text).is_err());
    }

    #[test]
    fn auto_arms_exactly_the_measured_gpus_with_their_lines() {
        use crate::Inkling2KvCodec::{F16, Q8};
        for arch in ["gfx1201", "gfx1100", "gfx1151"] {
            assert!(dflash2_auto_measured(arch), "{arch}");
            for codec in [F16, Q8] {
                let line = dflash2_retire_line(arch, codec).expect("measured cell");
                assert!(line.base > 2.5 && line.base < 3.2, "{arch} {codec:?}");
                assert!(line.per_1k_ctx > 0.0 && line.per_row == 0.0);
            }
        }
        let r_q8 = dflash2_retire_line("gfx1201", Q8).unwrap();
        assert_eq!((r_q8.base, r_q8.per_1k_ctx), (2.944, 0.228));
        let h_f16 = dflash2_retire_line("gfx1151", F16).unwrap();
        assert_eq!((h_f16.base, h_f16.per_1k_ctx), (2.675, 0.061));
        // Exact arch strings only: a sibling or a target-id suffix is not measured.
        for arch in [
            "gfx1200",
            "gfx1101",
            "gfx1150",
            "gfx942",
            "gfx1201:xnack-",
            "",
        ] {
            assert!(!dflash2_auto_measured(arch), "{arch}");
            assert!(dflash2_retire_line(arch, F16).is_none(), "{arch}");
            assert!(dflash2_retire_line(arch, Q8).is_none(), "{arch}");
        }
        assert!(dflash2_window_tape_auto("gfx1201"));
        assert!(!dflash2_window_tape_auto("gfx1100"));
        assert!(!dflash2_window_tape_auto("gfx1151"));
    }

    // ── The chain adapter: pure host logic, no device. ──

    /// Candidates `ids` with one dominant score on `pred + 1`: the chain a
    /// test can predict from the predecessor alone.
    fn successor_candidates(ids: &[u32], pred: u32) -> (Vec<u32>, Vec<f32>) {
        let want = pred + 1;
        let scores = ids
            .iter()
            .map(|&id| if id == want { 5.0 } else { id as f32 * 0.01 })
            .collect();
        (ids.to_vec(), scores)
    }

    #[test]
    fn the_greedy_choice_is_the_first_maximum_in_candidate_order() {
        assert_eq!(first_max(&[1.0, 3.0, 3.0, 2.0]), 1);
        // NaN never wins and never displaces a finite maximum.
        assert_eq!(first_max(&[f32::NAN, 0.5, 0.5]), 0);
        assert_eq!(first_max(&[0.5, f32::NAN, 0.75]), 2);
        // Candidate order, not id order: the earlier candidate wins a tie
        // even though its id is the larger one.
        let mut row = vec![f32::NEG_INFINITY; 16];
        let token = choose_candidate(&mut row, &mut None, 0, &[9, 5, 7], &[1.0, 1.0, 0.0]).unwrap();
        assert_eq!(token, 9);
        // Greedy never touches the row.
        assert!(row.iter().all(|v| *v == f32::NEG_INFINITY));
    }

    #[test]
    fn the_chain_threads_the_previous_choice_as_the_next_predecessor() {
        let ids: Vec<u32> = (1..=16).collect();
        let mut preds = Vec::new();
        let mut row = vec![f32::NEG_INFINITY; 32];
        let tokens = walk_chain(
            7,
            0,
            |_, pred| {
                preds.push(pred);
                Ok(successor_candidates(&ids, pred))
            },
            &mut |step, ids, scores| choose_candidate(&mut row, &mut None, step, ids, scores),
        )
        .unwrap();
        // Step 0 sees the seed; every later step the token the step before chose.
        assert_eq!(preds, vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(tokens, vec![1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn a_sampler_gets_the_capped_scores_at_the_candidates_and_neg_infinity_elsewhere() {
        let ids: Vec<u32> = vec![30, 4, 17, 2, 9, 21, 12, 28, 6, 15, 1, 25, 19, 8, 11, 23];
        let mut row = vec![f32::NEG_INFINITY; 40];
        let mut seen: Vec<Vec<f32>> = Vec::new();
        let mut pick = |step: usize, r: &mut [f32]| -> Result<u32, String> {
            seen.push(r.to_vec());
            Ok(if step == 0 { 30 } else { 8 })
        };
        let mut pick_ref: Option<&mut DraftPick<'_>> = Some(&mut pick);
        let mut preds = Vec::new();
        let tokens = walk_chain(
            2,
            99,
            |step, pred| {
                preds.push(pred);
                // Different candidate sets and scores per step.
                let sub: Vec<u32> = ids.iter().map(|id| (id + step as u32) % 40).collect();
                let scores = (0..16)
                    .map(|j| 30.0 * ((j as f32 - 8.0 + step as f32) / 30.0).tanh())
                    .collect();
                Ok((sub, scores))
            },
            &mut |step, ids, scores| choose_candidate(&mut row, &mut pick_ref, step, ids, scores),
        )
        .unwrap();
        assert_eq!(tokens, vec![30, 8]);
        // The sampler's token is the next step's predecessor; the seed starts it.
        assert_eq!(preds, vec![99, 30]);
        assert_eq!(seen.len(), 2);
        for (step, r) in seen.iter().enumerate() {
            let finite: Vec<usize> = (0..r.len())
                .filter(|&i| r[i] != f32::NEG_INFINITY)
                .collect();
            let mut want: Vec<usize> = ids
                .iter()
                .map(|id| ((id + step as u32) % 40) as usize)
                .collect();
            want.sort_unstable();
            assert_eq!(
                finite, want,
                "step {step}: finite entries are the candidates"
            );
            for (j, id) in ids.iter().enumerate() {
                let at = ((id + step as u32) % 40) as usize;
                let expect = 30.0 * ((j as f32 - 8.0 + step as f32) / 30.0).tanh();
                assert_eq!(
                    r[at].to_bits(),
                    expect.to_bits(),
                    "step {step} candidate {j}"
                );
            }
        }
    }

    #[test]
    fn the_sampled_law_is_the_sparse_softmax_over_the_top_16_under_the_request_policy() {
        use hipfire_runtime::spec_sampling::{SampleSpec, SparseDist};
        let ids: Vec<u32> = (0..16).map(|j| 3 + 7 * j as u32).collect();
        let scores: Vec<f32> = (0..16)
            .map(|j| 30.0 * ((j as f32 - 5.0) / 9.0).tanh())
            .collect();
        let temperature = 0.7f32;
        let mut row = vec![f32::NEG_INFINITY; 200];
        let mut q = SparseDist::default();
        let mut pool = Vec::new();
        // The driver's pick: temperature, the legacy pool (20 candidates) and
        // no truncation, exactly `policy_dist` without penalties.
        let spec = SampleSpec::cpu_ar(temperature, 1.0, None, 0.0);
        let mut pick = |_step: usize, r: &mut [f32]| -> Result<u32, String> {
            q.build_from_logits(r, spec, &mut pool)?;
            Ok(q.sample(0.5))
        };
        let mut pick_ref: Option<&mut DraftPick<'_>> = Some(&mut pick);
        choose_candidate(&mut row, &mut pick_ref, 0, &ids, &scores).unwrap();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = scores
            .iter()
            .map(|s| ((s - max) / temperature).exp())
            .collect();
        let sum: f32 = exp.iter().sum();
        for (j, &id) in ids.iter().enumerate() {
            let got = q.prob(id);
            let want = exp[j] / sum;
            assert!((got - want).abs() < 1e-6, "candidate {j}: {got} vs {want}");
        }
        // Zero outside the top-16: every other entry of the support has no mass.
        for &(token, p) in q.entries() {
            if !ids.contains(&token) {
                assert_eq!(p, 0.0, "token {token} outside the candidates has mass");
            }
        }
        let mass: f32 = q.entries().iter().map(|&(_, p)| p).sum();
        assert!((mass - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_penalty_or_block_on_a_candidate_keeps_everything_else_neg_infinity() {
        use hipfire_runtime::sampler::{apply_logit_policy_cpu, SamplerConfig};
        let ids = [5u32, 9, 2];
        let scores = [4.0f32, 3.0, 2.0];
        let mut row = vec![f32::NEG_INFINITY; 16];
        let cfg = SamplerConfig {
            repeat_penalty: 1.3,
            repeat_window: 8,
            presence_penalty: 0.5,
            blocked_tokens: vec![9, 12],
            ..SamplerConfig::default()
        };
        // History holds a candidate (5) and a non-candidate (11).
        let history = [5u32, 11];
        let mut pick = |_step: usize, r: &mut [f32]| -> Result<u32, String> {
            apply_logit_policy_cpu(r, &history, &cfg);
            // Blocked candidate 9 is gone; non-candidates 11 and 12 stay -inf.
            assert_eq!(r[9], f32::NEG_INFINITY);
            assert_eq!(r[11], f32::NEG_INFINITY);
            assert_eq!(r[12], f32::NEG_INFINITY);
            assert!(r[5] < 4.0 && r[5].is_finite());
            Ok(2)
        };
        let mut pick_ref: Option<&mut DraftPick<'_>> = Some(&mut pick);
        assert_eq!(
            choose_candidate(&mut row, &mut pick_ref, 0, &ids, &scores).unwrap(),
            2
        );
    }

    #[test]
    fn a_sampler_token_outside_the_visible_row_is_refused() {
        let mut row = vec![f32::NEG_INFINITY; 16];
        let mut pick = |_: usize, _: &mut [f32]| -> Result<u32, String> { Ok(16) };
        let mut pick_ref: Option<&mut DraftPick<'_>> = Some(&mut pick);
        assert!(choose_candidate(&mut row, &mut pick_ref, 0, &[1, 2], &[0.5, 0.25]).is_err());
        // A candidate id outside the row is refused before the sampler runs.
        let mut called = false;
        let mut pick = |_: usize, _: &mut [f32]| -> Result<u32, String> {
            called = true;
            Ok(0)
        };
        let mut pick_ref: Option<&mut DraftPick<'_>> = Some(&mut pick);
        assert!(choose_candidate(&mut row, &mut pick_ref, 0, &[16], &[0.5]).is_err());
        drop(pick_ref);
        assert!(!called);
    }

    #[test]
    fn a_chain_step_with_no_candidates_or_mismatched_scores_is_an_error() {
        let mut choose = |_: usize, _: &[u32], _: &[f32]| -> Result<u32, String> { Ok(0) };
        assert!(walk_chain(1, 0, |_, _| Ok((vec![], vec![])), &mut choose).is_err());
        assert!(walk_chain(1, 0, |_, _| Ok((vec![1, 2], vec![0.5])), &mut choose).is_err());
    }
}
