// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Validated view of the Inkling-2 weights inside an HFQ file.
//!
//! Phase 1 stores physical weights once (24 layers) with per-expert tensors
//! for the routed MoE (128 experts × gate_up/down per layer). This module
//! indexes and validates that set by name/shape, then hands raw `quant_type`
//! + bytes to the forward/GPU upload layer. No numerics live here.

use hipfire_runtime::hfq::{HfqFile, HfqTensorInfo};
use std::collections::HashMap;

/// A source of decoded f32 tensors for the CPU forward. Implemented by the
/// quantized HFQ index and by the raw (unquantized) safetensors checkpoint.
pub trait WeightSource {
    fn f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String>;
}

/// A single raw HFQ tensor: metadata plus a copy of its encoded bytes.
#[derive(Clone)]
pub struct RawTensor {
    pub info: HfqTensorInfo,
    pub data: Vec<u8>,
}

/// Index of every Inkling-2 tensor in the trunk HFQ, keyed by verbatim HFQ name.
pub struct Inkling2Weights {
    pub tensors: HashMap<String, RawTensor>,
    /// Lazily decoded f32 weights (a 48-visit forward reuses each tensor many times).
    f32_cache: std::sync::Mutex<HashMap<String, (Vec<usize>, Vec<f32>)>>,
    /// `Some` iff the file carries the typed `qt44-padded-awq-v1` layout and
    /// [`certify_xts`] accepted it; `None` for the legacy (shipped RTN) layout.
    pub xts: Option<XtsCertificate>,
}

impl WeightSource for Inkling2Weights {
    fn f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        Inkling2Weights::f32(self, name)
    }
}

impl Inkling2Weights {
    /// Load and index all tensors, validating the expected physical-layer and
    /// per-expert structure against `cfg`.
    pub fn load(hfq: &HfqFile, cfg: &crate::config::Inkling2Config) -> Result<Self, String> {
        let mut tensors = HashMap::new();
        for info in hfq.tensor_infos() {
            let (i, data) = hfq
                .tensor_data_vec(&info.name)
                .ok_or_else(|| format!("inkling2: cannot read tensor {}", info.name))?;
            tensors.insert(
                info.name.clone(),
                RawTensor {
                    info: i.clone(),
                    data: data.to_vec(),
                },
            );
        }

        // Structural validation: every physical layer must carry its router,
        // norms and the full 128-expert set. Fail closed on a partial artifact.
        for il in 0..cfg.n_phys {
            let p = format!("model.llm.layers.{il}.");
            // Every layer has router, MLP norm and attention output norm;
            // SWA layers use `attn_norm`, full layers use three input norms.
            for suffix in ["mlp.gate.weight", "mlp_norm.weight"] {
                let name = format!("{p}{suffix}");
                if !tensors.contains_key(&name) {
                    return Err(format!("inkling2: missing {name}"));
                }
            }
            let attn_norm = if cfg.swa_layers[il] {
                "attn_norm.weight"
            } else {
                "q_input_norm.weight"
            };
            let name = format!("{p}{attn_norm}");
            if !tensors.contains_key(&name) {
                return Err(format!("inkling2: missing {name}"));
            }
            for e in 0..cfg.n_experts {
                for leaf in ["gate_up_proj.weight", "down_proj.weight"] {
                    let name = format!("{p}mlp.experts.{e}.{leaf}");
                    let t = tensors
                        .get(&name)
                        .ok_or_else(|| format!("inkling2: missing {name}"))?;
                    if t.info.shape.len() != 2 {
                        return Err(format!("inkling2: {name} not 2-D: {:?}", t.info.shape));
                    }
                }
            }
        }
        for name in ["model.llm.embed.weight", "model.llm.norm.weight"] {
            if !tensors.contains_key(name) {
                return Err(format!("inkling2: missing {name}"));
            }
        }

        // qt49 (`MQ3G256V2`) exists only as the routed-expert gate_up wire of the typed layout.
        if !cfg.mq4_layout.is_xts() {
            if !cfg.qt49.is_empty() {
                return Err(format!(
                    "inkling2: {} requires the {} = \"{}\" layout",
                    crate::config::QT49_UNITS_KEY,
                    crate::config::MQ4_LAYOUT_KEY,
                    crate::config::MQ4_LAYOUT_XTS
                ));
            }
            if let Some((name, _)) = tensors
                .iter()
                .find(|(_, t)| t.info.quant_type == QT_MQ3G256V2)
            {
                return Err(format!(
                    "inkling2: {name} is qt49; qt49 is admitted only for the routed-expert gate_up of the typed layout"
                ));
            }
        }
        // Typed layout: certify the XTS census, headers and sidecars on the
        // host before anything reaches the GPU. Legacy files skip this.
        // The rung rides in the file metadata; the cert enforces the rung's
        // embed rule (symmetric on `base`, affine allowed on `xt`).
        let xts = if cfg.mq4_layout.is_xts() {
            let tier: Option<String> =
                serde_json::from_str::<serde_json::Value>(&hfq.metadata_json)
                    .ok()
                    .and_then(|meta| {
                        meta.pointer("/hipfire_product_tier")
                            .and_then(|v| v.as_str())
                            .map(str::to_string)
                    });
            Some(certify_xts(
                &tensors,
                cfg,
                XtsTier::from_product_tier(tier.as_deref()),
            )?)
        } else {
            None
        };

        Ok(Self {
            tensors,
            f32_cache: std::sync::Mutex::new(HashMap::new()),
            xts,
        })
    }

    pub fn get(&self, name: &str) -> Option<&RawTensor> {
        self.tensors.get(name)
    }

    /// Decode a named weight to true (un-rotated) f32 values. Uses hipfire's
    /// public HFQ decoder, which inverse-FWHTs the MQ4G256/G256V2 formats so
    /// the result is the original weight matrix (row-major, `shape`).
    pub fn f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        if let Some(cached) = self.f32_cache.lock().unwrap().get(name) {
            return Ok(cached.clone());
        }
        let result = self.f32_uncached(name)?;
        self.f32_cache
            .lock()
            .unwrap()
            .insert(name.to_string(), result.clone());
        Ok(result)
    }

    /// [`Self::f32`] without the cache: for callers that decode each tensor
    /// once and must not keep it resident (the routed experts of a batched
    /// CPU forward would otherwise grow the cache to ~100 GB).
    pub fn f32_uncached(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let t = self
            .get(name)
            .ok_or_else(|| format!("inkling2: tensor not found: {name}"))?;
        let shape: Vec<usize> = t.info.shape.iter().map(|&d| d as usize).collect();
        let n: usize = shape.iter().product();
        let vals = hipfire_runtime::weight_backend::dequantize_weight_to_f32(
            t.info.quant_type,
            &t.data,
            n,
        );
        if vals.len() != n {
            return Err(format!(
                "inkling2: decoded {name} to {} values, expected {n}",
                vals.len()
            ));
        }
        if let Some(cert) = self.xts.as_ref() {
            self.xts_calibrated_f32(name, cert, shape, vals)
        } else {
            Ok((shape, vals))
        }
    }

    /// XTS layout: the stored qt44 of a calibrated tensor is `Q(R · (W ⊙ S))`,
    /// so the dequantized matrix is `W ⊙ S` per input column. Divide every
    /// column by its F16 sidecar value (as f32) to recover `W`; a down
    /// projection is additionally sliced from the physical `[m, 1280]` to the
    /// logical `[m, 1152]` the CPU forward consumes. Tensors without a sidecar
    /// (embed, unembed, router, keeps) are returned untouched.
    fn xts_calibrated_f32(
        &self,
        name: &str,
        cert: &XtsCertificate,
        shape: Vec<usize>,
        mut vals: Vec<f32>,
    ) -> Result<(Vec<usize>, Vec<f32>), String> {
        let Some(side) = self.get(&awq_sidecar_name(name)) else {
            return Ok((shape, vals));
        };
        if shape.len() != 2 {
            return Err(format!("inkling2 xts: {name} not 2-D: {shape:?}"));
        }
        let (m, k) = (shape[0], shape[1]);
        if side.data.len() != 2 * k {
            return Err(format!(
                "inkling2 xts: {name} sidecar has {} bytes, expected {}",
                side.data.len(),
                2 * k
            ));
        }
        let s: Vec<f32> = side
            .data
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        for row in vals.chunks_exact_mut(k) {
            for (v, sc) in row.iter_mut().zip(&s) {
                *v /= *sc;
            }
        }
        if name.ends_with(".down_proj.weight") && k == cert.down_k_physical {
            let kl = cert.down_k_logical;
            let mut out = Vec::with_capacity(m * kl);
            for row in vals.chunks_exact(k) {
                out.extend_from_slice(&row[..kl]);
            }
            return Ok((vec![m, kl], out));
        }
        Ok((shape, vals))
    }

    /// Expected expert tensor count: n_phys × n_experts × 2 (gate_up + down).
    pub fn expected_expert_tensors(cfg: &crate::config::Inkling2Config) -> usize {
        cfg.n_phys * cfg.n_experts * 2
    }

    pub fn expert_tensor_count(&self) -> usize {
        self.tensors
            .keys()
            .filter(|n| {
                n.contains(".mlp.experts.")
                    && n.ends_with(".weight")
                    && !n.ends_with(AWQ_SIDECAR_SUFFIX)
            })
            .count()
    }
}

// ── XTS layout `qt44-padded-awq-v1`: certification ─────────────────────────
//
// The typed layout (`config::MQ4_LAYOUT_XTS`) is a hint only: every claim of
// `xts/CONTRACT.md` is re-derived here from the tensor bytes before upload.

/// `<stem>.awq_scale.weight` suffix of an AWQ sidecar tensor.
pub const AWQ_SIDECAR_SUFFIX: &str = ".awq_scale.weight";
const QT_F16: u8 = 1;
const QT_MQ4G256: u8 = 13;
const QT_MQ4G256V2: u8 = 44;
const QT_MQ6G256V2: u8 = 47;
const QT_MQ5G256V2: u8 = 48;
const QT_MQ3G256V2: u8 = 49;
const MQ4V2_GROUP_BYTES: usize = 136;
/// qt47 (`MQ6G256V2`) group: `[d0 z0 d1 z1]` f16 + 192 B of LSB-first 6-bit codes.
pub const MQ6V2_GROUP_BYTES: usize = 200;
/// qt48 (`MQ5G256V2`) group: `[d0 z0 d1 z1]` f16 + 160 B of LSB-first 5-bit codes.
pub const MQ5V2_GROUP_BYTES: usize = 168;
/// qt49 (`MQ3G256V2`) group: `[d0 z0 d1 z1]` f16 + 96 B of LSB-first 3-bit codes.
pub const MQ3V2_GROUP_BYTES: usize = 104;
const F16_ONE_BITS: u16 = 0x3C00;
/// Incumbent artifact A's tensor count; XTS adds one sidecar per calibrated tensor.
const MINI_A_TENSORS: usize = 6790;

/// Sidecar tensor name of a weight: `<stem>.awq_scale.weight`.
pub fn awq_sidecar_name(weight: &str) -> String {
    match weight.strip_suffix(".weight") {
        Some(stem) => format!("{stem}{AWQ_SIDECAR_SUFFIX}"),
        None => format!("{weight}{AWQ_SIDECAR_SUFFIX}"),
    }
}

/// `Some((layer, expert))` for a routed-expert gate/up weight name
/// `model.llm.layers.L.mlp.experts.E.gate_up_proj.weight` (not its AWQ sidecar): the only tensors
/// that may be qt49.
pub fn routed_gate_up_unit(name: &str) -> Option<(usize, usize)> {
    let rest = name.strip_prefix("model.llm.layers.")?;
    let (layer, rest) = rest.split_once(".mlp.experts.")?;
    let (expert, leaf) = rest.split_once('.')?;
    if leaf != "gate_up_proj.weight" {
        return None;
    }
    Some((layer.parse().ok()?, expert.parse().ok()?))
}

/// Logical and physical K of the routed down projection: the SiTU width and
/// that width rounded up to a whole 256-group.
pub fn xts_down_dims(cfg: &crate::config::Inkling2Config) -> (usize, usize) {
    (cfg.inter, cfg.inter.next_multiple_of(256))
}

/// What the certifier established about one physical layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XtsLayerFacts {
    /// Every attention projection (at `dense_qt`) half is symmetric.
    pub dense_symmetric: bool,
    /// Wire quant type of the layer's six attention projections: qt44, or the
    /// expert body width on the dense-A8 rung (certified per layer, not assumed).
    pub dense_qt: u8,
    /// Every routed expert gate_up / down half (qt44, or qt49 for a qt49 gate_up) is symmetric.
    pub experts_symmetric: bool,
    /// Attention sidecars of the layer (6).
    pub dense_sidecars: usize,
    /// Routed-expert sidecars of the layer (`2 * n_experts`).
    pub expert_sidecars: usize,
    /// Wire quant type of the layer's 128 `gate_up_proj` experts: 44, 49 (qt49 `MQ3G256V2`
    /// symmetric) when the layer is a listed [`crate::config::Qt49Units`] unit or the file
    /// rides the full qt49 body, else the body width on a lifted body. The 128 `down_proj`
    /// experts ride the body width too (qt44, or 49 on the full qt49 body).
    pub gate_up_qt: u8,
}

/// Result of [`certify_xts`]: host-side facts the GPU upload and the route
/// capability record are built from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XtsCertificate {
    pub layers: Vec<XtsLayerFacts>,
    /// The standalone `unembed` qt44 is symmetric.
    pub unembed_symmetric: bool,
    /// Total sidecars (6,288 on Mini).
    pub awq_sidecars: usize,
    pub down_k_logical: usize,
    pub down_k_physical: usize,
    /// Body width of the certified file (44, 48 on the MQ5 rung, 47 on the
    /// MQ6 rung, 49 on the D6 rung): the loader, the prefill routes and the serve admission branch on it. This
    /// is the *expert* width; dense may differ (see `dense_qt`).
    pub body_qt: u8,
    /// Wire quant type shared by every layer's six attention projections (44,
    /// or the body width on a uniform lifted file). Mixed dense-A8 files keep dense at qt44
    /// under a lifted expert body.
    pub dense_qt: u8,
}

impl XtsCertificate {
    /// Layers whose dense and routed qt44 halves are all symmetric.
    pub fn symmetric_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| l.dense_symmetric && l.experts_symmetric)
            .count()
    }
}

/// Check every 256-group of a qt44 stream is symmetric: per half `d >= +0`
/// (sign clear, finite), `z_bits == f16_bits(-8*d)` and `d == 0 => z == 0x8000`.
fn xts_check_symmetric(name: &str, data: &[u8]) -> Result<(), String> {
    if data.len() % MQ4V2_GROUP_BYTES != 0 {
        return Err(format!(
            "inkling2 xts: {name}: {} bytes is not a whole number of {MQ4V2_GROUP_BYTES}-byte qt44 groups",
            data.len()
        ));
    }
    for (g, grp) in data.chunks_exact(MQ4V2_GROUP_BYTES).enumerate() {
        for h in 0..2 {
            let d_bits = u16::from_le_bytes([grp[4 * h], grp[4 * h + 1]]);
            let z_bits = u16::from_le_bytes([grp[4 * h + 2], grp[4 * h + 3]]);
            let d = half::f16::from_bits(d_bits).to_f32();
            let ok = d_bits & 0x8000 == 0
                && d.is_finite()
                && z_bits == half::f16::from_f32(-8.0 * d).to_bits()
                && half::f16::from_bits(z_bits).to_f32().is_finite()
                && (d != 0.0 || z_bits == 0x8000);
            if !ok {
                return Err(format!(
                    "inkling2 xts: {name}: group {g} half {h} is not symmetric: d=0x{d_bits:04x} \
                     z=0x{z_bits:04x} expected z=0x{:04x} with d finite and >= +0",
                    half::f16::from_f32(-8.0 * d).to_bits()
                ));
            }
        }
    }
    Ok(())
}

/// [`xts_check_symmetric`] for a qt49 stream: per half `d >= +0` (sign clear, finite),
/// `z_bits == f16_bits(-4*d)`; `d == 0` stores `z == ±0` and every code 4 (the HFQ reader's
/// `mq3v2.symmetric` contract).
fn xts_check_symmetric_qt49(name: &str, data: &[u8]) -> Result<(), String> {
    if data.len() % MQ3V2_GROUP_BYTES != 0 {
        return Err(format!(
            "inkling2 xts: {name}: {} bytes is not a whole number of {MQ3V2_GROUP_BYTES}-byte qt49 groups",
            data.len()
        ));
    }
    // Eight code-4 values as one little-endian 3-byte octet.
    const ALL_CODE4: [u8; 3] = [0x24, 0x49, 0x92];
    for (g, grp) in data.chunks_exact(MQ3V2_GROUP_BYTES).enumerate() {
        for h in 0..2 {
            let d_bits = u16::from_le_bytes([grp[4 * h], grp[4 * h + 1]]);
            let z_bits = u16::from_le_bytes([grp[4 * h + 2], grp[4 * h + 3]]);
            let d = half::f16::from_bits(d_bits).to_f32();
            let want = half::f16::from_f32(-4.0 * d).to_bits();
            let header_ok = d_bits & 0x8000 == 0
                && d.is_finite()
                && if d == 0.0 {
                    z_bits == 0 || z_bits == 0x8000
                } else {
                    z_bits == want && half::f16::from_bits(z_bits).to_f32().is_finite()
                };
            if !header_ok {
                return Err(format!(
                    "inkling2 xts: {name}: group {g} half {h} is not symmetric qt49: d=0x{d_bits:04x} \
                     z=0x{z_bits:04x} expected z=0x{want:04x} with d finite and >= +0"
                ));
            }
            if d == 0.0 {
                let codes = &grp[8 + 48 * h..8 + 48 * (h + 1)];
                if codes.chunks_exact(3).any(|o| o != ALL_CODE4) {
                    return Err(format!(
                        "inkling2 xts: {name}: group {g} half {h}: d == 0 but the codes are not all 4"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// [`xts_check_symmetric`] for a qt48 stream: per half `d >= +0` (sign clear,
/// finite), `z_bits == f16_bits(-16*d)` bit-for-bit (signed zero included, so
/// `d == 0` stores `0x8000`). The 5-bit code payload is not read here: the
/// encoder's own tests pin the `<= 31` bound and the mid-16 degenerate fill.
fn xts_check_symmetric_qt48(name: &str, data: &[u8]) -> Result<(), String> {
    if data.len() % MQ5V2_GROUP_BYTES != 0 {
        return Err(format!(
            "inkling2 xts: {name}: {} bytes is not a whole number of {MQ5V2_GROUP_BYTES}-byte qt48 groups",
            data.len()
        ));
    }
    for (g, grp) in data.chunks_exact(MQ5V2_GROUP_BYTES).enumerate() {
        for h in 0..2 {
            let d_bits = u16::from_le_bytes([grp[4 * h], grp[4 * h + 1]]);
            let z_bits = u16::from_le_bytes([grp[4 * h + 2], grp[4 * h + 3]]);
            let d = half::f16::from_bits(d_bits).to_f32();
            let want = half::f16::from_f32(-16.0 * d).to_bits();
            let header_ok = d_bits & 0x8000 == 0
                && d.is_finite()
                && z_bits == want
                && half::f16::from_bits(z_bits).to_f32().is_finite();
            if !header_ok {
                return Err(format!(
                    "inkling2 xts: {name}: group {g} half {h} is not symmetric qt48: d=0x{d_bits:04x} \
                     z=0x{z_bits:04x} expected z=0x{want:04x} with d finite and >= +0"
                ));
            }
        }
    }
    Ok(())
}

/// [`xts_check_symmetric`] for a qt47 stream: per half `d >= +0` (sign clear,
/// finite), `z_bits == f16_bits(-32*d)` bit-for-bit (signed zero included, so
/// `d == 0` stores `0x8000`). The 6-bit code payload is not read here: the
/// encoder's own tests pin the `<= 63` bound and the mid-32 degenerate fill.
fn xts_check_symmetric_qt47(name: &str, data: &[u8]) -> Result<(), String> {
    if data.len() % MQ6V2_GROUP_BYTES != 0 {
        return Err(format!(
            "inkling2 xts: {name}: {} bytes is not a whole number of {MQ6V2_GROUP_BYTES}-byte qt47 groups",
            data.len()
        ));
    }
    for (g, grp) in data.chunks_exact(MQ6V2_GROUP_BYTES).enumerate() {
        for h in 0..2 {
            let d_bits = u16::from_le_bytes([grp[4 * h], grp[4 * h + 1]]);
            let z_bits = u16::from_le_bytes([grp[4 * h + 2], grp[4 * h + 3]]);
            let d = half::f16::from_bits(d_bits).to_f32();
            let want = half::f16::from_f32(-32.0 * d).to_bits();
            let header_ok = d_bits & 0x8000 == 0
                && d.is_finite()
                && z_bits == want
                && half::f16::from_bits(z_bits).to_f32().is_finite();
            if !header_ok {
                return Err(format!(
                    "inkling2 xts: {name}: group {g} half {h} is not symmetric qt47: d=0x{d_bits:04x} \
                     z=0x{z_bits:04x} expected z=0x{want:04x} with d finite and >= +0"
                ));
            }
        }
    }
    Ok(())
}

/// Validate one calibrated tensor (`qt` 44, 47, 48 or 49 `[m, k]`, symmetric, exact bytes) and its
/// F16 `[k]` sidecar (finite, > 0; for a down projection the tail
/// `down_logical..k` is exactly 1.0). Returns the sidecar bytes.
fn xts_check_calibrated<'a>(
    tensors: &'a HashMap<String, RawTensor>,
    name: &str,
    qt: u8,
    m: usize,
    k: usize,
    down_logical: Option<usize>,
) -> Result<&'a [u8], String> {
    let t = tensors
        .get(name)
        .ok_or_else(|| format!("inkling2 xts: missing {name}"))?;
    let group_bytes = match qt {
        QT_MQ4G256V2 => MQ4V2_GROUP_BYTES,
        QT_MQ6G256V2 => MQ6V2_GROUP_BYTES,
        QT_MQ5G256V2 => MQ5V2_GROUP_BYTES,
        QT_MQ3G256V2 => MQ3V2_GROUP_BYTES,
        other => {
            return Err(format!(
                "inkling2 xts: {name}: no calibrated qt{other} layout"
            ))
        }
    };
    if t.info.quant_type != qt {
        return Err(format!(
            "inkling2 xts: {name}: quant_type {} but the layout requires symmetric qt{qt}",
            t.info.quant_type
        ));
    }
    let shape: Vec<usize> = t.info.shape.iter().map(|&d| d as usize).collect();
    if shape != [m, k] {
        return Err(format!(
            "inkling2 xts: {name}: shape {shape:?}, expected [{m}, {k}]"
        ));
    }
    if k % 256 != 0 {
        return Err(format!(
            "inkling2 xts: {name}: K {k} is not a multiple of 256"
        ));
    }
    let want = m * (k / 256) * group_bytes;
    if t.data.len() != want {
        return Err(format!(
            "inkling2 xts: {name}: {} bytes, expected {m} rows x {} B = {want} (row stride {} B)",
            t.data.len(),
            (k / 256) * group_bytes,
            (k / 256) * group_bytes
        ));
    }
    if qt == QT_MQ3G256V2 {
        xts_check_symmetric_qt49(name, &t.data)?;
    } else if qt == QT_MQ5G256V2 {
        xts_check_symmetric_qt48(name, &t.data)?;
    } else if qt == QT_MQ6G256V2 {
        xts_check_symmetric_qt47(name, &t.data)?;
    } else {
        xts_check_symmetric(name, &t.data)?;
    }
    let sn = awq_sidecar_name(name);
    let s = tensors
        .get(&sn)
        .ok_or_else(|| format!("inkling2 xts: {name}: AWQ sidecar {sn} is missing"))?;
    if s.info.quant_type != QT_F16 {
        return Err(format!(
            "inkling2 xts: {sn}: quant_type {} but the sidecar must be F16 (qt 1)",
            s.info.quant_type
        ));
    }
    let sshape: Vec<usize> = s.info.shape.iter().map(|&d| d as usize).collect();
    if sshape != [k] || s.data.len() != 2 * k {
        return Err(format!(
            "inkling2 xts: {sn}: shape {sshape:?} / {} bytes, expected [{k}] / {} bytes",
            s.data.len(),
            2 * k
        ));
    }
    for (i, c) in s.data.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([c[0], c[1]]);
        if bits & 0x7C00 == 0x7C00 {
            return Err(format!(
                "inkling2 xts: {sn}[{i}] = 0x{bits:04x} is not finite"
            ));
        }
        if bits & 0x8000 != 0 || bits & 0x7FFF == 0 {
            return Err(format!(
                "inkling2 xts: {sn}[{i}] = 0x{bits:04x} is not strictly positive"
            ));
        }
        if let Some(logical) = down_logical {
            if i >= logical && bits != F16_ONE_BITS {
                return Err(format!(
                    "inkling2 xts: {sn}[{i}] = 0x{bits:04x}: the down tail {logical}..{k} must be exactly F16 1.0 (0x{F16_ONE_BITS:04x})"
                ));
            }
        }
    }
    Ok(&s.data)
}

#[derive(Clone, Copy)]
struct XtsDims {
    e: usize,
    eattn: usize,
    ekv: usize,
    erel: usize,
    inter: usize,
    phys: usize,
    n_experts: usize,
    n_phys: usize,
    vocab: usize,
}

fn xts_certify_layer(
    tensors: &HashMap<String, RawTensor>,
    d: XtsDims,
    il: usize,
    gate_up_qt: u8,
    down_qt: u8,
) -> Result<XtsLayerFacts, String> {
    use rayon::prelude::*;
    let p = format!("model.llm.layers.{il}.");
    let dense: [(&str, usize, usize); 6] = [
        ("attn.wq_du.weight", d.eattn, d.e),
        ("attn.wk_dv.weight", d.ekv, d.e),
        ("attn.wv_dv.weight", d.ekv, d.e),
        ("attn.wr_du.weight", d.erel, d.e),
        ("attn.gate_attn.weight", d.eattn, d.e),
        ("attn.wo_ud.weight", d.e, d.eattn),
    ];
    // Dense width is certified, not assumed: a lifted body may keep dense at
    // qt44 (the dense-A8 rung) while experts ride the body width. All six
    // projections must share one width (qt44, or the expert body width).
    let dense_qt = tensors
        .get(&format!("{p}attn.wq_du.weight"))
        .ok_or_else(|| format!("inkling2 xts: missing {p}attn.wq_du.weight"))?
        .info
        .quant_type;
    if dense_qt != QT_MQ4G256V2 && dense_qt != down_qt {
        return Err(format!(
            "inkling2 xts: {p}attn.wq_du.weight is qt{dense_qt}; dense must be qt44 or the expert body width qt{down_qt}"
        ));
    }
    let mut q_side: Option<&[u8]> = None;
    for (suffix, m, k) in dense {
        let name = format!("{p}{suffix}");
        let side = xts_check_calibrated(tensors, &name, dense_qt, m, k, None)?;
        match suffix {
            "attn.wq_du.weight" => q_side = Some(side),
            "attn.wr_du.weight" | "attn.gate_attn.weight" => {
                if q_side != Some(side) {
                    return Err(format!(
                        "inkling2 xts: {name}: sidecar differs from {p}attn.wq_du (wq_du / wr_du / gate_attn share one Q producer and must be byte-identical)"
                    ));
                }
            }
            _ => {}
        }
    }

    let router = format!("{p}mlp.gate.weight");
    let rt = tensors
        .get(&router)
        .ok_or_else(|| format!("inkling2 xts: missing {router}"))?;
    let rshape: Vec<usize> = rt.info.shape.iter().map(|&x| x as usize).collect();
    if rt.info.quant_type != QT_F16
        || rshape != [d.n_experts, d.e]
        || rt.data.len() != 2 * d.n_experts * d.e
    {
        return Err(format!(
            "inkling2 xts: {router}: qt {} shape {rshape:?} {} bytes, expected F16 (qt 1) [{}, {}] ({} bytes)",
            rt.info.quant_type,
            rt.data.len(),
            d.n_experts,
            d.e,
            2 * d.n_experts * d.e
        ));
    }

    // One quant type per expert table: a mix is its own diagnostic. The gate_up table is qt44
    // unless the layer is a listed qt49 unit (or the whole file rides a qt47/qt48 body); the down
    // table is qt44 always, except under a qt47/qt48 body where it rides the body width too.
    let want_qt = |leaf: &str| {
        if leaf == "gate_up_proj" {
            gate_up_qt
        } else {
            down_qt
        }
    };
    let mut qts: Vec<(usize, &str, u8)> = Vec::new();
    for ex in 0..d.n_experts {
        for leaf in ["gate_up_proj", "down_proj"] {
            let name = format!("{p}mlp.experts.{ex}.{leaf}.weight");
            let t = tensors
                .get(&name)
                .ok_or_else(|| format!("inkling2 xts: missing {name}"))?;
            qts.push((ex, leaf, t.info.quant_type));
        }
    }
    if let Some(&(ex, leaf, qt)) = qts.iter().find(|x| x.2 != want_qt(x.1)) {
        let want = want_qt(leaf);
        let mixed = qts.iter().any(|x| x.1 == leaf && x.2 != qt);
        return Err(format!(
            "inkling2 xts: layer {il} routed-expert table {} (expert {ex} {leaf} is qt{qt}; the layout requires qt{want} for {leaf}{})",
            if mixed {
                "mixes quant types".to_string()
            } else {
                format!("is uniformly not qt{want}")
            },
            if leaf == "gate_up_proj" && want == QT_MQ4G256V2 && qt == QT_MQ3G256V2 {
                format!(
                    "; layer {il} is not listed in the {} gate_up manifest",
                    crate::config::QT49_UNITS_KEY
                )
            } else if leaf == "gate_up_proj" && want == QT_MQ3G256V2 {
                format!(
                    "; layer {il} is listed in the {} gate_up manifest",
                    crate::config::QT49_UNITS_KEY
                )
            } else {
                String::new()
            }
        ));
    }
    let results: Vec<Result<(), String>> = (0..d.n_experts)
        .into_par_iter()
        .map(|ex| {
            xts_check_calibrated(
                tensors,
                &format!("{p}mlp.experts.{ex}.gate_up_proj.weight"),
                gate_up_qt,
                2 * d.inter,
                d.e,
                None,
            )?;
            xts_check_calibrated(
                tensors,
                &format!("{p}mlp.experts.{ex}.down_proj.weight"),
                down_qt,
                d.e,
                d.phys,
                Some(d.inter),
            )?;
            Ok(())
        })
        .collect();
    results.into_iter().collect::<Result<Vec<()>, String>>()?;
    Ok(XtsLayerFacts {
        dense_symmetric: true,
        dense_qt,
        experts_symmetric: true,
        dense_sidecars: 6,
        expert_sidecars: 2 * d.n_experts,
        gate_up_qt,
    })
}

/// Certified rung of a `qt44-padded-awq-v1` file: the embed container is the
/// only census difference (`xt` keeps the incumbent affine bytes, `base`
/// encodes it symmetric). Stamped as `hipfire_product_tier` at quantize time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XtsTier {
    Xt,
    Base,
}

impl XtsTier {
    /// `base` selects the base rung; anything else (including absent) means
    /// `xt`, the only other rung the cert admits.
    pub fn from_product_tier(tier: Option<&str>) -> Self {
        if tier == Some("base") {
            Self::Base
        } else {
            Self::Xt
        }
    }
}

/// Certify the `qt44-padded-awq-v1` census, shapes/strides, symmetric headers
/// and sidecars of `tensors` against `cfg` (host only, rayon). A model-global
/// symmetric flag is never consulted: every qt44 half is read.
pub fn certify_xts(
    tensors: &HashMap<String, RawTensor>,
    cfg: &crate::config::Inkling2Config,
    tier: XtsTier,
) -> Result<XtsCertificate, String> {
    use rayon::prelude::*;
    use std::collections::BTreeSet;
    let (down_logical, down_phys) = xts_down_dims(cfg);
    let d = XtsDims {
        e: cfg.n_embd,
        eattn: cfg.n_head * cfg.head_dim,
        ekv: cfg.n_head_kv * cfg.head_dim,
        erel: cfg.n_head * cfg.n_rel,
        inter: down_logical,
        phys: down_phys,
        n_experts: cfg.n_experts,
        n_phys: cfg.n_phys,
        vocab: cfg.vocab_size,
    };
    let layer_results: Vec<Result<XtsLayerFacts, String>> = (0..d.n_phys)
        .into_par_iter()
        .map(|il| {
            // Expert body width of this file: qt47 under the MQ6 layout, qt48
            // under the MQ5 layout, qt49 under the D6 layout, qt44 otherwise
            // (qt49 rides the per-layer gate_up units on a qt44 body).
            let lifted_mq6 = matches!(cfg.mq4_layout, crate::config::Mq4Layout::Qt47PaddedAwqV1);
            let lifted_mq5 = matches!(cfg.mq4_layout, crate::config::Mq4Layout::Qt48PaddedAwqV1);
            let lifted_mq3 = matches!(cfg.mq4_layout, crate::config::Mq4Layout::Qt49PaddedAwqV1);
            let gu_qt = if lifted_mq6 {
                QT_MQ6G256V2
            } else if lifted_mq5 {
                QT_MQ5G256V2
            } else if lifted_mq3 {
                QT_MQ3G256V2
            } else if cfg.qt49.gate_up_is_qt49(il) {
                QT_MQ3G256V2
            } else {
                QT_MQ4G256V2
            };
            let down_qt = if lifted_mq6 {
                QT_MQ6G256V2
            } else if lifted_mq5 {
                QT_MQ5G256V2
            } else if lifted_mq3 {
                QT_MQ3G256V2
            } else {
                QT_MQ4G256V2
            };
            xts_certify_layer(tensors, d, il, gu_qt, down_qt)
        })
        .collect();
    let mut layers = Vec::with_capacity(d.n_phys);
    for r in layer_results {
        layers.push(r?);
    }
    let body_qt = match cfg.mq4_layout {
        crate::config::Mq4Layout::Qt47PaddedAwqV1 => QT_MQ6G256V2,
        crate::config::Mq4Layout::Qt48PaddedAwqV1 => QT_MQ5G256V2,
        crate::config::Mq4Layout::Qt49PaddedAwqV1 => QT_MQ3G256V2,
        _ => QT_MQ4G256V2,
    };
    let body_group_bytes = match body_qt {
        QT_MQ6G256V2 => MQ6V2_GROUP_BYTES,
        QT_MQ5G256V2 => MQ5V2_GROUP_BYTES,
        QT_MQ3G256V2 => MQ3V2_GROUP_BYTES,
        _ => MQ4V2_GROUP_BYTES,
    };
    // Width-appropriate symmetric-header check for token IO.
    fn check_body_symmetric(name: &str, qt: u8, data: &[u8]) -> Result<(), String> {
        match qt {
            QT_MQ6G256V2 => xts_check_symmetric_qt47(name, data),
            QT_MQ5G256V2 => xts_check_symmetric_qt48(name, data),
            QT_MQ3G256V2 => xts_check_symmetric_qt49(name, data),
            _ => xts_check_symmetric(name, data),
        }
    }

    // Token IO: embed at the body width (symmetric required on `base` and on
    // every lifted body; incumbent affine bytes allowed on qt44 `xt` only; no
    // sidecar). Unembed rides the body width, except the retained qt44 head
    // the keeper rule pins on a lifted rung.
    fn io<'a>(
        tensors: &'a HashMap<String, RawTensor>,
        d: XtsDims,
        name: &str,
        qt: u8,
        group_bytes: usize,
    ) -> Result<&'a RawTensor, String> {
        let t = tensors
            .get(name)
            .ok_or_else(|| format!("inkling2 xts: missing {name}"))?;
        let shape: Vec<usize> = t.info.shape.iter().map(|&x| x as usize).collect();
        let want = d.vocab * (d.e / 256) * group_bytes;
        if t.info.quant_type != qt || shape != [d.vocab, d.e] || t.data.len() != want {
            return Err(format!(
                "inkling2 xts: {name}: qt {} shape {shape:?} {} bytes, expected qt{qt} [{}, {}] ({want} bytes)",
                t.info.quant_type,
                t.data.len(),
                d.vocab,
                d.e
            ));
        }
        Ok(t)
    }
    let embed = io(
        tensors,
        d,
        "model.llm.embed.weight",
        body_qt,
        body_group_bytes,
    )?;
    if tier == XtsTier::Base || body_qt != QT_MQ4G256V2 {
        check_body_symmetric("model.llm.embed.weight", body_qt, &embed.data)?;
    }
    // Unembed rides the body width, except the retained qt44 head of a lifted rung.
    let unembed_qt = tensors
        .get("model.llm.unembed.weight")
        .ok_or_else(|| "inkling2 xts: missing model.llm.unembed.weight".to_string())?
        .info
        .quant_type;
    if unembed_qt != body_qt && (unembed_qt != QT_MQ4G256V2 || body_qt == QT_MQ4G256V2) {
        return Err(format!(
            "inkling2 xts: model.llm.unembed.weight is qt{unembed_qt}; unembed must ride the body width qt{body_qt} or be the retained qt44 head of a lifted rung"
        ));
    }
    let unembed_group_bytes = match unembed_qt {
        QT_MQ6G256V2 => MQ6V2_GROUP_BYTES,
        QT_MQ5G256V2 => MQ5V2_GROUP_BYTES,
        QT_MQ3G256V2 => MQ3V2_GROUP_BYTES,
        _ => MQ4V2_GROUP_BYTES,
    };
    // The retained qt44 head belongs to the `xt` rung: a `base` file carries
    // the body-width unembed (the quantizer mints it that way on every rung).
    if tier == XtsTier::Base && unembed_qt != body_qt {
        return Err(format!(
            "inkling2 xts: model.llm.unembed.weight is qt{unembed_qt} on the base tier; base files carry the qt{body_qt} unembed"
        ));
    }
    let unembed = io(
        tensors,
        d,
        "model.llm.unembed.weight",
        unembed_qt,
        unembed_group_bytes,
    )?;
    check_body_symmetric("model.llm.unembed.weight", unembed_qt, &unembed.data)?;

    // Exact census: tensor classes and the sidecar name set.
    let n_calibrated = d.n_phys * (6 + 2 * d.n_experts);
    if let Some(&l) = cfg.qt49.gate_up.iter().find(|&&l| l >= d.n_phys) {
        return Err(format!(
            "inkling2 xts: {} names gate_up layer {l}, but the model has {} physical layers",
            crate::config::QT49_UNITS_KEY,
            d.n_phys
        ));
    }
    let mut n_body = 0usize;
    let mut qt49 = 0usize;
    let mut n_dense44 = 0usize;
    let mut n_retained_unembed = 0usize;
    // Dense attention projections may ride qt44 under a lifted expert body
    // (the dense-A8 rung); embed and every other tensor may not.
    fn is_dense44_candidate(name: &str) -> bool {
        let mut parts = name.rsplit('.');
        if parts.next() != Some("weight") {
            return false;
        }
        let leaf = parts.next().unwrap_or("");
        if !matches!(
            leaf,
            "wq_du" | "wk_dv" | "wv_dv" | "wr_du" | "gate_attn" | "wo_ud"
        ) {
            return false;
        }
        if parts.next() != Some("attn") {
            return false;
        }
        let layer = parts.next().unwrap_or("");
        if !layer.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        matches!(
            (parts.next(), parts.next(), parts.next()),
            (Some("layers"), Some("llm"), Some("model"))
        ) && parts.next().is_none()
    }
    let mut first_qt13: Option<&str> = None;
    let mut n_qt13 = 0usize;
    let mut actual_sidecars: BTreeSet<&str> = BTreeSet::new();
    for (name, t) in tensors {
        if name.ends_with(AWQ_SIDECAR_SUFFIX) {
            actual_sidecars.insert(name.as_str());
        } else if t.info.quant_type == body_qt {
            n_body += 1;
        } else if t.info.quant_type == QT_MQ3G256V2 {
            // qt49 is admitted for routed-expert gate_up only (by name).
            if routed_gate_up_unit(name).is_none() {
                return Err(format!(
                    "inkling2 xts: {name} is qt49; only routed-expert gate_up tensors may be qt49"
                ));
            }
            qt49 += 1;
        } else if t.info.quant_type == QT_MQ4G256V2 && body_qt != QT_MQ4G256V2 {
            // Two off-body-width residents are allowed on a lifted body: the
            // retained qt44 unembed (exactly one, named below), and the
            // dense-A8 rung's qt44 attention projections (exactly six per
            // physical layer); anything else at qt44 is refused by name.
            if name == "model.llm.unembed.weight" {
                n_retained_unembed += 1;
                continue;
            }
            if is_dense44_candidate(name) {
                n_dense44 += 1;
                continue;
            }
            return Err(format!(
                "inkling2 xts: qt44 tensor `{name}` is neither the retained unembed nor a dense-A8 attention projection"
            ));
        } else if t.info.quant_type == QT_MQ4G256 {
            n_qt13 += 1;
            first_qt13.get_or_insert(name.as_str());
        }
    }
    if n_qt13 != 0 {
        return Err(format!(
            "inkling2 xts: {n_qt13} qt13 tensors present (first {}); the layout has none",
            first_qt13.unwrap_or("?")
        ));
    }
    let want_qt49 = cfg.qt49.gate_up.len() * d.n_experts;
    if qt49 != want_qt49 {
        return Err(format!(
            "inkling2 xts: {qt49} qt49 tensors, but {} lists {} gate_up layers ({want_qt49} tensors)",
            crate::config::QT49_UNITS_KEY,
            cfg.qt49.gate_up.len()
        ));
    }
    // Body census: calibrated tensors + embed + the body-width unembed, minus
    // dense-A8 projections that ride qt44 (all-or-nothing per the layer
    // agreement: a partial lift is not a rung).
    if n_dense44 != 0 && n_dense44 != 6 * d.n_phys {
        return Err(format!(
            "inkling2 xts: {n_dense44} qt44 dense attention projections, expected 0 or {} (a partial dense-A8 lift is not a rung)",
            6 * d.n_phys
        ));
    }
    let want_body = n_calibrated + 1 + usize::from(unembed_qt == body_qt) - n_dense44;
    if n_body + qt49 != want_body {
        return Err(format!(
            "inkling2 xts: {n_body} qt{body_qt} + {qt49} qt49 tensors, expected {want_body} ({n_calibrated} calibrated + embed{} minus {n_dense44} dense-A8)",
            if unembed_qt == body_qt {
                " + body-width unembed"
            } else {
                " (retained qt44 unembed)"
            }
        ));
    }
    if n_retained_unembed != usize::from(unembed_qt == QT_MQ4G256V2 && body_qt != QT_MQ4G256V2) {
        return Err(format!(
            "inkling2 xts: {n_retained_unembed} retained qt44 unembeds, expected {}",
            usize::from(unembed_qt == QT_MQ4G256V2 && body_qt != QT_MQ4G256V2)
        ));
    }
    // Dense width is certified per layer; the census above forces
    // all-or-nothing, so layer 0 carries the file's dense width. Uniform
    // files carry dense_qt == body_qt; dense-A8 files dense_qt == 44.
    let dense_qt = layers.first().map(|l| l.dense_qt).unwrap_or(body_qt);
    let mut expected_sidecars: BTreeSet<String> = BTreeSet::new();
    for il in 0..d.n_phys {
        let p = format!("model.llm.layers.{il}.");
        for s in [
            "attn.wq_du",
            "attn.wk_dv",
            "attn.wv_dv",
            "attn.wr_du",
            "attn.gate_attn",
            "attn.wo_ud",
        ] {
            expected_sidecars.insert(format!("{p}{s}{AWQ_SIDECAR_SUFFIX}"));
        }
        for ex in 0..d.n_experts {
            for leaf in ["gate_up_proj", "down_proj"] {
                expected_sidecars.insert(format!("{p}mlp.experts.{ex}.{leaf}{AWQ_SIDECAR_SUFFIX}"));
            }
        }
    }
    let extra: Vec<&str> = actual_sidecars
        .iter()
        .copied()
        .filter(|n| !expected_sidecars.contains(*n))
        .collect();
    if !extra.is_empty() {
        return Err(format!(
            "inkling2 xts: {} unexpected AWQ sidecar tensor(s), first {}",
            extra.len(),
            extra[0]
        ));
    }
    if actual_sidecars.len() != expected_sidecars.len() {
        let missing = expected_sidecars
            .iter()
            .find(|n| !actual_sidecars.contains(n.as_str()))
            .map(String::as_str)
            .unwrap_or("?");
        return Err(format!(
            "inkling2 xts: {} AWQ sidecars, expected {} (first missing {missing})",
            actual_sidecars.len(),
            expected_sidecars.len()
        ));
    }
    if d.n_phys == 24 && d.n_experts == 128 && tensors.len() != MINI_A_TENSORS + n_calibrated {
        return Err(format!(
            "inkling2 xts: {} tensors, expected {} (artifact A's {MINI_A_TENSORS} + {n_calibrated} sidecars)",
            tensors.len(),
            MINI_A_TENSORS + n_calibrated
        ));
    }
    Ok(XtsCertificate {
        layers,
        unembed_symmetric: true,
        awq_sidecars: n_calibrated,
        down_k_logical: down_logical,
        down_k_physical: down_phys,
        body_qt,
        dense_qt,
    })
}

/// A weight source backed directly by the raw HF safetensors checkpoint
/// (BF16/F32, no quantization). Used for the decisive parity experiment:
/// run the CPU forward on unquantized weights and compare to llama.cpp.
pub struct RawWeights {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl RawWeights {
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("open {path:?}: {e}"))?;
        let mmap = unsafe { memmap2::Mmap::map(&file).map_err(|e| format!("mmap: {e}"))? };
        let st = safetensors::SafeTensors::deserialize(&mmap).map_err(|e| format!("parse: {e}"))?;
        let mut tensors = HashMap::new();
        for (name, view) in st.tensors() {
            let shape: Vec<usize> = view.shape().to_vec();
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = match view.dtype() {
                safetensors::Dtype::F32 => view
                    .data()
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                safetensors::Dtype::BF16 => view
                    .data()
                    .chunks_exact(2)
                    .map(|c| {
                        let b = u16::from_le_bytes([c[0], c[1]]);
                        half::bf16::from_bits(b).to_f32()
                    })
                    .collect(),
                safetensors::Dtype::F16 => view
                    .data()
                    .chunks_exact(2)
                    .map(|c| {
                        let b = u16::from_le_bytes([c[0], c[1]]);
                        half::f16::from_bits(b).to_f32()
                    })
                    .collect(),
                other => return Err(format!("unsupported dtype {other} for {name}")),
            };
            if vals.len() != n {
                return Err(format!("{name}: {} values != {n}", vals.len()));
            }
            tensors.insert(name, (shape, vals));
        }
        Ok(Self { tensors })
    }
}

impl WeightSource for RawWeights {
    fn f32(&self, hfq_name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        // Per-expert HFQ names `...experts.E.gate_up_proj.weight` /
        // `down_proj.weight` correspond to stacked checkpoint tensors
        // `...experts.w13_weight` [E, 2*inter, hidden] and
        // `...experts.w2_weight` [E, hidden, inter]. Slice out one expert and
        // regroup w13 interleaved [g0,u0,g1,u1,...] to [g...,u...].
        if let Some(rest) = hfq_name.strip_suffix(".gate_up_proj.weight") {
            if let Some(pos) = rest.rfind(".experts.") {
                let e: usize = rest[pos + ".experts.".len()..]
                    .parse()
                    .map_err(|_| "bad expert idx")?;
                let base = &rest[..pos + ".experts.".len()];
                let (shape, v) = self
                    .tensors
                    .get(&format!("{base}w13_weight"))
                    .ok_or("missing w13_weight")?;
                let ne = shape[0];
                let rows = shape[1];
                let cols = shape[2];
                let inter = rows / 2;
                let mut out = vec![0.0f32; rows * cols];
                let off = e * rows * cols;
                for j in 0..inter {
                    for c in 0..cols {
                        out[j * cols + c] = v[off + (2 * j) * cols + c];
                        out[(inter + j) * cols + c] = v[off + (2 * j + 1) * cols + c];
                    }
                }
                return Ok((vec![rows, cols], out));
            }
        }
        if let Some(rest) = hfq_name.strip_suffix(".down_proj.weight") {
            if let Some(pos) = rest.rfind(".experts.") {
                let e: usize = rest[pos + ".experts.".len()..]
                    .parse()
                    .map_err(|_| "bad expert idx")?;
                let base = &rest[..pos + ".experts.".len()];
                let (shape, v) = self
                    .tensors
                    .get(&format!("{base}w2_weight"))
                    .ok_or("missing w2_weight")?;
                let ne = shape[0];
                let per = shape[1] * shape[2];
                let out = v[e * per..(e + 1) * per].to_vec();
                let _ = ne;
                return Ok((vec![shape[1], shape[2]], out));
            }
        }
        self.tensors
            .get(hfq_name)
            .cloned()
            .ok_or_else(|| format!("raw: tensor not found: {hfq_name}"))
    }
}

/// Weight source backed by the F32 GGUF exported to a simple binary
/// (`gguf_to_f32_bin.py`): `[n][ (u32 name_len, name, u32 ndim, dims, f32 data) ]`.
/// All tensors are already dequantized F32 — the parity oracle's exact weights.
pub struct GgufF32 {
    path: std::path::PathBuf,
    /// name -> (shape, byte offset of data in file)
    index: HashMap<String, (Vec<usize>, u64)>,
    cache: std::cell::RefCell<HashMap<String, (Vec<usize>, Vec<f32>)>>,
}

impl GgufF32 {
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(path).map_err(|e| format!("open: {e}"))?;
        let mut buf = [0u8; 4];
        f.read_exact(&mut buf)
            .map_err(|e| format!("read count: {e}"))?;
        let n = u32::from_le_bytes(buf);
        let mut index = HashMap::new();
        for _ in 0..n {
            f.read_exact(&mut buf)
                .map_err(|e| format!("read name len: {e}"))?;
            let nl = u32::from_le_bytes(buf) as usize;
            let mut nb = vec![0u8; nl];
            f.read_exact(&mut nb)
                .map_err(|e| format!("read name: {e}"))?;
            let name = String::from_utf8(nb).map_err(|e| format!("name: {e}"))?;
            f.read_exact(&mut buf)
                .map_err(|e| format!("read ndim: {e}"))?;
            let nd = u32::from_le_bytes(buf) as usize;
            let mut db = vec![0u8; nd * 4];
            f.read_exact(&mut db)
                .map_err(|e| format!("read dims: {e}"))?;
            let shape: Vec<usize> = db
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
                .collect();
            let len: usize = shape.iter().product();
            let off = f.stream_position().map_err(|e| format!("pos: {e}"))?;
            f.seek(SeekFrom::Current((len * 4) as i64))
                .map_err(|e| format!("seek: {e}"))?;
            index.insert(name, (shape, off));
        }
        Ok(Self {
            path: path.to_path_buf(),
            index,
            cache: std::cell::RefCell::new(HashMap::new()),
        })
    }

    fn read(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        use std::io::{Read, Seek, SeekFrom};
        let (shape, off) = self
            .index
            .get(name)
            .cloned()
            .ok_or_else(|| format!("gguf: missing {name}"))?;
        let len: usize = shape.iter().product();
        let mut f = std::fs::File::open(&self.path).map_err(|e| format!("open: {e}"))?;
        f.seek(SeekFrom::Start(off))
            .map_err(|e| format!("seek: {e}"))?;
        // The .bin carries file-order dim labels but torch-order bytes; the
        // torch view is flat.reshape(reversed(shape)). Store the reversed
        // (torch-logical) shape so all downstream name handling is uniform.
        let shape: Vec<usize> = shape.iter().rev().copied().collect();
        // Read directly into f32 storage (avoids a second multi-GB byte buffer).
        let mut vals = vec![0.0f32; len];
        {
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, len * 4) };
            f.read_exact(bytes)
                .map_err(|e| format!("read {name}: {e}"))?;
        }
        Ok((shape, vals))
    }
}

/// The cross-pass `q` name is the one that is not the `kv` name; both end in
/// `_queries`, so a suffix test on `_queries` alone classifies both as q.
fn is_cross_pass_q_query(name: &str) -> bool {
    !name.ends_with("kv_queries")
}

impl WeightSource for GgufF32 {
    fn f32(&self, hfq: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        // map HFQ (checkpoint) name -> GGUF name, with per-GGUF-name cache.
        let get = |n: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
            if let Some(v) = self.cache.borrow().get(n) {
                return Ok(v.clone());
            }
            let v = self.read(n)?;
            // Only cache small tensors (norms, convs, clips, controllers,
            // small projections). Embed/head (~1.8 GB) and expert weights
            // (~21 MB × hundreds) would exhaust RAM if cached.
            if v.1.len() <= 4 * 1024 * 1024 {
                self.cache.borrow_mut().insert(n.to_string(), v.clone());
            }
            Ok(v)
        };
        if hfq == "model.llm.embed.weight" {
            return get("token_embd.weight");
        }
        if hfq == "model.llm.embed_norm.weight" {
            return self
                .read("token_embd_norm.weight")
                .or_else(|_| self.read("token_norm.weight"));
        }
        if hfq == "model.llm.norm.weight" {
            return get("output_norm.weight");
        }
        if hfq == "model.llm.unembed.weight" {
            return get("output.weight");
        }

        // per-expert
        if let Some(rest) = hfq.strip_prefix("model.llm.layers.") {
            // layers.N....
            let dot = rest.find('.').ok_or("bad layer name")?;
            let layer: usize = rest[..dot].parse().map_err(|_| "bad layer")?;
            let suffix = &rest[dot + 1..];
            let b = format!("blk.{layer}.");
            if let Some(e) = suffix.strip_prefix("mlp.experts.") {
                // mlp.experts.E.gate_up_proj.weight / down_proj.weight
                let dot2 = e.find('.').ok_or("bad expert")?;
                let ex: usize = e[..dot2].parse().map_err(|_| "bad expert idx")?;
                if e.ends_with("gate_up_proj.weight") {
                    // dims reversed at read -> torch [E, 2*inter, hidden].
                    let (shape, v) = get(&format!("{b}ffn_gate_up_exps.weight"))?;
                    let per = shape[1] * shape[2];
                    let out = v[ex * per..(ex + 1) * per].to_vec();
                    return Ok((vec![shape[1], shape[2]], out));
                }
                if e.ends_with("down_proj.weight") {
                    // torch [E, hidden, inter].
                    let (shape, v) = get(&format!("{b}ffn_down_exps.weight"))?;
                    let per = shape[1] * shape[2];
                    let out = v[ex * per..(ex + 1) * per].to_vec();
                    return Ok((vec![shape[1], shape[2]], out));
                }
            }
            // rel bias table: GGUF torch view [n_extent, n_rel]; forward wants
            // [n_rel, n_extent] (HFQ order) indexed [r * n_extent + d].
            if suffix == "attn.rel_logits_proj.proj" {
                let (shape, v) = get(&format!("{b}attn_rel_bias.weight"))?;
                let (extent, nrel) = (shape[0], shape[1]);
                let mut t = vec![0.0f32; nrel * extent];
                for r in 0..nrel {
                    for d2 in 0..extent {
                        t[r * extent + d2] = v[d2 * nrel + r];
                    }
                }
                return Ok((vec![nrel, extent], t));
            }
            // controllers.{attn,k,v,mlp}.{down,gain,forget}_weight
            // GGUF stores them transposed vs hipfire's control() convention.
            for (short, tag) in [("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")] {
                for (kind, ktag) in [("down", "down"), ("gain", "gain"), ("forget", "forget")] {
                    if suffix == format!("controllers.{short}.{kind}_weight") {
                        // dims reversed at read -> torch order, no transpose.
                        return get(&format!("{b}loop_{tag}_ctrl_{ktag}.weight"));
                    }
                }
            }
            let map = |s: &str| -> String {
                match s {
                    "attn.wq_du.weight" => format!("{b}attn_q.weight"),
                    "attn.wk_dv.weight" => format!("{b}attn_k.weight"),
                    "attn.wv_dv.weight" => format!("{b}attn_v.weight"),
                    "attn.wr_du.weight" => format!("{b}attn_rel.weight"),
                    "attn.gate_attn.weight" => format!("{b}attn_gate.weight"),
                    "attn.wo_ud.weight" => format!("{b}attn_output.weight"),
                    "attn.attn_sink_proj.weight" => format!("{b}attn_sink_proj.weight"),
                    "attn.rel_logits_proj.proj" => format!("{b}attn_rel_bias.weight"),
                    "attn.q_l2_clip.scale" => format!("{b}attn_q_clip.weight"),
                    "attn.rel_l2_clip.scale" => format!("{b}attn_rel_clip.weight"),
                    "attn_norm.weight" => format!("{b}attn_norm.weight"),
                    "q_input_norm.weight" => format!("{b}attn_q_inp_norm.weight"),
                    "k_input_norm.weight" => format!("{b}attn_k_inp_norm.weight"),
                    "v_input_norm.weight" => format!("{b}attn_v_inp_norm.weight"),
                    "attn.k_sconv.weight" | "attn.k_sconv.static_w" => {
                        format!("{b}attn_k_conv.weight")
                    }
                    "attn.v_sconv.weight" | "attn.v_sconv.static_w" => {
                        format!("{b}attn_v_conv.weight")
                    }
                    "attn.k_sconv.weight_proj" => format!("{b}attn_k_conv_proj.weight"),
                    "attn.v_sconv.weight_proj" => format!("{b}attn_v_conv_proj.weight"),
                    "attn_sconv.weight" => format!("{b}attn_post_conv.weight"),
                    "mlp_sconv.weight" => format!("{b}ffn_post_conv.weight"),
                    "mlp.gate.weight" => format!("{b}ffn_gate_inp.weight"),
                    "mlp.gate.bias" => format!("{b}exp_probs_b.bias"),
                    "mlp_norm.weight" => format!("{b}ffn_norm.weight"),
                    _ => format!("{b}{s}"),
                }
            };
            return get(&map(suffix));
        }
        // Cross-pass globals: GGUF stores per-layer loop_msg_query [n_embd,4]
        // for core layers 6..18. Reassemble the two (24,n_embd) globals that
        // pack_message_queries expects: q rows = [msg[..0], msg[..3]], kv rows
        // = [msg[..1], msg[..2]] per core layer.
        if hfq == "model.llm.middle_cycle_cross_pass_queries"
            || hfq == "model.llm.middle_cycle_cross_pass_kv_queries"
        {
            // Both names end in "_queries"; only the kv one is not q.
            let is_q = is_cross_pass_q_query(hfq);
            let e = 2304usize;
            let mut q_rows: Vec<f32> = Vec::with_capacity(24 * e);
            let mut kv_rows: Vec<f32> = Vec::with_capacity(24 * e);
            for layer in 6..18 {
                let (_, m) = get(&format!("blk.{layer}.loop_msg_query.weight"))?;
                // m layout [n_embd, 4] row-major => col c at m[c*e..(c+1)*e]
                q_rows.extend_from_slice(&m[0..e]);
                q_rows.extend_from_slice(&m[3 * e..4 * e]);
                kv_rows.extend_from_slice(&m[1 * e..2 * e]);
                kv_rows.extend_from_slice(&m[2 * e..3 * e]);
            }
            return Ok((vec![24, e], if is_q { q_rows } else { kv_rows }));
        }
        // AttnRes queries: dims reversed at read -> torch [rows, n_embd] (or
        // [n_embd] for single-row). GGUF query i lives on block i+1.
        if hfq == "model.llm.attn_res.output_query" {
            return get("output_res_query.weight");
        }
        if let Some(rest) = hfq.strip_prefix("model.llm.attn_res.attn_queries.") {
            let i: usize = rest.parse().map_err(|_| "bad query idx")?;
            return get(&format!("blk.{}.attn_res_query.weight", i + 1));
        }
        if let Some(rest) = hfq.strip_prefix("model.llm.attn_res.mlp_queries.") {
            let i: usize = rest.parse().map_err(|_| "bad query idx")?;
            return get(&format!("blk.{i}.ffn_res_query.weight"));
        }
        get(hfq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a synthetic gguf-f32.bin carrying the AttnRes/cross-pass tensors
    /// so the HFQ-name -> GGUF-name mapping is testable without the 98 GB
    /// export. This is the regression net for the class of bug where a name
    /// went unmapped and the forward silently skipped a required tensor.
    fn synthetic_bin(entries: &[(&str, &[usize])]) -> std::path::PathBuf {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "inkling2-synthetic-{}-{}.bin",
            std::process::id(),
            entries.len()
        ));
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        f.write_all(&(entries.len() as u32).to_le_bytes()).unwrap();
        for (name, dims) in entries {
            let len: usize = dims.iter().product();
            f.write_all(&(name.len() as u32).to_le_bytes()).unwrap();
            f.write_all(name.as_bytes()).unwrap();
            f.write_all(&(dims.len() as u32).to_le_bytes()).unwrap();
            for d in *dims {
                f.write_all(&(*d as u32).to_le_bytes()).unwrap();
            }
            for i in 0..len {
                f.write_all(&((i as f32) * 0.5).to_le_bytes()).unwrap();
            }
        }
        f.flush().unwrap();
        path
    }

    #[test]
    fn gguf_mapping_covers_attnres_and_cross_pass_tensors() {
        let e = 2304usize;
        // GGUF file order is ne0 first, so a [4, e] torch view is stored [e, 4].
        let one = [e];
        let four = [e, 4];
        let mut names: Vec<(String, usize)> = vec![
            ("output_res_query.weight".to_string(), 0),
            ("output_norm.weight".to_string(), 0),
            ("blk.6.attn_res_query.weight".to_string(), 0),
            ("blk.6.ffn_res_query.weight".to_string(), 0),
        ];
        for l in 6..18 {
            names.push((format!("blk.{l}.loop_msg_query.weight"), 1));
        }
        let entries: Vec<(&str, &[usize])> = names
            .iter()
            .map(|(n, four_col)| {
                (
                    n.as_str(),
                    if *four_col == 1 { &four[..] } else { &one[..] },
                )
            })
            .collect();
        let path = synthetic_bin(&entries);
        let w = GgufF32::open(&path).expect("open synthetic");
        let len = |name: &str| -> usize {
            w.f32(name)
                .unwrap_or_else(|e| panic!("{name} must map: {e}"))
                .1
                .len()
        };
        // bug #4: this one was unmapped, so the final AttnRes mix was skipped
        assert_eq!(len("model.llm.attn_res.output_query"), e);
        assert_eq!(len("model.llm.attn_res.attn_queries.5"), e);
        assert_eq!(len("model.llm.attn_res.mlp_queries.6"), e);
        let q = w
            .f32("model.llm.middle_cycle_cross_pass_queries")
            .unwrap()
            .1;
        let kv = w
            .f32("model.llm.middle_cycle_cross_pass_kv_queries")
            .unwrap()
            .1;
        assert_eq!(q.len(), 24 * e);
        assert_eq!(kv.len(), 24 * e);
        // the two globals must not be the same rows (bug #3)
        assert_ne!(q, kv);
        // unknown names still fail closed
        assert!(w.f32("model.llm.attn_res.nonexistent").is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn cross_pass_query_names_classify_q_and_kv() {
        assert!(is_cross_pass_q_query(
            "model.llm.middle_cycle_cross_pass_queries"
        ));
        assert!(is_cross_pass_q_query("model.cross_pass_messages.queries"));
        assert!(!is_cross_pass_q_query(
            "model.llm.middle_cycle_cross_pass_kv_queries"
        ));
        assert!(!is_cross_pass_q_query(
            "model.cross_pass_messages.kv_queries"
        ));
    }

    #[test]
    fn expected_expert_count_for_mini() {
        let cfg = crate::config::LoopConfig::mini();
        // Use the typed config shape indirectly: 24 phys × 128 experts × 2.
        assert_eq!(
            24 * 128 * 2,
            Inkling2Weights::expected_expert_tensors(&tiny_cfg())
        );
        let _ = cfg;
    }

    fn tiny_cfg() -> crate::config::Inkling2Config {
        // Reuse the metadata parser test's config by parsing the same JSON.
        crate::config::Inkling2Config::from_metadata_json(TEST_META).unwrap()
    }

    pub(crate) fn test_meta() -> &'static str {
        TEST_META
    }

    const TEST_META: &str = r#"{"config":{"eos_token_id":200006,"text_config":{
        "num_hidden_layers":24,"hidden_size":2304,"vocab_size":201024,
        "unpadded_vocab_size":200058,"num_attention_heads":24,"num_key_value_heads":8,
        "head_dim":128,"sliding_window_size":1024,"d_rel":16,"rel_extent":1024,
        "qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
        "log_scaling_n_floor":8192,"log_scaling_alpha":0.1,"sconv_kernel_size":4,
        "n_layers_per_attn_res_block":6,"final_logit_softcapping":30.0,
        "n_routed_experts":128,"num_experts_per_tok":8,"intermediate_size":1152,
        "route_scale":8.0,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"rms_norm_eps":1e-6,
        "local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
        "loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64,"is_varloop":false}
    }}}"#;

    #[test]
    #[ignore = "requires the 14 GB artifact; verify embedded tokenizer"]
    fn tokenizer_from_artifact() {
        use hipfire_runtime::hfq::HfqFile;
        let hfq = HfqFile::open(std::path::Path::new(
            r"D:\hipfire-models\inkling2-mini-mq4.hfq",
        ))
        .expect("open");
        let tok = hipfire_runtime::tokenizer::Tokenizer::from_hfq_metadata(&hfq.metadata_json)
            .expect("tokenizer from HFQ metadata");
        let ids = tok.encode("The capital of France is");
        eprintln!(
            "tokenized {} -> {} ids: {:?}",
            "The capital of France is",
            ids.len(),
            &ids[..ids.len().min(16)]
        );
        assert!(!ids.is_empty());
        let roundtrip = tok.decode(&ids);
        assert!(!roundtrip.is_empty());
        eprintln!("roundtrip: {:?}", &roundtrip[..roundtrip.len().min(80)]);
    }

    #[test]
    #[ignore = "print decoded qt44 stats to compare with GGUF"]
    fn inspect_qt44_decode() {
        use hipfire_runtime::hfq::HfqFile;
        let hfq = HfqFile::open(std::path::Path::new(
            r"D:\hipfire-models\inkling2-mini-mq4.hfq",
        ))
        .expect("open");
        let w = Inkling2Weights::load(
            &hfq,
            &crate::config::Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap(),
        )
        .unwrap();
        for name in [
            "model.llm.layers.0.attn.wk_dv.weight",
            "model.llm.layers.0.attn.wq_du.weight",
        ] {
            let (shape, v) = w.f32(name).unwrap();
            let min = v.iter().copied().fold(f32::INFINITY, f32::min);
            let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mean: f64 = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
            eprintln!("{name}: shape={shape:?} min={min} max={max} mean={mean}");
            let first: Vec<String> = v[..8].iter().map(|x| format!("{:.5}", x)).collect();
            eprintln!("  first8={:?}", first);
            if name.ends_with("wk_dv.weight") {
                let mut s = String::new();
                for x in &v {
                    s.push_str(&format!("{}\n", x.to_bits()));
                }
                std::fs::write(r"D:\hipfire-models\decoded-wk.txt", s).unwrap();
            }
        }
    }

    #[test]
    #[ignore = "requires the 14 GB inkling2-mini-mq4.hfq artifact"]
    fn loads_real_artifact() {
        let hfq = HfqFile::open(std::path::Path::new(
            r"D:\hipfire-models\inkling2-mini-mq4.hfq",
        ))
        .expect("open artifact");
        let cfg = tiny_cfg();
        let w = Inkling2Weights::load(&hfq, &cfg).expect("load weights");
        assert_eq!(
            w.expert_tensor_count(),
            Inkling2Weights::expected_expert_tensors(&cfg)
        );
        assert!(w.get("model.llm.embed.weight").is_some());
    }
}

#[cfg(test)]
pub(crate) mod xts_tests {
    use super::*;
    use crate::config::{Inkling2Config, Mq4Layout};

    /// Tiny geometry: 2 layers, 2 experts, hidden 256, inter 128 (down K 128 -> 256).
    pub(crate) fn tiny_cfg() -> Inkling2Config {
        let mut cfg = Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        cfg.n_phys = 2;
        cfg.n_embd = 256;
        cfg.n_head = 2;
        cfg.n_head_kv = 1;
        cfg.head_dim = 128;
        cfg.n_rel = 2;
        cfg.n_experts = 2;
        cfg.inter = 128;
        cfg.vocab_size = 4;
        cfg.swa_layers = vec![true, false];
        cfg.mq4_layout = Mq4Layout::Qt44PaddedAwqV1;
        cfg
    }

    fn f16b(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    /// `m` rows of `k` weights as symmetric qt44 groups (every 5th half has d == 0).
    pub(crate) fn sym_qt44(m: usize, k: usize, salt: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for g in 0..m * (k / 256) {
            let mut grp = [0u8; 136];
            for h in 0..2 {
                let d = if (g + h + salt) % 5 == 0 {
                    0.0
                } else {
                    ((g + salt) % 7 + 1) as f32 * 0.01
                };
                let d_bits = f16b(d);
                let dv = half::f16::from_bits(d_bits).to_f32();
                let z_bits = f16b(-8.0 * dv);
                grp[4 * h..4 * h + 2].copy_from_slice(&d_bits.to_le_bytes());
                grp[4 * h + 2..4 * h + 4].copy_from_slice(&z_bits.to_le_bytes());
            }
            for i in 0..128 {
                grp[8 + i] = ((i * 7 + g + salt) % 16) as u8 | ((((i * 3 + g) % 16) as u8) << 4);
            }
            out.extend_from_slice(&grp);
        }
        out
    }

    /// Affine (incumbent-style) qt44 groups: z = 1.0 regardless of d.
    fn affine_qt44(m: usize, k: usize) -> Vec<u8> {
        let mut out = sym_qt44(m, k, 1);
        for grp in out.chunks_exact_mut(136) {
            for h in 0..2 {
                grp[4 * h + 2..4 * h + 4].copy_from_slice(&f16b(1.0).to_le_bytes());
            }
        }
        out
    }

    pub(crate) fn f16_vec(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|&v| f16b(v).to_le_bytes()).collect()
    }

    pub(crate) fn put(
        map: &mut HashMap<String, RawTensor>,
        name: &str,
        qt: u8,
        shape: &[usize],
        data: Vec<u8>,
    ) {
        map.insert(
            name.to_string(),
            RawTensor {
                info: HfqTensorInfo {
                    name: name.to_string(),
                    quant_type: qt,
                    shape: shape.iter().map(|&d| d as u32).collect(),
                    group_size: 256,
                    data_offset: 0,
                    data_size: data.len(),
                },
                data,
            },
        );
    }

    /// Sidecar `[k]`: 2.0 on the live prefix, exact 1.0 on the down tail.
    fn sidecar(k: usize, live: usize) -> Vec<u8> {
        let v: Vec<f32> = (0..k).map(|i| if i < live { 2.0 } else { 1.0 }).collect();
        f16_vec(&v)
    }

    fn put_calibrated(
        map: &mut HashMap<String, RawTensor>,
        name: &str,
        m: usize,
        k: usize,
        live: usize,
    ) {
        put(map, name, 44, &[m, k], sym_qt44(m, k, name.len()));
        put(map, &awq_sidecar_name(name), 1, &[k], sidecar(k, live));
    }

    /// `m` rows of `k` weights as symmetric qt47 groups (every 5th half has
    /// d == 0): the 200 B container with the mid-32 grid. Codes are stored
    /// unpacked (one byte per code, all < 64): the certifier reads headers
    /// and byte counts only.
    pub(crate) fn sym_qt47(m: usize, k: usize, salt: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for g in 0..m * (k / 256) {
            let mut grp = [0u8; 200];
            for h in 0..2 {
                let d = if (g + h + salt) % 5 == 0 {
                    0.0
                } else {
                    ((g + salt) % 7 + 1) as f32 * 0.01
                };
                let d_bits = f16b(d);
                let dv = half::f16::from_bits(d_bits).to_f32();
                let z_bits = f16b(-32.0 * dv);
                grp[4 * h..4 * h + 2].copy_from_slice(&d_bits.to_le_bytes());
                grp[4 * h + 2..4 * h + 4].copy_from_slice(&z_bits.to_le_bytes());
            }
            for i in 0..192 {
                grp[8 + i] = ((i * 7 + g + salt) % 61) as u8;
            }
            out.extend_from_slice(&grp);
        }
        out
    }

    /// Affine qt47 groups: z = 1.0 regardless of d (never emitted by a rung;
    /// the cert must refuse it wherever symmetry is required).
    fn affine_qt47(m: usize, k: usize) -> Vec<u8> {
        let mut out = sym_qt47(m, k, 1);
        for grp in out.chunks_exact_mut(200) {
            for h in 0..2 {
                grp[4 * h + 2..4 * h + 4].copy_from_slice(&f16b(1.0).to_le_bytes());
            }
        }
        out
    }

    /// `m` rows of `k` weights as symmetric qt48 groups (every 5th half has
    /// d == 0): the 168 B container with the mid-16 grid. Codes are stored
    /// unpacked (one byte per code, all < 32): the certifier reads headers
    /// and byte counts only.
    pub(crate) fn sym_qt48(m: usize, k: usize, salt: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for g in 0..m * (k / 256) {
            let mut grp = [0u8; 168];
            for h in 0..2 {
                let d = if (g + h + salt) % 5 == 0 {
                    0.0
                } else {
                    ((g + salt) % 7 + 1) as f32 * 0.01
                };
                let d_bits = f16b(d);
                let dv = half::f16::from_bits(d_bits).to_f32();
                let z_bits = f16b(-16.0 * dv);
                grp[4 * h..4 * h + 2].copy_from_slice(&d_bits.to_le_bytes());
                grp[4 * h + 2..4 * h + 4].copy_from_slice(&z_bits.to_le_bytes());
            }
            for i in 0..160 {
                grp[8 + i] = ((i * 7 + g + salt) % 29) as u8;
            }
            out.extend_from_slice(&grp);
        }
        out
    }

    /// Affine qt48 groups: z = 1.0 regardless of d (never emitted by a rung;
    /// the cert must refuse it wherever symmetry is required).
    fn affine_qt48(m: usize, k: usize) -> Vec<u8> {
        let mut out = sym_qt48(m, k, 1);
        for grp in out.chunks_exact_mut(168) {
            for h in 0..2 {
                grp[4 * h + 2..4 * h + 4].copy_from_slice(&f16b(1.0).to_le_bytes());
            }
        }
        out
    }

    /// `m` rows of `k` weights as symmetric qt49 groups (every 5th half has
    /// d == 0): the 104 B container with the mid-4 grid. A zero-scale half
    /// stores all code 4 (the HFQ reader's symmetric contract, enforced by
    /// the certifier), so the fixture packs 3-bit codes LSB-first and writes
    /// the all-4 octet there.
    pub(crate) fn sym_qt49(m: usize, k: usize, salt: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for g in 0..m * (k / 256) {
            let mut grp = [0u8; MQ3V2_GROUP_BYTES];
            for h in 0..2 {
                let zero = (g + h + salt) % 5 == 0;
                let d = if zero {
                    0.0
                } else {
                    ((g + salt) % 7 + 1) as f32 * 0.01
                };
                let d_bits = f16b(d);
                let dv = half::f16::from_bits(d_bits).to_f32();
                let z_bits = if zero { 0x8000 } else { f16b(-4.0 * dv) };
                grp[4 * h..4 * h + 2].copy_from_slice(&d_bits.to_le_bytes());
                grp[4 * h + 2..4 * h + 4].copy_from_slice(&z_bits.to_le_bytes());
                for o in 0..16 {
                    let mut v = 0u32;
                    for j in 0..8 {
                        let c = if zero {
                            4
                        } else {
                            (o * 5 + j * 3 + g + salt) % 8
                        };
                        v |= (c as u32) << (3 * j);
                    }
                    let at = 8 + 48 * h + 3 * o;
                    grp[at..at + 3].copy_from_slice(&v.to_le_bytes()[..3]);
                }
            }
            out.extend_from_slice(&grp);
        }
        out
    }

    /// Affine qt49 groups: z = 1.0 regardless of d (never emitted by a rung;
    /// the cert must refuse it wherever symmetry is required).
    fn affine_qt49(m: usize, k: usize) -> Vec<u8> {
        let mut out = sym_qt49(m, k, 1);
        for grp in out.chunks_exact_mut(MQ3V2_GROUP_BYTES) {
            for h in 0..2 {
                grp[4 * h + 2..4 * h + 4].copy_from_slice(&f16b(1.0).to_le_bytes());
            }
        }
        out
    }

    fn put_calibrated_qt(
        map: &mut HashMap<String, RawTensor>,
        name: &str,
        m: usize,
        k: usize,
        live: usize,
        qt: u8,
    ) {
        let body = if qt == QT_MQ6G256V2 {
            sym_qt47(m, k, name.len())
        } else if qt == QT_MQ5G256V2 {
            sym_qt48(m, k, name.len())
        } else if qt == QT_MQ3G256V2 {
            sym_qt49(m, k, name.len())
        } else {
            sym_qt44(m, k, name.len())
        };
        put(map, name, qt, &[m, k], body);
        put(map, &awq_sidecar_name(name), 1, &[k], sidecar(k, live));
    }

    /// Tiny census at an explicit body width: `embed_affine` selects the
    /// incumbent affine embed (qt44 `xt` only); otherwise the embed is
    /// symmetric at the body width. The unembed rides the body width here;
    /// the caller replaces it for the retained-qt44 `xt` shape.
    pub(crate) fn build_qt(
        cfg: &Inkling2Config,
        body_qt: u8,
        embed_affine: bool,
    ) -> HashMap<String, RawTensor> {
        let (e, eattn, ekv, erel) = (
            cfg.n_embd,
            cfg.n_head * cfg.head_dim,
            cfg.n_head_kv * cfg.head_dim,
            cfg.n_head * cfg.n_rel,
        );
        let (logical, phys) = xts_down_dims(cfg);
        let mut map = HashMap::new();
        for il in 0..cfg.n_phys {
            let p = format!("model.llm.layers.{il}.");
            for (s, m, k) in [
                ("attn.wq_du", eattn, e),
                ("attn.wk_dv", ekv, e),
                ("attn.wv_dv", ekv, e),
                ("attn.wr_du", erel, e),
                ("attn.gate_attn", eattn, e),
                ("attn.wo_ud", e, eattn),
            ] {
                put_calibrated_qt(&mut map, &format!("{p}{s}.weight"), m, k, k, body_qt);
            }
            // wq_du / wr_du / gate_attn share one sidecar: copy wq's bytes.
            let q = map[&format!("{p}attn.wq_du.awq_scale.weight")].data.clone();
            for s in ["attn.wr_du", "attn.gate_attn"] {
                map.get_mut(&format!("{p}{s}.awq_scale.weight"))
                    .unwrap()
                    .data = q.clone();
            }
            put(
                &mut map,
                &format!("{p}mlp.gate.weight"),
                1,
                &[cfg.n_experts, e],
                f16_vec(&vec![0.5; cfg.n_experts * e]),
            );
            for ex in 0..cfg.n_experts {
                put_calibrated_qt(
                    &mut map,
                    &format!("{p}mlp.experts.{ex}.gate_up_proj.weight"),
                    2 * cfg.inter,
                    e,
                    e,
                    body_qt,
                );
                put_calibrated_qt(
                    &mut map,
                    &format!("{p}mlp.experts.{ex}.down_proj.weight"),
                    e,
                    phys,
                    logical,
                    body_qt,
                );
            }
        }
        let embed_body = if embed_affine {
            debug_assert_eq!(body_qt, QT_MQ4G256V2);
            affine_qt44(cfg.vocab_size, e)
        } else if body_qt == QT_MQ6G256V2 {
            sym_qt47(cfg.vocab_size, e, 5)
        } else if body_qt == QT_MQ5G256V2 {
            sym_qt48(cfg.vocab_size, e, 5)
        } else if body_qt == QT_MQ3G256V2 {
            sym_qt49(cfg.vocab_size, e, 5)
        } else {
            sym_qt44(cfg.vocab_size, e, 5)
        };
        put(
            &mut map,
            "model.llm.embed.weight",
            body_qt,
            &[cfg.vocab_size, e],
            embed_body,
        );
        let unembed_body = if body_qt == QT_MQ6G256V2 {
            sym_qt47(cfg.vocab_size, e, 3)
        } else if body_qt == QT_MQ5G256V2 {
            sym_qt48(cfg.vocab_size, e, 3)
        } else if body_qt == QT_MQ3G256V2 {
            sym_qt49(cfg.vocab_size, e, 3)
        } else {
            sym_qt44(cfg.vocab_size, e, 3)
        };
        put(
            &mut map,
            "model.llm.unembed.weight",
            body_qt,
            &[cfg.vocab_size, e],
            unembed_body,
        );
        map
    }

    /// Tiny config carrying the qt47 layout tag (MQ6 rungs).
    fn tiny_cfg_mq6() -> Inkling2Config {
        let mut cfg = tiny_cfg();
        cfg.mq4_layout = Mq4Layout::Qt47PaddedAwqV1;
        cfg
    }

    /// `build_qt` at qt47 with the MQ6 `xt` IO rule (symmetric embed,
    /// retained qt44 unembed).
    pub(crate) fn build_mq6_xt(cfg: &Inkling2Config) -> HashMap<String, RawTensor> {
        let mut map = build_qt(cfg, QT_MQ6G256V2, false);
        put(
            &mut map,
            "model.llm.unembed.weight",
            QT_MQ4G256V2,
            &[cfg.vocab_size, cfg.n_embd],
            sym_qt44(cfg.vocab_size, cfg.n_embd, 3),
        );
        map
    }

    /// `build_mq6_xt` with the six dense attention projections re-encoded
    /// qt44-symmetric (the dense-A8 rung): experts stay qt47, the symmetric
    /// qt47 embed and the retained qt44 unembed stay. Shared sidecars
    /// (wq_du / wr_du / gate_attn) are re-copied exactly like `build_qt`.
    pub(crate) fn build_mq6_dense44_xt(cfg: &Inkling2Config) -> HashMap<String, RawTensor> {
        let mut map = build_mq6_xt(cfg);
        let (e, eattn, ekv, erel) = (
            cfg.n_embd,
            cfg.n_head * cfg.head_dim,
            cfg.n_head_kv * cfg.head_dim,
            cfg.n_head * cfg.n_rel,
        );
        for il in 0..cfg.n_phys {
            let p = format!("model.llm.layers.{il}.");
            for (s, m, k) in [
                ("attn.wq_du", eattn, e),
                ("attn.wk_dv", ekv, e),
                ("attn.wv_dv", ekv, e),
                ("attn.wr_du", erel, e),
                ("attn.gate_attn", eattn, e),
                ("attn.wo_ud", e, eattn),
            ] {
                put_calibrated_qt(&mut map, &format!("{p}{s}.weight"), m, k, k, QT_MQ4G256V2);
            }
            let q = map[&format!("{p}attn.wq_du.awq_scale.weight")].data.clone();
            for s in ["attn.wr_du", "attn.gate_attn"] {
                map.get_mut(&format!("{p}{s}.awq_scale.weight"))
                    .unwrap()
                    .data = q.clone();
            }
        }
        map
    }

    pub(crate) fn build(cfg: &Inkling2Config) -> HashMap<String, RawTensor> {
        let (e, eattn, ekv, erel) = (
            cfg.n_embd,
            cfg.n_head * cfg.head_dim,
            cfg.n_head_kv * cfg.head_dim,
            cfg.n_head * cfg.n_rel,
        );
        let (logical, phys) = xts_down_dims(cfg);
        let mut map = HashMap::new();
        for il in 0..cfg.n_phys {
            let p = format!("model.llm.layers.{il}.");
            for (s, m, k) in [
                ("attn.wq_du", eattn, e),
                ("attn.wk_dv", ekv, e),
                ("attn.wv_dv", ekv, e),
                ("attn.wr_du", erel, e),
                ("attn.gate_attn", eattn, e),
                ("attn.wo_ud", e, eattn),
            ] {
                put_calibrated(&mut map, &format!("{p}{s}.weight"), m, k, k);
            }
            // wq_du / wr_du / gate_attn share one sidecar: copy wq's bytes.
            let q = map[&format!("{p}attn.wq_du.awq_scale.weight")].data.clone();
            for s in ["attn.wr_du", "attn.gate_attn"] {
                map.get_mut(&format!("{p}{s}.awq_scale.weight"))
                    .unwrap()
                    .data = q.clone();
            }
            put(
                &mut map,
                &format!("{p}mlp.gate.weight"),
                1,
                &[cfg.n_experts, e],
                f16_vec(&vec![0.5; cfg.n_experts * e]),
            );
            for ex in 0..cfg.n_experts {
                put_calibrated(
                    &mut map,
                    &format!("{p}mlp.experts.{ex}.gate_up_proj.weight"),
                    2 * cfg.inter,
                    e,
                    e,
                );
                put_calibrated(
                    &mut map,
                    &format!("{p}mlp.experts.{ex}.down_proj.weight"),
                    e,
                    phys,
                    logical,
                );
            }
        }
        put(
            &mut map,
            "model.llm.embed.weight",
            44,
            &[cfg.vocab_size, e],
            affine_qt44(cfg.vocab_size, e),
        );
        put(
            &mut map,
            "model.llm.unembed.weight",
            44,
            &[cfg.vocab_size, e],
            sym_qt44(cfg.vocab_size, e, 3),
        );
        map
    }

    fn err_of(map: &HashMap<String, RawTensor>, cfg: &Inkling2Config) -> String {
        certify_xts(map, cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail")
    }

    fn err_of_tier(
        map: &HashMap<String, RawTensor>,
        cfg: &Inkling2Config,
        tier: XtsTier,
    ) -> String {
        certify_xts(map, cfg, tier)
            .err()
            .expect("certification must fail")
    }

    const GU: &str = "model.llm.layers.1.mlp.experts.1.gate_up_proj.weight";
    const DN: &str = "model.llm.layers.0.mlp.experts.0.down_proj.weight";

    #[test]
    fn mq6_xt_rung_certifies_with_retained_qt44_unembed() {
        let cfg = tiny_cfg_mq6();
        let cert = certify_xts(&build_mq6_xt(&cfg), &cfg, XtsTier::Xt).unwrap();
        assert_eq!(cert.body_qt, QT_MQ6G256V2);
        assert_eq!(cert.symmetric_layers(), 2);
        assert!(cert.unembed_symmetric);
        assert_eq!(cert.awq_sidecars, 2 * (6 + 2 * 2));
        // A qt44 body on the MQ6 tag is refused (width rides the tag, not the bytes).
        let e = certify_xts(&build(&cfg), &cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail");
        assert!(e.contains("qt47"), "{e}");
        // An affine embed is refused on the MQ6 `xt` rung (symmetric required).
        let mut map = build_mq6_xt(&cfg);
        map.insert("model.llm.embed.weight".into(), {
            let mut t = map["model.llm.embed.weight"].clone();
            t.info.quant_type = QT_MQ6G256V2;
            t.data = affine_qt47(cfg.vocab_size, cfg.n_embd);
            t
        });
        let e = certify_xts(&map, &cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail");
        assert!(
            e.contains("model.llm.embed.weight") && e.contains("not symmetric"),
            "{e}"
        );
    }

    /// Tiny config carrying the qt48 layout tag (MQ5 rungs).
    fn tiny_cfg_mq5() -> Inkling2Config {
        let mut cfg = tiny_cfg();
        cfg.mq4_layout = Mq4Layout::Qt48PaddedAwqV1;
        cfg
    }

    /// `build_qt` at qt48 with the MQ5 `xt` IO rule (symmetric embed,
    /// retained qt44 unembed).
    pub(crate) fn build_mq5_xt(cfg: &Inkling2Config) -> HashMap<String, RawTensor> {
        let mut map = build_qt(cfg, QT_MQ5G256V2, false);
        put(
            &mut map,
            "model.llm.unembed.weight",
            QT_MQ4G256V2,
            &[cfg.vocab_size, cfg.n_embd],
            sym_qt44(cfg.vocab_size, cfg.n_embd, 3),
        );
        map
    }

    #[test]
    fn mq5_xt_rung_certifies_with_retained_qt44_unembed() {
        let cfg = tiny_cfg_mq5();
        let cert = certify_xts(&build_mq5_xt(&cfg), &cfg, XtsTier::Xt).unwrap();
        assert_eq!(cert.body_qt, QT_MQ5G256V2);
        assert_eq!(cert.symmetric_layers(), 2);
        assert!(cert.unembed_symmetric);
        assert_eq!(cert.awq_sidecars, 2 * (6 + 2 * 2));
        // A qt44 body on the MQ5 tag is refused (width rides the tag, not the bytes).
        let e = certify_xts(&build(&cfg), &cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail");
        assert!(e.contains("qt48"), "{e}");
        // An affine embed is refused on the MQ5 `xt` rung (symmetric required).
        let mut map = build_mq5_xt(&cfg);
        map.insert("model.llm.embed.weight".into(), {
            let mut t = map["model.llm.embed.weight"].clone();
            t.info.quant_type = QT_MQ5G256V2;
            t.data = affine_qt48(cfg.vocab_size, cfg.n_embd);
            t
        });
        let e = certify_xts(&map, &cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail");
        assert!(
            e.contains("model.llm.embed.weight") && e.contains("not symmetric"),
            "{e}"
        );
    }

    #[test]
    fn mq5_base_rung_requires_qt48_unembed() {
        let cfg = tiny_cfg_mq5();
        // Full qt48 file certifies on `base`.
        let cert = certify_xts(&build_qt(&cfg, QT_MQ5G256V2, false), &cfg, XtsTier::Base).unwrap();
        assert_eq!(cert.body_qt, QT_MQ5G256V2);
        // The retained qt44 unembed belongs to `xt`: refused on `base`.
        let e = certify_xts(&build_mq5_xt(&cfg), &cfg, XtsTier::Base)
            .err()
            .expect("certification must fail");
        assert!(e.contains("unembed") && e.contains("qt48"), "{e}");
    }

    /// Tiny config carrying the qt49 layout tag (D6 rungs).
    fn tiny_cfg_mq3() -> Inkling2Config {
        let mut cfg = tiny_cfg();
        cfg.mq4_layout = Mq4Layout::Qt49PaddedAwqV1;
        cfg
    }

    /// `build_qt` at qt49 with the D6 `xt` IO rule (symmetric embed,
    /// retained qt44 unembed).
    pub(crate) fn build_mq3_xt(cfg: &Inkling2Config) -> HashMap<String, RawTensor> {
        let mut map = build_qt(cfg, QT_MQ3G256V2, false);
        put(
            &mut map,
            "model.llm.unembed.weight",
            QT_MQ4G256V2,
            &[cfg.vocab_size, cfg.n_embd],
            sym_qt44(cfg.vocab_size, cfg.n_embd, 3),
        );
        map
    }

    /// `build_qt` at qt49 with the dense-A8 split the shippable `mq3-xts`
    /// carries: six qt44 attention projections per layer, qt49 experts, embed
    /// and unembed. Built on the `base` tier (body-width unembed).
    pub(crate) fn build_mq3_dense44_base(cfg: &Inkling2Config) -> HashMap<String, RawTensor> {
        let mut map = build_qt(cfg, QT_MQ3G256V2, false);
        let (e, eattn, ekv, erel) = (
            cfg.n_embd,
            cfg.n_head * cfg.head_dim,
            cfg.n_head_kv * cfg.head_dim,
            cfg.n_head * cfg.n_rel,
        );
        for il in 0..cfg.n_phys {
            let p = format!("model.llm.layers.{il}.");
            for (s, m, k) in [
                ("attn.wq_du", eattn, e),
                ("attn.wk_dv", ekv, e),
                ("attn.wv_dv", ekv, e),
                ("attn.wr_du", erel, e),
                ("attn.gate_attn", eattn, e),
                ("attn.wo_ud", e, eattn),
            ] {
                put_calibrated_qt(&mut map, &format!("{p}{s}.weight"), m, k, k, QT_MQ4G256V2);
            }
            let q = map[&format!("{p}attn.wq_du.awq_scale.weight")].data.clone();
            for s in ["attn.wr_du", "attn.gate_attn"] {
                map.get_mut(&format!("{p}{s}.awq_scale.weight"))
                    .unwrap()
                    .data = q.clone();
            }
        }
        map
    }

    #[test]
    fn mq3_xt_rung_certifies_with_retained_qt44_unembed() {
        let cfg = tiny_cfg_mq3();
        let cert = certify_xts(&build_mq3_xt(&cfg), &cfg, XtsTier::Xt).unwrap();
        assert_eq!(cert.body_qt, QT_MQ3G256V2);
        assert_eq!(cert.symmetric_layers(), 2);
        assert!(cert.unembed_symmetric);
        assert_eq!(cert.awq_sidecars, 2 * (6 + 2 * 2));
        // A qt44 body on the D6 tag is refused (width rides the tag, not the bytes).
        let e = certify_xts(&build(&cfg), &cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail");
        assert!(e.contains("qt49"), "{e}");
        // An affine embed is refused on the D6 `xt` rung (symmetric required).
        let mut map = build_mq3_xt(&cfg);
        map.insert("model.llm.embed.weight".into(), {
            let mut t = map["model.llm.embed.weight"].clone();
            t.info.quant_type = QT_MQ3G256V2;
            t.data = affine_qt49(cfg.vocab_size, cfg.n_embd);
            t
        });
        let e = certify_xts(&map, &cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail");
        assert!(
            e.contains("model.llm.embed.weight") && e.contains("not symmetric"),
            "{e}"
        );
    }

    #[test]
    fn mq3_base_rung_requires_qt49_unembed() {
        let cfg = tiny_cfg_mq3();
        // Full qt49 file certifies on `base`.
        let cert = certify_xts(&build_qt(&cfg, QT_MQ3G256V2, false), &cfg, XtsTier::Base).unwrap();
        assert_eq!(cert.body_qt, QT_MQ3G256V2);
        // The retained qt44 unembed belongs to `xt`: refused on `base`.
        let e = certify_xts(&build_mq3_xt(&cfg), &cfg, XtsTier::Base)
            .err()
            .expect("certification must fail");
        assert!(e.contains("unembed") && e.contains("qt49"), "{e}");
    }

    #[test]
    fn mq3_dense44_split_certifies_with_qt44_dense() {
        let cfg = tiny_cfg_mq3();
        let cert = certify_xts(&build_mq3_dense44_base(&cfg), &cfg, XtsTier::Base).unwrap();
        assert_eq!(cert.body_qt, QT_MQ3G256V2);
        assert_eq!(cert.dense_qt, QT_MQ4G256V2);
        assert_eq!(cert.symmetric_layers(), 2);
        assert_eq!(
            cert.layers
                .iter()
                .filter(|l| l.dense_qt == QT_MQ4G256V2)
                .count(),
            2
        );
        // Uniform qt49 still certifies with dense_qt == body_qt.
        let uniform =
            certify_xts(&build_qt(&cfg, QT_MQ3G256V2, false), &cfg, XtsTier::Base).unwrap();
        assert_eq!(uniform.dense_qt, QT_MQ3G256V2);
    }

    #[test]
    fn mq3_partial_dense44_lift_is_refused() {
        let cfg = tiny_cfg_mq3();
        let mut map = build_mq3_dense44_base(&cfg);
        // Flip one dense projection back to the body width: 11 of 12 dense-qt44.
        put_calibrated_qt(
            &mut map,
            "model.llm.layers.0.attn.wk_dv.weight",
            cfg.n_head_kv * cfg.head_dim,
            cfg.n_embd,
            cfg.n_embd,
            QT_MQ3G256V2,
        );
        let e = certify_xts(&map, &cfg, XtsTier::Base)
            .err()
            .expect("certification must fail");
        assert!(e.contains("attn.wk_dv"), "{e}");
    }

    #[test]
    fn qt44_expert_under_qt49_body_is_refused() {
        let cfg = tiny_cfg_mq3();
        let mut map = build_mq3_xt(&cfg);
        // A qt44 gate_up outside the dense set: the expert table must be uniform.
        map.get_mut(GU).unwrap().info.quant_type = QT_MQ4G256V2;
        let e = certify_xts(&map, &cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail");
        assert!(
            e.contains("layer 1") && e.contains("gate_up_proj") && e.contains("mixes quant types"),
            "{e}"
        );
    }

    #[test]
    fn mq6_base_rung_requires_qt47_unembed() {        let cfg = tiny_cfg_mq6();
        // Full qt47 file certifies on `base`.
        let cert = certify_xts(&build_qt(&cfg, QT_MQ6G256V2, false), &cfg, XtsTier::Base).unwrap();
        assert_eq!(cert.body_qt, QT_MQ6G256V2);
        // The retained qt44 unembed belongs to `xt`: refused on `base`.
        let e = certify_xts(&build_mq6_xt(&cfg), &cfg, XtsTier::Base)
            .err()
            .expect("certification must fail");
        assert!(e.contains("unembed") && e.contains("qt47"), "{e}");
    }

    #[test]
    fn mq6_dense44_split_certifies_with_qt44_dense() {
        let cfg = tiny_cfg_mq6();
        let cert = certify_xts(&build_mq6_dense44_xt(&cfg), &cfg, XtsTier::Xt).unwrap();
        assert_eq!(cert.body_qt, QT_MQ6G256V2);
        assert_eq!(cert.dense_qt, QT_MQ4G256V2);
        assert_eq!(cert.symmetric_layers(), 2);
        assert_eq!(
            cert.layers
                .iter()
                .filter(|l| l.dense_qt == QT_MQ4G256V2)
                .count(),
            2
        );
        // Uniform qt47 still certifies with dense_qt == body_qt.
        let uniform = certify_xts(&build_mq6_xt(&cfg), &cfg, XtsTier::Xt).unwrap();
        assert_eq!(uniform.dense_qt, QT_MQ6G256V2);
    }

    #[test]
    fn mq6_partial_dense44_lift_is_refused() {
        let cfg = tiny_cfg_mq6();
        let mut map = build_mq6_dense44_xt(&cfg);
        // Flip one dense projection back to the body width: 11 of 12 dense-qt44.
        put_calibrated_qt(
            &mut map,
            "model.llm.layers.0.attn.wk_dv.weight",
            cfg.n_head_kv * cfg.head_dim,
            cfg.n_embd,
            cfg.n_embd,
            QT_MQ6G256V2,
        );
        let e = certify_xts(&map, &cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail");
        assert!(e.contains("attn.wk_dv"), "{e}");
    }

    #[test]
    fn qt44_expert_under_qt47_body_is_refused() {
        let cfg = tiny_cfg_mq6();
        let mut map = build_mq6_xt(&cfg);
        // A qt44 gate_up outside the dense set: the expert table must be uniform.
        map.get_mut(GU).unwrap().info.quant_type = QT_MQ4G256V2;
        let e = certify_xts(&map, &cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail");
        assert!(
            e.contains("layer 1") && e.contains("gate_up_proj") && e.contains("mixes quant types"),
            "{e}"
        );
    }

    #[test]
    fn valid_tiny_layout_certifies() {
        let cfg = tiny_cfg();
        let cert = certify_xts(&build(&cfg), &cfg, XtsTier::Xt).unwrap();
        assert_eq!(cert.symmetric_layers(), 2);
        assert_eq!(cert.awq_sidecars, 2 * (6 + 2 * 2));
        assert_eq!((cert.down_k_logical, cert.down_k_physical), (128, 256));
        assert!(cert.unembed_symmetric);
        assert!(cert
            .layers
            .iter()
            .all(|l| l.dense_sidecars == 6 && l.expert_sidecars == 4));
    }

    #[test]
    fn base_tier_requires_a_symmetric_embed() {
        let cfg = tiny_cfg();
        // The xt fixture carries the incumbent affine embed: rejected on base.
        let e = err_of_tier(&build(&cfg), &cfg, XtsTier::Base);
        assert!(
            e.contains("model.llm.embed.weight") && e.contains("not symmetric"),
            "{e}"
        );
        // Symmetric embed certifies on base with the same census.
        let mut map = build(&cfg);
        map.insert("model.llm.embed.weight".into(), {
            let mut t = map["model.llm.embed.weight"].clone();
            t.data = sym_qt44(cfg.vocab_size, cfg.n_embd, 7);
            t
        });
        let cert = certify_xts(&map, &cfg, XtsTier::Base).unwrap();
        assert!(cert.unembed_symmetric);
    }

    #[test]
    fn planted_asymmetric_half_is_rejected_with_tensor_group_half() {
        let cfg = tiny_cfg();
        let mut map = build(&cfg);
        // Group 1 half 1 of an expert: z no longer -8*d.
        let t = map.get_mut(GU).unwrap();
        let off = 136 + 4 + 2;
        t.data[off..off + 2].copy_from_slice(&f16b(0.125).to_le_bytes());
        t.data[136 + 4..136 + 6].copy_from_slice(&f16b(0.25).to_le_bytes());
        let e = err_of(&map, &cfg);
        assert!(
            e.contains(GU) && e.contains("group 1 half 1") && e.contains("not symmetric"),
            "{e}"
        );
    }

    #[test]
    fn negative_zero_and_nonfinite_scales_and_unembed_are_rejected() {
        let cfg = tiny_cfg();
        // d == -0.0
        let mut map = build(&cfg);
        map.get_mut(GU).unwrap().data[0..2].copy_from_slice(&0x8000u16.to_le_bytes());
        assert!(err_of(&map, &cfg).contains("not symmetric"));
        // d == 0 but z != 0x8000
        let mut map = build(&cfg);
        let t = map.get_mut(GU).unwrap();
        t.data[0..2].copy_from_slice(&0u16.to_le_bytes());
        t.data[2..4].copy_from_slice(&0u16.to_le_bytes());
        assert!(err_of(&map, &cfg).contains("not symmetric"));
        // d == +inf
        let mut map = build(&cfg);
        let t = map.get_mut(GU).unwrap();
        t.data[0..2].copy_from_slice(&0x7C00u16.to_le_bytes());
        assert!(err_of(&map, &cfg).contains("not symmetric"));
        // asymmetric unembed
        let mut map = build(&cfg);
        map.insert("model.llm.unembed.weight".into(), {
            let mut t = map["model.llm.unembed.weight"].clone();
            t.data = affine_qt44(cfg.vocab_size, cfg.n_embd);
            t
        });
        let e = err_of(&map, &cfg);
        assert!(
            e.contains("model.llm.unembed.weight") && e.contains("not symmetric"),
            "{e}"
        );
    }

    #[test]
    fn missing_and_extra_sidecars_are_rejected() {
        let cfg = tiny_cfg();
        let mut map = build(&cfg);
        map.remove(&awq_sidecar_name(GU));
        let e = err_of(&map, &cfg);
        assert!(
            e.contains("is missing") && e.contains(&awq_sidecar_name(GU)),
            "{e}"
        );

        let mut map = build(&cfg);
        // A router (or any non-calibrated tensor) must not carry a sidecar.
        put(
            &mut map,
            "model.llm.layers.0.mlp.gate.awq_scale.weight",
            1,
            &[256],
            sidecar(256, 256),
        );
        let e = err_of(&map, &cfg);
        assert!(
            e.contains("unexpected AWQ sidecar") && e.contains("mlp.gate.awq_scale"),
            "{e}"
        );
    }

    #[test]
    fn bad_sidecar_values_shape_and_type_are_rejected() {
        let cfg = tiny_cfg();
        let sn = awq_sidecar_name(GU);
        for (bits, needle) in [
            (0x0000u16, "strictly positive"),
            (0xBC00, "strictly positive"),
            (0x7E00, "not finite"),
            (0x7C00, "not finite"),
        ] {
            let mut map = build(&cfg);
            map.get_mut(&sn).unwrap().data[10..12].copy_from_slice(&bits.to_le_bytes());
            let e = err_of(&map, &cfg);
            assert!(
                e.contains(&sn) && e.contains("[5]") && e.contains(needle),
                "{bits:04x}: {e}"
            );
        }
        // wrong length
        let mut map = build(&cfg);
        put(&mut map, &sn, 1, &[255], f16_vec(&vec![1.0; 255]));
        assert!(err_of(&map, &cfg).contains(&sn));
        // not F16
        let mut map = build(&cfg);
        map.get_mut(&sn).unwrap().info.quant_type = 2;
        assert!(err_of(&map, &cfg).contains("must be F16"));
    }

    #[test]
    fn wrong_down_tail_is_rejected() {
        let cfg = tiny_cfg();
        let sn = awq_sidecar_name(DN);
        let mut map = build(&cfg);
        // tail entry 128 (first padded channel) = 2.0
        map.get_mut(&sn).unwrap().data[256..258].copy_from_slice(&f16b(2.0).to_le_bytes());
        let e = err_of(&map, &cfg);
        assert!(
            e.contains(&sn) && e.contains("[128]") && e.contains("down tail"),
            "{e}"
        );
    }

    #[test]
    fn mixed_qt_in_an_expert_table_and_qt13_are_rejected() {
        let cfg = tiny_cfg();
        let mut map = build(&cfg);
        map.get_mut(GU).unwrap().info.quant_type = 13;
        let e = err_of(&map, &cfg);
        assert!(
            e.contains("layer 1") && e.contains("mixes quant types"),
            "{e}"
        );
        // a stray qt13 tensor outside the expert tables trips the census
        let mut map = build(&cfg);
        put(
            &mut map,
            "model.llm.layers.0.stray.weight",
            13,
            &[1, 256],
            vec![0u8; 136],
        );
        assert!(err_of(&map, &cfg).contains("qt13"));
    }

    #[test]
    fn wrong_shapes_strides_and_router_are_rejected() {
        let cfg = tiny_cfg();
        // legacy-style logical down [e, inter]
        let mut map = build(&cfg);
        map.get_mut(DN).unwrap().info.shape = vec![256, 128];
        let e = err_of(&map, &cfg);
        assert!(e.contains(DN) && e.contains("shape"), "{e}");
        // truncated bytes (wrong row stride)
        let mut map = build(&cfg);
        map.get_mut(DN).unwrap().data.truncate(136 * 255);
        assert!(err_of(&map, &cfg).contains(DN));
        // router must be F16 [n_experts, e]
        let mut map = build(&cfg);
        put(
            &mut map,
            "model.llm.layers.0.mlp.gate.weight",
            44,
            &[2, 256],
            sym_qt44(2, 256, 0),
        );
        assert!(err_of(&map, &cfg).contains("mlp.gate.weight"));
        // sidecar groups of Q / R / gate must be byte-identical
        let mut map = build(&cfg);
        let r = "model.llm.layers.0.attn.wr_du.awq_scale.weight";
        map.get_mut(r).unwrap().data[0..2].copy_from_slice(&f16b(3.0).to_le_bytes());
        let e = err_of(&map, &cfg);
        assert!(e.contains("byte-identical"), "{e}");
        // embed must stay a [vocab, e] qt44
        let mut map = build(&cfg);
        map.get_mut("model.llm.embed.weight")
            .unwrap()
            .info
            .quant_type = 1;
        assert!(err_of(&map, &cfg).contains("model.llm.embed.weight"));
    }

    #[test]
    fn layout_detection_is_typed() {
        let mut meta: serde_json::Value = serde_json::from_str(crate::TEST_METADATA).unwrap();
        assert_eq!(Mq4Layout::from_metadata(&meta).unwrap(), Mq4Layout::Legacy);
        assert_eq!(
            Inkling2Config::from_metadata_json(crate::TEST_METADATA)
                .unwrap()
                .mq4_layout,
            Mq4Layout::Legacy
        );
        meta["hipfire_inkling2_mq4_layout"] = "qt44-padded-awq-v1".into();
        assert_eq!(
            Mq4Layout::from_metadata(&meta).unwrap(),
            Mq4Layout::Qt44PaddedAwqV1
        );
        let cfg = Inkling2Config::from_metadata_json(&meta.to_string()).unwrap();
        assert!(cfg.mq4_layout.is_xts());
        for bad in [
            serde_json::json!("qt44-padded-awq-v2"),
            serde_json::json!(1),
            serde_json::json!(""),
        ] {
            meta["hipfire_inkling2_mq4_layout"] = bad;
            let e = Mq4Layout::from_metadata(&meta).unwrap_err();
            assert!(e.contains("hipfire_inkling2_mq4_layout"), "{e}");
            assert!(Inkling2Config::from_metadata_json(&meta.to_string()).is_err());
        }
    }

    pub(crate) fn weights_with(
        map: HashMap<String, RawTensor>,
        xts: Option<XtsCertificate>,
    ) -> Inkling2Weights {
        Inkling2Weights {
            tensors: map,
            f32_cache: std::sync::Mutex::new(HashMap::new()),
            xts,
        }
    }

    #[test]
    fn xts_f32_divides_columns_by_sidecar_and_slices_down() {
        let cfg = tiny_cfg();
        let map = build(&cfg);
        let cert = certify_xts(&map, &cfg, XtsTier::Xt).unwrap();
        let w = weights_with(map.clone(), Some(cert));

        // Dense tensor with a non-unit (2.0) sidecar: deq(W) / 2 per column.
        let name = "model.llm.layers.0.attn.wk_dv.weight";
        let (shape, got) = w.f32(name).unwrap();
        let raw = &map[name];
        let base =
            hipfire_runtime::weight_backend::dequantize_weight_to_f32(44, &raw.data, 128 * 256);
        assert_eq!(shape, vec![128, 256]);
        assert!(base.iter().any(|&v| v != 0.0));
        for (g, b) in got.iter().zip(&base) {
            assert_eq!(g.to_bits(), (b / 2.0).to_bits());
        }

        // Down: physical [256, 256] -> logical [256, 128]; live columns /2, tail dropped.
        let (dshape, dgot) = w.f32(DN).unwrap();
        assert_eq!(dshape, vec![256, 128]);
        let dbase =
            hipfire_runtime::weight_backend::dequantize_weight_to_f32(44, &map[DN].data, 256 * 256);
        for r in 0..256 {
            for c in 0..128 {
                assert_eq!(
                    dgot[r * 128 + c].to_bits(),
                    (dbase[r * 256 + c] / 2.0).to_bits()
                );
            }
        }

        // Embed / unembed / router carry no sidecar: untouched dequant.
        let (_, emb) = w.f32("model.llm.embed.weight").unwrap();
        let ebase = hipfire_runtime::weight_backend::dequantize_weight_to_f32(
            44,
            &map["model.llm.embed.weight"].data,
            4 * 256,
        );
        assert_eq!(emb, ebase);
        let (rs, rg) = w.f32("model.llm.layers.0.mlp.gate.weight").unwrap();
        assert_eq!(rs, vec![2, 256]);
        assert!(rg.iter().all(|&v| v == 0.5));
    }

    #[test]
    fn legacy_weights_f32_is_the_plain_dequant_even_next_to_a_sidecar_name() {
        let cfg = tiny_cfg();
        let map = build(&cfg);
        let w = weights_with(map.clone(), None);
        let name = "model.llm.layers.0.attn.wk_dv.weight";
        let (shape, got) = w.f32(name).unwrap();
        let base = hipfire_runtime::weight_backend::dequantize_weight_to_f32(
            44,
            &map[name].data,
            128 * 256,
        );
        assert_eq!(shape, vec![128, 256]);
        assert_eq!(got, base);
        // legacy expert counting ignores sidecars either way
        assert_eq!(w.expert_tensor_count(), cfg.n_phys * cfg.n_experts * 2);
    }
}

#[cfg(test)]
mod qt49_tests {
    use super::xts_tests::{build, put, tiny_cfg};
    use super::*;

    fn f16b(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    /// `m` rows of `k` weights as symmetric qt49 groups (every 5th half has d == 0, all code 4).
    fn sym_qt49(m: usize, k: usize, salt: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for g in 0..m * (k / 256) {
            let mut grp = [0u8; MQ3V2_GROUP_BYTES];
            for h in 0..2 {
                let zero = (g + h + salt) % 5 == 0;
                let d = if zero {
                    0.0
                } else {
                    ((g + salt) % 7 + 1) as f32 * 0.01
                };
                let d_bits = f16b(d);
                let z = if zero {
                    0x8000
                } else {
                    f16b(-4.0 * half::f16::from_bits(d_bits).to_f32())
                };
                grp[4 * h..4 * h + 2].copy_from_slice(&d_bits.to_le_bytes());
                grp[4 * h + 2..4 * h + 4].copy_from_slice(&z.to_le_bytes());
                for o in 0..16 {
                    let mut v = 0u32;
                    for j in 0..8 {
                        let c = if zero {
                            4
                        } else {
                            (o * 5 + j * 3 + g + salt) % 8
                        };
                        v |= (c as u32) << (3 * j);
                    }
                    let at = 8 + 48 * h + 3 * o;
                    grp[at..at + 3].copy_from_slice(&v.to_le_bytes()[..3]);
                }
            }
            out.extend_from_slice(&grp);
        }
        out
    }

    fn gu_name(il: usize, ex: usize) -> String {
        format!("model.llm.layers.{il}.mlp.experts.{ex}.gate_up_proj.weight")
    }

    /// Tiny layout with the gate_up experts of `layers` stored as qt49 (and listed, or not).
    fn with_qt49(
        layers: &[usize],
        list: bool,
    ) -> (crate::config::Inkling2Config, HashMap<String, RawTensor>) {
        let mut cfg = tiny_cfg();
        let mut map = build(&cfg);
        for &il in layers {
            for ex in 0..cfg.n_experts {
                let name = gu_name(il, ex);
                put(
                    &mut map,
                    &name,
                    49,
                    &[2 * cfg.inter, cfg.n_embd],
                    sym_qt49(2 * cfg.inter, cfg.n_embd, il + ex),
                );
            }
        }
        if list {
            cfg.qt49.gate_up = layers.to_vec();
        }
        (cfg, map)
    }

    fn err_of(cfg: &crate::config::Inkling2Config, map: &HashMap<String, RawTensor>) -> String {
        certify_xts(map, cfg, XtsTier::Xt)
            .err()
            .expect("certification must fail")
    }

    #[test]
    fn a_listed_qt49_gate_up_layer_certifies_and_carries_its_wire() {
        let (cfg, map) = with_qt49(&[1], true);
        let cert = certify_xts(&map, &cfg, XtsTier::Xt).unwrap();
        assert_eq!(cert.symmetric_layers(), 2);
        assert_eq!(
            cert.layers.iter().map(|l| l.gate_up_qt).collect::<Vec<_>>(),
            [44, 49]
        );
        assert!(cert.layers.iter().all(|l| l.experts_symmetric));
        // every layer qt49 is fine too; none is the qt44 artifact
        let (cfg, map) = with_qt49(&[0, 1], true);
        assert_eq!(
            certify_xts(&map, &cfg, XtsTier::Xt)
                .unwrap()
                .layers
                .iter()
                .filter(|l| l.gate_up_qt == 49)
                .count(),
            2
        );
        let cfg = tiny_cfg();
        assert!(certify_xts(&build(&cfg), &cfg, XtsTier::Xt)
            .unwrap()
            .layers
            .iter()
            .all(|l| l.gate_up_qt == 44));
    }

    #[test]
    fn qt49_outside_the_manifest_or_manifest_without_qt49_is_refused() {
        // qt49 tensors, nothing listed
        let (cfg, map) = with_qt49(&[1], false);
        let e = err_of(&cfg, &map);
        assert!(e.contains("layer 1") && e.contains("not listed"), "{e}");
        // listed layer whose tensors are qt44
        let (mut cfg, map) = with_qt49(&[], false);
        cfg.qt49.gate_up = vec![1];
        let e = err_of(&cfg, &map);
        assert!(e.contains("layer 1") && e.contains("is listed"), "{e}");
        // a listed layer past the model
        let (mut cfg, map) = with_qt49(&[1], true);
        cfg.qt49.gate_up = vec![1, 5];
        assert!(err_of(&cfg, &map).contains("layer 5"));
    }

    #[test]
    fn a_mixed_gate_up_table_is_refused() {
        let (cfg, mut map) = with_qt49(&[1], true);
        // expert 1 of the listed layer goes back to qt44
        put(
            &mut map,
            &gu_name(1, 1),
            44,
            &[2 * cfg.inter, cfg.n_embd],
            xts_tests::sym_qt44(2 * cfg.inter, cfg.n_embd, 1),
        );
        let e = err_of(&cfg, &map);
        assert!(
            e.contains("layer 1") && e.contains("mixes quant types"),
            "{e}"
        );
    }

    #[test]
    fn asymmetric_or_malformed_qt49_groups_are_rejected_by_name() {
        let name = gu_name(1, 1);
        // z no longer -4 d (group 1 half 1)
        let (cfg, mut map) = with_qt49(&[1], true);
        let t = map.get_mut(&name).unwrap();
        let at = MQ3V2_GROUP_BYTES + 4;
        let d = u16::from_le_bytes([t.data[at], t.data[at + 1]]);
        assert_ne!(d & 0x7FFF, 0, "fixture: group 1 half 1 has a live scale");
        t.data[at + 2..at + 4].copy_from_slice(&f16b(0.5).to_le_bytes());
        let e = err_of(&cfg, &map);
        assert!(
            e.contains(&name) && e.contains("group 1 half 1") && e.contains("not symmetric qt49"),
            "{e}"
        );
        // negative d
        let (cfg, mut map) = with_qt49(&[1], true);
        let t = map.get_mut(&name).unwrap();
        t.data[1] |= 0x80;
        assert!(err_of(&cfg, &map).contains("group 0 half 0"));
        // d == 0 with a code other than 4: find the first d == 0 half and break its payload
        let (cfg, mut map) = with_qt49(&[1], true);
        let t = map.get_mut(&name).unwrap();
        let (g, h) = (0..t.data.len() / MQ3V2_GROUP_BYTES)
            .flat_map(|g| [(g, 0usize), (g, 1)])
            .find(|&(g, h)| {
                let at = g * MQ3V2_GROUP_BYTES + 4 * h;
                t.data[at] == 0 && t.data[at + 1] == 0
            })
            .expect("fixture has a zero-scale half");
        t.data[g * MQ3V2_GROUP_BYTES + 8 + 48 * h] = 0x25;
        let e = err_of(&cfg, &map);
        assert!(
            e.contains(&format!("group {g} half {h}")) && e.contains("codes are not all 4"),
            "{e}"
        );
        // z = +0 on a zero-scale half is the reader's accepted spelling
        let (cfg, mut map) = with_qt49(&[1], true);
        let t = map.get_mut(&name).unwrap();
        let (g, h) = (0..t.data.len() / MQ3V2_GROUP_BYTES)
            .flat_map(|g| [(g, 0usize), (g, 1)])
            .find(|&(g, h)| {
                let at = g * MQ3V2_GROUP_BYTES + 4 * h;
                t.data[at] == 0 && t.data[at + 1] == 0
            })
            .unwrap();
        let at = g * MQ3V2_GROUP_BYTES + 4 * h + 2;
        t.data[at..at + 2].copy_from_slice(&0u16.to_le_bytes());
        certify_xts(&map, &cfg, XtsTier::Xt).unwrap();
    }

    #[test]
    fn qt49_is_refused_everywhere_but_routed_gate_up() {
        // the down site
        let (cfg, mut map) = with_qt49(&[1], true);
        let dn = "model.llm.layers.0.mlp.experts.0.down_proj.weight";
        map.get_mut(dn).unwrap().info.quant_type = 49;
        let e = err_of(&cfg, &map);
        assert!(
            e.contains("layer 0")
                && e.contains("expert 0 down_proj is qt49")
                && e.contains("requires qt44 for down_proj"),
            "{e}"
        );
        // a dense projection
        let (cfg, mut map) = with_qt49(&[1], true);
        let wq = "model.llm.layers.0.attn.wq_du.weight";
        map.get_mut(wq).unwrap().info.quant_type = 49;
        assert!(err_of(&cfg, &map).contains(wq));
        // a stray tensor
        let (cfg, mut map) = with_qt49(&[1], true);
        put(
            &mut map,
            "model.llm.layers.0.stray.weight",
            49,
            &[1, 256],
            vec![0; MQ3V2_GROUP_BYTES],
        );
        assert!(err_of(&cfg, &map).contains("only routed-expert gate_up tensors may be qt49"));
    }

    #[test]
    fn gate_up_names_are_exactly_the_weights_not_the_sidecars() {
        assert_eq!(routed_gate_up_unit(&gu_name(7, 31)), Some((7, 31)));
        for no in [
            "model.llm.layers.7.mlp.experts.31.gate_up_proj.awq_scale.weight",
            "model.llm.layers.7.mlp.experts.31.down_proj.weight",
            "model.llm.layers.7.mlp.gate.weight",
            "model.llm.layers.x.mlp.experts.31.gate_up_proj.weight",
            "model.llm.embed.weight",
        ] {
            assert_eq!(routed_gate_up_unit(no), None, "{no}");
        }
    }
}
