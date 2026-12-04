// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2-Mini (arch 24) `mq4-xts` artifact layout `qt44-padded-awq-v1`.
//!
//! One layout shared by the RTN control **B** (`--arch-id 24 --format mq4v2
//! --tier xt --mq4v2-symmetric`) and the H2 artifact **C**
//! (`--input B.hfq --mq4v2-final-codes RECORDS --output C.hfq`):
//!
//! | tensor | qt | shape | AWQ sidecar |
//! |---|---|---|---|
//! | `layers.L.attn.{wq_du,wk_dv,wv_dv,wr_du,gate_attn,wo_ud}.weight` | 44 sym | A's `[M,K]` | `[K]` |
//! | `layers.L.mlp.experts.e.gate_up_proj.weight` | 44 sym | `[2*inter, hidden]` | `[hidden]` |
//! | `layers.L.mlp.experts.e.down_proj.weight` | 44 sym | `[hidden, 1280]` (logical K 1152, zero tail **before** FWHT) | `[1280]`, tail 1.0 |
//! | `layers.L.mlp.gate.weight` (router) | 1 (F16 from source) | `[experts, hidden]` | none |
//! | `embed.weight` | 44 affine (xt) / 44 symmetric (base), never a sidecar | `[vocab, hidden]` | none |
//! | `unembed.weight` | 44 symmetric RTN | `[vocab, hidden]` | none |
//!
//! The D5 slow rung (`--tier base --mq5v2-symmetric --format mq5v2`) keeps
//! this table's shape with the body at qt48 (`qt48-padded-awq-v1`, 168 B
//! container, mid-16 symmetric grid): dense/attn + routed experts as qt48
//! symmetric + AWQ sidecars, routers F16, embed and unembed qt48 symmetric
//! (`embed+lm_head`). It rides the explicit F16-control path (no new grouped
//! GEMM; the fast grouped core is a required follow-up, not this rung).
//! There is no D5 `xt` rung: the keeper rule (head = max(body, 44)) refuses
//! the below-width-head shape at write time, so only `base` mints at qt48.
//!
//! The D6 slow rung (`--tier base --mq3v2-symmetric --format mq3v2`) keeps
//! the same shape with the body at qt49 (`qt49-padded-awq-v1`, 104 B
//! container, mid-4 symmetric grid): dense/attn + routed experts as qt49
//! symmetric + AWQ sidecars, routers F16, embed and unembed qt49 symmetric.
//! Same F16-control execution contract as D5 (functional slow rung
//! explicit/non-default, gate deferred, fast grouped core follow-up).
//! There is no D6 `xt` rung either (same keeper rule; the on-disk `mq3-xt`
//! grandfathered artifact still loads under the loader cert, but no new
//! below-width-head file mints).
//!
//! The MQ6 rung (`--tier base --mq6v2-symmetric --format mq6v2`) keeps the
//! same shape with the body at qt47 (`qt47-padded-awq-v1`, 200 B container,
//! mid-32 symmetric grid). It mints two arms: the xts arm (`--dense-qt44`,
//! dense stays qt44 while experts ride qt47) and the uniform arm (no flag,
//! dense follows the qt47 body width). Same F16-control execution contract
//! as D5/D6; there is no MQ6 `xt` rung (same keeper rule).
//!
//! The sidecars are all-ones F16 in B (a real S=1 RTN control) and H2's `S` in
//! C. Every other tensor is whatever the legacy arch-24 path emits.
//!
//! ## Rung map (arch-24 concrete; `pro` is provisional)
//!
//! Rungs name a ladder position (`ladder.md` §2), not a tensor list. Mapped
//! onto this substrate via the existing `--tier` machinery:
//!
//! | rung | flag | embed | unembed | dense / experts | routers |
//! |---|---|---|---|---|
//! | `xt` | `--tier xt` | qt44 **affine** (incumbent encoder) | qt44 symmetric | qt44 symmetric + AWQ sidecars | F16 |
//! | `base` | `--tier base` | qt44 **symmetric** | qt44 symmetric | qt44 symmetric + AWQ sidecars | F16 |
//! | `xt-mq5` (D5) | n/a (refused) | — | — | — | — |
//! | `base-mq5` (D5) | `--tier base --mq5v2-symmetric --format mq5v2` | qt48 **symmetric** | qt48 symmetric | qt48 symmetric + AWQ sidecars | F16 |
//! | `xt-mq3` (D6) | n/a (refused) | — | — | — | — |
//! | `base-mq3` (D6) | `--tier base --mq3v2-symmetric --format mq3v2` | qt49 **symmetric** | qt49 symmetric | qt49 symmetric + AWQ sidecars | F16 |
//! | `base-mq6` (MQ6 uniform) | `--tier base --mq6v2-symmetric --format mq6v2` | qt47 **symmetric** | qt47 symmetric | qt47 symmetric + AWQ sidecars | F16 |
//! | `xts-mq6` (MQ6 split) | `--tier base --mq6v2-symmetric --format mq6v2 --dense-qt44` | qt47 **symmetric** | qt47 symmetric | qt44 dense + qt47 experts, AWQ sidecars | F16 |
//! | `pro` | `--tier pro` | **refused** (stubbed): the MoE `pro` role is a maintainer decision (tiers plan §5.4 draft PR) |
//!
//! `base` is the matched-tier symmetric control for the Lloyd-vs-symmetric
//! KLD gate: same role map as the `mq4l-experts` base-tier file (which keeps
//! routers/embed/unembed/dense at base width), with the symmetric+AWQ body in
//! place of affine-dense + Lloyd experts. `xt` and `base` differ **only** in
//! the embed container, so both ride the identical loader/prefill/decode fast
//! path with no new kernels.
//!
//! `shortcut: embed stays qt44 (the packed embed row path decodes qt44
//! only); the Q8 embed lift waits on an embed row path that supports it.`

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use hipfire_quantize::float16::{f16_to_f32, f32_to_f16};
use hipfire_runtime::hfq::{HfqFile as RuntimeHfqFile, HfqTensorInfo};
use rayon::prelude::*;

use crate::hfq::{HfqTensor, QuantType};
use crate::quant_fwht::{
    gen_fwht_signs, quantize_mq4g256v2, quantize_mq4g256v2_symmetric, quantize_mq5g256v2_symmetric,
    quantize_mq6g256v2_symmetric, MQ4V2_GROUP_BYTES, MQ5V2_GROUP_BYTES, MQ6V2_GROUP_BYTES,
};
use crate::quant_mq::{quantize_mq3g256v2_symmetric, MQ3V2_GROUP_BYTES};

pub(crate) const ARCH_ID: u32 = 24;
/// Layout name of the qt44 body (D1 `xt`/`base` rungs; the H2 final-code path).
pub(crate) const LAYOUT_NAME: &str = "qt44-padded-awq-v1";
/// Layout name of the qt48 body (D5 `base` slow rung: same census and
/// role map shape, 168 B container, mid-16 symmetric grid).
pub(crate) const LAYOUT_NAME_MQ5: &str = "qt48-padded-awq-v1";
/// Layout name of the qt49 body (D6 `base` slow rung: same census and
/// role map shape, 104 B container, mid-4 symmetric grid).
pub(crate) const LAYOUT_NAME_MQ3: &str = "qt49-padded-awq-v1";
/// Layout name of the qt47 body (MQ6 rung: same census and role map shape,
/// 200 B container, mid-32 symmetric grid).
pub(crate) const LAYOUT_NAME_MQ6: &str = "qt47-padded-awq-v1";
pub(crate) const LAYOUT_KEY: &str = "hipfire_inkling2_mq4_layout";
pub(crate) const MANIFEST_KEY: &str = "hipfire_inkling2_quant_manifest";
pub(crate) const CALIBRATION_RTN: &str = "rtn-s1";
pub(crate) const CALIBRATION_H2: &str = "h2-v1";
/// Total tensor count of the real Inkling-2-Mini B/C artifact.
pub(crate) const MINI_TOTAL_TENSORS: usize = 13_078;
const ONE_F16: u16 = 0x3C00;
const ROWS_PER_UNIT: usize = 32;

/// Geometry of one XTS artifact. `Layout::mini()` is the real model; tests use
/// a miniature with the same structure. `qt` is the body width: 44 (D1, 136 B
/// groups), 48 (D5, 168 B groups) or 49 (D6, 104 B groups).
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    pub(crate) layers: usize,
    pub(crate) experts: usize,
    pub(crate) hidden: usize,
    /// Routed expert intermediate width = logical K of `down_proj`.
    pub(crate) inter: usize,
    /// Physical (padded) K of `down_proj`.
    pub(crate) down_k_phys: usize,
    pub(crate) vocab: usize,
    /// Body quant type of the calibrated tensors (44, 47, 48 or 49).
    pub(crate) qt: u8,
    /// Wire quant type of the six dense attention projections of every layer.
    /// Uniform rungs carry `dense_qt == qt`; the dense-A8 rung keeps dense at
    /// qt44 under a qt48/qt49 expert body (`--dense-qt44`).
    pub(crate) dense_qt: u8,
    /// `(leaf, M, K)` of the six calibrated attention projections.
    pub(crate) attn: [(&'static str, usize, usize); 6],
}

impl Layout {
    /// Real-model geometry with the qt44 body (D1 rungs).
    pub(crate) fn mini() -> Self {
        Self {
            layers: 24,
            experts: 128,
            hidden: 2304,
            inter: 1152,
            down_k_phys: 1280,
            vocab: 201_024,
            qt: 44,
            dense_qt: 44,
            attn: [
                ("wq_du", 3072, 2304),
                ("wk_dv", 1024, 2304),
                ("wv_dv", 1024, 2304),
                ("wr_du", 384, 2304),
                ("gate_attn", 3072, 2304),
                ("wo_ud", 2304, 3072),
            ],
        }
    }

    /// Real-model geometry with the qt48 body (D5 slow rungs).
    pub(crate) fn mini_mq5() -> Self {
        Self {
            qt: 48,
            dense_qt: 48,
            ..Self::mini()
        }
    }

    /// Real-model geometry with the qt49 body (D6 slow rungs).
    pub(crate) fn mini_mq3() -> Self {
        Self {
            qt: 49,
            dense_qt: 49,
            ..Self::mini()
        }
    }

    /// Real-model geometry with the qt47 body (MQ6 rung).
    pub(crate) fn mini_mq6() -> Self {
        Self {
            qt: 47,
            dense_qt: 47,
            ..Self::mini()
        }
    }

    /// Layout (metadata) name of this width's body.
    pub(crate) fn layout_name(&self) -> &'static str {
        if self.qt == 47 {
            LAYOUT_NAME_MQ6
        } else if self.qt == 48 {
            LAYOUT_NAME_MQ5
        } else if self.qt == 49 {
            LAYOUT_NAME_MQ3
        } else {
            LAYOUT_NAME
        }
    }

    /// Wire group bytes of this width's container (136, 168, 104 or 200).
    pub(crate) fn group_bytes(&self) -> usize {
        if self.qt == 47 {
            MQ6V2_GROUP_BYTES
        } else if self.qt == 48 {
            MQ5V2_GROUP_BYTES
        } else if self.qt == 49 {
            MQ3V2_GROUP_BYTES
        } else {
            MQ4V2_GROUP_BYTES
        }
    }

    /// Wire quant type of this width's body.
    pub(crate) fn body_quant(&self) -> QuantType {
        quant_type_for(self.qt)
    }

    /// Wire quant type of the dense attention projections (`dense_qt`, qt44 on
    /// the dense-A8 rung).
    pub(crate) fn dense_quant(&self) -> QuantType {
        quant_type_for(self.dense_qt)
    }

    pub(crate) fn sidecars(&self) -> usize {
        self.layers * (self.attn.len() + 2 * self.experts)
    }

    fn attn_name(&self, layer: usize, leaf: &str) -> String {
        format!("model.llm.layers.{layer}.attn.{leaf}.weight")
    }
    fn gate_up_name(&self, layer: usize, e: usize) -> String {
        format!("model.llm.layers.{layer}.mlp.experts.{e}.gate_up_proj.weight")
    }
    fn down_name(&self, layer: usize, e: usize) -> String {
        format!("model.llm.layers.{layer}.mlp.experts.{e}.down_proj.weight")
    }
    fn router_name(&self, layer: usize) -> String {
        format!("model.llm.layers.{layer}.mlp.gate.weight")
    }

    /// The calibrated (qt44 + sidecar) tensors: `(name, M, K_physical)`, in a
    /// fixed order.
    pub(crate) fn calibrated(&self) -> Vec<(String, usize, usize)> {
        let mut out = Vec::with_capacity(self.sidecars());
        for l in 0..self.layers {
            for &(leaf, m, k) in &self.attn {
                out.push((self.attn_name(l, leaf), m, k));
            }
            for e in 0..self.experts {
                out.push((self.gate_up_name(l, e), 2 * self.inter, self.hidden));
                out.push((self.down_name(l, e), self.hidden, self.down_k_phys));
            }
        }
        out
    }

    fn is_down(&self, name: &str) -> bool {
        name.ends_with(".down_proj.weight")
    }
}

/// Wire quant type of a rung width: 47 → MQ6G256V2, 48 → MQ5G256V2, 49 → MQ3G256V2, else qt44.
pub(crate) fn quant_type_for(qt: u8) -> QuantType {
    if qt == 47 {
        QuantType::MQ6G256V2
    } else if qt == 48 {
        QuantType::MQ5G256V2
    } else if qt == 49 {
        QuantType::MQ3G256V2
    } else {
        QuantType::MQ4G256V2
    }
}

/// Router matrices: `model.llm.layers.N.mlp.gate.weight` (never the bias).
pub(crate) fn is_router(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("model.llm.layers.") else {
        return false;
    };
    let Some((layer, tail)) = rest.split_once('.') else {
        return false;
    };
    !layer.is_empty() && layer.bytes().all(|b| b.is_ascii_digit()) && tail == "mlp.gate.weight"
}

pub(crate) fn is_embed(name: &str) -> bool {
    name == "model.llm.embed.weight"
}

pub(crate) fn is_unembed(name: &str) -> bool {
    name == "model.llm.unembed.weight"
}

/// `Some(K)` when `name` is one of the six calibrated attention projections.
pub(crate) fn attn_site_k(layout: &Layout, name: &str) -> Option<usize> {
    let rest = name.strip_prefix("model.llm.layers.")?;
    let (layer, tail) = rest.split_once('.')?;
    if layer.is_empty() || !layer.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let leaf = tail.strip_prefix("attn.")?.strip_suffix(".weight")?;
    layout
        .attn
        .iter()
        .find(|(l, _, _)| *l == leaf)
        .map(|&(_, _, k)| k)
}

/// All-ones F16 sidecar payload of length `n`.
pub(crate) fn unit_sidecar_f16(n: usize) -> Vec<u8> {
    let one = ONE_F16.to_le_bytes();
    let mut v = Vec::with_capacity(2 * n);
    for _ in 0..n {
        v.extend_from_slice(&one);
    }
    v
}

fn sidecar_tensor(weight_name: &str, k: usize) -> HfqTensor {
    HfqTensor {
        name: crate::pipeline::awq_sidecar_name(weight_name),
        quant_type: QuantType::F16,
        shape: vec![k as u32],
        group_size: 0,
        data: unit_sidecar_f16(k),
        spilled_len: 0,
    }
}

/// Quantize `rows x k` (zero-padded on the right to `phys`) onto the body's
/// width (`qt` 44, 47, 48 or 49). The padding is applied to the F32 row **before**
/// the FWHT, so the last 256-group of a padded row mixes real and zero
/// coordinates. `symmetric = false` is the incumbent affine encoder (qt44
/// `xt` embed only; no affine qt48/qt49 rung exists).
pub(crate) fn quantize_padded_rows(
    data: &[f32],
    rows: usize,
    k: usize,
    phys: usize,
    symmetric: bool,
    qt: u8,
) -> Vec<u8> {
    assert!(phys >= k && phys % 256 == 0, "bad padded K {k} -> {phys}");
    assert_eq!(data.len(), rows * k);
    let s1 = gen_fwht_signs(42, 256);
    let s2 = gen_fwht_signs(1042, 256);
    let encode = |unit: &[f32], unit_rows: usize| -> Vec<u8> {
        match (qt, symmetric) {
            (44, true) => quantize_mq4g256v2_symmetric(unit, unit_rows, phys, &s1, &s2),
            (44, false) => quantize_mq4g256v2(unit, unit_rows, phys, &s1, &s2),
            (47, true) => quantize_mq6g256v2_symmetric(unit, unit_rows, phys, &s1, &s2),
            (47, false) => {
                panic!("inkling2: no affine qt47 encoder rung (qt47 is symmetric-only)")
            }
            (48, true) => quantize_mq5g256v2_symmetric(unit, unit_rows, phys, &s1, &s2),
            (48, false) => {
                panic!("inkling2: no affine qt48 encoder rung (qt48 is symmetric-only)")
            }
            (49, true) => quantize_mq3g256v2_symmetric(unit, unit_rows, phys, &s1, &s2),
            (49, false) => {
                panic!("inkling2: no affine qt49 encoder rung (qt49 is symmetric-only)")
            }
            _ => panic!("inkling2: body width qt={qt} is not a rung width (44/47/48/49)"),
        }
    };
    let units = rows.div_ceil(ROWS_PER_UNIT);
    let parts: Vec<Vec<u8>> = (0..units)
        .into_par_iter()
        .map(|u| {
            let r0 = u * ROWS_PER_UNIT;
            let r1 = (r0 + ROWS_PER_UNIT).min(rows);
            if phys == k {
                encode(&data[r0 * k..r1 * k], r1 - r0)
            } else {
                let mut padded = vec![0.0f32; (r1 - r0) * phys];
                for (i, r) in (r0..r1).enumerate() {
                    padded[i * phys..i * phys + k].copy_from_slice(&data[r * k..(r + 1) * k]);
                }
                encode(&padded, r1 - r0)
            }
        })
        .collect();
    parts.concat()
}

fn qt_tensor(name: &str, rows: usize, phys: usize, data: Vec<u8>, qt: QuantType) -> HfqTensor {
    HfqTensor {
        name: name.to_string(),
        quant_type: qt,
        shape: vec![rows as u32, phys as u32],
        group_size: 256,
        data,
        spilled_len: 0,
    }
}

/// Verify the symmetric headers of an encoded body tensor for its width.
fn verify_body(name: &str, data: &[u8], qt: u8) -> Result<(), String> {
    if qt == 47 {
        crate::raon::verify_symmetric_headers_mq6(name, data)?;
    } else if qt == 48 {
        crate::raon::verify_symmetric_headers_mq5(name, data)?;
    } else if qt == 49 {
        crate::raon::verify_symmetric_headers_mq3(name, data)?;
    } else {
        crate::raon::verify_symmetric_headers(name, data)?;
    }
    Ok(())
}

/// Calibrated attention projection: symmetric body-qt + all-ones sidecar.
pub(crate) fn encode_attn(
    layout: &Layout,
    name: &str,
    data: &[f32],
    rows: usize,
    k: usize,
) -> Result<Vec<HfqTensor>, String> {
    // Dense rides `dense_qt` (qt44 on the dense-A8 rung), not the body width.
    let q = quantize_padded_rows(data, rows, k, k, true, layout.dense_qt);
    verify_body(name, &q, layout.dense_qt)?;
    Ok(vec![
        qt_tensor(name, rows, k, q, layout.dense_quant()),
        sidecar_tensor(name, k),
    ])
}

/// Embedding: body-qt with no sidecar. `xt` keeps the incumbent affine
/// encoder (bytes equal A's, qt44 only); `base` (and every D5/D6 rung) encodes
/// symmetric so the rung carries the symmetric body on every weight role.
/// The global symmetric request must not reach the affine `xt` tensor, and
/// the symmetric arm is verified at encode time.
pub(crate) fn encode_embed(
    layout: &Layout,
    name: &str,
    data: &[f32],
    rows: usize,
    k: usize,
    symmetric: bool,
) -> Result<Vec<HfqTensor>, String> {
    let q = quantize_padded_rows(data, rows, k, k, symmetric, layout.qt);
    if symmetric {
        verify_body(name, &q, layout.qt)?;
    }
    Ok(vec![qt_tensor(name, rows, k, q, layout.body_quant())])
}

/// Unembedding: symmetric RTN at `qt` (the rung's unembed width: 44 on D1
/// rungs, 48/49/47 on the lifted `base` rungs — the keeper rule refuses a
/// below-width head, so no lifted `xt` width mints), no sidecar.
pub(crate) fn encode_unembed(
    name: &str,
    data: &[f32],
    rows: usize,
    k: usize,
    qt: u8,
) -> Result<Vec<HfqTensor>, String> {
    let body = quantize_padded_rows(data, rows, k, k, true, qt);
    verify_body(name, &body, qt)?;
    let quant = quant_type_for(qt);
    Ok(vec![qt_tensor(name, rows, k, body, quant)])
}

/// All routed experts of one stacked tensor. For `w13`, `f32_all` is the
/// converter's `[gate0, up0, gate1, up1, ...]` row order per expert and is
/// regrouped here to `[gate..., up...]`; `w2` is zero-padded to the physical K.
///
/// Emits, per expert, the symmetric body-qt weight followed by its sidecar.
pub(crate) fn encode_experts(
    layout: &Layout,
    base: &str,
    f32_all: &[f32],
    experts: usize,
    rows: usize,
    cols: usize,
    is_w13: bool,
) -> Result<Vec<HfqTensor>, String> {
    let per_expert = rows * cols;
    if f32_all.len() != experts * per_expert {
        return Err(format!(
            "{base}: dequantized length {} != {experts}*{rows}*{cols}",
            f32_all.len()
        ));
    }
    if is_w13 && (rows != 2 * layout.inter || cols != layout.hidden) {
        return Err(format!(
            "{base}: w13 is [{rows},{cols}], layout expects [{},{}]",
            2 * layout.inter,
            layout.hidden
        ));
    }
    if !is_w13 && (rows != layout.hidden || cols != layout.inter) {
        return Err(format!(
            "{base}: w2 is [{rows},{cols}], layout expects [{},{}]",
            layout.hidden, layout.inter
        ));
    }
    let leaf = if is_w13 { "gate_up_proj" } else { "down_proj" };
    let phys = if is_w13 { cols } else { layout.down_k_phys };
    let s1 = gen_fwht_signs(42, 256);
    let s2 = gen_fwht_signs(1042, 256);
    let body_qt = layout.body_quant();
    let per: Vec<[HfqTensor; 2]> = (0..experts)
        .into_par_iter()
        .map(|e| {
            let src = &f32_all[e * per_expert..(e + 1) * per_expert];
            let name = format!("{base}.experts.{e}.{leaf}.weight");
            let q = if is_w13 {
                // Converter stores w13 rows as [gate0, up0, gate1, up1, ...];
                // the loader expects [gate..., up...] of shape [2*inter, hidden].
                let inter = rows / 2;
                let mut grouped = vec![0.0f32; per_expert];
                for j in 0..inter {
                    grouped[j * cols..(j + 1) * cols]
                        .copy_from_slice(&src[(2 * j) * cols..(2 * j + 1) * cols]);
                    grouped[(inter + j) * cols..(inter + j + 1) * cols]
                        .copy_from_slice(&src[(2 * j + 1) * cols..(2 * j + 2) * cols]);
                }
                if layout.qt == 47 {
                    quantize_mq6g256v2_symmetric(&grouped, rows, cols, &s1, &s2)
                } else if layout.qt == 48 {
                    quantize_mq5g256v2_symmetric(&grouped, rows, cols, &s1, &s2)
                } else if layout.qt == 49 {
                    quantize_mq3g256v2_symmetric(&grouped, rows, cols, &s1, &s2)
                } else {
                    quantize_mq4g256v2_symmetric(&grouped, rows, cols, &s1, &s2)
                }
            } else {
                let mut padded = vec![0.0f32; rows * phys];
                for r in 0..rows {
                    padded[r * phys..r * phys + cols]
                        .copy_from_slice(&src[r * cols..(r + 1) * cols]);
                }
                if layout.qt == 47 {
                    quantize_mq6g256v2_symmetric(&padded, rows, phys, &s1, &s2)
                } else if layout.qt == 48 {
                    quantize_mq5g256v2_symmetric(&padded, rows, phys, &s1, &s2)
                } else if layout.qt == 49 {
                    quantize_mq3g256v2_symmetric(&padded, rows, phys, &s1, &s2)
                } else {
                    quantize_mq4g256v2_symmetric(&padded, rows, phys, &s1, &s2)
                }
            };
            [
                qt_tensor(&name, rows, phys, q, body_qt),
                sidecar_tensor(&name, phys),
            ]
        })
        .collect();
    for pair in &per {
        verify_body(&pair[0].name, &pair[0].data, layout.qt)?;
    }
    Ok(per.into_iter().flatten().collect())
}

// ── metadata ────────────────────────────────────────────────────────────────

pub(crate) fn manifest_value(layout: &Layout, calibration: &str) -> serde_json::Value {
    serde_json::json!({
        "down_k_logical": layout.inter,
        "down_k_physical": layout.down_k_phys,
        "awq_sidecars": layout.sidecars(),
        "dense_qt": layout.dense_qt,
        "calibration": calibration,
    })
}

/// Stamp the typed layout hint and quant manifest for a freshly written B.
/// The layout name rides the width (`qt44-padded-awq-v1` / `qt48-padded-awq-v1`
/// / `qt49-padded-awq-v1`).
pub(crate) fn stamp_metadata(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    layout: &Layout,
) {
    obj.insert(LAYOUT_KEY.to_string(), layout.layout_name().into());
    obj.insert(
        MANIFEST_KEY.to_string(),
        manifest_value(layout, CALIBRATION_RTN),
    );
}

// ── template validation ─────────────────────────────────────────────────────

/// Name/qt/shape/group view of one tensor-index entry.
pub(crate) struct Entry<'a> {
    pub(crate) name: &'a str,
    pub(crate) qt: u8,
    pub(crate) shape: &'a [u32],
    pub(crate) group: u32,
}

impl<'a> From<&'a HfqTensorInfo> for Entry<'a> {
    fn from(t: &'a HfqTensorInfo) -> Self {
        Entry {
            name: &t.name,
            qt: t.quant_type,
            shape: &t.shape,
            group: t.group_size,
        }
    }
}

impl<'a> From<&'a HfqTensor> for Entry<'a> {
    fn from(t: &'a HfqTensor) -> Self {
        Entry {
            name: &t.name,
            qt: t.quant_type as u8,
            shape: &t.shape,
            group: t.group_size,
        }
    }
}

/// Certify the body census: exactly the calibrated body-qt+sidecar pairs, the
/// rung's embed/unembed without sidecars, F16 routers, and nothing else
/// quantized (no qt13 / stray body tensor / orphan sidecar).
///
/// Keeper rule: the head rides at least the body width (`unembed_qt` is
/// `max(body_qt, 44)`, so the D5/D6 `xt` below-width-head shape is refused
/// at write time — mint `base`, not `xt`, at a lifted width).
///
/// Dense-A8 rung: the six attention projections ride `dense_qt` (qt44 under a
/// qt48/qt49 body) instead of the body width; experts, embed and the census
/// shape are unchanged.
pub(crate) fn check_template(
    layout: &Layout,
    entries: &[Entry<'_>],
    _base: bool,
) -> Result<(), String> {
    let body_qt = layout.qt;
    let unembed_qt = body_qt.max(44);
    let mut by_name: HashMap<&str, &Entry<'_>> = HashMap::with_capacity(entries.len());
    for e in entries {
        if by_name.insert(e.name, e).is_some() {
            return Err(format!("XTS type map has duplicate tensor `{}`", e.name));
        }
    }
    let mismatch = |what: &str, e: &Entry<'_>, want: &str| -> String {
        format!(
            "XTS type map: {what} `{}` is qt={} shape={:?} group_size={}, expected {want}",
            e.name, e.qt, e.shape, e.group
        )
    };
    let mut body_expected = BTreeSet::new();
    let mut sidecar_expected = BTreeSet::new();
    for (name, m, k) in layout.calibrated() {
        // Attention projections ride the dense width (qt44 on the dense-A8
        // rung); every other calibrated tensor rides the body width.
        let want_qt = if attn_site_k(layout, &name).is_some() {
            layout.dense_qt
        } else {
            body_qt
        };
        let e = by_name
            .get(name.as_str())
            .ok_or_else(|| format!("XTS type map is missing calibrated tensor `{name}`"))?;
        if e.qt != want_qt || e.group != 256 || e.shape != [m as u32, k as u32] {
            return Err(mismatch(
                "tensor",
                e,
                &format!("qt={want_qt} [{m},{k}] group_size=256"),
            ));
        }
        let sc = crate::pipeline::awq_sidecar_name(&name);
        let s = by_name
            .get(sc.as_str())
            .ok_or_else(|| format!("XTS type map is missing AWQ sidecar `{sc}`"))?;
        if s.qt != QuantType::F16 as u8 || s.group != 0 || s.shape != [k as u32] {
            return Err(mismatch("sidecar", s, &format!("qt=1 [{k}] group_size=0")));
        }
        body_expected.insert(name);
        sidecar_expected.insert(sc);
    }
    let hidden = layout.hidden as u32;
    // Token IO: the embed rides the body width at every rung; the unembed
    // rides the keeper width (head = max(body, 44), so the body width at
    // every minted rung).
    for (name, label, want_qt) in [
        ("model.llm.embed.weight", "embed", body_qt),
        ("model.llm.unembed.weight", "unembed", unembed_qt),
    ] {
        let e = by_name
            .get(name)
            .ok_or_else(|| format!("XTS type map is missing `{name}`"))?;
        if e.qt != want_qt || e.group != 256 || e.shape != [layout.vocab as u32, hidden] {
            return Err(mismatch(
                label,
                e,
                &format!(
                    "qt={want_qt} [{},{}] group_size=256",
                    layout.vocab, layout.hidden
                ),
            ));
        }
        let sc = crate::pipeline::awq_sidecar_name(name);
        if by_name.contains_key(sc.as_str()) {
            return Err(format!("XTS type map: `{name}` must not carry a sidecar"));
        }
        body_expected.insert(name.to_string());
    }
    for l in 0..layout.layers {
        let name = layout.router_name(l);
        let e = by_name
            .get(name.as_str())
            .ok_or_else(|| format!("XTS type map is missing router `{name}`"))?;
        if e.qt != QuantType::F16 as u8 || e.shape != [layout.experts as u32, hidden] {
            return Err(mismatch(
                "router",
                e,
                &format!("qt=1 [{},{}]", layout.experts, layout.hidden),
            ));
        }
    }
    for e in entries {
        match e.qt {
            qt if qt == body_qt => {
                if !body_expected.contains(e.name) {
                    return Err(format!(
                        "XTS type map has unexpected qt{body_qt} tensor `{}`",
                        e.name
                    ));
                }
            }
            1 => {}
            // Keeper rule: nothing rides off the body width (a below-width
            // head is refused at write time — mint `base`, not `xt`), except
            // the dense-A8 rung's qt44 attention projections.
            other => {
                let dense_ok = layout.dense_qt != body_qt
                    && other == layout.dense_qt
                    && attn_site_k(layout, e.name).is_some()
                    && body_expected.contains(e.name);
                if !dense_ok {
                    return Err(format!(
                        "XTS type map: `{}` has qt={other}; only qt{body_qt}, F16{} are allowed",
                        e.name,
                        if layout.dense_qt != body_qt {
                            " and the qt44 dense-A8 projections"
                        } else {
                            ""
                        },
                    ));
                }
            }
        }
        if e.name.ends_with(".awq_scale.weight") && !sidecar_expected.contains(e.name) {
            return Err(format!("XTS type map has orphan AWQ sidecar `{}`", e.name));
        }
    }
    Ok(())
}

fn require_str(meta: &serde_json::Value, ptr: &str, want: &str) -> Result<(), String> {
    match meta.pointer(ptr).and_then(|v| v.as_str()) {
        Some(got) if got == want => Ok(()),
        Some(got) => Err(format!(
            "input HFQ metadata `{ptr}` is `{got}`, expected `{want}`"
        )),
        None => Err(format!(
            "input HFQ metadata lacks `{ptr}` (expected `{want}`)"
        )),
    }
}

/// Arch-24 arm of the final-code template validation: the typed layout hint,
/// symmetric marker, RTN-control manifest and the full census.
pub(crate) fn validate_template(
    layout: &Layout,
    metadata_json: &str,
    tensors: &[HfqTensorInfo],
) -> Result<(), String> {
    let meta: serde_json::Value = serde_json::from_str(metadata_json)
        .map_err(|e| format!("input HFQ metadata is invalid JSON: {e}"))?;
    let tier = meta
        .pointer("/hipfire_product_tier")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if tier != "xt" && tier != "base" {
        return Err(
            "final-code import requires an HFQ with hipfire_product_tier=`xt` or `base`"
                .to_string(),
        );
    }
    require_str(&meta, "/hipfire_base_format", "mq4v2")
        .map_err(|_| "final-code import requires an MQ4V2 XT source artifact".to_string())?;
    require_str(&meta, &format!("/{LAYOUT_KEY}"), LAYOUT_NAME)?;
    if meta.get("mq4v2.symmetric") != Some(&serde_json::json!(1)) {
        return Err("input HFQ metadata lacks `mq4v2.symmetric` = 1".to_string());
    }
    let manifest = meta
        .get(MANIFEST_KEY)
        .ok_or_else(|| format!("input HFQ metadata lacks `{MANIFEST_KEY}`"))?;
    if manifest.get("down_k_logical") != Some(&serde_json::json!(layout.inter))
        || manifest.get("down_k_physical") != Some(&serde_json::json!(layout.down_k_phys))
        || manifest.get("awq_sidecars") != Some(&serde_json::json!(layout.sidecars()))
    {
        return Err(format!(
            "input HFQ `{MANIFEST_KEY}` geometry {manifest} does not match the layout \
             (down_k {}->{}, {} sidecars)",
            layout.inter,
            layout.down_k_phys,
            layout.sidecars()
        ));
    }
    if manifest.get("calibration").and_then(|v| v.as_str()) != Some(CALIBRATION_RTN) {
        return Err(format!(
            "final-code import needs the `{CALIBRATION_RTN}` control B as input; \
             `{MANIFEST_KEY}.calibration` is {}",
            manifest
                .get("calibration")
                .unwrap_or(&serde_json::Value::Null)
        ));
    }
    let entries: Vec<Entry<'_>> = tensors.iter().map(Entry::from).collect();
    // The H2 import admits qt44 bodies only (D5 files never reach it: they
    // fail the `mq4v2` base-format gate above). Both qt44 rungs share one
    // census, so the rung flag is cosmetic here.
    check_template(layout, &entries, tier == "base")
}

// ── record validation ───────────────────────────────────────────────────────

/// The shared-Q producer group (`wq_du`, `wr_du`, `gate_attn` read one
/// normalized operand and therefore carry one scale vector). K and V are
/// separate.
pub(crate) fn shared_scale_group(name: &str) -> Option<String> {
    for leaf in ["wq_du", "wr_du", "gate_attn"] {
        if let Some(prefix) = name.strip_suffix(&format!("{leaf}.weight")) {
            return Some(format!("{prefix}q_producer"));
        }
    }
    None
}

/// Strict one-to-one mapping of the record names onto the calibrated tensors:
/// refuses missing, extra and (already refused by the loader) duplicate records.
pub(crate) fn check_record_set<'a>(
    layout: &Layout,
    names: impl Iterator<Item = &'a str>,
) -> Result<(), String> {
    let expected: BTreeSet<String> = layout.calibrated().into_iter().map(|(n, _, _)| n).collect();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut extra: Vec<&str> = Vec::new();
    for n in names {
        if !seen.insert(n) {
            return Err(format!("duplicate final-code record for `{n}`"));
        }
        if !expected.contains(n) {
            extra.push(n);
        }
    }
    if !extra.is_empty() {
        return Err(format!(
            "{} final-code record(s) do not name a calibrated XTS tensor, e.g. `{}`",
            extra.len(),
            extra[0]
        ));
    }
    let missing: Vec<&String> = expected
        .iter()
        .filter(|n| !seen.contains(n.as_str()))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "{} of {} calibrated XTS tensors have no final-code record, e.g. `{}`",
            missing.len(),
            expected.len(),
            missing[0]
        ));
    }
    Ok(())
}

/// Per-record arch-24 contract on top of the shared record validation:
/// symmetric `(d, z)` grid and the down S tail.
pub(crate) fn check_record(
    layout: &Layout,
    name: &str,
    m: usize,
    k: usize,
    s_f16: &[u8],
    d_z_f16: &[u8],
) -> Result<(), String> {
    let bits = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let groups = m * (k / 256);
    if d_z_f16.len() != groups * 4 * 2 {
        return Err(format!(
            "{name}: d_z_f16 has {} bytes for {groups} groups",
            d_z_f16.len()
        ));
    }
    for g in 0..groups {
        for half in 0..2 {
            let d_bits = bits(d_z_f16, g * 4 + half * 2);
            let z_bits = bits(d_z_f16, g * 4 + half * 2 + 1);
            let d = f16_to_f32(d_bits);
            if d_bits & 0x8000 != 0 || !d.is_finite() {
                return Err(format!(
                    "{name}: group {g} half {half} scale 0x{d_bits:04x} is negative or non-finite"
                ));
            }
            let want = f32_to_f16(-8.0 * d);
            if z_bits != want {
                return Err(format!(
                    "{name}: group {g} half {half} is not symmetric: d=0x{d_bits:04x} \
                     z=0x{z_bits:04x}, expected z=f16(-8d)=0x{want:04x}"
                ));
            }
        }
    }
    if layout.is_down(name) {
        if k != layout.down_k_phys {
            return Err(format!(
                "{name}: down record K={k}, expected {}",
                layout.down_k_phys
            ));
        }
        for i in layout.inter..k {
            if bits(s_f16, i) != ONE_F16 {
                return Err(format!(
                    "{name}: S_f16[{i}] = 0x{:04x} but the padded tail must be exactly 1.0 (0x3c00)",
                    bits(s_f16, i)
                ));
            }
        }
    }
    Ok(())
}

/// Pack the frozen `(d, z)` grid and codes of one XTS record.
///
/// Zero-scale halves (`d == 0`, `z == 0x8000`) reconstruct 0 whatever their
/// codes. They are canonicalized to the mid code 8, exactly what
/// `quantize_symmetric_half` writes for B's degenerate halves, whatever code
/// (0 or 8) the record carried. The shared packer only accepts code 0 under a
/// zero scale, so those halves are packed as 0 and then patched to 0x88 bytes.
pub(crate) fn pack_final_codes(
    m: usize,
    k: usize,
    d_z_f16: &[u8],
    codes: &[u8],
) -> Result<Vec<u8>, String> {
    let groups = m * (k / 256);
    let zero_half = |g: usize, half: usize| {
        let i = (g * 4 + half * 2) * 2;
        d_z_f16[i] == 0 && d_z_f16[i + 1] == 0
    };
    let mut zeroed: Option<Vec<u8>> = None;
    for g in 0..groups {
        for half in 0..2 {
            if zero_half(g, half) {
                let r = g * 256 + half * 128..g * 256 + (half + 1) * 128;
                if codes[r.clone()].iter().any(|&c| c != 0) {
                    zeroed.get_or_insert_with(|| codes.to_vec())[r].fill(0);
                }
            }
        }
    }
    let mut packed = crate::quant_fwht::pack_mq4g256v2_from_f16_grid(
        m,
        k,
        d_z_f16,
        zeroed.as_deref().unwrap_or(codes),
    )?;
    for g in 0..groups {
        for half in 0..2 {
            if zero_half(g, half) {
                let off = g * MQ4V2_GROUP_BYTES + 8 + half * 64;
                packed[off..off + 64].fill(0x88);
            }
        }
    }
    Ok(packed)
}

/// SHA-256 over `name \t sha256(record file) \n` lines in name order: one
/// hash for the whole record set, independent of directory listing order.
pub(crate) fn record_set_sha256(files: &[(String, PathBuf)]) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let sorted: BTreeMap<&str, &PathBuf> = files.iter().map(|(n, p)| (n.as_str(), p)).collect();
    let mut hasher = Sha256::new();
    for (name, path) in sorted {
        let sha = crate::calibration::sha256_file_hex(path)?;
        hasher.update(format!("{name}\t{sha}\n").as_bytes());
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// B's metadata with the manifest advanced to the H2 artifact.
pub(crate) fn import_metadata(
    source_metadata_json: &str,
    source_sha: &str,
    record_set_sha: &str,
    n_records: usize,
) -> Result<String, String> {
    let mut meta: serde_json::Value = serde_json::from_str(source_metadata_json)
        .map_err(|e| format!("input HFQ metadata is invalid JSON: {e}"))?;
    let manifest = meta
        .get_mut(MANIFEST_KEY)
        .and_then(|m| m.as_object_mut())
        .ok_or_else(|| format!("input HFQ metadata lacks object `{MANIFEST_KEY}`"))?;
    manifest.insert("calibration".to_string(), CALIBRATION_H2.into());
    manifest.insert("source_sha256".to_string(), source_sha.into());
    manifest.insert("record_set_sha256".to_string(), record_set_sha.into());
    manifest.insert("records".to_string(), n_records.into());
    serde_json::to_string(&meta).map_err(|e| format!("serialize metadata: {e}"))
}

/// Rewrite the header/metadata/index region `[0, data_offset)` of a copy of the
/// source HFQ with `new_metadata_json`, keeping the tensor index bytes and the
/// data offset (the 4096 alignment slack absorbs the longer metadata). Fails
/// when the new front matter does not fit before the data section.
pub(crate) fn rewrite_front_matter(
    file: &mut File,
    source: &RuntimeHfqFile,
    new_metadata_json: &str,
) -> Result<(), String> {
    let data_offset = source.data_offset() as usize;
    let old_meta_len = source.metadata_json.len();
    let index_len: usize = 4 + source
        .tensors()
        .iter()
        .map(|t| 2 + t.name.len() + 1 + 1 + 4 * t.shape.len() + 4 + 8)
        .sum::<usize>();
    let new_end = 32 + new_metadata_json.len() + index_len;
    if new_end > data_offset {
        return Err(format!(
            "updated metadata ({} B) does not fit before the data section at {data_offset}",
            new_metadata_json.len()
        ));
    }
    let mut front = vec![0u8; data_offset];
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("seek: {e}"))?;
    file.read_exact(&mut front)
        .map_err(|e| format!("read front matter: {e}"))?;
    if &front[32..32 + old_meta_len] != source.metadata_json.as_bytes() {
        return Err(
            "front matter does not carry the source metadata JSON at offset 32".to_string(),
        );
    }
    let n = u32::from_le_bytes(
        front[32 + old_meta_len..36 + old_meta_len]
            .try_into()
            .unwrap(),
    );
    if n as usize != source.tensors().len() {
        return Err("tensor index does not start where the metadata JSON ends".to_string());
    }
    let index = front[32 + old_meta_len..32 + old_meta_len + index_len].to_vec();
    let mut out = Vec::with_capacity(data_offset);
    out.extend_from_slice(&front[..32]);
    out.extend_from_slice(new_metadata_json.as_bytes());
    out.extend_from_slice(&index);
    out.resize(data_offset, 0);
    file.seek(SeekFrom::Start(0))
        .and_then(|_| file.write_all(&out))
        .map_err(|e| format!("write front matter: {e}"))
}

/// Which Inkling-2 recipes this invocation selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Recipe {
    /// `--tier xt --mq4v2-symmetric --format mq4v2`: the XTS layout (B).
    pub(crate) xts: bool,
    /// `--tier base --mq4v2-symmetric --format mq4v2`: the symmetric base
    /// rung — same qt44 body as `xts`, embed symmetric instead of affine.
    pub(crate) base: bool,
    /// `--tier base --mq5v2-symmetric --format mq5v2`: the D5 slow rung
    /// — the qt48 symmetric+AWQ body with the qt48 unembed. `--tier xt`
    /// with the flag encodes but the keeper census refuses the
    /// below-width head at write time (mint `base`, not `xt`).
    /// Functional width only: the fast grouped core
    /// is a required follow-up, and the rung rides the explicit F16-control
    /// path until it lands.
    pub(crate) mq5: bool,
    /// `--tier base --mq3v2-symmetric --format mq3v2`: the D6 slow rung
    /// — the qt49 symmetric+AWQ body with the qt49 unembed. `--tier xt`
    /// with the flag encodes but the keeper census refuses the
    /// below-width head at write time (mint `base`, not `xt`).
    /// Same execution contract as D5 (functional slow
    /// rung explicit/non-default, gate deferred, fast grouped core follow-up).
    pub(crate) mq3: bool,
    /// `--tier base --mq6v2-symmetric --format mq6v2`: the MQ6 rung — the qt47
    /// symmetric+AWQ expert body. With `--dense-qt44` dense stays qt44 (the
    /// xts fast-dense arm); without it dense follows the body width (the
    /// uniform arm). `--tier xt` is refused at write time by the keeper rule
    /// like the D5/D6 rungs.
    pub(crate) mq6: bool,
    /// Routers kept F16 from the source (implied by `xts`/`base`/`mq5`, or `--inkling2-f16-router`).
    pub(crate) f16_router: bool,
    /// `--dense-qt44` under an mq5/mq3 body: the six dense attention
    /// projections stay qt44 symmetric while experts, embed and unembed follow
    /// the body recipe (the dense-A8 rung the loader certifies and the A8
    /// dense path serves).
    pub(crate) dense_44: bool,
}

/// Resolve and validate the arch-24 recipe. Other architectures and arch 24
/// without `--tier {xt,base} --mq*v2-symmetric` keep their legacy output;
/// every flag the writer would silently ignore is refused instead.
/// `--tier pro` with a symmetric flag is refused outright: the MoE `pro`
/// role is a maintainer decision (tiers plan §5.4 draft PR), not baked here.
pub(crate) fn resolve_recipe(
    args: &crate::cli::QuantizeArgs,
    arch_id: u32,
    tier: Option<crate::model_filter::ProductTier>,
) -> Result<Recipe, String> {
    use crate::model_filter::ProductTier::{Base, Pro, Xt};
    if arch_id != ARCH_ID {
        if args.inkling2_f16_router {
            return Err(
                "--inkling2-f16-router only applies to Inkling-2-Mini (--arch-id 24)".into(),
            );
        }
        if args.mq5v2_symmetric {
            return Err("--mq5v2-symmetric only applies to Inkling-2-Mini (--arch-id 24)".into());
        }
        if args.mq3v2_symmetric {
            return Err("--mq3v2-symmetric only applies to Inkling-2-Mini (--arch-id 24)".into());
        }
        if args.mq6v2_symmetric {
            return Err("--mq6v2-symmetric only applies to Inkling-2-Mini (--arch-id 24)".into());
        }
        if args.dense_qt44 {
            return Err("--dense-qt44 only applies to Inkling-2-Mini (--arch-id 24)".into());
        }
        return Ok(Recipe {
            xts: false,
            base: false,
            mq5: false,
            mq3: false,
            mq6: false,
            f16_router: false,
            dense_44: false,
        });
    }
    let tier_is_xt = tier == Some(Xt);
    let tier_is_base = tier == Some(Base);
    if tier == Some(Pro)
        && (args.mq4v2_symmetric
            || args.mq5v2_symmetric
            || args.mq3v2_symmetric
            || args.mq6v2_symmetric)
    {
        return Err(
            "--tier pro with a symmetric flag is not defined: the Inkling-2 MoE `pro` role \
             is a maintainer decision (tiers plan §5.4 draft PR); refusing instead of guessing"
                .into(),
        );
    }
    if (args.mq4v2_symmetric && args.mq5v2_symmetric)
        || (args.mq4v2_symmetric && args.mq3v2_symmetric)
        || (args.mq5v2_symmetric && args.mq3v2_symmetric)
        || (args.mq4v2_symmetric && args.mq6v2_symmetric)
        || (args.mq5v2_symmetric && args.mq6v2_symmetric)
        || (args.mq3v2_symmetric && args.mq6v2_symmetric)
    {
        return Err(
            "--mq4v2-symmetric, --mq5v2-symmetric, --mq3v2-symmetric and --mq6v2-symmetric select different body widths; pass exactly one"
                .into(),
        );
    }
    let xts = tier_is_xt && args.mq4v2_symmetric;
    // `base` names the tier, not the width: the D5 `base` rung (qt48 body) is
    // a base rung with `mq5` set, and the D6 `base` rung (qt49 body) is a base
    // rung with `mq3` set, so every rung-tier branch below Just Works.
    let base = tier_is_base
        && (args.mq4v2_symmetric
            || args.mq5v2_symmetric
            || args.mq3v2_symmetric
            || args.mq6v2_symmetric);
    let mq5 = (tier_is_xt || tier_is_base) && args.mq5v2_symmetric;
    let mq3 = (tier_is_xt || tier_is_base) && args.mq3v2_symmetric;
    let mq6 = (tier_is_xt || tier_is_base) && args.mq6v2_symmetric;
    // The dense-A8 split rides the lifted-width rungs only: dense is already
    // qt44 on the D1 rungs, and no other recipe has a certified dense split.
    // The MQ6 rung additionally admits the uniform arm (no flag): dense
    // follows the qt47 body width and serves the F16-control slow rung,
    // exactly like the mq5/mq3 uniform bases.
    let dense_44 = (mq5 || mq3 || mq6) && args.dense_qt44;
    if args.dense_qt44 && !(mq5 || mq3 || mq6) {
        return Err(
            "--dense-qt44 needs an mq5/mq3/mq6 body (--tier {xt,base} --format mq5v2/mq3v2/mq6v2 with the matching --mq*v2-symmetric flag)".into(),
        );
    }
    // No refusal for mq6 without --dense-qt44: that is the uniform arm
    // (--tier base mints it; --tier xt resolves here and is refused at write
    // time by the keeper rule, as for D5/D6).
    let d1_rung = xts || (base && args.mq4v2_symmetric);
    if d1_rung {
        let rung = if xts { "xt" } else { "base" };
        if args.format != "mq4v2" {
            return Err(format!(
                "the Inkling-2 {rung} layout (--tier {rung} --mq4v2-symmetric) requires --format mq4v2, got {}",
                args.format
            ));
        }
        let refused: [(&str, bool); 17] = [
            (
                "--inkling2-f16-router (already implied by the rung layout)",
                args.inkling2_f16_router,
            ),
            ("--awq", args.awq),
            ("--awq-alpha", args.awq_alpha.is_some()),
            ("--imatrix", args.imatrix.is_some()),
            ("--hessian-dir", args.hessian_dir.is_some()),
            ("--awq-a4-aware", args.awq_a4_aware),
            ("--awq-a4-route-c2", args.awq_a4_route_c2),
            (
                "--awq-a4-signed-capture",
                args.awq_a4_signed_capture.is_some(),
            ),
            ("--fixed-tier", args.fixed_tier.is_some()),
            (
                "--reap-overlay/--reap-bake",
                args.reap_overlay.is_some() || args.reap_bake.is_some(),
            ),
            ("--include-vision", args.include_vision),
            ("--vision-only", args.vision_only),
            ("--include-prefix", args.include_prefix.is_some()),
            (
                "--mq3v2-symmetric (different body width)",
                args.mq3v2_symmetric,
            ),
            (
                "--mq5v2-symmetric (different body width)",
                args.mq5v2_symmetric,
            ),
            ("--moe-expert-down", args.moe_expert_down.is_some()),
            (
                "--dense-qt44 (already qt44 dense; split is D5/D6-only)",
                args.dense_qt44,
            ),
        ];
        if let Some((flag, _)) = refused.iter().find(|(_, set)| *set) {
            return Err(format!(
                "{flag} cannot be combined with the Inkling-2 {rung} layout (qt44-padded-awq-v1)"
            ));
        }
    }
    if mq5 {
        let rung = if tier_is_xt { "xt" } else { "base" };
        if args.format != "mq5v2" {
            return Err(format!(
                "the Inkling-2 {rung}-mq5 layout (--tier {rung} --mq5v2-symmetric) requires --format mq5v2, got {}",
                args.format
            ));
        }
        let refused: [(&str, bool); 16] = [
            (
                "--inkling2-f16-router (already implied by the rung layout)",
                args.inkling2_f16_router,
            ),
            ("--awq", args.awq),
            ("--awq-alpha", args.awq_alpha.is_some()),
            ("--imatrix", args.imatrix.is_some()),
            ("--hessian-dir", args.hessian_dir.is_some()),
            ("--awq-a4-aware", args.awq_a4_aware),
            ("--awq-a4-route-c2", args.awq_a4_route_c2),
            (
                "--awq-a4-signed-capture",
                args.awq_a4_signed_capture.is_some(),
            ),
            ("--fixed-tier", args.fixed_tier.is_some()),
            (
                "--reap-overlay/--reap-bake",
                args.reap_overlay.is_some() || args.reap_bake.is_some(),
            ),
            ("--include-vision", args.include_vision),
            ("--vision-only", args.vision_only),
            ("--include-prefix", args.include_prefix.is_some()),
            (
                "--mq3v2-symmetric (different body width)",
                args.mq3v2_symmetric,
            ),
            (
                "--mq4v2-symmetric (different body width)",
                args.mq4v2_symmetric,
            ),
            ("--moe-expert-down", args.moe_expert_down.is_some()),
        ];
        if let Some((flag, _)) = refused.iter().find(|(_, set)| *set) {
            return Err(format!(
                "{flag} cannot be combined with the Inkling-2 {rung}-mq5 layout (qt48-padded-awq-v1)"
            ));
        }
    }
    if mq3 {
        let rung = if tier_is_xt { "xt" } else { "base" };
        if args.format != "mq3v2" {
            return Err(format!(
                "the Inkling-2 {rung}-mq3 layout (--tier {rung} --mq3v2-symmetric) requires --format mq3v2, got {}",
                args.format
            ));
        }
        let refused: [(&str, bool); 16] = [
            (
                "--inkling2-f16-router (already implied by the rung layout)",
                args.inkling2_f16_router,
            ),
            ("--awq", args.awq),
            ("--awq-alpha", args.awq_alpha.is_some()),
            ("--imatrix", args.imatrix.is_some()),
            ("--hessian-dir", args.hessian_dir.is_some()),
            ("--awq-a4-aware", args.awq_a4_aware),
            ("--awq-a4-route-c2", args.awq_a4_route_c2),
            (
                "--awq-a4-signed-capture",
                args.awq_a4_signed_capture.is_some(),
            ),
            ("--fixed-tier", args.fixed_tier.is_some()),
            (
                "--reap-overlay/--reap-bake",
                args.reap_overlay.is_some() || args.reap_bake.is_some(),
            ),
            ("--include-vision", args.include_vision),
            ("--vision-only", args.vision_only),
            ("--include-prefix", args.include_prefix.is_some()),
            (
                "--mq4v2-symmetric (different body width)",
                args.mq4v2_symmetric,
            ),
            (
                "--mq5v2-symmetric (different body width)",
                args.mq5v2_symmetric,
            ),
            ("--moe-expert-down", args.moe_expert_down.is_some()),
        ];
        if let Some((flag, _)) = refused.iter().find(|(_, set)| *set) {
            return Err(format!(
                "{flag} cannot be combined with the Inkling-2 {rung}-mq3 layout (qt49-padded-awq-v1)"
            ));
        }
    }
    if mq6 {
        let rung = if tier_is_xt { "xt" } else { "base" };
        if args.format != "mq6v2" {
            return Err(format!(
                "the Inkling-2 {rung}-mq6 layout (--tier {rung} --mq6v2-symmetric) requires --format mq6v2, got {}",
                args.format
            ));
        }
        let refused: [(&str, bool); 17] = [
            (
                "--inkling2-f16-router (already implied by the rung layout)",
                args.inkling2_f16_router,
            ),
            ("--awq", args.awq),
            ("--awq-alpha", args.awq_alpha.is_some()),
            ("--imatrix", args.imatrix.is_some()),
            ("--hessian-dir", args.hessian_dir.is_some()),
            ("--awq-a4-aware", args.awq_a4_aware),
            ("--awq-a4-route-c2", args.awq_a4_route_c2),
            (
                "--awq-a4-signed-capture",
                args.awq_a4_signed_capture.is_some(),
            ),
            ("--fixed-tier", args.fixed_tier.is_some()),
            (
                "--reap-overlay/--reap-bake",
                args.reap_overlay.is_some() || args.reap_bake.is_some(),
            ),
            ("--include-vision", args.include_vision),
            ("--vision-only", args.vision_only),
            ("--include-prefix", args.include_prefix.is_some()),
            (
                "--mq4v2-symmetric (different body width)",
                args.mq4v2_symmetric,
            ),
            (
                "--mq5v2-symmetric (different body width)",
                args.mq5v2_symmetric,
            ),
            (
                "--mq3v2-symmetric (different body width)",
                args.mq3v2_symmetric,
            ),
            ("--moe-expert-down", args.moe_expert_down.is_some()),
        ];
        if let Some((flag, _)) = refused.iter().find(|(_, set)| *set) {
            return Err(format!(
                "{flag} cannot be combined with the Inkling-2 {rung}-mq6 layout (qt47-padded-awq-v1)"
            ));
        }
    }
    Ok(Recipe {
        xts,
        base,
        mq5,
        mq3,
        mq6,
        f16_router: xts || base || mq5 || mq3 || mq6 || args.inkling2_f16_router,
        dense_44,
    })
}

/// Bytes of one HFQ tensor-index record.
fn index_record_len(name: &str, ndims: usize) -> usize {
    2 + name.len() + 1 + 1 + 4 * ndims + 4 + 8
}

/// Largest metadata growth the import (`h2-v1` manifest: two 64-hex hashes, a
/// count and key names) may need.
const IMPORT_METADATA_GROWTH: usize = 512;

/// Guarantee the 4096-aligned slack before the data section absorbs the
/// import's longer metadata. When the writer's natural slack is smaller, a
/// `hipfire_inkling2_front_slack` filler grows the front matter into the next
/// 4096 page (cost: at most one page), so `rewrite_front_matter` can never run
/// out of room.
pub(crate) fn reserve_front_slack(
    metadata_json: &str,
    tensors: &[HfqTensor],
) -> Result<String, String> {
    let index_len: usize = 4 + tensors
        .iter()
        .map(|t| index_record_len(&t.name, t.shape.len()))
        .sum::<usize>();
    let slack = |meta_len: usize| {
        let used = 32 + meta_len + index_len;
        ((used + 4095) & !4095) - used
    };
    if slack(metadata_json.len()) >= IMPORT_METADATA_GROWTH {
        return Ok(metadata_json.to_string());
    }
    let mut meta: serde_json::Value = serde_json::from_str(metadata_json)
        .map_err(|e| format!("metadata is not valid JSON: {e}"))?;
    let obj = meta
        .as_object_mut()
        .ok_or("metadata must be a top-level object")?;
    obj.insert("hipfire_inkling2_front_slack".to_string(), "".into());
    let base = serde_json::to_string(&meta).map_err(|e| format!("serialize metadata: {e}"))?;
    // Grow to the next page boundary plus the required slack.
    let used = 32 + base.len() + index_len;
    let target = ((used + 4095) & !4095) + 4096 - IMPORT_METADATA_GROWTH;
    let filler = target - used;
    let obj = meta.as_object_mut().expect("object");
    obj.insert(
        "hipfire_inkling2_front_slack".to_string(),
        " ".repeat(filler).into(),
    );
    let out = serde_json::to_string(&meta).map_err(|e| format!("serialize metadata: {e}"))?;
    debug_assert!(slack(out.len()) >= IMPORT_METADATA_GROWTH);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hfq::write_hfq;
    use crate::quant_fwht::cpu_fwht_256;
    use clap::{CommandFactory, FromArgMatches};
    use safetensors::tensor::{serialize_to_file, TensorView};
    use safetensors::Dtype;
    use std::path::Path;

    fn tiny() -> Layout {
        Layout {
            layers: 1,
            experts: 2,
            hidden: 256,
            inter: 128,
            down_k_phys: 256,
            vocab: 256,
            qt: 44,
            dense_qt: 44,
            attn: [
                ("wq_du", 8, 256),
                ("wk_dv", 4, 256),
                ("wv_dv", 4, 256),
                ("wr_du", 4, 256),
                ("gate_attn", 8, 256),
                ("wo_ud", 8, 512),
            ],
        }
    }

    /// `tiny()` with the qt48 body (D5 rung geometry).
    fn tiny_mq5() -> Layout {
        Layout {
            qt: 48,
            dense_qt: 48,
            ..tiny()
        }
    }

    /// `tiny()` with the qt49 body (D6 rung geometry).
    fn tiny_mq3() -> Layout {
        Layout {
            qt: 49,
            dense_qt: 49,
            ..tiny()
        }
    }

    /// `tiny()` with the qt47 body (MQ6 rung geometry).
    fn tiny_mq6() -> Layout {
        Layout {
            qt: 47,
            dense_qt: 47,
            ..tiny()
        }
    }

    fn rand_f32(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2
            })
            .collect()
    }

    fn header_bits(group: &[u8]) -> [u16; 4] {
        let b = |i: usize| u16::from_le_bytes([group[2 * i], group[2 * i + 1]]);
        [b(0), b(1), b(2), b(3)]
    }

    fn unpack_codes(group: &[u8]) -> Vec<u8> {
        let mut codes = Vec::with_capacity(256);
        for b in &group[8..MQ4V2_GROUP_BYTES] {
            codes.push(b & 0xF);
            codes.push(b >> 4);
        }
        codes
    }

    // ── padding ─────────────────────────────────────────────────────────────

    #[test]
    fn inkling2_xts_padding_zero_tail_before_fwht() {
        let (rows, k, phys) = (3usize, 128usize, 256usize);
        let data = rand_f32(rows * k, 7);
        let got = quantize_padded_rows(&data, rows, k, phys, true, 44);
        assert_eq!(got.len(), rows * MQ4V2_GROUP_BYTES);

        // Reference: pad the F32 row with zeros, then the stock symmetric encoder.
        let mut padded = vec![0.0f32; rows * phys];
        for r in 0..rows {
            padded[r * phys..r * phys + k].copy_from_slice(&data[r * k..(r + 1) * k]);
        }
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        let want = quantize_mq4g256v2_symmetric(&padded, rows, phys, &s1, &s2);
        assert_eq!(got, want);

        // The last (only) group of a padded row mixes 128 real and 128 zero
        // coordinates: after the FWHT the second half is not zero and was
        // quantized like any other half (nonzero scale), not discarded.
        for r in 0..rows {
            let mut g = [0.0f32; 256];
            g.copy_from_slice(&padded[r * phys..(r + 1) * phys]);
            assert!(g[128..].iter().all(|&v| v == 0.0));
            cpu_fwht_256(&mut g, &s1, &s2);
            assert!(g[128..].iter().any(|&v| v != 0.0), "FWHT must mix the tail");
            let h = header_bits(&got[r * MQ4V2_GROUP_BYTES..(r + 1) * MQ4V2_GROUP_BYTES]);
            assert_ne!(h[0], 0, "real half scale");
            assert_ne!(h[2], 0, "mixed zero-tail half keeps a nonzero scale");
        }
    }

    #[test]
    fn inkling2_xts_expert_down_is_padded_and_w13_regrouped() {
        let l = tiny();
        let (rows, cols) = (l.hidden, l.inter);
        let all = rand_f32(l.experts * rows * cols, 11);
        let t = encode_experts(
            &l,
            "model.llm.layers.0.mlp",
            &all,
            l.experts,
            rows,
            cols,
            false,
        )
        .unwrap();
        assert_eq!(t.len(), 2 * l.experts);
        assert_eq!(
            t[0].name,
            "model.llm.layers.0.mlp.experts.0.down_proj.weight"
        );
        assert_eq!(t[0].shape, vec![l.hidden as u32, l.down_k_phys as u32]);
        assert_eq!(
            t[0].data.len(),
            l.hidden * (l.down_k_phys / 256) * MQ4V2_GROUP_BYTES
        );
        assert_eq!(
            t[1].name,
            "model.llm.layers.0.mlp.experts.0.down_proj.awq_scale.weight"
        );
        assert_eq!(t[1].shape, vec![l.down_k_phys as u32]);
        assert_eq!(t[1].data, unit_sidecar_f16(l.down_k_phys));

        // w13: converter order [gate0, up0, gate1, up1, ...] -> [gate..., up...].
        let (rows13, cols13) = (2 * l.inter, l.hidden);
        let all13 = rand_f32(l.experts * rows13 * cols13, 13);
        let t13 = encode_experts(
            &l,
            "model.llm.layers.0.mlp",
            &all13,
            l.experts,
            rows13,
            cols13,
            true,
        )
        .unwrap();
        let mut grouped = vec![0.0f32; rows13 * cols13];
        for j in 0..l.inter {
            grouped[j * cols13..(j + 1) * cols13]
                .copy_from_slice(&all13[(2 * j) * cols13..(2 * j + 1) * cols13]);
            grouped[(l.inter + j) * cols13..(l.inter + j + 1) * cols13]
                .copy_from_slice(&all13[(2 * j + 1) * cols13..(2 * j + 2) * cols13]);
        }
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        assert_eq!(
            t13[0].data,
            quantize_mq4g256v2_symmetric(&grouped, rows13, cols13, &s1, &s2)
        );
        assert_eq!(t13[0].shape, vec![rows13 as u32, cols13 as u32]);
        assert_eq!(t13[1].shape, vec![cols13 as u32]);
    }

    // ── symmetric invariant, embed passthrough ──────────────────────────────

    #[test]
    fn inkling2_xts_symmetric_header_invariant() {
        let data = rand_f32(4 * 512, 3);
        let q = quantize_padded_rows(&data, 4, 512, 512, true, 44);
        let halves = crate::raon::verify_symmetric_headers("t", &q).unwrap();
        assert_eq!(halves, 4 * 2 * 2);
        for g in q.chunks_exact(MQ4V2_GROUP_BYTES) {
            let h = header_bits(g);
            assert_eq!(h[0] & 0x8000, 0, "d >= +0");
            assert_eq!(h[2] & 0x8000, 0, "d >= +0");
            assert_eq!(h[1], f32_to_f16(-8.0 * f16_to_f32(h[0])));
            assert_eq!(h[3], f32_to_f16(-8.0 * f16_to_f32(h[2])));
        }
        // All-zero halves: d = 0, z = 0x8000 (-0.0), code 8.
        let z = quantize_padded_rows(&vec![0.0; 2 * 256], 2, 256, 256, true, 44);
        for g in z.chunks_exact(MQ4V2_GROUP_BYTES) {
            let h = header_bits(g);
            assert_eq!([h[0], h[1], h[2], h[3]], [0, 0x8000, 0, 0x8000]);
            assert!(unpack_codes(g).iter().all(|&c| c == 8));
        }
        crate::raon::verify_symmetric_headers("z", &z).unwrap();
    }

    #[test]
    fn inkling2_xts_embed_is_the_affine_encoder_not_symmetric() {
        let l = tiny();
        let data = rand_f32(l.vocab * l.hidden, 5);
        let e = encode_embed(
            &l,
            "model.llm.embed.weight",
            &data,
            l.vocab,
            l.hidden,
            false,
        )
        .unwrap();
        assert_eq!(e.len(), 1, "embed carries no sidecar");
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        assert_eq!(
            e[0].data,
            quantize_mq4g256v2(&data, l.vocab, l.hidden, &s1, &s2)
        );
        assert_ne!(
            e[0].data,
            quantize_mq4g256v2_symmetric(&data, l.vocab, l.hidden, &s1, &s2)
        );
        assert!(crate::raon::verify_symmetric_headers("embed", &e[0].data).is_err());
        assert_eq!(e[0].quant_type as u8, 44);
        // Unembed is symmetric RTN, also without a sidecar.
        let u = encode_unembed("model.llm.unembed.weight", &data, l.vocab, l.hidden, 44).unwrap();
        assert_eq!(u.len(), 1);
        assert_eq!(
            u[0].data,
            quantize_mq4g256v2_symmetric(&data, l.vocab, l.hidden, &s1, &s2)
        );
    }

    #[test]
    fn inkling2_base_embed_is_symmetric_qt44() {
        let l = tiny();
        let data = rand_f32(l.vocab * l.hidden, 5);
        let e = encode_embed(&l, "model.llm.embed.weight", &data, l.vocab, l.hidden, true).unwrap();
        assert_eq!(e.len(), 1, "embed carries no sidecar");
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        assert_eq!(
            e[0].data,
            quantize_mq4g256v2_symmetric(&data, l.vocab, l.hidden, &s1, &s2)
        );
        assert_eq!(e[0].quant_type as u8, 44);
    }

    #[test]
    fn inkling2_mq5_experts_encode_168b_symmetric() {
        let l = tiny_mq5();
        let (rows, cols) = (l.hidden, l.inter);
        let all = rand_f32(l.experts * rows * cols, 11);
        let t = encode_experts(
            &l,
            "model.llm.layers.0.mlp",
            &all,
            l.experts,
            rows,
            cols,
            false,
        )
        .unwrap();
        assert_eq!(t.len(), 2 * l.experts);
        assert_eq!(t[0].quant_type as u8, 48);
        assert_eq!(t[0].shape, vec![l.hidden as u32, l.down_k_phys as u32]);
        assert_eq!(
            t[0].data.len(),
            l.hidden * (l.down_k_phys / 256) * MQ5V2_GROUP_BYTES
        );
        // Encode-time verification already ran; the loader-side predicate
        // agrees (mid-16 grid, 168 B container).
        crate::raon::verify_symmetric_headers_mq5(&t[0].name, &t[0].data).unwrap();
        // w13 regrouping is width-independent: same reference bytes, new width.
        let (rows13, cols13) = (2 * l.inter, l.hidden);
        let all13 = rand_f32(l.experts * rows13 * cols13, 13);
        let t13 = encode_experts(
            &l,
            "model.llm.layers.0.mlp",
            &all13,
            l.experts,
            rows13,
            cols13,
            true,
        )
        .unwrap();
        let mut grouped = vec![0.0f32; rows13 * cols13];
        for j in 0..l.inter {
            grouped[j * cols13..(j + 1) * cols13]
                .copy_from_slice(&all13[(2 * j) * cols13..(2 * j + 1) * cols13]);
            grouped[(l.inter + j) * cols13..(l.inter + j + 1) * cols13]
                .copy_from_slice(&all13[(2 * j + 1) * cols13..(2 * j + 2) * cols13]);
        }
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        assert_eq!(
            t13[0].data,
            quantize_mq5g256v2_symmetric(&grouped, rows13, cols13, &s1, &s2)
        );
    }

    #[test]
    fn inkling2_mq5_rung_io_widths() {
        let l = tiny_mq5();
        let data = rand_f32(l.vocab * l.hidden, 5);
        // Embed is qt48 symmetric at every D5 rung (the affine container is
        // a D1-xt-only shape).
        let e = encode_embed(&l, "model.llm.embed.weight", &data, l.vocab, l.hidden, true).unwrap();
        assert_eq!(e[0].quant_type as u8, 48);
        assert_eq!(
            e[0].data.len(),
            l.vocab * (l.hidden / 256) * MQ5V2_GROUP_BYTES
        );
        crate::raon::verify_symmetric_headers_mq5("embed", &e[0].data).unwrap();
        // The rung delta is the unembed width: retained qt44 on `xt`, qt48 on `base`.
        for (unembed_qt, group_bytes) in [(44u8, MQ4V2_GROUP_BYTES), (48u8, MQ5V2_GROUP_BYTES)] {
            let u = encode_unembed(
                "model.llm.unembed.weight",
                &data,
                l.vocab,
                l.hidden,
                unembed_qt,
            )
            .unwrap();
            assert_eq!(u[0].quant_type as u8, unembed_qt);
            assert_eq!(u[0].data.len(), l.vocab * (l.hidden / 256) * group_bytes);
        }
        // No affine qt48 rung exists.
        let affine = std::panic::catch_unwind(|| {
            quantize_padded_rows(&data, l.vocab, l.hidden, l.hidden, false, 48)
        });
        assert!(
            affine.is_err(),
            "affine qt48 must panic, not silently encode"
        );
    }

    #[test]
    fn inkling2_mq5_census_xt_and_base() {
        let l = tiny_mq5();
        // Keeper rule: no below-width head mints. The old `xt` shape (embed
        // 48 symmetric, unembed retained 44) is refused on both flags.
        let t = tiny_tensors_io(&l, true, 44);
        let n48 = t.iter().filter(|x| x.quant_type as u8 == 48).count();
        assert_eq!(n48, l.sidecars() + 1, "calibrated + embed at qt48");
        assert_eq!(
            t.iter().filter(|x| x.quant_type as u8 == 44).count(),
            1,
            "only the retained unembed stays qt44"
        );
        let e = check_rung(&l, &t, false).unwrap_err();
        assert!(e.contains("unembed") && e.contains("qt=48"), "{e}");
        let e = check_rung(&l, &t, true).unwrap_err();
        assert!(e.contains("unembed") && e.contains("qt=48"), "{e}");
        // `base`: embed + unembed at qt48.
        let t = tiny_tensors_io(&l, true, 48);
        assert!(t.iter().all(|x| x.quant_type as u8 != 44));
        check_rung(&l, &t, true).unwrap();
        // The keeper census no longer keys on the flag: the base shape
        // passes on both.
        check_rung(&l, &t, false).unwrap();
        // A stray qt44 tensor is refused on both flags: the keeper rule
        // admits nothing off the body width.
        let mut bad_base = tiny_tensors_io(&l, true, 48);
        bad_base.push(HfqTensor {
            name: "model.llm.layers.0.attn.extra.weight".into(),
            quant_type: QuantType::MQ4G256V2,
            shape: vec![4, 256],
            group_size: 256,
            data: vec![0u8; 4 * MQ4V2_GROUP_BYTES],
            spilled_len: 0,
        });
        let e = check_rung(&l, &bad_base, true).unwrap_err();
        assert!(e.contains("only qt48, F16"), "{e}");
        let mut bad_xt = tiny_tensors_io(&l, true, 44);
        bad_xt.push(HfqTensor {
            name: "model.llm.layers.0.attn.extra.weight".into(),
            quant_type: QuantType::MQ4G256V2,
            shape: vec![4, 256],
            group_size: 256,
            data: vec![0u8; 4 * MQ4V2_GROUP_BYTES],
            spilled_len: 0,
        });
        let e = check_rung(&l, &bad_xt, false).unwrap_err();
        assert!(e.contains("unembed") && e.contains("qt=48"), "{e}");
        // A qt44 body never admits a qt48 tensor.
        let l44 = tiny();
        let mut bad44 = tiny_tensors(&l44);
        bad44.push(HfqTensor {
            name: "model.llm.layers.0.attn.extra.weight".into(),
            quant_type: QuantType::MQ5G256V2,
            shape: vec![4, 256],
            group_size: 256,
            data: vec![0u8; 4 * MQ5V2_GROUP_BYTES],
            spilled_len: 0,
        });
        let e = check_rung(&l44, &bad44, false).unwrap_err();
        assert!(e.contains("only qt44, F16"), "{e}");
    }

    #[test]
    fn inkling2_mq3_experts_encode_104b_symmetric() {
        let l = tiny_mq3();
        let (rows, cols) = (l.hidden, l.inter);
        let all = rand_f32(l.experts * rows * cols, 11);
        let t = encode_experts(
            &l,
            "model.llm.layers.0.mlp",
            &all,
            l.experts,
            rows,
            cols,
            false,
        )
        .unwrap();
        assert_eq!(t.len(), 2 * l.experts);
        assert_eq!(t[0].quant_type as u8, 49);
        assert_eq!(t[0].shape, vec![l.hidden as u32, l.down_k_phys as u32]);
        assert_eq!(
            t[0].data.len(),
            l.hidden * (l.down_k_phys / 256) * MQ3V2_GROUP_BYTES
        );
        // Encode-time verification already ran; the loader-side predicate
        // agrees (mid-4 grid, 104 B container).
        crate::raon::verify_symmetric_headers_mq3(&t[0].name, &t[0].data).unwrap();
        // w13 regrouping is width-independent: same reference bytes, new width.
        let (rows13, cols13) = (2 * l.inter, l.hidden);
        let all13 = rand_f32(l.experts * rows13 * cols13, 13);
        let t13 = encode_experts(
            &l,
            "model.llm.layers.0.mlp",
            &all13,
            l.experts,
            rows13,
            cols13,
            true,
        )
        .unwrap();
        let mut grouped = vec![0.0f32; rows13 * cols13];
        for j in 0..l.inter {
            grouped[j * cols13..(j + 1) * cols13]
                .copy_from_slice(&all13[(2 * j) * cols13..(2 * j + 1) * cols13]);
            grouped[(l.inter + j) * cols13..(l.inter + j + 1) * cols13]
                .copy_from_slice(&all13[(2 * j + 1) * cols13..(2 * j + 2) * cols13]);
        }
        let s1 = gen_fwht_signs(42, 256);
        let s2 = gen_fwht_signs(1042, 256);
        assert_eq!(
            t13[0].data,
            quantize_mq3g256v2_symmetric(&grouped, rows13, cols13, &s1, &s2)
        );
    }

    #[test]
    fn inkling2_mq3_rung_io_widths() {
        let l = tiny_mq3();
        let data = rand_f32(l.vocab * l.hidden, 5);
        // Embed is qt49 symmetric at every D6 rung (the affine container is
        // a D1-xt-only shape).
        let e = encode_embed(&l, "model.llm.embed.weight", &data, l.vocab, l.hidden, true).unwrap();
        assert_eq!(e[0].quant_type as u8, 49);
        assert_eq!(
            e[0].data.len(),
            l.vocab * (l.hidden / 256) * MQ3V2_GROUP_BYTES
        );
        crate::raon::verify_symmetric_headers_mq3("embed", &e[0].data).unwrap();
        // The rung delta is the unembed width: retained qt44 on `xt`, qt49 on `base`.
        for (unembed_qt, group_bytes) in [(44u8, MQ4V2_GROUP_BYTES), (49u8, MQ3V2_GROUP_BYTES)] {
            let u = encode_unembed(
                "model.llm.unembed.weight",
                &data,
                l.vocab,
                l.hidden,
                unembed_qt,
            )
            .unwrap();
            assert_eq!(u[0].quant_type as u8, unembed_qt);
            assert_eq!(u[0].data.len(), l.vocab * (l.hidden / 256) * group_bytes);
        }
        // No affine qt49 rung exists.
        let affine = std::panic::catch_unwind(|| {
            quantize_padded_rows(&data, l.vocab, l.hidden, l.hidden, false, 49)
        });
        assert!(
            affine.is_err(),
            "affine qt49 must panic, not silently encode"
        );
    }

    #[test]
    fn inkling2_mq3_census_xt_and_base() {
        let l = tiny_mq3();
        // Keeper rule: no below-width head mints. The old `xt` shape (embed
        // 49 symmetric, unembed retained 44) is refused on both flags.
        let t = tiny_tensors_io(&l, true, 44);
        let n49 = t.iter().filter(|x| x.quant_type as u8 == 49).count();
        assert_eq!(n49, l.sidecars() + 1, "calibrated + embed at qt49");
        assert_eq!(
            t.iter().filter(|x| x.quant_type as u8 == 44).count(),
            1,
            "only the retained unembed stays qt44"
        );
        let e = check_rung(&l, &t, false).unwrap_err();
        assert!(e.contains("unembed") && e.contains("qt=49"), "{e}");
        let e = check_rung(&l, &t, true).unwrap_err();
        assert!(e.contains("unembed") && e.contains("qt=49"), "{e}");
        // `base`: embed + unembed at qt49.
        let t = tiny_tensors_io(&l, true, 49);
        assert!(t.iter().all(|x| x.quant_type as u8 != 44));
        check_rung(&l, &t, true).unwrap();
        // The keeper census no longer keys on the flag: the base shape
        // passes on both.
        check_rung(&l, &t, false).unwrap();
        // A stray qt44 tensor is refused on both flags: the keeper rule
        // admits nothing off the body width.
        let mut bad_base = tiny_tensors_io(&l, true, 49);
        bad_base.push(HfqTensor {
            name: "model.llm.layers.0.attn.extra.weight".into(),
            quant_type: QuantType::MQ4G256V2,
            shape: vec![4, 256],
            group_size: 256,
            data: vec![0u8; 4 * MQ4V2_GROUP_BYTES],
            spilled_len: 0,
        });
        let e = check_rung(&l, &bad_base, true).unwrap_err();
        assert!(e.contains("only qt49, F16"), "{e}");
        let mut bad_xt = tiny_tensors_io(&l, true, 44);
        bad_xt.push(HfqTensor {
            name: "model.llm.layers.0.attn.extra.weight".into(),
            quant_type: QuantType::MQ4G256V2,
            shape: vec![4, 256],
            group_size: 256,
            data: vec![0u8; 4 * MQ4V2_GROUP_BYTES],
            spilled_len: 0,
        });
        let e = check_rung(&l, &bad_xt, false).unwrap_err();
        assert!(e.contains("unembed") && e.contains("qt=49"), "{e}");
    }

    #[test]
    fn inkling2_dense44_split_census() {
        // Dense-A8 rung: qt44 attention under a qt49 body passes the census;
        // experts, embed, unembed and the census shape are unchanged.
        let mut l = tiny_mq3();
        l.dense_qt = 44;
        let t = tiny_tensors_io(&l, true, 49);
        let attn44 = t
            .iter()
            .filter(|x| {
                x.quant_type as u8 == 44
                    && x.name.contains(".attn.")
                    && !x.name.ends_with(".awq_scale.weight")
            })
            .count();
        assert_eq!(attn44, l.layers * 6, "six qt44 attention weights per layer");
        assert!(t
            .iter()
            .filter(|x| x.name.contains(".mlp.experts."))
            .all(|x| x.quant_type as u8 == 49 || x.name.ends_with(".awq_scale.weight")));
        check_rung(&l, &t, true).unwrap();
        // A stray qt44 tensor outside the dense set is still refused.
        let mut bad = tiny_tensors_io(&l, true, 49);
        bad.push(HfqTensor {
            name: "model.llm.layers.0.attn.extra.weight".into(),
            quant_type: QuantType::MQ4G256V2,
            shape: vec![4, 256],
            group_size: 256,
            data: vec![0u8; 4 * MQ4V2_GROUP_BYTES],
            spilled_len: 0,
        });
        let e = check_rung(&l, &bad, true).unwrap_err();
        assert!(e.contains("only qt49"), "{e}");
    }

    #[test]
    fn inkling2_mq6_dense44_split_census() {
        // Dense-A8 rung: qt44 attention under a qt47 body passes the census;
        // experts (qt47), embed (qt47 symmetric) and unembed (qt47) unchanged.
        let mut l = tiny_mq6();
        l.dense_qt = 44;
        let t = tiny_tensors_io(&l, true, 47);
        let attn44 = t
            .iter()
            .filter(|x| {
                x.quant_type as u8 == 44
                    && x.name.contains(".attn.")
                    && !x.name.ends_with(".awq_scale.weight")
            })
            .count();
        assert_eq!(attn44, l.layers * 6, "six qt44 attention weights per layer");
        assert!(t
            .iter()
            .filter(|x| x.name.contains(".mlp.experts."))
            .all(|x| x.quant_type as u8 == 47 || x.name.ends_with(".awq_scale.weight")));
        check_rung(&l, &t, true).unwrap();
        // A stray qt44 tensor outside the dense set is still refused.
        let mut bad = tiny_tensors_io(&l, true, 47);
        bad.push(HfqTensor {
            name: "model.llm.layers.0.attn.extra.weight".into(),
            quant_type: QuantType::MQ4G256V2,
            shape: vec![4, 256],
            group_size: 256,
            data: vec![0u8; 4 * MQ4V2_GROUP_BYTES],
            spilled_len: 0,
        });
        let e = check_rung(&l, &bad, true).unwrap_err();
        assert!(e.contains("only qt47"), "{e}");
    }

    #[test]
    fn inkling2_mq3_stray_qt49_is_refused() {
        // A qt44 body never admits a qt49 tensor.
        let l44 = tiny();
        let mut bad44 = tiny_tensors(&l44);
        bad44.push(HfqTensor {
            name: "model.llm.layers.0.attn.extra.weight".into(),
            quant_type: QuantType::MQ3G256V2,
            shape: vec![4, 256],
            group_size: 256,
            data: vec![0u8; 4 * MQ3V2_GROUP_BYTES],
            spilled_len: 0,
        });
        let e = check_rung(&l44, &bad44, false).unwrap_err();
        assert!(e.contains("only qt44, F16"), "{e}");
    }

    // ── router keep and recipe resolution ───────────────────────────────────

    #[test]
    fn inkling2_xts_router_predicate_is_exact() {
        assert!(is_router("model.llm.layers.0.mlp.gate.weight"));
        assert!(is_router("model.llm.layers.23.mlp.gate.weight"));
        assert!(!is_router("model.llm.layers.0.mlp.gate.bias"));
        assert!(!is_router("model.llm.layers.x.mlp.gate.weight"));
        assert!(!is_router(
            "model.llm.layers.0.mlp.experts.1.gate_up_proj.weight"
        ));
        assert!(!is_router("model.llm.layers.0.attn.gate_attn.weight"));
        assert!(!is_router("layers.0.mlp.gate.weight"));
        let l = Layout::mini();
        assert_eq!(
            attn_site_k(&l, "model.llm.layers.5.attn.wo_ud.weight"),
            Some(3072)
        );
        assert_eq!(
            attn_site_k(&l, "model.llm.layers.5.attn.wq_du.weight"),
            Some(2304)
        );
        assert_eq!(
            attn_site_k(&l, "model.llm.layers.5.attn.attn_sink_proj.weight"),
            None
        );
        assert_eq!(
            attn_site_k(&l, "model.llm.layers.5.attn.k_sconv.weight"),
            None
        );
    }

    fn recipe(extra: &[&str]) -> Result<Recipe, String> {
        let argv = ["hipfire-quantize", "--input", "i", "--output", "o"]
            .into_iter()
            .chain(extra.iter().copied());
        let matches = crate::cli::QuantizeArgs::command()
            .try_get_matches_from(argv)
            .unwrap();
        let args = crate::cli::QuantizeArgs::from_arg_matches(&matches).unwrap();
        let tier = args
            .tier
            .as_deref()
            .and_then(crate::model_filter::ProductTier::from_flag);
        resolve_recipe(&args, args.arch_id.unwrap_or(0), tier)
    }

    #[test]
    fn inkling2_xts_recipe_selection_leaves_legacy_untouched() {
        let xts = [
            "--arch-id",
            "24",
            "--format",
            "mq4v2",
            "--tier",
            "xt",
            "--mq4v2-symmetric",
        ];
        assert_eq!(
            recipe(&xts).unwrap(),
            Recipe {
                xts: true,
                base: false,
                mq5: false,
                mq3: false,
                mq6: false,
                f16_router: true,
                dense_44: false
            }
        );
        // Base rung: same body, same refusals, embed symmetric instead of affine.
        let base = [
            "--arch-id",
            "24",
            "--format",
            "mq4v2",
            "--tier",
            "base",
            "--mq4v2-symmetric",
        ];
        assert_eq!(
            recipe(&base).unwrap(),
            Recipe {
                xts: false,
                base: true,
                mq5: false,
                mq3: false,
                mq6: false,
                f16_router: true,
                dense_44: false
            }
        );
        // Pro with the symmetric flag is refused (stubbed): the MoE `pro`
        // role is a maintainer decision, not baked here.
        let pro_err = recipe(&[
            "--arch-id",
            "24",
            "--format",
            "mq4v2",
            "--tier",
            "pro",
            "--mq4v2-symmetric",
        ])
        .unwrap_err();
        assert!(
            pro_err.contains("maintainer decision"),
            "unexpected: {pro_err}"
        );
        // Legacy arch-24 invocations: nothing changes.
        for legacy in [
            vec!["--arch-id", "24", "--format", "mq4v2"],
            vec!["--arch-id", "24", "--format", "mq4v2", "--mq4v2-symmetric"],
            vec!["--arch-id", "24", "--format", "mq4v2", "--tier", "xt"],
            vec!["--arch-id", "24", "--format", "mq4v2", "--tier", "base"],
            vec!["--arch-id", "24", "--format", "mq4v2", "--tier", "pro"],
        ] {
            assert_eq!(
                recipe(&legacy).unwrap(),
                Recipe {
                    xts: false,
                    base: false,
                    mq5: false,
                    mq3: false,
                    mq6: false,
                    f16_router: false,
                    dense_44: false
                },
                "{legacy:?}"
            );
        }
        // A_R: explicit opt-in on the legacy path.
        assert_eq!(
            recipe(&[
                "--arch-id",
                "24",
                "--format",
                "mq4v2",
                "--inkling2-f16-router"
            ])
            .unwrap(),
            Recipe {
                xts: false,
                base: false,
                mq5: false,
                mq3: false,
                mq6: false,
                f16_router: true,
                dense_44: false
            }
        );
        // Other architectures never see the recipe, and refuse the flag.
        assert_eq!(
            recipe(&[
                "--arch-id",
                "6",
                "--format",
                "mq4v2",
                "--tier",
                "xt",
                "--mq4v2-symmetric"
            ])
            .unwrap(),
            Recipe {
                xts: false,
                base: false,
                mq5: false,
                mq3: false,
                mq6: false,
                f16_router: false,
                dense_44: false
            }
        );
        assert!(recipe(&["--arch-id", "6", "--inkling2-f16-router"]).is_err());
        // Ignored-flag combinations are refused, not silently dropped.
        for extra in [
            ["--awq"].as_slice(),
            &["--include-vision"],
            &["--fixed-tier", "embed:q8"],
            &["--inkling2-f16-router"],
        ] {
            let mut v = xts.to_vec();
            v.extend_from_slice(extra);
            assert!(recipe(&v).is_err(), "{extra:?}");
            let mut b = base.to_vec();
            b.extend_from_slice(extra);
            assert!(recipe(&b).is_err(), "{extra:?}");
        }
        let mut v = xts.to_vec();
        v[3] = "mq4";
        assert!(recipe(&v).unwrap_err().contains("--format mq4v2"));
        let mut b = base.to_vec();
        b[3] = "mq4";
        assert!(recipe(&b).unwrap_err().contains("--format mq4v2"));
        // D5 slow rungs: xt/base at qt48 via --mq5v2-symmetric --format mq5v2.
        let xt5 = [
            "--arch-id",
            "24",
            "--format",
            "mq5v2",
            "--tier",
            "xt",
            "--mq5v2-symmetric",
        ];
        let base5 = [
            "--arch-id",
            "24",
            "--format",
            "mq5v2",
            "--tier",
            "base",
            "--mq5v2-symmetric",
        ];
        for (flags, want_base) in [(&xt5[..], false), (&base5[..], true)] {
            assert_eq!(
                recipe(flags).unwrap(),
                Recipe {
                    xts: false,
                    base: want_base,
                    mq5: true,
                    mq3: false,
                    mq6: false,
                    f16_router: true,
                    dense_44: false
                },
                "{flags:?}"
            );
        }
        // The two symmetric flags select different widths: never both.
        let mut both = xt5.to_vec();
        both.push("--mq4v2-symmetric");
        assert!(recipe(&both).unwrap_err().contains("exactly one"));
        // D5 needs --format mq5v2, and the mq4 format never admits it.
        let mut wrong = xt5.to_vec();
        wrong[3] = "mq4v2";
        assert!(recipe(&wrong).unwrap_err().contains("--format mq5v2"));
        // Pro with the mq5 flag is refused like the mq4 one (tiers plan §5.4).
        let pro5_err = recipe(&[
            "--arch-id",
            "24",
            "--format",
            "mq5v2",
            "--tier",
            "pro",
            "--mq5v2-symmetric",
        ])
        .unwrap_err();
        assert!(
            pro5_err.contains("maintainer decision"),
            "unexpected: {pro5_err}"
        );
        // Non-arch-24 refuses the flag outright (no silent no-op).
        assert!(recipe(&["--arch-id", "6", "--mq5v2-symmetric"]).is_err());
        // D5 inherits the ignored-flag refusals.
        for extra in [["--awq"].as_slice(), &["--mq3v2-symmetric"]] {
            let mut q = xt5.to_vec();
            q.extend_from_slice(extra);
            assert!(recipe(&q).is_err(), "{extra:?}");
        }
        // D6 slow rungs: xt/base at qt49 via --mq3v2-symmetric --format mq3v2.
        let xt6 = [
            "--arch-id",
            "24",
            "--format",
            "mq3v2",
            "--tier",
            "xt",
            "--mq3v2-symmetric",
        ];
        let base6 = [
            "--arch-id",
            "24",
            "--format",
            "mq3v2",
            "--tier",
            "base",
            "--mq3v2-symmetric",
        ];
        for (flags, want_base) in [(&xt6[..], false), (&base6[..], true)] {
            assert_eq!(
                recipe(flags).unwrap(),
                Recipe {
                    xts: false,
                    base: want_base,
                    mq5: false,
                    mq3: true,
                    mq6: false,
                    f16_router: true,
                    dense_44: false
                },
                "{flags:?}"
            );
        }
        // The three symmetric flags select different widths: never two.
        for other in ["--mq4v2-symmetric", "--mq5v2-symmetric"] {
            let mut both = xt6.to_vec();
            both.push(other);
            assert!(recipe(&both).unwrap_err().contains("exactly one"));
        }
        // D6 needs --format mq3v2, and the mq4 format never admits it.
        let mut wrong = xt6.to_vec();
        wrong[3] = "mq4v2";
        assert!(recipe(&wrong).unwrap_err().contains("--format mq3v2"));
        // Pro with the mq3 flag is refused like the mq4/mq5 ones (tiers plan §5.4).
        let pro6_err = recipe(&[
            "--arch-id",
            "24",
            "--format",
            "mq3v2",
            "--tier",
            "pro",
            "--mq3v2-symmetric",
        ])
        .unwrap_err();
        assert!(
            pro6_err.contains("maintainer decision"),
            "unexpected: {pro6_err}"
        );
        // Non-arch-24 refuses the flag outright (no silent no-op).
        assert!(recipe(&["--arch-id", "6", "--mq3v2-symmetric"]).is_err());
        // D6 inherits the ignored-flag refusals.
        for extra in [["--awq"].as_slice(), &["--mq5v2-symmetric"]] {
            let mut q = xt6.to_vec();
            q.extend_from_slice(extra);
            assert!(recipe(&q).is_err(), "{extra:?}");
        }
        // --dense-qt44 rides the D5/D6 rungs: accepted with either body flag,
        // refused alone, on D1 rungs, and off arch 24.
        for rung in [&xt6[..], &base6[..], &xt5[..], &base5[..]] {
            let mut q = rung.to_vec();
            q.push("--dense-qt44");
            let r = recipe(&q).unwrap();
            assert!(r.dense_44, "{rung:?}");
            assert!(r.mq3 || r.mq5, "{rung:?}");
        }
        assert!(recipe(&["--arch-id", "24", "--dense-qt44"]).is_err());
        assert!(recipe(&["--arch-id", "6", "--dense-qt44"]).is_err());
        let mut d1 = xts.to_vec();
        d1.push("--dense-qt44");
        assert!(recipe(&d1).is_err(), "D1 is already qt44 dense");
    }

    #[test]
    fn inkling2_mq6_recipe_selection() {
        // MQ6 rungs: base at qt47 via --mq6v2-symmetric --format mq6v2, with
        // (--dense-qt44, the xts fast-dense arm) or without (the uniform arm,
        // dense follows the body width like the mq5/mq3 bases).
        let base6 = [
            "--arch-id",
            "24",
            "--format",
            "mq6v2",
            "--tier",
            "base",
            "--mq6v2-symmetric",
            "--dense-qt44",
        ];
        assert_eq!(
            recipe(&base6).unwrap(),
            Recipe {
                xts: false,
                base: true,
                mq5: false,
                mq3: false,
                mq6: true,
                f16_router: true,
                dense_44: true
            },
            "{base6:?}"
        );
        // Without --dense-qt44 the rung resolves as the uniform arm.
        let mut no_dense = base6.to_vec();
        no_dense.retain(|&f| f != "--dense-qt44");
        assert_eq!(
            recipe(&no_dense).unwrap(),
            Recipe {
                xts: false,
                base: true,
                mq5: false,
                mq3: false,
                mq6: true,
                f16_router: true,
                dense_44: false
            },
            "{no_dense:?}"
        );
        // xt at a lifted width is refused at write time, not at recipe time:
        // the recipe resolves, the keeper census refuses the below-width head.
        let mut xt6 = base6.to_vec();
        xt6[5] = "xt";
        assert!(recipe(&xt6).unwrap().mq6, "{xt6:?}");
        // Wrong format is refused.
        let mut wrong = base6.to_vec();
        wrong[3] = "mq4v2";
        assert!(recipe(&wrong).unwrap_err().contains("--format mq6v2"));
        // Pro with the mq6 flag is refused like the other rungs.
        let mut pro = base6.to_vec();
        pro[5] = "pro";
        assert!(recipe(&pro).unwrap_err().contains("maintainer decision"));
        // Non-arch-24 refuses the flag outright (no silent no-op).
        assert!(recipe(&["--arch-id", "6", "--mq6v2-symmetric"]).is_err());
        assert!(recipe(&["--arch-id", "6", "--format", "mq6v2", "--mq6v2-symmetric"]).is_err());
        // The mq6 flag composes with nothing else: never two body widths.
        for other in [
            "--mq4v2-symmetric",
            "--mq5v2-symmetric",
            "--mq3v2-symmetric",
        ] {
            let mut both = base6.to_vec();
            both.push(other);
            assert!(recipe(&both).unwrap_err().contains("exactly one"));
        }
        // D6/D5 ignored-flag refusals apply unchanged.
        for extra in [["--awq"].as_slice(), &["--mq3v2-symmetric"]] {
            let mut q = base6.to_vec();
            q.extend_from_slice(extra);
            assert!(recipe(&q).is_err(), "{extra:?}");
        }
    }

    // ── census ──────────────────────────────────────────────────────────────

    /// A complete tiny XTS tensor list: calibrated qt44 + unit sidecars,
    /// F16 routers, affine embed, symmetric unembed, one extra F16 tensor.
    /// `embed` goes last so the unchanged runtime reader's symmetric sampler
    /// (first four qt44 tensors) sees symmetric headers.
    fn tiny_tensors(l: &Layout) -> Vec<HfqTensor> {
        tiny_tensors_io(l, false, 44)
    }

    /// Full tiny census with explicit IO containers: `embed_symmetric`
    /// selects the embed encoder arm, `unembed_qt` the unembed width (44 on
    /// the D1 rungs, 48/49/47 on the lifted `base` rungs; a 44 unembed under a
    /// lifted body is census-refused by the keeper rule).
    fn tiny_tensors_io(l: &Layout, embed_symmetric: bool, unembed_qt: u8) -> Vec<HfqTensor> {
        let mut t = Vec::new();
        for layer in 0..l.layers {
            let base = format!("model.llm.layers.{layer}.mlp");
            for (i, &(leaf, m, k)) in l.attn.iter().enumerate() {
                let name = l.attn_name(layer, leaf);
                t.extend(encode_attn(l, &name, &rand_f32(m * k, 100 + i as u32), m, k).unwrap());
            }
            let (r13, c13) = (2 * l.inter, l.hidden);
            t.extend(
                encode_experts(
                    l,
                    &base,
                    &rand_f32(l.experts * r13 * c13, 21),
                    l.experts,
                    r13,
                    c13,
                    true,
                )
                .unwrap(),
            );
            let (r2, c2) = (l.hidden, l.inter);
            t.extend(
                encode_experts(
                    l,
                    &base,
                    &rand_f32(l.experts * r2 * c2, 22),
                    l.experts,
                    r2,
                    c2,
                    false,
                )
                .unwrap(),
            );
            t.push(HfqTensor {
                name: l.router_name(layer),
                quant_type: QuantType::F16,
                shape: vec![l.experts as u32, l.hidden as u32],
                group_size: 0,
                data: vec![0x11; l.experts * l.hidden * 2],
                spilled_len: 0,
            });
        }
        t.push(HfqTensor {
            name: "model.llm.norm.weight".into(),
            quant_type: QuantType::F16,
            shape: vec![l.hidden as u32],
            group_size: 0,
            data: vec![0x22; l.hidden * 2],
            spilled_len: 0,
        });
        t.extend(
            encode_unembed(
                "model.llm.unembed.weight",
                &rand_f32(l.vocab * l.hidden, 31),
                l.vocab,
                l.hidden,
                unembed_qt,
            )
            .unwrap(),
        );
        t.extend(
            encode_embed(
                l,
                "model.llm.embed.weight",
                &rand_f32(l.vocab * l.hidden, 32),
                l.vocab,
                l.hidden,
                embed_symmetric,
            )
            .unwrap(),
        );
        t
    }

    fn check(l: &Layout, t: &[HfqTensor]) -> Result<(), String> {
        check_rung(l, t, false)
    }

    fn check_rung(l: &Layout, t: &[HfqTensor], base: bool) -> Result<(), String> {
        let entries: Vec<Entry<'_>> = t.iter().map(Entry::from).collect();
        check_template(l, &entries, base)
    }

    #[test]
    fn inkling2_xts_sidecar_census() {
        let l = tiny();
        let t = tiny_tensors(&l);
        let sidecars: Vec<&HfqTensor> = t
            .iter()
            .filter(|x| x.name.ends_with(".awq_scale.weight"))
            .collect();
        assert_eq!(sidecars.len(), l.sidecars());
        assert_eq!(l.sidecars(), 1 * (6 + 2 * 2));
        let qt44 = t.iter().filter(|x| x.quant_type as u8 == 44).count();
        assert_eq!(qt44, l.sidecars() + 2, "calibrated + embed + unembed");
        assert!(t.iter().all(|x| x.quant_type as u8 != 13), "no legacy qt13");
        check(&l, &t).unwrap();
        // Sidecars are all-ones F16 and each shared q-producer sidecar is equal.
        for s in &sidecars {
            assert!(
                s.data.chunks_exact(2).all(|c| c == [0x00, 0x3C]),
                "{}",
                s.name
            );
        }
        // The real geometry's counts (contract: 6,288 pairs, 13,078 tensors).
        let m = Layout::mini();
        assert_eq!(m.sidecars(), 6288);
        assert_eq!(m.calibrated().len(), 6288);
        assert_eq!(6144 + 144 + 2 + 6288 + 24 + 476, MINI_TOTAL_TENSORS);
    }

    #[test]
    fn inkling2_xts_census_rejects_deviations() {
        let l = tiny();
        let good = tiny_tensors(&l);
        let drop = |pat: &str| -> Vec<HfqTensor> {
            good.iter()
                .filter(|t| t.name != pat)
                .map(|t| HfqTensor {
                    name: t.name.clone(),
                    quant_type: t.quant_type,
                    shape: t.shape.clone(),
                    group_size: t.group_size,
                    data: Vec::new(),
                    spilled_len: 0,
                })
                .collect()
        };
        let e = check(&l, &drop("model.llm.layers.0.attn.wq_du.awq_scale.weight")).unwrap_err();
        assert!(e.contains("missing AWQ sidecar"), "{e}");
        let e = check(
            &l,
            &drop("model.llm.layers.0.mlp.experts.1.down_proj.weight"),
        )
        .unwrap_err();
        assert!(e.contains("missing calibrated tensor"), "{e}");
        let e = check(&l, &drop("model.llm.layers.0.mlp.gate.weight")).unwrap_err();
        assert!(e.contains("missing router"), "{e}");
        let e = check(&l, &drop("model.llm.embed.weight")).unwrap_err();
        assert!(e.contains("missing"), "{e}");

        let mut t = drop("");
        // router quantized (A's layout) instead of F16
        t.iter_mut()
            .find(|x| x.name.ends_with("mlp.gate.weight"))
            .unwrap()
            .quant_type = QuantType::MQ4G256V2;
        assert!(check(&l, &t).unwrap_err().contains("router"));
        // legacy qt13 expert
        let mut t = drop("");
        t.iter_mut()
            .find(|x| x.name.ends_with("experts.0.gate_up_proj.weight"))
            .unwrap()
            .quant_type = QuantType::MQ4G256;
        assert!(check(&l, &t).unwrap_err().contains("qt=13"));
        // down not padded
        let mut t = drop("");
        let d = t
            .iter_mut()
            .find(|x| x.name.ends_with("experts.0.down_proj.weight"))
            .unwrap();
        d.shape = vec![l.hidden as u32, l.inter as u32];
        assert!(check(&l, &t).unwrap_err().contains("down_proj"));
        // sidecar on the embed
        let mut t = drop("");
        t.push(HfqTensor {
            name: "model.llm.embed.awq_scale.weight".into(),
            quant_type: QuantType::F16,
            shape: vec![l.hidden as u32],
            group_size: 0,
            data: Vec::new(),
            spilled_len: 0,
        });
        assert!(check(&l, &t)
            .unwrap_err()
            .contains("must not carry a sidecar"));
        // stray qt44 tensor
        let mut t = drop("");
        t.push(HfqTensor {
            name: "model.llm.layers.0.attn.extra.weight".into(),
            quant_type: QuantType::MQ4G256V2,
            shape: vec![4, 256],
            group_size: 256,
            data: Vec::new(),
            spilled_len: 0,
        });
        assert!(check(&l, &t).unwrap_err().contains("unexpected qt44"));
        // orphan sidecar
        let mut t = drop("");
        t.push(HfqTensor {
            name: "model.llm.norm.awq_scale.weight".into(),
            quant_type: QuantType::F16,
            shape: vec![l.hidden as u32],
            group_size: 0,
            data: Vec::new(),
            spilled_len: 0,
        });
        assert!(check(&l, &t).unwrap_err().contains("orphan"));
    }

    #[test]
    fn inkling2_xts_metadata_stamp_and_slack() {
        let l = Layout::mini();
        let mut obj = serde_json::Map::new();
        stamp_metadata(&mut obj, &l);
        assert_eq!(obj[LAYOUT_KEY], "qt44-padded-awq-v1");
        let m = &obj[MANIFEST_KEY];
        assert_eq!(m["down_k_logical"], 1152);
        assert_eq!(m["down_k_physical"], 1280);
        assert_eq!(m["awq_sidecars"], 6288);
        assert_eq!(m["calibration"], "rtn-s1");
        // The D5 body stamps its own layout name under the same key; the
        // manifest shape is width-independent.
        let l5 = Layout::mini_mq5();
        assert_eq!(l5.layout_name(), "qt48-padded-awq-v1");
        assert_eq!(l5.group_bytes(), 168);
        let mut obj5 = serde_json::Map::new();
        stamp_metadata(&mut obj5, &l5);
        assert_eq!(obj5[LAYOUT_KEY], "qt48-padded-awq-v1");
        assert_eq!(obj5[MANIFEST_KEY]["awq_sidecars"], 6288);
        // The D6 body likewise: 104 B container, same census shape.
        let l6 = Layout::mini_mq3();
        assert_eq!(l6.layout_name(), "qt49-padded-awq-v1");
        assert_eq!(l6.group_bytes(), 104);
        assert_eq!(l6.body_quant(), QuantType::MQ3G256V2);
        let mut obj6 = serde_json::Map::new();
        stamp_metadata(&mut obj6, &l6);
        assert_eq!(obj6[LAYOUT_KEY], "qt49-padded-awq-v1");
        assert_eq!(obj6[MANIFEST_KEY]["awq_sidecars"], 6288);

        // reserve_front_slack always leaves room for the import's metadata.
        let t = tiny_tensors(&tiny());
        for pad in 0..40usize {
            let meta = serde_json::json!({ "x": "a".repeat(60 * pad) }).to_string();
            let out = reserve_front_slack(&meta, &t).unwrap();
            let index_len: usize = 4 + t
                .iter()
                .map(|x| index_record_len(&x.name, x.shape.len()))
                .sum::<usize>();
            let used = 32 + out.len() + index_len;
            assert!(
                ((used + 4095) & !4095) - used >= IMPORT_METADATA_GROWTH,
                "pad {pad}"
            );
        }
    }

    // ── final-code import ───────────────────────────────────────────────────

    fn build_tiny_b(dir: &Path, l: &Layout) -> PathBuf {
        let t = tiny_tensors(l);
        let mut obj = serde_json::Map::new();
        obj.insert("architecture".into(), "inkling2_loop".into());
        obj.insert("hipfire_product_tier".into(), "xt".into());
        obj.insert("hipfire_base_format".into(), "mq4v2".into());
        obj.insert("mq4v2.symmetric".into(), 1.into());
        stamp_metadata(&mut obj, l);
        let meta = reserve_front_slack(&serde_json::Value::Object(obj).to_string(), &t).unwrap();
        let path = dir.join("b.hfq");
        write_hfq(&path, ARCH_ID, &meta, &t, None).unwrap();
        path
    }

    struct Rec {
        name: String,
        m: usize,
        k: usize,
        qt: String,
        sha: String,
        s: Vec<u8>,
        grid: Vec<u8>,
        codes: Vec<u8>,
    }

    /// One valid record per calibrated tensor, derived from B's own grid and
    /// codes (one code bumped so the import visibly changes bytes) with
    /// non-unit S (down tail 1.0; q-producer siblings share S).
    fn valid_records(b: &RuntimeHfqFile, l: &Layout, sha: &str) -> Vec<Rec> {
        let mut out = Vec::new();
        for (name, m, k) in l.calibrated() {
            let (_, data) = b.tensor_data(&name).unwrap();
            let mut grid = Vec::new();
            let mut codes = Vec::new();
            for g in data.chunks_exact(MQ4V2_GROUP_BYTES) {
                grid.extend_from_slice(&g[..8]);
                codes.extend_from_slice(&unpack_codes(g));
            }
            codes[3] = (codes[3] + 5) % 16;
            let live = if l.is_down(&name) { l.inter } else { k };
            let key = shared_scale_group(&name).unwrap_or_else(|| name.clone());
            let seed = key
                .bytes()
                .fold(0u32, |a, c| a.wrapping_mul(31).wrapping_add(c as u32));
            let s: Vec<u8> = (0..k)
                .flat_map(|i| {
                    let v = if i < live {
                        0.5 + ((i as u32 + seed) % 7) as f32 * 0.25
                    } else {
                        1.0
                    };
                    f32_to_f16(v).to_le_bytes()
                })
                .collect();
            out.push(Rec {
                name,
                m,
                k,
                qt: "44".into(),
                sha: sha.into(),
                s,
                grid,
                codes,
            });
        }
        out
    }

    fn write_records(dir: &Path, recs: &[Rec]) {
        std::fs::create_dir_all(dir).unwrap();
        for (i, r) in recs.iter().enumerate() {
            let tensors = [
                (
                    "S_f16",
                    TensorView::new(Dtype::F16, vec![r.k], &r.s).unwrap(),
                ),
                (
                    "d_z_f16",
                    TensorView::new(Dtype::F16, vec![r.m, r.k / 256, 2, 2], &r.grid).unwrap(),
                ),
                (
                    "codes_u8",
                    TensorView::new(Dtype::U8, vec![r.m, r.k], &r.codes).unwrap(),
                ),
            ];
            let metadata = std::collections::HashMap::from([
                ("name".to_string(), r.name.clone()),
                ("M".into(), r.m.to_string()),
                ("K".into(), r.k.to_string()),
                ("qt".into(), r.qt.clone()),
                ("source_sha".into(), r.sha.clone()),
            ]);
            serialize_to_file(
                tensors,
                Some(metadata),
                &dir.join(format!("r{i:03}.safetensors")),
            )
            .unwrap();
        }
    }

    fn import(b: &Path, dir: &Path, out: &Path, l: &Layout) -> Result<(usize, String), String> {
        crate::pipeline::export_mq4v2_final_codes_with(b, dir, out, l)
    }

    /// Build B, apply `mutate` to the valid records, import; returns the error text.
    fn reject(mutate: impl FnOnce(&mut Vec<Rec>)) -> String {
        let l = tiny();
        let dir = tempfile::tempdir().unwrap();
        let b = build_tiny_b(dir.path(), &l);
        let sha = crate::calibration::sha256_file_hex(&b).unwrap();
        let bf = RuntimeHfqFile::open_with_reap_plan(&b, None).unwrap();
        let mut recs = valid_records(&bf, &l, &sha);
        mutate(&mut recs);
        write_records(&dir.path().join("recs"), &recs);
        let out = dir.path().join("c.hfq");
        let e = import(&b, &dir.path().join("recs"), &out, &l).unwrap_err();
        assert!(!out.exists(), "a refused import must not leave an output");
        e
    }

    #[test]
    fn inkling2_xts_import_accepts_exact_record_set() {
        let l = tiny();
        let dir = tempfile::tempdir().unwrap();
        let b = build_tiny_b(dir.path(), &l);
        let sha = crate::calibration::sha256_file_hex(&b).unwrap();
        let bf = RuntimeHfqFile::open_with_reap_plan(&b, None).unwrap();
        let mut recs = valid_records(&bf, &l, &sha);
        // A zero-scale half carrying the mid code (what B's encoder emits) and
        // one carrying code 0 both canonicalize to d=0, z=0x8000, code 8.
        for (idx, fill) in [(0usize, 8u8), (1usize, 0u8)] {
            let r = &mut recs[idx];
            r.grid[0..4].copy_from_slice(&[0, 0, 0x00, 0x80]);
            r.codes[..128].fill(fill);
        }
        write_records(&dir.path().join("recs"), &recs);
        let c = dir.path().join("c.hfq");
        let (n, src) = import(&b, &dir.path().join("recs"), &c, &l).unwrap();
        assert_eq!(n, l.sidecars());
        assert_eq!(src, sha);

        let cf = RuntimeHfqFile::open_with_reap_plan(&c, None).unwrap();
        // Same tensor index, header and data offset; only the manifest advanced.
        assert_eq!(bf.data_offset(), cf.data_offset());
        assert_eq!(bf.tensors().len(), cf.tensors().len());
        for (x, y) in bf.tensors().iter().zip(cf.tensors()) {
            assert_eq!(
                (
                    &x.name,
                    x.quant_type,
                    &x.shape,
                    x.group_size,
                    x.data_offset,
                    x.data_size
                ),
                (
                    &y.name,
                    y.quant_type,
                    &y.shape,
                    y.group_size,
                    y.data_offset,
                    y.data_size
                )
            );
        }
        let mut mb: serde_json::Value = serde_json::from_str(&bf.metadata_json).unwrap();
        let mut mc: serde_json::Value = serde_json::from_str(&cf.metadata_json).unwrap();
        let man = mc[MANIFEST_KEY].take();
        assert_eq!(man["calibration"], "h2-v1");
        assert_eq!(man["source_sha256"], sha.as_str());
        assert_eq!(man["records"], l.sidecars());
        assert_eq!(man["record_set_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(man["awq_sidecars"], l.sidecars());
        let man_b = mb[MANIFEST_KEY].take();
        assert_eq!(man_b["calibration"], "rtn-s1");
        assert_eq!(mb, mc, "all other metadata keys are untouched");

        let calibrated: BTreeSet<String> = l.calibrated().into_iter().map(|(n, _, _)| n).collect();
        let by_rec: HashMap<&str, &Rec> = recs.iter().map(|r| (r.name.as_str(), r)).collect();
        for t in bf.tensors() {
            let (_, before) = bf.tensor_data(&t.name).unwrap();
            let (_, after) = cf.tensor_data(&t.name).unwrap();
            if let Some(stem) = t.name.strip_suffix(".awq_scale.weight") {
                let r = by_rec[format!("{stem}.weight").as_str()];
                assert_eq!(after, r.s.as_slice(), "{} sidecar", t.name);
            } else if calibrated.contains(&t.name) {
                let r = by_rec[t.name.as_str()];
                assert_eq!(
                    after,
                    pack_final_codes(r.m, r.k, &r.grid, &r.codes).unwrap(),
                    "{}",
                    t.name
                );
                assert_ne!(after, before, "{} must change", t.name);
            } else {
                assert_eq!(after, before, "{} must stay byte-identical", t.name);
            }
        }
        // Zero-scale half: header (0, 0x8000) and mid-code bytes for both records.
        for idx in [0usize, 1] {
            let (_, d) = cf.tensor_data(&recs[idx].name).unwrap();
            assert_eq!(&d[..4], &[0, 0, 0x00, 0x80]);
            assert!(
                d[8..8 + 64].iter().all(|&b| b == 0x88),
                "mid code 8 in the zero half"
            );
        }
        // The standing runtime sampler accepts the result's symmetric headers.
        assert!(cf.mq4v2_symmetric());
    }

    #[test]
    fn inkling2_xts_import_refuses_bad_record_sets() {
        // missing record
        let e = reject(|r| {
            r.pop();
        });
        assert!(e.contains("no final-code record"), "{e}");
        // extra record naming an uncalibrated tensor (embed has no sidecar)
        let e = reject(|r| {
            let extra = Rec {
                name: "model.llm.embed.weight".into(),
                ..clone_rec(&r[0])
            };
            r.push(extra);
        });
        assert!(e.contains("do not name a calibrated"), "{e}");
        // duplicate record
        let e = reject(|r| {
            let dup = clone_rec(&r[0]);
            r.push(dup);
        });
        assert!(e.contains("duplicate"), "{e}");
        // wrong source sha
        let e = reject(|r| r[2].sha = "0".repeat(64));
        assert!(e.contains("does not match input artifact"), "{e}");
        // wrong qt
        let e = reject(|r| r[2].qt = "13".into());
        assert!(e.contains("qt=13"), "{e}");
    }

    fn clone_rec(r: &Rec) -> Rec {
        Rec {
            name: r.name.clone(),
            m: r.m,
            k: r.k,
            qt: r.qt.clone(),
            sha: r.sha.clone(),
            s: r.s.clone(),
            grid: r.grid.clone(),
            codes: r.codes.clone(),
        }
    }

    #[test]
    fn inkling2_xts_import_refuses_malformed_records() {
        // wrong M (and codes sized to match so the record itself is well formed)
        let e = reject(|r| {
            let x = &mut r[0];
            x.m += 1;
            let extra_grid = x.grid[..(x.k / 256) * 8].to_vec();
            x.grid.extend_from_slice(&extra_grid);
            let extra = x.codes[..x.k].to_vec();
            x.codes.extend_from_slice(&extra);
        });
        assert!(e.contains("source type-map entry"), "{e}");
        // wrong K for a down tensor (unpadded 128): sidecar/shape mismatch
        let e = reject(|r| {
            let i = r
                .iter()
                .position(|x| x.name.ends_with("down_proj.weight"))
                .unwrap();
            let x = &mut r[i];
            x.k = 512; // 256-aligned but not the physical down K
            x.s = unit_sidecar_f16(x.k);
            x.grid = vec![0; x.m * (x.k / 256) * 8];
            x.codes = vec![0; x.m * x.k];
            for g in x.grid.chunks_exact_mut(8) {
                g[2..4].copy_from_slice(&0x8000u16.to_le_bytes());
                g[6..8].copy_from_slice(&0x8000u16.to_le_bytes());
            }
        });
        assert!(e.contains("down record K"), "{e}");
        // non-symmetric z
        let e = reject(|r| r[0].grid[2..4].copy_from_slice(&0x1234u16.to_le_bytes()));
        assert!(e.contains("not symmetric"), "{e}");
        // negative d (with z = f16(-8d) so only the sign is wrong)
        let e = reject(|r| {
            let d = f32_to_f16(-0.25);
            r[0].grid[0..2].copy_from_slice(&d.to_le_bytes());
            r[0].grid[2..4].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        });
        assert!(e.contains("negative"), "{e}");
        // d == 0 must carry z = 0x8000, not +0
        let e = reject(|r| {
            r[0].grid[0..4].copy_from_slice(&[0, 0, 0, 0]);
            r[0].codes[..128].fill(0);
        });
        assert!(e.contains("not symmetric"), "{e}");
        // non-positive and non-finite S
        let e = reject(|r| r[0].s[0..2].copy_from_slice(&0u16.to_le_bytes()));
        assert!(e.contains("finite and positive"), "{e}");
        let e = reject(|r| r[0].s[0..2].copy_from_slice(&0x7C00u16.to_le_bytes()));
        assert!(e.contains("finite and positive"), "{e}");
        // down S tail must be exactly 1.0
        let e = reject(|r| {
            let i = r
                .iter()
                .position(|x| x.name.ends_with("down_proj.weight"))
                .unwrap();
            let n = r[i].s.len();
            r[i].s[n - 2..].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        });
        assert!(e.contains("padded tail"), "{e}");
        // wq_du / wr_du / gate_attn sidecars must be identical
        let e = reject(|r| {
            let i = r
                .iter()
                .position(|x| x.name.ends_with("attn.wr_du.weight"))
                .unwrap();
            r[i].s[0..2].copy_from_slice(&f32_to_f16(3.0).to_le_bytes());
        });
        assert!(e.contains("shared producer group"), "{e}");
    }

    #[test]
    fn inkling2_xts_import_requires_the_rtn_control_template() {
        let l = tiny();
        let dir = tempfile::tempdir().unwrap();
        let b = build_tiny_b(dir.path(), &l);
        let bf = RuntimeHfqFile::open_with_reap_plan(&b, None).unwrap();
        let tensors = bf.tensors();
        validate_template(&l, &bf.metadata_json, tensors).unwrap();
        // The base rung imports through the same template as xt.
        let base_meta = bf.metadata_json.replace("\"xt\"", "\"base\"");
        assert_ne!(base_meta, bf.metadata_json);
        validate_template(&l, &base_meta, tensors).unwrap();
        for (from, to, needle) in [
            ("qt44-padded-awq-v1", "qt44-other", LAYOUT_KEY),
            ("\"rtn-s1\"", "\"h2-v1\"", "rtn-s1"),
            ("\"xt\"", "\"pro\"", "hipfire_product_tier"),
            (
                "\"mq4v2.symmetric\":1",
                "\"mq4v2.symmetric\":0",
                "mq4v2.symmetric",
            ),
            (
                "\"down_k_physical\":256",
                "\"down_k_physical\":512",
                "geometry",
            ),
        ] {
            let meta = bf.metadata_json.replace(from, to);
            assert_ne!(meta, bf.metadata_json, "{from}");
            let e = validate_template(&l, &meta, &tensors).unwrap_err();
            assert!(e.contains(needle), "{from}: {e}");
        }
    }
}
