// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Loop geometry and fail-closed validation, ported from llama.cpp's
//! `llama_model_inkling2_loop::load_arch_hparams` and the merged converter's
//! `Inkling2LoopModel.__init__` (merge `29b52d398`).

/// Provisional primary arch id; cheap to change before any artifact ships.
pub const ARCH_ID: u32 = 24;
/// Provisional MTP draft sidecar id.
pub const MTP_SIDECAR_ARCH_ID: u32 = 25;
/// Upstream `LLAMA_MAX_LAYERS` (llama-hparams.h at the merge commit).
pub const LLAMA_MAX_LAYERS: usize = 512;

/// Top-level HFQ metadata key carrying the typed MQ layout hint (the key name
/// predates the qt48 body; the value names the container).
pub const MQ4_LAYOUT_KEY: &str = "hipfire_inkling2_mq4_layout";
/// The D1 layout value: symmetric qt44 + F16 AWQ sidecars + padded routed down.
pub const MQ4_LAYOUT_XTS: &str = "qt44-padded-awq-v1";
/// The D5 layout value: symmetric qt48 + F16 AWQ sidecars + padded routed
/// down (same census shape, 168 B container, mid-16 grid). The fast grouped
/// core does not exist for this width: the rung rides the explicit F16-control
/// path, and retained serve stays refused until the fast core lands.
pub const MQ5_LAYOUT_XTS: &str = "qt48-padded-awq-v1";
/// The MQ6 layout value: symmetric qt47 + F16 AWQ sidecars + padded routed
/// down (same census shape, 200 B container, mid-32 grid). No grouped core
/// exists for this width yet: explicit F16-control path, retained serve
/// refused until the fast core lands (same deferred gate as D5/D6).
pub const MQ6_LAYOUT_XTS: &str = "qt47-padded-awq-v1";
/// The D6 layout value: symmetric qt49 + F16 AWQ sidecars + padded routed
/// down (104 B container, mid-4 grid). The body width rides the tag: experts,
/// embed and unembed are qt49, dense may stay qt44 (the dense-A8 split).
/// Execution matches the lifted rungs (explicit F16-control path; the fast
/// grouped core runs under its opt-in, retained serve admits per width).
pub const MQ3_LAYOUT_XTS: &str = "qt49-padded-awq-v1";

/// Typed weight layout of an Inkling-2-Mini HFQ. The metadata value is a hint
/// that the loader certifies against the exact tensor census; it is never
/// inferred from tensor formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mq4Layout {
    /// Key absent: the shipped RTN artifact (qt13 experts, flat down, qt44 routers).
    Legacy,
    /// `qt44-padded-awq-v1`: see `xts/CONTRACT.md`.
    Qt44PaddedAwqV1,
    /// `qt48-padded-awq-v1`: the D5 slow rung (certified by the tier-aware
    /// census in `weights::certify_xts`, executed on the F16-control path).
    Qt48PaddedAwqV1,
    /// `qt47-padded-awq-v1`: the MQ6 rung (same certification shape, 200 B
    /// container, mid-32 grid; explicit F16-control path, fast grouped core
    /// deferred — no W6A8 core exists yet).
    Qt47PaddedAwqV1,
    /// `qt49-padded-awq-v1`: the D6 rung (full qt49 body: experts, embed and
    /// unembed at qt49, dense qt44 or qt49; same execution contract as the
    /// lifted rungs).
    Qt49PaddedAwqV1,
}

impl Mq4Layout {
    /// Read the typed hint from the top level of the HFQ metadata JSON: absent
    /// is [`Mq4Layout::Legacy`], a known tag is its layout, anything else
    /// (unknown string, non-string value) is a clean load error.
    pub fn from_metadata(meta: &serde_json::Value) -> Result<Self, String> {
        match meta.get(MQ4_LAYOUT_KEY) {
            None => Ok(Self::Legacy),
            Some(serde_json::Value::String(s)) if s == MQ4_LAYOUT_XTS => Ok(Self::Qt44PaddedAwqV1),
            Some(serde_json::Value::String(s)) if s == MQ5_LAYOUT_XTS => Ok(Self::Qt48PaddedAwqV1),
            Some(serde_json::Value::String(s)) if s == MQ6_LAYOUT_XTS => Ok(Self::Qt47PaddedAwqV1),
            Some(serde_json::Value::String(s)) if s == MQ3_LAYOUT_XTS => Ok(Self::Qt49PaddedAwqV1),
            Some(other) => Err(format!(
                "inkling2: unknown {MQ4_LAYOUT_KEY} {other} (supported: absent, \"{MQ4_LAYOUT_XTS}\", \"{MQ5_LAYOUT_XTS}\", \"{MQ6_LAYOUT_XTS}\", \"{MQ3_LAYOUT_XTS}\")"
            )),
        }
    }

    pub fn is_xts(self) -> bool {
        matches!(
            self,
            Self::Qt44PaddedAwqV1
                | Self::Qt48PaddedAwqV1
                | Self::Qt47PaddedAwqV1
                | Self::Qt49PaddedAwqV1
        )
    }
}

/// Top-level HFQ metadata key naming the routed-expert units stored natively
/// as qt49 (`MQ3G256V2`, symmetric).
pub const QT49_UNITS_KEY: &str = "hipfire_inkling2_qt49_units";
/// The only wire tag of [`QT49_UNITS_KEY`]: qt49 `[d0 z0 d1 z1]` f16 + 96 B of LSB-first 3-bit
/// codes per 256 K, `value = (c3 - 4) * d`, `z = f16(-4 d)`.
pub const QT49_WIRE: &str = "qt49-sym-v1";

/// The (layer, site) routed-expert units of a load stored as qt49. Only the
/// gate/up site may be qt49; every other tensor of the artifact is qt44. The
/// metadata value is a hint the loader certifies against the exact tensor census
/// ([`crate::weights::certify_xts`]): a qt49 tensor outside this list, or a listed
/// unit that is not wholly qt49, refuses the load.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Qt49Units {
    /// Physical layers whose 128 `gate_up_proj` experts are qt49, ascending.
    pub gate_up: Vec<usize>,
}

impl Qt49Units {
    /// Read [`QT49_UNITS_KEY`]: absent is empty; anything but
    /// `{"wire": QT49_WIRE, "gate_up": [layer, ...]}` (ascending, unique, no other
    /// key) is a clean load error.
    pub fn from_metadata(meta: &serde_json::Value) -> Result<Self, String> {
        let Some(v) = meta.get(QT49_UNITS_KEY) else {
            return Ok(Self::default());
        };
        let bad = |why: &str| format!("inkling2: {QT49_UNITS_KEY} {v}: {why}");
        let obj = v.as_object().ok_or_else(|| bad("not an object"))?;
        if obj.get("wire").and_then(|w| w.as_str()) != Some(QT49_WIRE) {
            return Err(bad(&format!("wire must be \"{QT49_WIRE}\"")));
        }
        if let Some(k) = obj
            .keys()
            .find(|k| !matches!(k.as_str(), "wire" | "gate_up"))
        {
            return Err(bad(&format!(
                "unknown key {k:?} (only gate_up may be qt49)"
            )));
        }
        let layers = obj
            .get("gate_up")
            .and_then(|a| a.as_array())
            .ok_or_else(|| bad("gate_up must be an array of layer indices"))?;
        let mut gate_up = Vec::with_capacity(layers.len());
        for l in layers {
            let l = l
                .as_u64()
                .ok_or_else(|| bad("gate_up holds a non-integer"))? as usize;
            if gate_up.last().is_some_and(|&p| p >= l) {
                return Err(bad("gate_up must be strictly ascending"));
            }
            gate_up.push(l);
        }
        Ok(Self { gate_up })
    }

    /// The metadata member text naming `gate_up` (ascending, unique layer indices), member order
    /// fixed (`wire`, then `gate_up`) so a writer's bytes never depend on the JSON library's map order.
    pub fn metadata_json(gate_up: &[usize]) -> String {
        let layers: Vec<String> = gate_up.iter().map(usize::to_string).collect();
        format!(
            "{{\"wire\":\"{QT49_WIRE}\",\"gate_up\":[{}]}}",
            layers.join(",")
        )
    }

    pub fn gate_up_is_qt49(&self, layer: usize) -> bool {
        self.gate_up.binary_search(&layer).is_ok()
    }

    pub fn is_empty(&self) -> bool {
        self.gate_up.is_empty()
    }
}

/// Verified Mini geometry from the live `config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopConfig {
    pub n_phys: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
    pub n_layers_per_attn_res_block: usize,
}

impl LoopConfig {
    /// `thinkingmachines/Inkling-2-Mini`: 24 physical layers, core [6,18)
    /// visited 3 times, gate rank 64, fixed loop, 6-layer residual blocks.
    pub fn mini() -> Self {
        Self {
            n_phys: 24,
            core_start: 6,
            core_end: 18,
            num_passes: 3,
            gate_rank: 64,
            is_varloop: false,
            n_layers_per_attn_res_block: 6,
        }
    }

    /// Number of cache slots / per-visit stream states.
    pub fn n_slot(&self) -> usize {
        self.n_phys + (self.num_passes - 1) * (self.core_end - self.core_start)
    }

    /// Upstream's structural sharing: visits at or past `n_phys` reuse the
    /// physical layer's weights but keep their own KV/conv state.
    /// Physical layer executed at a visit slot. Visit order is prelude
    /// `0..core_start`, `num_passes` passes over `core_start..core_end`, then
    /// the post layers `core_end..n_phys` — NOT the physical layer order.
    pub fn layer_phys(&self, visit: usize) -> usize {
        let core_len = self.core_end - self.core_start;
        let looped = self.num_passes * core_len;
        if visit < self.core_start {
            visit
        } else if visit < self.core_start + looped {
            self.core_start + (visit - self.core_start) % core_len
        } else {
            self.core_end + (visit - self.core_start - looped)
        }
    }

    /// The visit order of a decode step: all physical layers once, then the
    /// core repeated `num_passes - 1` more times.
    pub fn visit_schedule(&self) -> Vec<usize> {
        (0..self.n_slot()).map(|v| self.layer_phys(v)).collect()
    }

    /// Mirror upstream's validation exactly — no stricter and no looser.
    /// A fixed loop needs at least 2 passes, a varying loop at least 1.
    pub fn validate(&self) -> Result<(), String> {
        let block = self.n_layers_per_attn_res_block;
        let min_passes = if self.is_varloop { 1 } else { 2 };
        if self.num_passes < min_passes {
            return Err(format!(
                "loop needs at least {min_passes} pass(es), got {}",
                self.num_passes
            ));
        }
        if self.gate_rank == 0 {
            return Err("loop gate rank must be >= 1".to_string());
        }
        if block == 0 || self.core_start == 0 || self.core_start >= self.core_end {
            return Err(format!(
                "invalid loop core [{}, {}) with block size {block}",
                self.core_start, self.core_end
            ));
        }
        if self.core_end > self.n_phys {
            return Err(format!(
                "loop end {} exceeds {} physical layers",
                self.core_end, self.n_phys
            ));
        }
        if self.core_start % block != 0 || self.core_end % block != 0 {
            return Err(format!(
                "loop core [{}, {}) is not aligned to block size {block}",
                self.core_start, self.core_end
            ));
        }
        let n_slot = self.n_slot();
        if n_slot > LLAMA_MAX_LAYERS {
            return Err(format!(
                "loop expands to {n_slot} slots, exceeds LLAMA_MAX_LAYERS={LLAMA_MAX_LAYERS}"
            ));
        }
        Ok(())
    }
}

/// Typed model geometry parsed from the HFQ `metadata_json` that the quantizer
/// embeds verbatim from the source `config.json`.
#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub n_phys: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub n_rel: usize,
    pub n_extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: usize,
    pub log_alpha: f32,
    pub conv_kernel: usize,
    pub attn_res_block: usize,
    pub softcap: f32,
    pub n_experts: usize,
    pub n_expert_used: usize,
    pub inter: usize,
    pub route_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub rms_norm_eps: f32,
    pub eos_token: u32,
    pub swa_layers: Vec<bool>,
    pub loop_cfg: LoopConfig,
    /// Typed layout hint from the HFQ metadata (`Legacy` when the key is absent).
    pub mq4_layout: Mq4Layout,
    /// Routed-expert units stored as qt49 (empty when the key is absent).
    pub qt49: Qt49Units,
}

impl Inkling2Config {
    /// Parse the `metadata_json` string stored in the HFQ header.
    pub fn from_metadata_json(json: &str) -> Result<Self, String> {
        let meta: serde_json::Value =
            serde_json::from_str(json).map_err(|e| format!("bad HFQ metadata JSON: {e}"))?;
        let cfg = &meta["config"];
        let t = &cfg["text_config"];
        let loop_v = &t["loop_config"];
        let num = |v: &serde_json::Value, key: &str| -> Result<usize, String> {
            v[key]
                .as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| format!("missing or non-integer {key}"))
        };
        let fnum = |v: &serde_json::Value, key: &str| -> Result<f32, String> {
            v[key]
                .as_f64()
                .map(|n| n as f32)
                .ok_or_else(|| format!("missing or non-numeric {key}"))
        };
        let n_phys = num(t, "num_hidden_layers")?;
        let n_layers_per_attn_res_block = num(t, "n_layers_per_attn_res_block")?;
        let local_ids: Vec<usize> = serde_json::from_value(t["local_layer_ids"].clone())
            .map_err(|e| format!("bad local_layer_ids: {e}"))?;
        let mut swa_layers = vec![false; n_phys];
        for id in local_ids {
            if id >= n_phys {
                return Err(format!("local layer id {id} >= {n_phys}"));
            }
            swa_layers[id] = true;
        }
        let loop_cfg = LoopConfig {
            n_phys,
            core_start: num(loop_v, "core_start")?,
            core_end: num(loop_v, "core_end")?,
            num_passes: num(loop_v, "num_passes")?,
            gate_rank: num(loop_v, "gate_rank")?,
            is_varloop: loop_v["is_varloop"].as_bool().ok_or("missing is_varloop")?,
            n_layers_per_attn_res_block,
        };
        loop_cfg.validate()?;
        // Full-attention τ: a zero floor or non-finite alpha has no defined
        // scale (and the per-load GPU table would be garbage); refuse the load.
        let log_floor = num(t, "log_scaling_n_floor")?;
        let log_alpha = fnum(t, "log_scaling_alpha")?;
        if log_floor == 0 || log_floor > u32::MAX as usize || !log_alpha.is_finite() {
            return Err(format!(
                "inkling2: invalid log scaling floor {log_floor} / alpha {log_alpha}"
            ));
        }
        Ok(Self {
            n_phys,
            n_embd: num(t, "hidden_size")?,
            vocab_size: num(t, "vocab_size")?,
            unpadded_vocab_size: num(t, "unpadded_vocab_size")?,
            n_head: num(t, "num_attention_heads")?,
            n_head_kv: num(t, "num_key_value_heads")?,
            head_dim: num(t, "head_dim")?,
            sliding_window: num(t, "sliding_window_size")?,
            n_rel: num(t, "d_rel")?,
            n_extent: num(t, "rel_extent")?,
            qk_clip: fnum(t, "qk_l2_clip_threshold")?,
            rel_clip: fnum(t, "rel_l2_clip_threshold")?,
            log_floor,
            log_alpha,
            conv_kernel: num(t, "sconv_kernel_size")?,
            attn_res_block: n_layers_per_attn_res_block,
            softcap: fnum(t, "final_logit_softcapping")?,
            n_experts: num(t, "n_routed_experts")?,
            n_expert_used: num(t, "num_experts_per_tok")?,
            inter: num(t, "intermediate_size")?,
            route_scale: fnum(t, "route_scale")?,
            situ_beta: fnum(t, "mlp_gate_softcap")?,
            situ_linear_beta: fnum(t, "mlp_up_softcap")?,
            rms_norm_eps: fnum(t, "rms_norm_eps")?,
            eos_token: cfg["eos_token_id"].as_u64().ok_or("missing eos_token_id")? as u32,
            swa_layers,
            loop_cfg,
            mq4_layout: Mq4Layout::from_metadata(&meta)?,
            qt49: Qt49Units::from_metadata(&meta)?,
        })
    }

    /// Full-attention log scaling τ at zero-based `pos` (applied to Q and R
    /// on global visits; exactly 1 while `pos + 1 <= log_floor`).
    pub fn full_attention_tau(&self, pos: usize) -> f32 {
        crate::oracle::tau(pos, self.log_floor, self.log_alpha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mini_schedule_is_48_visits_with_correct_counts() {
        let cfg = LoopConfig::mini();
        cfg.validate().unwrap();
        let sched = cfg.visit_schedule();
        assert_eq!(sched.len(), 48);
        assert_eq!(cfg.n_slot(), 48);
        for il in 0..24 {
            let visits = sched.iter().filter(|&&v| v == il).count();
            let want = if (6..18).contains(&il) { 3 } else { 1 };
            assert_eq!(visits, want, "physical layer {il}");
        }
        // Visit order: prelude, then 3 core passes, then the post layers.
        assert_eq!(&sched[..6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(&sched[6..12], &[6, 7, 8, 9, 10, 11]);
        assert_eq!(&sched[17..19], &[17, 6]);
        assert_eq!(&sched[41..48], &[17, 18, 19, 20, 21, 22, 23]);
    }

    #[test]
    fn layer_phys_shares_core_weights() {
        let cfg = LoopConfig::mini();
        // every visit slot of all three passes maps to its own pass's layer
        for (v, want) in [
            (0, 0),
            (5, 5),
            (6, 6),
            (17, 17),
            (18, 6),
            (23, 11),
            (29, 17),
            (30, 6),
            (41, 17),
            (42, 18),
            (47, 23),
        ] {
            assert_eq!(cfg.layer_phys(v), want, "visit {v}");
        }
    }

    #[test]
    fn refuses_upstream_invalid_configs() {
        let base = LoopConfig::mini();
        let mut c = base.clone();
        c.num_passes = 1;
        assert!(c.validate().is_err(), "fixed loop needs >= 2 passes");
        c = base.clone();
        c.gate_rank = 0;
        assert!(c.validate().is_err());
        c = base.clone();
        c.core_start = 0;
        assert!(c.validate().is_err());
        c = base.clone();
        c.core_start = 18;
        assert!(c.validate().is_err());
        c = base.clone();
        c.core_end = 25;
        assert!(c.validate().is_err());
        c = base.clone();
        c.core_start = 7;
        assert!(c.validate().is_err(), "core start not block aligned");
        c = base.clone();
        c.num_passes = 100;
        assert!(c.validate().is_err(), "slot count exceeds LLAMA_MAX_LAYERS");
    }

    #[test]
    fn varying_loop_allows_one_pass() {
        let mut c = LoopConfig::mini();
        c.is_varloop = true;
        c.num_passes = 1;
        c.validate().unwrap();
        assert_eq!(c.n_slot(), 24);
    }

    #[test]
    fn arch_ids_are_the_provisional_guesses() {
        assert_eq!(ARCH_ID, 24);
        assert_eq!(MTP_SIDECAR_ARCH_ID, 25);
    }

    #[test]
    fn parses_embedded_metadata_shape() {
        let json = r#"{
          "config": {
            "eos_token_id": 200006,
            "text_config": {
              "num_hidden_layers": 24, "hidden_size": 2304,
              "vocab_size": 201024, "unpadded_vocab_size": 200058,
              "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
              "sliding_window_size": 1024, "d_rel": 16, "rel_extent": 1024,
              "qk_l2_clip_threshold": 22.627416997969522,
              "rel_l2_clip_threshold": 8.0, "log_scaling_n_floor": 8192,
              "log_scaling_alpha": 0.1, "sconv_kernel_size": 4,
              "n_layers_per_attn_res_block": 6, "final_logit_softcapping": 30.0,
              "n_routed_experts": 128, "num_experts_per_tok": 8,
              "intermediate_size": 1152, "route_scale": 8.0,
              "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0,"rms_norm_eps": 1e-6,
              "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
              "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3,
                              "gate_rank": 64, "is_varloop": false}
            }
          }
        }"#;
        let cfg = Inkling2Config::from_metadata_json(json).unwrap();
        assert_eq!(cfg.n_phys, 24);
        assert_eq!(cfg.n_embd, 2304);
        assert_eq!(cfg.eos_token, 200006);
        assert_eq!(cfg.swa_layers.iter().filter(|x| **x).count(), 20);
        assert!(!cfg.swa_layers[5]);
        assert!(cfg.swa_layers[6]);
        assert_eq!(cfg.loop_cfg.n_slot(), 48);
        assert_eq!(cfg.n_experts, 128);
    }

    #[test]
    fn tau_matches_the_plan_values_and_invalid_scaling_is_refused() {
        let cfg = Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        assert_eq!(cfg.full_attention_tau(8191), 1.0);
        for (p, want) in [
            (8192usize, 1.0000121593f64),
            (8193, 1.0000244379),
            (16383, 1.0693147182),
            (32767, 1.1386294365),
            (131071, 1.2772588730),
            (1048575, 1.4852030277),
        ] {
            let got = cfg.full_attention_tau(p) as f64;
            assert!((got - want).abs() < 1e-7, "τ({p}) {got} vs {want}");
        }
        let bad = crate::TEST_METADATA
            .replace("\"log_scaling_n_floor\":8192", "\"log_scaling_n_floor\":0");
        assert_ne!(bad, crate::TEST_METADATA);
        assert!(Inkling2Config::from_metadata_json(&bad).is_err());
    }

    #[test]
    fn qt49_units_parse_and_refuse() {
        let meta = |v: &str| -> Result<Qt49Units, String> {
            Qt49Units::from_metadata(
                &serde_json::from_str(&format!("{{\"{QT49_UNITS_KEY}\":{v}}}")).unwrap(),
            )
        };
        assert_eq!(
            Qt49Units::from_metadata(&serde_json::json!({})).unwrap(),
            Qt49Units::default()
        );
        let ok = meta(&Qt49Units::metadata_json(&[0, 3, 23])).unwrap();
        assert_eq!(ok.gate_up, [0, 3, 23]);
        assert!(ok.gate_up_is_qt49(3) && !ok.gate_up_is_qt49(4) && !ok.is_empty());
        assert_eq!(
            Qt49Units::metadata_json(&[0, 1]),
            "{\"wire\":\"qt49-sym-v1\",\"gate_up\":[0,1]}"
        );
        for bad in [
            "\"qt49\"",
            "{\"wire\":\"qt49-sym-v2\",\"gate_up\":[0]}",
            "{\"gate_up\":[0]}",
            "{\"wire\":\"qt49-sym-v1\"}",
            "{\"wire\":\"qt49-sym-v1\",\"gate_up\":[1,1]}",
            "{\"wire\":\"qt49-sym-v1\",\"gate_up\":[2,1]}",
            "{\"wire\":\"qt49-sym-v1\",\"gate_up\":[\"a\"]}",
            "{\"wire\":\"qt49-sym-v1\",\"gate_up\":[0],\"down\":[0]}",
        ] {
            assert!(meta(bad).is_err(), "{bad}");
        }
        // the key rides the config parse
        let with = crate::TEST_METADATA.replacen(
            "{\"config\"",
            &format!(
                "{{\"{QT49_UNITS_KEY}\":{},\"config\"",
                Qt49Units::metadata_json(&[2])
            ),
            1,
        );
        assert_ne!(with, crate::TEST_METADATA);
        assert_eq!(
            Inkling2Config::from_metadata_json(&with)
                .unwrap()
                .qt49
                .gate_up,
            [2]
        );
        assert!(Inkling2Config::from_metadata_json(crate::TEST_METADATA)
            .unwrap()
            .qt49
            .is_empty());
    }
    #[test]
    fn mq4_layout_admits_all_typed_bodies() {
        let meta = |v: Option<&str>| match v {
            Some(s) => serde_json::json!({ MQ4_LAYOUT_KEY: s }),
            None => serde_json::json!({}),
        };
        assert_eq!(
            Mq4Layout::from_metadata(&meta(None)).unwrap(),
            Mq4Layout::Legacy
        );
        assert_eq!(
            Mq4Layout::from_metadata(&meta(Some(MQ4_LAYOUT_XTS))).unwrap(),
            Mq4Layout::Qt44PaddedAwqV1
        );
        assert_eq!(
            Mq4Layout::from_metadata(&meta(Some(MQ5_LAYOUT_XTS))).unwrap(),
            Mq4Layout::Qt48PaddedAwqV1
        );
        assert_eq!(
            Mq4Layout::from_metadata(&meta(Some(MQ6_LAYOUT_XTS))).unwrap(),
            Mq4Layout::Qt47PaddedAwqV1
        );
        assert_eq!(
            Mq4Layout::from_metadata(&meta(Some(MQ3_LAYOUT_XTS))).unwrap(),
            Mq4Layout::Qt49PaddedAwqV1
        );
        assert!(Mq4Layout::from_metadata(&meta(Some("qt99"))).is_err());
        assert!(Mq4Layout::Qt44PaddedAwqV1.is_xts());
        assert!(Mq4Layout::Qt48PaddedAwqV1.is_xts());
        assert!(Mq4Layout::Qt47PaddedAwqV1.is_xts());
        assert!(Mq4Layout::Qt49PaddedAwqV1.is_xts());
        assert!(!Mq4Layout::Legacy.is_xts());
    }
}
