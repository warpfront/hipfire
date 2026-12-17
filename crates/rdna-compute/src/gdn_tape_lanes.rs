// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Two-launch replay of Qwen3.5's GDN tape over lane x layer rows.
//!
//! The kernels derive from the current D8 `_from` sources at load time. Each
//! table row is lane-major (`lane * layers + layer`) and carries that lane's
//! keep count; recurrence frame offsets match sequential per-lane replays.

use crate::dflash_gdn_replay::{
    self, DflashReplayPreLayer, GdnLayerTable, DFLASH_GDN_REPLAY_MAX_STEPS,
};
use crate::dispatch::{Gpu, GpuTensor};
use hip_bridge::{HipError, HipResult, KernargBlob};
use std::ffi::c_void;
use std::sync::LazyLock;

pub const GDN_TAPE_ROLLBACK_PRE_SYMBOL: &str = "dflash_gdn_tape_rollback_pre_lanes";
pub const GDN_TAPE_ROLLBACK_GDN_SYMBOL: &str = "gated_delta_net_q8_fast_tape_lanes_from";
const PRE_BLOCK: u32 = dflash_gdn_replay::DFLASH_GDN_REPLAY_PRE_BLOCK;
const HEAD_DIM: usize = dflash_gdn_replay::DFLASH_GDN_REPLAY_HEAD_DIM;
const GDN_TILE_ROWS: u32 = 4;
const MAX_GRID_ROWS: usize = 65_535;

/// One source-derived preamble row. Layout follows `DflashReplayPreLayer`,
/// `conv_state_src`, then the two lane fields inserted in the HIP struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DflashReplayPreTapeLaneFrom {
    pub base: DflashReplayPreLayer,
    pub conv_state_src: u64,
    pub lane_steps: u32,
    pub lane_pad: u32,
}

/// One source-derived recurrence row. `lane_frame_off` is the frame prefix
/// before this layer in its lane, relative to the one reservation for the step.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnLayerTapeLaneFrom {
    pub base: dflash_gdn_replay::GdnLayerTableFrom,
    pub lane_tokens: u32,
    pub lane_frame_off: u32,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<DflashReplayPreLayer>() == 48);
    assert!(size_of::<DflashReplayPreTapeLaneFrom>() == 64);
    assert!(align_of::<DflashReplayPreTapeLaneFrom>() == 8);
    assert!(offset_of!(DflashReplayPreTapeLaneFrom, conv_state_src) == 48);
    assert!(offset_of!(DflashReplayPreTapeLaneFrom, lane_steps) == 56);
    assert!(offset_of!(DflashReplayPreTapeLaneFrom, lane_pad) == 60);
    assert!(size_of::<GdnLayerTable>() == 72);
    assert!(size_of::<dflash_gdn_replay::GdnLayerTableFrom>() == 96);
    assert!(size_of::<GdnLayerTapeLaneFrom>() == 104);
    assert!(align_of::<GdnLayerTapeLaneFrom>() == 8);
    assert!(offset_of!(GdnLayerTapeLaneFrom, lane_tokens) == 96);
    assert!(offset_of!(GdnLayerTapeLaneFrom, lane_frame_off) == 100);
};

static PRE_SOURCE: LazyLock<Result<String, &'static str>> =
    LazyLock::new(|| derive_pre_source(dflash_gdn_replay::DFLASH_GDN_REPLAY_PRE_ML_FROM_SRC));
static GDN_SOURCE: LazyLock<Result<String, &'static str>> =
    LazyLock::new(|| derive_gdn_source(dflash_gdn_replay::GATED_DELTA_NET_Q8_FAST_ML_FROM_SRC));

fn replace_once(
    source: &str,
    anchor: &'static str,
    replacement: &str,
    name: &'static str,
) -> Result<String, &'static str> {
    let mut matches = source.match_indices(anchor);
    let (at, _) = matches.next().ok_or(name)?;
    if matches.next().is_some() {
        return Err(name);
    }
    let mut out =
        String::with_capacity(source.len() + replacement.len().saturating_sub(anchor.len()));
    out.push_str(&source[..at]);
    out.push_str(replacement);
    out.push_str(&source[at + anchor.len()..]);
    Ok(out)
}

fn normalize_source(source: &str) -> std::borrow::Cow<'_, str> {
    if source.contains('\r') {
        source.replace("\r\n", "\n").into()
    } else {
        source.into()
    }
}

fn derive_pre_source(source: &str) -> Result<String, &'static str> {
    let source = normalize_source(source);
    let source = replace_once(
        &source,
        "    const float* conv_state_src;  // [n_channels x 3] pre-step ring (snapshot)\n",
        "    const float* conv_state_src;  // [n_channels x 3] pre-step ring (snapshot)\n    unsigned int lane_steps;\n    unsigned int lane_pad;\n",
        "gdn tape rollback preamble struct anchor",
    )?;
    let source = replace_once(
        &source,
        "    const DflashReplayPreLayer layer = layers[blockIdx.y];\n",
        "    const DflashReplayPreLayer layer = layers[blockIdx.y];\n    n_steps = (int)layer.lane_steps;\n",
        "gdn tape rollback preamble row anchor",
    )?;
    replace_once(
        &source,
        "#define DFLASH_GDN_REPLAY_PRE_KERNEL dflash_gdn_replay_pre_ml_from\n",
        "#define DFLASH_GDN_REPLAY_PRE_KERNEL dflash_gdn_tape_rollback_pre_lanes\n",
        "gdn tape rollback preamble symbol anchor",
    )
}

fn derive_gdn_source(source: &str) -> Result<String, &'static str> {
    let source = normalize_source(source);
    let source = replace_once(
        &source,
        "    const __half* s_ef_residual_src;\n#endif\n};\n",
        "    const __half* s_ef_residual_src;\n#endif\n    unsigned int lane_tokens;\n    unsigned int lane_frame_off;\n};\n",
        "gdn tape rollback recurrence struct anchor",
    )?;
    let source = replace_once(
        &source,
        "    const GdnLayerTable gdn_layer = gdn_layers[blockIdx.z];\n",
        "    const GdnLayerTable gdn_layer = gdn_layers[blockIdx.z];\n    n_tokens = (int)gdn_layer.lane_tokens;\n",
        "gdn tape rollback recurrence row anchor",
    )?;
    let source = replace_once(
        &source,
        "    const unsigned int frame = frame_base + (unsigned int)blockIdx.z * (unsigned int)n_tokens;\n",
        "    const unsigned int frame = frame_base + gdn_layer.lane_frame_off;\n",
        "gdn tape rollback recurrence frame anchor",
    )?;
    replace_once(
        &source,
        "#define HIPFIRE_GDN_KERNEL gated_delta_net_q8_fast_ml_from\n",
        "#define HIPFIRE_GDN_KERNEL gated_delta_net_q8_fast_tape_lanes_from\n",
        "gdn tape rollback recurrence symbol anchor",
    )
}

fn derived_source(
    source: &'static LazyLock<Result<String, &'static str>>,
    kernel: &'static str,
) -> HipResult<&'static str> {
    source
        .as_ref()
        .map(String::as_str)
        .map_err(|why| HipError::new(0, &format!("gdn tape rollback {kernel} source: {why}")))
}

impl Gpu {
    /// JIT both tape rollback kernels before table uploads or state mutation.
    pub fn ensure_gdn_tape_rollback_lanes(&mut self) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            GDN_TAPE_ROLLBACK_PRE_SYMBOL,
            derived_source(&PRE_SOURCE, "preamble")?,
            GDN_TAPE_ROLLBACK_PRE_SYMBOL,
        )?;
        self.ensure_kernel(
            GDN_TAPE_ROLLBACK_GDN_SYMBOL,
            derived_source(&GDN_SOURCE, "recurrence")?,
            GDN_TAPE_ROLLBACK_GDN_SYMBOL,
        )
    }

    /// Reject a replay before compilation, table upload, or state mutation
    /// when a recording cannot attribute its device-table reads.
    pub fn check_gdn_tape_rollback_context(&self) -> HipResult<()> {
        if self.graphs.capture_mode {
            return Err(HipError::new(
                0,
                "gdn tape rollback: replay during graph capture",
            ));
        }
        if self.replay.is_recording() {
            return Err(HipError::new(
                0,
                "gdn tape rollback: replay during Redline recording",
            ));
        }
        Ok(())
    }

    /// Upload caller-owned lane-major tables. The host bytes may be dropped
    /// after this call; capture and Redline recording cannot contain the copy.
    pub fn upload_gdn_tape_rollback_tables(
        &mut self,
        pre_table: &GpuTensor,
        pre_bytes: &[u8],
        gdn_table: &GpuTensor,
        gdn_bytes: &[u8],
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.check_gdn_tape_rollback_context()?;
        if pre_bytes.len() > pre_table.buf.size() || gdn_bytes.len() > gdn_table.buf.size() {
            return Err(HipError::new(
                0,
                "gdn tape rollback: caller table buffer is too small",
            ));
        }
        match self.active_stream.as_ref() {
            Some(stream) => {
                self.hip
                    .memcpy_htod_async(&pre_table.buf, pre_bytes, stream)?;
                self.hip
                    .memcpy_htod_async(&gdn_table.buf, gdn_bytes, stream)?;
                self.hip.stream_synchronize(stream)
            }
            None => {
                self.hip.memcpy_htod(&pre_table.buf, pre_bytes)?;
                self.hip.memcpy_htod(&gdn_table.buf, gdn_bytes)
            }
        }
    }

    /// Launch the preamble and Q8 recurrence over lane-major rows.
    ///
    /// # Safety
    /// `pre_table` and `gdn_table` must point to contiguous, aligned device
    /// arrays of [`DflashReplayPreTapeLaneFrom`] and [`GdnLayerTapeLaneFrom`]
    /// rows, respectively. Each array must hold `lanes * layers` rows in
    /// lane-major order.
    /// Every row's `lane_steps` and `lane_tokens` must be in `1..=max_keep`,
    /// and `max_keep` must be in `1..=DFLASH_GDN_REPLAY_MAX_STEPS`.
    /// Every pointer field must address a valid range for the launch geometry
    /// and meet its required alignment.
    /// Scratch addresses must be 16-byte aligned. Each recurrence frame offset
    /// plus its token count must fit within `total_frames`.
    /// Writable ranges must not overlap each other or snapshot inputs. Keep
    /// both tables and every referenced allocation alive and unchanged until
    /// both launches complete.
    ///
    /// `total_frames` is `layers * sum(keep)` and is reserved once, so every
    /// row uses the frame offset of sequential per-lane singleton replays.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_tape_rollback_lanes(
        &mut self,
        pre_table: *const c_void,
        gdn_table: *const c_void,
        lanes: usize,
        layers: usize,
        value_heads: usize,
        key_heads: usize,
        k_dim: usize,
        v_dim: usize,
        qkv_dim: usize,
        max_keep: usize,
        total_frames: usize,
        q_scale: f32,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.check_gdn_tape_rollback_context()?;
        let rows = lanes
            .checked_mul(layers)
            .ok_or_else(|| HipError::new(0, "gdn tape rollback: row count overflow"))?;
        let dimensions_match = key_heads
            .checked_mul(HEAD_DIM)
            .and_then(|k| k.checked_mul(2))
            .and_then(|k2| {
                value_heads
                    .checked_mul(HEAD_DIM)
                    .and_then(|v| k2.checked_add(v))
            })
            == Some(qkv_dim)
            && key_heads.checked_mul(HEAD_DIM) == Some(k_dim)
            && value_heads.checked_mul(HEAD_DIM) == Some(v_dim);
        if pre_table.is_null()
            || gdn_table.is_null()
            || lanes == 0
            || layers == 0
            || rows > MAX_GRID_ROWS
            || !(1..=DFLASH_GDN_REPLAY_MAX_STEPS).contains(&max_keep)
            || key_heads == 0
            || value_heads == 0
            || value_heads % key_heads != 0
            || !dimensions_match
            || [key_heads, value_heads, k_dim, v_dim, qkv_dim]
                .into_iter()
                .any(|n| n > i32::MAX as usize)
            || total_frames == 0
            || total_frames > u32::MAX as usize
        {
            return Err(HipError::new(
                0,
                "gdn tape rollback: invalid lane geometry or frame extent",
            ));
        }
        self.ensure_gdn_tape_rollback_lanes()?;

        let tp = pre_table as *mut c_void;
        let nvh = value_heads as i32;
        let nkh = key_heads as i32;
        let ratio = (value_heads / key_heads) as i32;
        let kd = k_dim as i32;
        let vd = v_dim as i32;
        let qd = qkv_dim as i32;
        let ns = max_keep as i32;
        let mut pre_params: Vec<*mut c_void> = vec![
            &tp as *const _ as *mut c_void,
            &nvh as *const _ as *mut c_void,
            &nkh as *const _ as *mut c_void,
            &ratio as *const _ as *mut c_void,
            &kd as *const _ as *mut c_void,
            &vd as *const _ as *mut c_void,
            &qd as *const _ as *mut c_void,
            &ns as *const _ as *mut c_void,
            &q_scale as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        let v_blocks = v_dim.div_ceil(PRE_BLOCK as usize);
        self.launch_maybe_blob(
            GDN_TAPE_ROLLBACK_PRE_SYMBOL,
            [(key_heads + v_blocks) as u32, rows as u32, 1],
            [PRE_BLOCK, 1, 1],
            0,
            &mut pre_params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(tp);
                b.push_i32(nvh);
                b.push_i32(nkh);
                b.push_i32(ratio);
                b.push_i32(kd);
                b.push_i32(vd);
                b.push_i32(qd);
                b.push_i32(ns);
                b.push_f32(q_scale);
                b.push_f32(eps);
                b
            },
        )?;

        let tp = gdn_table as *mut c_void;
        let nt = max_keep as i32;
        let nh = value_heads as i32;
        let hd = HEAD_DIM as i32;
        let fr = crate::norm::reserve_gdn_requant_frames(total_frames as u32);
        let mut gdn_params: Vec<*mut c_void> = vec![
            &tp as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &fr as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            GDN_TAPE_ROLLBACK_GDN_SYMBOL,
            [
                value_heads as u32,
                (HEAD_DIM as u32 / GDN_TILE_ROWS),
                rows as u32,
            ],
            [32, 1, 1],
            0,
            &mut gdn_params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(tp);
                b.push_i32(nt);
                b.push_i32(nh);
                b.push_i32(hd);
                b.push_u32(fr);
                b
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_snapshot_sources_have_exact_lane_anchors_and_only_expected_changes() {
        let pre_original = dflash_gdn_replay::DFLASH_GDN_REPLAY_PRE_ML_FROM_SRC;
        let pre = derive_pre_source(pre_original).expect("preamble anchors");
        assert_eq!(
            pre.matches("    unsigned int lane_steps;\n    unsigned int lane_pad;\n")
                .count(),
            1
        );
        assert_eq!(
            pre.matches("    n_steps = (int)layer.lane_steps;\n")
                .count(),
            1
        );
        let pre = pre
            .replace(
                "    unsigned int lane_steps;\n    unsigned int lane_pad;\n",
                "",
            )
            .replace("    n_steps = (int)layer.lane_steps;\n", "")
            .replace(
                GDN_TAPE_ROLLBACK_PRE_SYMBOL,
                dflash_gdn_replay::DFLASH_GDN_REPLAY_PRE_ML_FROM_SYMBOL,
            );
        assert_eq!(pre, pre_original.replace("\r\n", "\n"));

        let gdn_original = dflash_gdn_replay::GATED_DELTA_NET_Q8_FAST_ML_FROM_SRC;
        let gdn = derive_gdn_source(gdn_original).expect("recurrence anchors");
        assert_eq!(
            gdn.matches("    unsigned int lane_tokens;\n    unsigned int lane_frame_off;\n")
                .count(),
            1
        );
        assert_eq!(
            gdn.matches("    n_tokens = (int)gdn_layer.lane_tokens;\n")
                .count(),
            1
        );
        assert_eq!(
            gdn.matches("    const unsigned int frame = frame_base + gdn_layer.lane_frame_off;\n")
                .count(),
            1
        );
        let gdn = gdn
            .replace("    unsigned int lane_tokens;\n    unsigned int lane_frame_off;\n", "")
            .replace("    n_tokens = (int)gdn_layer.lane_tokens;\n", "")
            .replace("    const unsigned int frame = frame_base + gdn_layer.lane_frame_off;\n", "    const unsigned int frame = frame_base + (unsigned int)blockIdx.z * (unsigned int)n_tokens;\n")
            .replace(GDN_TAPE_ROLLBACK_GDN_SYMBOL, dflash_gdn_replay::GATED_DELTA_NET_Q8_FAST_ML_FROM_SYMBOL);
        assert_eq!(gdn, gdn_original.replace("\r\n", "\n"));
    }

    #[test]
    fn crlf_sources_are_normalized_before_anchor_matching() {
        let pre_original = dflash_gdn_replay::DFLASH_GDN_REPLAY_PRE_ML_FROM_SRC;
        let pre_crlf = normalize_source(pre_original).replace('\n', "\r\n");
        assert_eq!(
            derive_pre_source(&pre_crlf).expect("CRLF preamble anchors"),
            derive_pre_source(pre_original).expect("LF preamble anchors"),
        );

        let gdn_original = dflash_gdn_replay::GATED_DELTA_NET_Q8_FAST_ML_FROM_SRC;
        let gdn_crlf = normalize_source(gdn_original).replace('\n', "\r\n");
        assert_eq!(
            derive_gdn_source(&gdn_crlf).expect("CRLF recurrence anchors"),
            derive_gdn_source(gdn_original).expect("LF recurrence anchors"),
        );
    }

    #[test]
    fn dump_derived_sources_for_hip_verify_when_requested() {
        let Ok(dir) = std::env::var("GDN_TAPE_KERNEL_DUMP_DIR") else {
            return;
        };
        let dir = std::path::Path::new(&dir);
        std::fs::create_dir_all(dir).expect("create kernel dump directory");
        std::fs::write(
            dir.join("gdn_tape_rollback_pre_derived.hip"),
            derive_pre_source(dflash_gdn_replay::DFLASH_GDN_REPLAY_PRE_ML_FROM_SRC)
                .expect("preamble anchors"),
        )
        .expect("write derived preamble");
        std::fs::write(
            dir.join("gdn_tape_rollback_gdn_derived.hip"),
            derive_gdn_source(dflash_gdn_replay::GATED_DELTA_NET_Q8_FAST_ML_FROM_SRC)
                .expect("recurrence anchors"),
        )
        .expect("write derived recurrence");
    }

    #[test]
    fn source_anchor_mismatch_is_a_named_error_not_a_panic() {
        assert_eq!(
            derive_pre_source("missing"),
            Err("gdn tape rollback preamble struct anchor")
        );
        assert_eq!(
            derive_gdn_source("missing"),
            Err("gdn tape rollback recurrence struct anchor")
        );
    }
}
