// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! NemoChonk sparse-index and row-normalization kernel launches.

use std::ffi::c_void;

use crate::dispatch::{DType, Gpu, GpuTensor};
use crate::kernels;
use crate::norm::{nemo_expect_f32, nemo_f32_bytes, nemo_overlaps, nemo_tensor_len};
use hip_bridge::HipResult;

fn index_disjoint(
    op: &str,
    a: &GpuTensor,
    a_bytes: usize,
    b: &GpuTensor,
    b_bytes: usize,
    what: &str,
) -> Result<(), String> {
    if a_bytes == 0 || b_bytes == 0 {
        return Ok(());
    }
    if nemo_overlaps(a.buf.as_ptr(), a_bytes, b.buf.as_ptr(), b_bytes) {
        return Err(format!("{op}: {what} overlaps"));
    }
    Ok(())
}

// DType has no separate I32 tag. Raw tensors store the integer words directly;
// a Raw shape may either count words or count bytes, as in the other launches.
fn expect_i32(t: &GpuTensor, expected: usize, what: &str) -> Result<(), String> {
    let actual = nemo_tensor_len(t).map_err(|error| format!("{what}: {error}"))?;
    if t.dtype != DType::Raw {
        return Err(format!("{what} must be Raw I32 storage"));
    }
    let bytes = expected
        .checked_mul(4)
        .ok_or_else(|| format!("{what}: byte extent overflows"))?;
    let raw_byte_shape = actual == bytes;
    if actual != expected && !raw_byte_shape {
        return Err(format!(
            "{what} holds {actual} elements, expected {expected} I32 words"
        ));
    }
    if t.buf.size() < bytes {
        return Err(format!(
            "{what} buffer holds {} bytes, needs {bytes}",
            t.buf.size()
        ));
    }
    Ok(())
}

/// Pure host validation for [`Gpu::nemochonk_layer_norm`].
pub fn nemochonk_layer_norm_check(
    x: &GpuTensor,
    weight: &GpuTensor,
    bias: &GpuTensor,
    out: &GpuTensor,
    n: usize,
    dim: usize,
    eps: f32,
) -> Result<(), String> {
    const OP: &str = "nemochonk_layer_norm";
    if n == 0 || dim == 0 {
        return Err(format!("{OP}: n and dim must be nonzero"));
    }
    if n > i32::MAX as usize || dim > i32::MAX as usize {
        return Err(format!("{OP}: n or dim exceeds i32"));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(format!("{OP}: eps must be finite and > 0"));
    }
    let row_len = n
        .checked_mul(dim)
        .ok_or_else(|| format!("{OP}: n*dim overflows"))?;
    let row_bytes = nemo_f32_bytes(row_len).map_err(|error| format!("{OP}: {error}"))?;
    let parameter_bytes = nemo_f32_bytes(dim).map_err(|error| format!("{OP}: {error}"))?;
    nemo_expect_f32(x, row_len, "x")?;
    nemo_expect_f32(weight, dim, "weight")?;
    nemo_expect_f32(bias, dim, "bias")?;
    nemo_expect_f32(out, row_len, "out")?;
    for (input, input_bytes, what) in [
        (x, row_bytes, "x"),
        (weight, parameter_bytes, "weight"),
        (bias, parameter_bytes, "bias"),
    ] {
        index_disjoint(OP, out, row_bytes, input, input_bytes, what)?;
    }
    Ok(())
}

impl Gpu {
    /// Per-row layer normalization with an affine weight and bias.
    #[allow(clippy::too_many_arguments)]
    pub fn nemochonk_layer_norm(
        &mut self,
        x: &GpuTensor,
        weight: &GpuTensor,
        bias: &GpuTensor,
        out: &GpuTensor,
        n: usize,
        dim: usize,
        eps: f32,
    ) -> HipResult<()> {
        const OP: &str = "nemochonk_layer_norm";
        self.bind_thread()?;
        nemochonk_layer_norm_check(x, weight, bias, out, n, dim, eps)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(OP, kernels::NEMOCHONK_LAYER_NORM_SRC, OP)?;

        let mut x_ptr = x.buf.as_ptr();
        let mut weight_ptr = weight.buf.as_ptr();
        let mut bias_ptr = bias.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut n_val = n as i32;
        let mut dim_val = dim as i32;
        let mut eps_val = eps;
        let mut params: Vec<*mut c_void> = vec![
            &mut x_ptr as *mut _ as *mut c_void,
            &mut weight_ptr as *mut _ as *mut c_void,
            &mut bias_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
            &mut dim_val as *mut _ as *mut c_void,
            &mut eps_val as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(OP, [n as u32, 1, 1], [256, 1, 1], 0, &mut params, || {
            let mut blob = hip_bridge::KernargBlob::new();
            blob.push_ptr(x_ptr);
            blob.push_ptr(weight_ptr);
            blob.push_ptr(bias_ptr);
            blob.push_ptr(out_ptr);
            blob.push_i32(n_val);
            blob.push_i32(dim_val);
            blob.push_f32(eps_val);
            blob
        })
    }
}

/// Pure host validation for [`Gpu::nemochonk_gather_rows`].
pub fn nemochonk_gather_rows_check(
    src: &GpuTensor,
    ids: &GpuTensor,
    out: &GpuTensor,
    count: usize,
    width: usize,
    src_rows: usize,
) -> Result<(), String> {
    const OP: &str = "nemochonk_gather_rows";
    if count == 0 || width == 0 || src_rows == 0 {
        return Err(format!("{OP}: count, width, and src_rows must be nonzero"));
    }
    if count > i32::MAX as usize || width > i32::MAX as usize || src_rows > i32::MAX as usize {
        return Err(format!("{OP}: a count exceeds i32"));
    }
    let source_len = src_rows
        .checked_mul(width)
        .ok_or_else(|| format!("{OP}: src_rows*width overflows"))?;
    let out_len = count
        .checked_mul(width)
        .ok_or_else(|| format!("{OP}: count*width overflows"))?;
    let src_len = nemo_tensor_len(src).map_err(|error| format!("src: {error}"))?;
    if src_len < source_len {
        return Err(format!("{OP}: src has fewer than src_rows rows"));
    }
    nemo_expect_f32(src, src_len, "src")?;
    expect_i32(ids, count, "ids")?;
    nemo_expect_f32(out, out_len, "out")?;
    if out_len.div_ceil(256) > u32::MAX as usize {
        return Err(format!("{OP}: launch grid exceeds u32"));
    }

    let src_bytes = nemo_f32_bytes(src_len).map_err(|error| format!("{OP}: {error}"))?;
    let ids_bytes = nemo_f32_bytes(count).map_err(|error| format!("{OP}: {error}"))?;
    let out_bytes = nemo_f32_bytes(out_len).map_err(|error| format!("{OP}: {error}"))?;
    index_disjoint(OP, out, out_bytes, src, src_bytes, "out and src")?;
    index_disjoint(OP, out, out_bytes, ids, ids_bytes, "out and ids")?;
    Ok(())
}

impl Gpu {
    /// Gather rows by device-resident I32 ids, preserving F32 bits.
    pub fn nemochonk_gather_rows(
        &mut self,
        src: &GpuTensor,
        ids: &GpuTensor,
        out: &GpuTensor,
        count: usize,
        width: usize,
        src_rows: usize,
    ) -> HipResult<()> {
        const OP: &str = "nemochonk_gather_rows";
        self.bind_thread()?;
        nemochonk_gather_rows_check(src, ids, out, count, width, src_rows)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(OP, kernels::NEMOCHONK_GATHER_ROWS_SRC, OP)?;
        let out_len = count * width;

        let mut src_ptr = src.buf.as_ptr();
        let mut ids_ptr = ids.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut count_val = count as i32;
        let mut width_val = width as i32;
        let mut src_rows_val = src_rows as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut src_ptr as *mut _ as *mut c_void,
            &mut ids_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut count_val as *mut _ as *mut c_void,
            &mut width_val as *mut _ as *mut c_void,
            &mut src_rows_val as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            OP,
            [out_len.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(src_ptr);
                blob.push_ptr(ids_ptr);
                blob.push_ptr(out_ptr);
                blob.push_i32(count_val);
                blob.push_i32(width_val);
                blob.push_i32(src_rows_val);
                blob
            },
        )
    }
}

/// Pure host validation for [`Gpu::nemochonk_index_select`].
pub fn nemochonk_index_select_check(
    score: &GpuTensor,
    ids: &GpuTensor,
    n: usize,
    base: usize,
    stride: usize,
    topk: usize,
) -> Result<(), String> {
    const OP: &str = "nemochonk_index_select";
    if n == 0 || stride == 0 || topk == 0 {
        return Err(format!("{OP}: n, stride, and topk must be nonzero"));
    }
    if n > i32::MAX as usize
        || base > i32::MAX as usize
        || stride > i32::MAX as usize
        || topk > i32::MAX as usize
    {
        return Err(format!("{OP}: a count exceeds i32"));
    }
    let end = base
        .checked_add(n)
        .ok_or_else(|| format!("{OP}: base+n overflows"))?;
    if end > i32::MAX as usize {
        return Err(format!("{OP}: base+n exceeds i32"));
    }
    if stride < end {
        return Err(format!("{OP}: stride must be >= base+n"));
    }
    let first = base
        .checked_add(1)
        .ok_or_else(|| format!("{OP}: base+1 overflows"))?;
    if first <= topk {
        return Err(format!("{OP}: base+1 <= topk uses the dense path"));
    }
    let score_len = n
        .checked_mul(stride)
        .ok_or_else(|| format!("{OP}: n*stride overflows"))?;
    let ids_len = n
        .checked_mul(topk)
        .ok_or_else(|| format!("{OP}: n*topk overflows"))?;
    nemo_expect_f32(score, score_len, "score")?;
    expect_i32(ids, ids_len, "ids")?;
    if n > u32::MAX as usize {
        return Err(format!("{OP}: launch grid exceeds u32"));
    }

    let score_bytes = nemo_f32_bytes(score_len).map_err(|error| format!("{OP}: {error}"))?;
    let ids_bytes = nemo_f32_bytes(ids_len).map_err(|error| format!("{OP}: {error}"))?;
    index_disjoint(OP, ids, ids_bytes, score, score_bytes, "ids and score")?;
    Ok(())
}

impl Gpu {
    /// Exact top-k index selection, returned in ascending position order.
    pub fn nemochonk_index_select(
        &mut self,
        score: &GpuTensor,
        ids: &GpuTensor,
        n: usize,
        base: usize,
        stride: usize,
        topk: usize,
    ) -> HipResult<()> {
        const OP: &str = "nemochonk_index_select";
        self.bind_thread()?;
        nemochonk_index_select_check(score, ids, n, base, stride, topk)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(OP, kernels::NEMOCHONK_INDEX_SELECT_SRC, OP)?;

        let mut score_ptr = score.buf.as_ptr();
        let mut ids_ptr = ids.buf.as_ptr();
        let mut n_val = n as i32;
        let mut base_val = base as i32;
        let mut stride_val = stride as i32;
        let mut topk_val = topk as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut score_ptr as *mut _ as *mut c_void,
            &mut ids_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
            &mut base_val as *mut _ as *mut c_void,
            &mut stride_val as *mut _ as *mut c_void,
            &mut topk_val as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(OP, [n as u32, 1, 1], [256, 1, 1], 0, &mut params, || {
            let mut blob = hip_bridge::KernargBlob::new();
            blob.push_ptr(score_ptr);
            blob.push_ptr(ids_ptr);
            blob.push_i32(n_val);
            blob.push_i32(base_val);
            blob.push_i32(stride_val);
            blob.push_i32(topk_val);
            blob
        })
    }
}

const NEMO_INDEX_SCORE_BLOCK_THREADS: usize = 256;
// Must match the default #define NEMO_INDEX_SCORE_ROWS in the HIP source.
const NEMO_INDEX_SCORE_ROWS_PER_TILE: usize = 4;
// Eight waves x eight keys per block. Must match the #define in the HIP source.
const NEMO_INDEX_SCORE_KEYS_PER_BLOCK: usize = 64;

/// Pure host validation for [`Gpu::nemochonk_index_score`].
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_index_score_check(
    iq: &GpuTensor,
    iw: &GpuTensor,
    keys: &GpuTensor,
    score: &GpuTensor,
    n: usize,
    base: usize,
    ih: usize,
    id: usize,
    iw_scale: f32,
    stride: usize,
) -> Result<(), String> {
    const OP: &str = "nemochonk_index_score";
    if n == 0 || ih == 0 || id == 0 || stride == 0 {
        return Err(format!("{OP}: n, ih, id, and stride must be nonzero"));
    }
    if ih != 4 {
        return Err(format!("{OP}: ih must be 4"));
    }
    if id > 256 || !id.is_multiple_of(4) {
        return Err(format!(
            "{OP}: id must be a nonzero multiple of 4 up to 256"
        ));
    }
    if n > i32::MAX as usize
        || base > i32::MAX as usize
        || ih > i32::MAX as usize
        || id > i32::MAX as usize
        || stride > i32::MAX as usize
    {
        return Err(format!("{OP}: a count exceeds i32"));
    }
    let end = base
        .checked_add(n)
        .ok_or_else(|| format!("{OP}: base+n overflows"))?;
    if end > i32::MAX as usize {
        return Err(format!("{OP}: base+n exceeds i32"));
    }
    if stride < end {
        return Err(format!("{OP}: stride must be >= base+n"));
    }
    if !iw_scale.is_finite() {
        return Err(format!("{OP}: iw_scale must be finite"));
    }
    let iq_len = n
        .checked_mul(ih)
        .and_then(|value| value.checked_mul(id))
        .ok_or_else(|| format!("{OP}: n*ih*id overflows"))?;
    let iw_len = n
        .checked_mul(ih)
        .ok_or_else(|| format!("{OP}: n*ih overflows"))?;
    let score_len = n
        .checked_mul(stride)
        .ok_or_else(|| format!("{OP}: n*stride overflows"))?;
    let keys_len = nemo_tensor_len(keys).map_err(|error| format!("keys: {error}"))?;
    if keys_len % id != 0 {
        return Err(format!("{OP}: keys extent is not a whole number of rows"));
    }
    let capacity = keys_len / id;
    if capacity < end {
        return Err(format!("{OP}: keys capacity is smaller than base+n"));
    }
    nemo_expect_f32(iq, iq_len, "iq")?;
    nemo_expect_f32(iw, iw_len, "iw")?;
    nemo_expect_f32(keys, keys_len, "keys")?;
    nemo_expect_f32(score, score_len, "score")?;
    if end.div_ceil(NEMO_INDEX_SCORE_KEYS_PER_BLOCK) > u32::MAX as usize
        || n.div_ceil(NEMO_INDEX_SCORE_ROWS_PER_TILE) > u32::MAX as usize
    {
        return Err(format!("{OP}: launch grid exceeds u32"));
    }

    let iq_bytes = nemo_f32_bytes(iq_len).map_err(|error| format!("{OP}: {error}"))?;
    let iw_bytes = nemo_f32_bytes(iw_len).map_err(|error| format!("{OP}: {error}"))?;
    let keys_bytes = nemo_f32_bytes(keys_len).map_err(|error| format!("{OP}: {error}"))?;
    let score_bytes = nemo_f32_bytes(score_len).map_err(|error| format!("{OP}: {error}"))?;
    for (input, input_bytes, what) in [
        (iq, iq_bytes, "iq"),
        (iw, iw_bytes, "iw"),
        (keys, keys_bytes, "keys"),
    ] {
        index_disjoint(OP, score, score_bytes, input, input_bytes, what)?;
    }
    Ok(())
}

impl Gpu {
    /// Causal sparse-index scores for a batch of rows.
    #[allow(clippy::too_many_arguments)]
    pub fn nemochonk_index_score(
        &mut self,
        iq: &GpuTensor,
        iw: &GpuTensor,
        keys: &GpuTensor,
        score: &GpuTensor,
        n: usize,
        base: usize,
        ih: usize,
        id: usize,
        iw_scale: f32,
        stride: usize,
    ) -> HipResult<()> {
        const OP: &str = "nemochonk_index_score";
        self.bind_thread()?;
        nemochonk_index_score_check(iq, iw, keys, score, n, base, ih, id, iw_scale, stride)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(OP, kernels::NEMOCHONK_INDEX_SCORE_SRC, OP)?;
        let end = base + n;

        let mut iq_ptr = iq.buf.as_ptr();
        let mut iw_ptr = iw.buf.as_ptr();
        let mut keys_ptr = keys.buf.as_ptr();
        let mut score_ptr = score.buf.as_ptr();
        let mut n_val = n as i32;
        let mut base_val = base as i32;
        let mut ih_val = ih as i32;
        let mut id_val = id as i32;
        let mut iw_scale_val = iw_scale;
        let mut stride_val = stride as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut iq_ptr as *mut _ as *mut c_void,
            &mut iw_ptr as *mut _ as *mut c_void,
            &mut keys_ptr as *mut _ as *mut c_void,
            &mut score_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
            &mut base_val as *mut _ as *mut c_void,
            &mut ih_val as *mut _ as *mut c_void,
            &mut id_val as *mut _ as *mut c_void,
            &mut iw_scale_val as *mut _ as *mut c_void,
            &mut stride_val as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            OP,
            [
                end.div_ceil(NEMO_INDEX_SCORE_KEYS_PER_BLOCK) as u32,
                n.div_ceil(NEMO_INDEX_SCORE_ROWS_PER_TILE) as u32,
                1,
            ],
            [NEMO_INDEX_SCORE_BLOCK_THREADS as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(iq_ptr);
                blob.push_ptr(iw_ptr);
                blob.push_ptr(keys_ptr);
                blob.push_ptr(score_ptr);
                blob.push_i32(n_val);
                blob.push_i32(base_val);
                blob.push_i32(ih_val);
                blob.push_i32(id_val);
                blob.push_f32(iw_scale_val);
                blob.push_i32(stride_val);
                blob
            },
        )
    }
}

#[cfg(test)]
mod nemo_index_score_rows_tests {
    use super::{NEMO_INDEX_SCORE_KEYS_PER_BLOCK, NEMO_INDEX_SCORE_ROWS_PER_TILE};
    use crate::kernels;

    fn kernel_define(name: &str) -> usize {
        let prefix = format!("#define {name} ");
        kernels::NEMOCHONK_INDEX_SCORE_SRC
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .expect("kernel define")
            .trim()
            .parse::<usize>()
            .expect("kernel define is an integer")
    }

    #[test]
    fn rows_match_kernel_default() {
        assert_eq!(
            kernel_define("NEMO_INDEX_SCORE_ROWS"),
            NEMO_INDEX_SCORE_ROWS_PER_TILE
        );
        assert_eq!(
            kernel_define("NEMO_INDEX_SCORE_KEYS_PER_BLOCK"),
            NEMO_INDEX_SCORE_KEYS_PER_BLOCK
        );
    }
}
