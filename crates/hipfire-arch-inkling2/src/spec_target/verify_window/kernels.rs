// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The verify window's eager journal kernels (hipcc, module
//! `inkling2_window_journal`), one launch each per resolution:
//!
//! * `ink_win_conv_gather8` — `Raw8` conv restore: writes the live `[3, 6656]`
//!   history of every visit after `k` rows from the entry history (journal slot
//!   0) and the visit's raw rows. The index law is exactly
//!   `inkling2_fz_conv_state4_f32`'s (`rdna-compute/src/inkling2_fuse_post.rs`):
//!   lane `a = 0..3`, `j = k + a`, `entry[j]` if `j < 3` else `raw[j - 3]`; F32
//!   bits. It always reads entry + raw, never the live history, so a repeated
//!   shrink is right.
//! * `ink_win_kv_undo_save` / `ink_win_kv_undo_restore` — the K/V undo of the
//!   SWA rings: save (prepare) and put back (publish, shrink, abort) the ring
//!   slot bytes of every row with `p + i >= ring`, across all visits and all K/V
//!   planes in one launch.
//!
//! Both read one immutable per-visit descriptor table ([`JournalTables`]: the
//! live conv, the K/V plane roots and the ring of each visit) uploaded once at
//! the arena's construction; no pointer is uploaded per window. The table names
//! the load's device buffers, which never move for the life of the state;
//! [`JournalTables::matches`] re-checks that against the state before every
//! prepare.
//!
//! The kernels carry a `fault` word for the test-only fault seam
//! ([`super::WindowFault`]); product launches pass 0.

use super::hip;
use crate::gpu::Inkling2GpuState;
use hip_bridge::KernargBlob;
use rdna_compute::{DType, Gpu, GpuTensor, ReplayLaunchBindings};

const MODULE: &str = "inkling2_window_journal";
const SYM_CONV: &str = "ink_win_conv_gather8";
const SYM_SAVE: &str = "ink_win_kv_undo_save";
const SYM_RESTORE: &str = "ink_win_kv_undo_restore";

/// Most K/V planes per visit (F16: 8 K + 8 V; Q8: 1 + 1).
const MAX_PLANES: usize = 16;
/// `VisitDesc` bytes: 16 plane roots, the conv root, the ring and a pad word.
const DESC_BYTES: usize = MAX_PLANES * 8 + 8 + 8;

/// Fault words of the kernels (0 = none).
pub(super) mod fault {
    /// Gather: the K and V raw streams swapped.
    pub const SWAP_KV: i32 = 1;
    /// Gather: the attention-out and MoE raw streams swapped.
    pub const SWAP_ATTN_MOE: i32 = 2;
    /// Gather: raw rows of visit `v + 1`.
    pub const NEXT_VISIT: i32 = 3;
    /// Undo restore: skip the visit named by `fault_arg`.
    pub const SKIP_VISIT: i32 = 4;
}

const SRC: &str = r#"
#include <hip/hip_runtime.h>
#define RAW_ROWS 8
#define CONV_W 6656
struct VisitDesc {
    unsigned long long plane[16];
    unsigned long long conv;
    int ring;
    int pad;
};
// Live history after `k` rows (`0 <= k <= RAW_ROWS`) of every visit, from the
// entry history (`bank` slot 0: `[visit][3][CONV_W]`) and the raw rows
// (`bank + raw_base_words`: `[visit][stream][RAW_ROWS][width]`).
extern "C" __global__ void ink_win_conv_gather8(
    const VisitDesc* __restrict__ tab, const float* __restrict__ bank,
    int n_visit, int conv_words, int raw_base_words, int k, int fault, int base_live)
{
    const int c = (int)(blockIdx.x * 256 + threadIdx.x);
    if (c >= CONV_W) return;
    const int v = (int)blockIdx.y;
    float* live = (float*)tab[v].conv;
    const int col[4] = {0, 1024, 2048, 4352};
    const int wid[4] = {1024, 1024, 2304, 2304};
    const int s = c < 1024 ? 0 : (c < 2048 ? 1 : (c < 4352 ? 2 : 3));
    const int cc = c - col[s];
    int ss = s;
    int vv = v;
    if (fault == 1 && s < 2) ss = s ^ 1;
    if (fault == 2 && s >= 2) ss = s ^ 1;
    if (fault == 3) vv = (v + 1) % n_visit;
    const float* entry = base_live ? (const float*)live : bank + (size_t)v * conv_words;
    const float* raw = bank + raw_base_words + (size_t)vv * RAW_ROWS * CONV_W
                       + (size_t)RAW_ROWS * col[ss] + cc;
    float seq[3];
    for (int a = 0; a < 3; ++a) {
        const int j = k + a;
        seq[a] = j < 3 ? entry[(size_t)j * CONV_W + c] : raw[(size_t)(j - 3) * wid[ss]];
    }
    for (int a = 0; a < 3; ++a) live[(size_t)a * CONV_W + c] = seq[a];
}

// Save (dir 0) or restore (dir 1) the ring slot bytes of rows `from..n` with
// `p + i >= ring`: `undo` is `[visit][planes2][max_rows][row_words]` words.
// One block per (row, visit).
__device__ __forceinline__ void undo_body(
    const VisitDesc* __restrict__ tab, unsigned* undo, int planes2, int max_rows,
    int row_words, int p, int from, int n, int dir, int fault, int fault_arg)
{
    const int i = (int)blockIdx.x;
    const int v = (int)blockIdx.y;
    if (i < from || i >= n) return;
    if (dir == 1 && fault == 4 && v == fault_arg) return;
    const int ring = tab[v].ring;
    if (p + i < ring) return;
    const int slot = (p + i) % ring;
    const int total = planes2 * row_words;
    for (int q = (int)threadIdx.x; q < total; q += 256) {
        const int pl = q / row_words;
        const int w = q - pl * row_words;
        unsigned* plane = (unsigned*)tab[v].plane[pl];
        unsigned* u = undo + (size_t)((v * planes2 + pl) * max_rows + i) * row_words + w;
        unsigned* kv = plane + (size_t)slot * row_words + w;
        if (dir == 0) *u = *kv; else *kv = *u;
    }
}
extern "C" __global__ void ink_win_kv_undo_save(
    const VisitDesc* __restrict__ tab, unsigned* undo, int planes2, int max_rows,
    int row_words, int p, int from, int n, int fault, int fault_arg)
{
    undo_body(tab, undo, planes2, max_rows, row_words, p, from, n, 0, fault, fault_arg);
}
extern "C" __global__ void ink_win_kv_undo_restore(
    const VisitDesc* __restrict__ tab, unsigned* undo, int planes2, int max_rows,
    int row_words, int p, int from, int n, int fault, int fault_arg)
{
    undo_body(tab, undo, planes2, max_rows, row_words, p, from, n, 1, fault, fault_arg);
}
"#;

/// Compile the journal kernels (load time, never inside a window).
pub(super) fn ensure(gpu: &mut Gpu) -> Result<(), String> {
    for sym in [SYM_CONV, SYM_SAVE, SYM_RESTORE] {
        gpu.ensure_kernel_public(MODULE, SRC, sym)
            .map_err(|e| format!("inkling2 verify window: kernel {sym}: {e:?}"))?;
    }
    Ok(())
}

fn launch(gpu: &mut Gpu, sym: &str, grid: [u32; 3], mut blob: KernargBlob) -> Result<(), String> {
    blob.pad_to(16);
    gpu.launch_blob_recorded(
        sym,
        grid,
        [256, 1, 1],
        0,
        blob.as_mut_slice(),
        ReplayLaunchBindings::NONE,
    )
    .map_err(|e| format!("inkling2 verify window: {sym}: {e:?}"))
}

/// The immutable per-visit descriptor table of one load's window arena.
pub(super) struct JournalTables {
    desc: GpuTensor,
    /// `(conv root, K/V plane roots, ring)` of every visit, as uploaded.
    fingerprint: Vec<u64>,
    n_visit: usize,
    planes: usize,
}

fn fingerprint(gs: &Inkling2GpuState, planes: usize) -> Vec<u64> {
    let mut f = Vec::with_capacity(gs.conv.len() * (2 * planes + 2));
    for v in 0..gs.conv.len() {
        f.push(gs.conv[v].buf.as_ptr() as u64);
        for pl in 0..2 * planes {
            let t = if pl < planes {
                &gs.k_cache[v][pl]
            } else {
                &gs.v_cache[v][pl - planes]
            };
            f.push(t.buf.as_ptr() as u64);
        }
        f.push(gs.visit_rows[v] as u64);
    }
    f
}

impl JournalTables {
    /// Build and upload the table for a state with `planes` K/V planes per side.
    pub(super) fn build(
        gpu: &mut Gpu,
        gs: &Inkling2GpuState,
        planes: usize,
    ) -> Result<Self, String> {
        if planes == 0 || 2 * planes > MAX_PLANES {
            return Err(format!(
                "inkling2 verify window: {planes} planes per side outside 1..={}",
                MAX_PLANES / 2
            ));
        }
        let n_visit = gs.conv.len();
        let mut bytes = vec![0u8; n_visit * DESC_BYTES];
        for v in 0..n_visit {
            let d = &mut bytes[v * DESC_BYTES..(v + 1) * DESC_BYTES];
            for pl in 0..2 * planes {
                let t = if pl < planes {
                    &gs.k_cache[v][pl]
                } else {
                    &gs.v_cache[v][pl - planes]
                };
                d[pl * 8..pl * 8 + 8].copy_from_slice(&(t.buf.as_ptr() as u64).to_le_bytes());
            }
            d[MAX_PLANES * 8..MAX_PLANES * 8 + 8]
                .copy_from_slice(&(gs.conv[v].buf.as_ptr() as u64).to_le_bytes());
            let ring = i32::try_from(gs.visit_rows[v])
                .map_err(|_| "inkling2 verify window: ring exceeds i32".to_string())?;
            d[MAX_PLANES * 8 + 8..MAX_PLANES * 8 + 12].copy_from_slice(&ring.to_le_bytes());
        }
        let desc = hip(
            gpu.alloc_tensor(&[n_visit * DESC_BYTES], DType::Raw),
            "alloc journal table",
        )?;
        if let Err(e) = hip(
            gpu.memcpy_htod_auto(&desc.buf, &bytes),
            "upload journal table",
        ) {
            let _ = gpu.free_tensor(desc);
            return Err(e);
        }
        Ok(Self {
            desc,
            fingerprint: fingerprint(gs, planes),
            n_visit,
            planes,
        })
    }

    /// Whether the state still names exactly the buffers and rings the table
    /// was built from.
    pub(super) fn matches(&self, gs: &Inkling2GpuState) -> bool {
        gs.conv.len() == self.n_visit && fingerprint(gs, self.planes) == self.fingerprint
    }

    pub(super) fn bytes(&self) -> usize {
        self.desc.buf.size()
    }

    pub(super) fn free(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.desc);
    }

    /// One launch: the live conv of every visit after `k` rows
    /// (`0 <= k <= 8`) from `bank`'s slot 0 and raw rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv_gather(
        &self,
        gpu: &mut Gpu,
        bank: &GpuTensor,
        conv_bytes: usize,
        raw_base_bytes: usize,
        k: usize,
        fault: i32,
        base_live: bool,
    ) -> Result<(), String> {
        let mut b = KernargBlob::new();
        b.push_ptr(self.desc.buf.as_ptr() as *const _);
        b.push_ptr(bank.buf.as_ptr() as *const _);
        b.push_i32(self.n_visit as i32);
        b.push_i32((conv_bytes / 4) as i32);
        b.push_i32((raw_base_bytes / 4) as i32);
        b.push_i32(k as i32);
        b.push_i32(fault);
        b.push_i32(i32::from(base_live));
        launch(gpu, SYM_CONV, [26, self.n_visit as u32, 1], b)
    }

    /// One launch: save (`restore == false`) or put back (`true`) the ring slot
    /// bytes of rows `from..n` with `p + i >= ring` of every visit and plane.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn undo(
        &self,
        gpu: &mut Gpu,
        undo: &GpuTensor,
        max_rows: usize,
        row_bytes: usize,
        p: usize,
        from: usize,
        n: usize,
        restore: bool,
        fault: i32,
        fault_arg: usize,
    ) -> Result<(), String> {
        let mut b = KernargBlob::new();
        b.push_ptr(self.desc.buf.as_ptr() as *const _);
        b.push_ptr(undo.buf.as_ptr() as *const _);
        b.push_i32((2 * self.planes) as i32);
        b.push_i32(max_rows as i32);
        b.push_i32((row_bytes / 4) as i32);
        b.push_i32(p as i32);
        b.push_i32(from as i32);
        b.push_i32(n as i32);
        b.push_i32(fault);
        b.push_i32(fault_arg as i32);
        let sym = if restore { SYM_RESTORE } else { SYM_SAVE };
        launch(gpu, sym, [n as u32, self.n_visit as u32, 1], b)
    }
}
