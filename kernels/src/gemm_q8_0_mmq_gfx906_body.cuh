// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kevin Read
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

// ═══ Q8_0 × Q8_1 dp4a MMQ kernel body for gfx906 (HIPF-1727) ═══
//
// Wave64 dp4a port of the Q8_0 MMQ design (`gemm_q8_0_mmq_i8.gfx11.hip`,
// `gemm_q8_0_mmq_4w.gfx1151.hip`) onto the gfx906 MMQ topology of
// `gemm_hfq4g256_residual_mmq_gfx906_body.cuh` (Option C+pad window
// streaming). Targets the Muse Glimmer 1.5 lm_head on the MI50:
// M=202048, K=6656 Q8_0 weight (1.43 GB) re-streamed by every decode /
// verify head call.
//
// Topology (wave-native gfx906, identical to the HFQ4 template):
//   block dim (64, 4, 1) = 256 threads = 4 wave64s
//   mmq_y = 128 weight rows per workgroup
//   mmq_x = templated {8, 16, 24, 32, 40, 48, 56, 64} activation columns
//
// Window streaming (Q8_0 adaptation of the template's Option C):
//   window = 128 K-elements = 4 Q8_0 weight blocks (4 x 34 B = 136 B per
//   row) = 1 block_q8_1_mmq activation block. K/128 windows per row;
//   per window: cooperative weight + activation load, one __syncthreads,
//   4 sub-block (32-K) dp4a computes back-to-back, one __syncthreads.
//   2 syncs per 128 K (the template pays 4 per 256 K — same rate).
//
// Q8_0 block layout vs the HFQ4 group layout (the port's core difference):
//   HFQ4: 256 K per group, ONE (scale, zero) pair per group, 4-bit
//         nibbles unpacked to int8 in the loader.
//   Q8_0: 32 K per block, ONE f16 scale per block, int8 quants stored
//         direct (no unpack). A 128-K window therefore carries 4 weight
//         scales per row (one per sub-block), not 1: x_dm holds
//         4 x MMQ_Y floats laid out x_dm[sub * MMQ_Y + row].
//   Q8_0 has no zero point: only the activation d (ds4[sub].x) is used;
//   the activation sum half and any zp term are dropped.
//
// Weight dword loads: row_stride = 34 * (K/32) bytes is a multiple of 4
// when K % 128 == 0 (K/32 is then even), and the caller gates on a
// 4-byte aligned weight base, so every row starts dword-aligned. Within
// a row, sub-block sb sits at byte offset window*136 + sb*34:
//   sb even: block starts on a dword boundary. Scale = low half of
//     d[0]; qs int v = (d[v] >> 16) | (d[v+1] << 16) for v = 0..7 over
//     d[0..8] (d[8]'s high half is the next block's scale, shifted out).
//   sb odd:  block starts 2 B into a dword. Scale = high half of d[0]
//     (the dword at off-2); qs int v = d[v+1] for v = 0..7 (d[1..8] are
//     exactly the 32 qs bytes).
// All reads stay inside the row: the last window's sb=3 (odd) reads up
// to byte off+33 < row_stride, and every even sb's d[8] high half is the
// scale of a sub-block that exists in the same window.
//
// ═══ KERNEL INVARIANTS — caller MUST satisfy ═══
//
//   1. K must be a multiple of 128 (= window). Body assumes
//      `windows = K / 128`; not asserted at runtime (caller's job).
//      K % 128 == 0 also makes row_stride a multiple of 4 (invariant 5).
//
//   2. M alignment depends on the kernel variant:
//        `_x{N}`            (need_check=true)  → ANY M ≥ 1 is safe.
//                                                OOB rows clamp to M-1
//                                                weights in shared memory
//                                                and accumulate spurious
//                                                sums, but write_back skips
//                                                them so observable Y is
//                                                correct.
//        `_full_add_x{N}`   (need_check=false, add=1) → CALLER MUST GUARANTEE
//                                                       `M % 128 == 0`.
//        `_full_set_x{N}`   (need_check=false, add=0) → CALLER MUST GUARANTEE
//                                                       `M % 128 == 0`.
//      The `_full_*` variants drop the `(row >= M ? skip)` check from
//      writeback for ~5 % perf — they will write GARBAGE to OOB rows
//      otherwise. The dispatcher enforces `is_full = m % 128 == 0 &&
//      batch_size % mmq_x == 0` before naming a `_full_*` kernel; do not
//      bypass that gate.
//
//   3. N (batch_size) alignment depends on the kernel variant:
//        `_x{N}`        → ANY N ≥ 1 is safe (need_check=true skips OOB cols).
//        `_full_*_x{N}` → CALLER MUST GUARANTEE `batch_size % mmq_x == 0`.
//
//   4. Body's row-clamp at `(row0 + i < M) ? (row0 + i) : (M - 1)`
//      means non-`_full_*` variants over-fetch row M-1 weights into the
//      LDS slots that correspond to OOB rows. This costs ~0 % perf (cache-
//      hot reads) but breaks if M==0 (would index row -1 underflowing
//      to 2^64-1). Caller must also guarantee M ≥ 1.
//
//   5. The weight base pointer must be 4-byte aligned (dword loads; see
//      the header above). The dispatcher checks
//      `(w_ptr as usize) % 4 == 0` in the routing gate.
//
//   6. Numeric contract (pins the drift vs the F32-activation routes):
//      per 32-K block b, folded in ascending b order into an F32
//      accumulator that starts at +0:
//        acc = fma(RN(w_scale[b] * d_x[b]), (float)dot32_b, acc)
//      where dot32_b is the exact int32 dp4a dot (|dot| ≤ 32*127*128 <
//      2^22, so (float)dot32 is exact). This is bit-identical per output
//      element to `gemm_q8_0_mmq_i8_gfx11` / `gemm_q8_0_mmq_4w_gfx1151`
//      on the same `quantize_q8_1_mmq_ds4` activations. Against the
//      F32-activation routes (`gemm_q8_0_batched_wide_exact`,
//      `gemv_q8_0`) it differs by design: the activation is quantized to
//      Q8_1 (per-32-K d) and the summation order changes. Expected logit
//      drift is stated in the HIPF-1727 PR; greedy ids are compared
//      against the base route on the MI50.

#define MMQ_Y 128
#define MMQ_NWARPS 4
#define WAVE_SIZE 64
#define QK8_0 32          // 32 K-elements per Q8_0 block
#define Q8_0_BLOCK_BYTES 34 // f16 scale + 32 int8 quants
#define WINDOW_K 128       // 4 Q8_0 blocks per streaming window
#define WINDOW_BYTES 136   // 4 * 34
#define QK8_1 32

// X_STRIDE chosen per-mmq_x exactly as the HFQ4 template (see
// gemm_hfq4g256_residual_mmq_gfx906_body.cuh): stride 40 (16-B aligned
// rows → 100 % ds_read_b128) from mmq_x ≥ 32, stride 33 (0-way bank
// conflict) below. MUST stay in lockstep with the b128 path in
// vec_dot_dp4a_streaming below.
template <int mmq_x>
constexpr int x_stride_for() { return mmq_x >= 32 ? 40 : 33; }

#define Y_STRIDE 36

// LDS layout invariant — KEEP IN SYNC WITH the dispatcher
// (crates/rdna-compute/src/gemm_q8_mmq_gfx906.rs):
//   [x_qs:   i32   × MMQ_Y * x_stride ]  = 128 * x_stride * 4
//   [x_dm:   float × 4 * MMQ_Y        ]  = 2,048 B (x_dm[sub*128 + row])
//   [tile_y: i32   × mmq_x * Y_STRIDE ]  = mmq_x * 144 B
// At mmq_x=64 (stride 40): 20,480 + 2,048 + 9,216 = 31,744 B per WG.
// At mmq_x=32 (stride 40): 20,480 + 2,048 + 4,608 = 27,136 B per WG.
// At mmq_x=8  (stride 33): 16,896 + 2,048 + 1,152 = 20,096 B per WG.
// Budget: ≤ 32 KiB/WG so 2 WGs/CU fit in 64 KiB cap. Verified ✅.
// VGPR budget (Pele's hipcc compile on the MI50, HIPF-1783 review):
//   mmq_x=8 -> 60 VGPRs, mmq_x=16 -> 81, up to mmq_x=56 -> 96 VGPRs,
//   0 scratch registers, 2-4 waves/SIMD — no spills at any mmq_x.

struct block_q8_1_mmq {
    half2 ds4[4];
    int8_t qs[4 * QK8_1];
};
static_assert(sizeof(block_q8_1_mmq) == 144, "bad block_q8_1_mmq size");

// ─── Tile loaders ─────────────────────────────────────────────────────────

// Load one 128-K window of Q8_0 weights for the 128 rows of the tile.
// 512 sub-block units (128 rows x 4 sub-blocks), 2 per thread; unit
// (i, sb) writes 8 ints of x_qs (32 qs bytes) and one f32 scale of x_dm.
template <int x_stride>
static __device__ __forceinline__ void load_q8_0_tile_streaming(
    const char* __restrict__ W,
    int* __restrict__ x_qs,
    float* __restrict__ x_dm,
    int row0, int window, int M, long long row_stride
) {
    const int tid = threadIdx.y * WAVE_SIZE + threadIdx.x; // 0..255

    #pragma unroll
    for (int loop = 0; loop < 2; ++loop) {
        const int task = tid + loop * 256; // 0..511
        const int i = task >> 2;           // row within tile, 0..127
        const int sb = task & 3;           // 32-K sub-block, 0..3

        const int row = (row0 + i < M) ? (row0 + i) : (M - 1);
        const char* rowp = W + (long long)row * row_stride;
        const int off = window * WINDOW_BYTES + sb * Q8_0_BLOCK_BYTES;
        // off & ~3: exact for even sb, the scale dword (off-2) for odd sb.
        const unsigned* p = (const unsigned*)(rowp + (off & ~3));
        unsigned d[9];
        #pragma unroll
        for (int j = 0; j < 9; ++j) d[j] = p[j];

        unsigned scale_bits;
        int q[8];
        if (sb & 1) {
            scale_bits = d[0] >> 16;
            #pragma unroll
            for (int v = 0; v < 8; ++v) q[v] = (int)d[v + 1];
        } else {
            scale_bits = d[0] & 0xFFFFu;
            #pragma unroll
            for (int v = 0; v < 8; ++v) q[v] = (int)((d[v] >> 16) | (d[v + 1] << 16));
        }

        #pragma unroll
        for (int v = 0; v < 8; ++v) x_qs[i * x_stride + sb * 8 + v] = q[v];
        x_dm[sb * MMQ_Y + i] =
            __half2float(__ushort_as_half((unsigned short)scale_bits));
    }
}

// Load one block_q8_1_mmq (128 K-elements) for all mmq_x columns.
// Identical to the HFQ4 template's loader; kb = window (one activation
// block per 128-K window).
template <int mmq_x>
static __device__ __forceinline__ void load_q8_1_tile_coalesced(
    const block_q8_1_mmq* __restrict__ Xq,
    int* __restrict__ tile_y,
    int col0, int kb, int N
) {
    const int tid = threadIdx.y * WAVE_SIZE + threadIdx.x; // 0..255
    const int total_ints = mmq_x * Y_STRIDE;

    #pragma unroll
    for (int u = tid; u < total_ints; u += 256) {
        const int j = u / Y_STRIDE;
        const int slot = u % Y_STRIDE;
        const bool valid = (col0 + j) < N;
        const int col = valid ? (col0 + j) : (N - 1);

        const int* src = (const int*)(Xq + (long long)kb * N + col);
        tile_y[u] = valid ? src[slot] : 0;
    }
}

// ─── dp4a compute ─────────────────────────────────────────────────────────

// Compute one 32-K sub-block's contribution into `sum`.
//
// Invariants (caller-enforced):
//   - x_qs: holds the current 128-K window (4 sub-blocks resident,
//     8 ints per sub-block per row). Reads stripe at
//     `kx_start = sub_block * 8` within each row of stride x_stride.
//   - x_dm: holds the 4 weight scales of the current window,
//     x_dm[sub_block * MMQ_Y + row].
//   - tile_y: holds ONE block_q8_1_mmq (128 K-elements = 4 sub-blocks).
//     `sub_block` (0..3) selects which 32-K sub-block to consume from
//     both x_qs and tile_y. Only the d half of ds4[sub_block] is used
//     (Q8_0 has no zero point).
//
// tile_y layout (Y_STRIDE=36 ints/col):
//   slots 0..3 : 4 half2 ds values (one per 32-K sub-block)
//   slots 4..35: 32 int8 qs (= 8 ints/sub-block × 4 sub-blocks)
template <int mmq_x>
static __device__ __forceinline__ void vec_dot_dp4a_streaming(
    const int* __restrict__ x_qs,
    const float* __restrict__ x_dm,
    const int* __restrict__ tile_y,
    float* __restrict__ sum,
    int sub_block
) {
    constexpr int vdr = 8; // 8 ints cover 32 K-elements.
    constexpr int x_stride = x_stride_for<mmq_x>();
    const int kx_start = sub_block * 8;
    const int ky_start = 4 + sub_block * 8;

    #pragma unroll
    for (int j0 = 0; j0 < mmq_x; j0 += MMQ_NWARPS) {
        const int j = j0 + threadIdx.y;

        const half2* y_ds_col = (const half2*)(tile_y + j * Y_STRIDE);
        const half2 ds_j = y_ds_col[sub_block];

        #pragma unroll
        for (int i0 = 0; i0 < MMQ_Y; i0 += WAVE_SIZE) {
            const int i = i0 + threadIdx.x;

            int sumi = 0;
            if constexpr (mmq_x >= 32) {
                // b128 path: 2× int4 (b128) reads per operand; stride 40
                // keeps every row 16-B aligned (lockstep with
                // x_stride_for<>, see the HFQ4 template header).
                const int4 x_v0 = *(const int4*)&x_qs[i * x_stride + kx_start + 0];
                const int4 x_v1 = *(const int4*)&x_qs[i * x_stride + kx_start + 4];
                const int4 y_v0 = *(const int4*)&tile_y[j * Y_STRIDE + ky_start + 0];
                const int4 y_v1 = *(const int4*)&tile_y[j * Y_STRIDE + ky_start + 4];
                sumi = __builtin_amdgcn_sdot4(x_v0.x, y_v0.x, sumi, false);
                sumi = __builtin_amdgcn_sdot4(x_v0.y, y_v0.y, sumi, false);
                sumi = __builtin_amdgcn_sdot4(x_v0.z, y_v0.z, sumi, false);
                sumi = __builtin_amdgcn_sdot4(x_v0.w, y_v0.w, sumi, false);
                sumi = __builtin_amdgcn_sdot4(x_v1.x, y_v1.x, sumi, false);
                sumi = __builtin_amdgcn_sdot4(x_v1.y, y_v1.y, sumi, false);
                sumi = __builtin_amdgcn_sdot4(x_v1.z, y_v1.z, sumi, false);
                sumi = __builtin_amdgcn_sdot4(x_v1.w, y_v1.w, sumi, false);
            } else {
                // Scalar (b32) path for small mmq_x (template-validated:
                // mmq_x=8/16/24 regress under b128, mmq_x≥32 wins).
                #pragma unroll
                for (int v = 0; v < vdr; ++v) {
                    const int x_int = x_qs[i * x_stride + kx_start + v];
                    const int y_int = tile_y[j * Y_STRIDE + ky_start + v];
                    sumi = __builtin_amdgcn_sdot4(x_int, y_int, sumi, false);
                }
            }

            const float scale_w = x_dm[sub_block * MMQ_Y + i];
            const float d_x = __half22float2(ds_j).x;

            const int idx = (j0 / MMQ_NWARPS) * (MMQ_Y / WAVE_SIZE) + (i0 / WAVE_SIZE);
            // Numeric contract (header invariant 6): fma(RN(ws * dx),
            // (float)dot32, acc), blocks folded in ascending order.
            sum[idx] = __builtin_fmaf(scale_w * d_x, (float)sumi, sum[idx]);
        }
    }
}

// ─── Write-back ───────────────────────────────────────────────────────────

template <int mmq_x, bool need_check>
static __device__ __forceinline__ void write_back_templated(
    float* __restrict__ Y,
    const float* __restrict__ sum,
    int row0, int col0, int M, int N, int add
) {
    #pragma unroll
    for (int j0 = 0; j0 < mmq_x; j0 += MMQ_NWARPS) {
        const int j = j0 + threadIdx.y;
        const int col = col0 + j;
        if (need_check && col >= N) continue;

        #pragma unroll
        for (int i0 = 0; i0 < MMQ_Y; i0 += WAVE_SIZE) {
            const int i = i0 + threadIdx.x;
            const int row = row0 + i;
            if (need_check && row >= M) continue;

            const int idx = (j0 / MMQ_NWARPS) * (MMQ_Y / WAVE_SIZE) + (i0 / WAVE_SIZE);
            const long long out_idx = (long long)col * M + row;
            if (add) {
                Y[out_idx] += sum[idx];
            } else {
                Y[out_idx]  = sum[idx];
            }
        }
    }
}

// ─── Shared kernel body ───────────────────────────────────────────────────

template <int mmq_x, bool need_check, int add_mode>
static __device__ __forceinline__ void mmq_body_templated(
    const char* __restrict__ W,
    const block_q8_1_mmq* __restrict__ Xq,
    float* __restrict__ Y,
    int M, int K, int N, int add_param
) {
    const int row0 = blockIdx.x * MMQ_Y;
    const int col0 = blockIdx.y * mmq_x;
    if (need_check && (row0 >= M || col0 >= N)) return;

    const int windows = K / WINDOW_K;
    const int add = (add_mode == -1) ? add_param : add_mode;
    const long long row_stride = (long long)(K / QK8_0) * Q8_0_BLOCK_BYTES;

    // LDS layout (must match the dispatcher shared_mem calc):
    //   x_qs   : MMQ_Y * x_stride ints
    //   x_dm   : 4 * MMQ_Y floats (per-sub-block weight scales)
    //   tile_y : mmq_x * Y_STRIDE ints
    constexpr int x_stride = x_stride_for<mmq_x>();
    extern __shared__ int smem[];
    int*    x_qs   = smem;
    float*  x_dm   = (float*)(x_qs + MMQ_Y * x_stride);
    int*    tile_y = (int*)(x_dm + 4 * MMQ_Y);

    float sum[(mmq_x / MMQ_NWARPS) * (MMQ_Y / WAVE_SIZE)] = {0.0f};

    for (int w = 0; w < windows; ++w) {
        load_q8_1_tile_coalesced<mmq_x>(Xq, tile_y, col0, w, N);
        load_q8_0_tile_streaming<x_stride>(W, x_qs, x_dm, row0, w, M, row_stride);
        __syncthreads();
        #pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            vec_dot_dp4a_streaming<mmq_x>(x_qs, x_dm, tile_y, sum, sub);
        }
        __syncthreads();
    }

    write_back_templated<mmq_x, need_check>(Y, sum, row0, col0, M, N, add);
}
