// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// DFlash2 ranked draft head (Qwen4-35B-A3B, hidden 2048, MQ6G256V2 lm_head).
//
// The selector reads the per-row top-K of the target head's logits over the draft rows.
// A ranked head replaces the dense MQ6 GEMM with four steps:
//   1. an MQ2 copy of the head ranks the whole vocabulary (the gfx12 WMMA MQ2 projection, not here);
//   2. `rank_head_select_pass` x3 + `rank_head_select_collect`: the exact top-N (N = 4096) rows of
//      each approximate logits row, as a SET of token ids (radix select on the order-preserving
//      key of the F32 bits; ties at the threshold resolve to the lowest token ids, so the set is
//      deterministic; the order of the ids inside the list is not);
//   3. `rank_head_rescore_mq6g256v2_k2048`: each candidate's exact logit, the dot product of
//      the dense `gemm_mq6g256v2_f32_rows_split_*` kernels (the arithmetic of their header:
//      w = fma(sc, q, zp); d = x1*w1, then fma x0, x2..x7; four streams by group % 4; (a0+a1)
//      +(a2+a3); wave shfl_down 16..1), so a candidate's value is bit-identical to the dense
//      logit of that token;
//   4. `rank_head_topk_merge_f32`: the top-K of the candidates by (value desc, token asc),
//      with `topk_values_regrid_f32`'s contract: a row whose leading K+1 values are not strictly
//      descending is marked (`top_idx[b*K] = -1`) for the caller's dense fallback.
// Nothing here rounds: outputs are selections of the exact dots.

#define RK_BLOCK 256
#define RK_WAVES (RK_BLOCK / 32)
#define RK_BINS 2048
#define RK_STATE_WORDS 8
// Per-row scratch words: [0..3) pass arrival counters, [3] collect arrival counter,
// [4] threshold prefix, [5] ties still wanted, [6] ties present, [7] append cursor, then three
// histograms of RK_BINS words.
#define RK_ROW_WORDS (RK_STATE_WORDS + 3 * RK_BINS)

// Order-preserving key of a float: larger float, larger key. NaN ranks below everything
// (it can never be selected over a real value).
__device__ __forceinline__ unsigned int rk_key(float v) {
    if (v != v) return 0u;
    const unsigned int u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Pass p of 3: digit widths 11 / 11 / 10 bits from the top. Grid (slices, rows).
extern "C" __launch_bounds__(RK_BLOCK)
__global__ void rank_head_select_pass(
    const float* __restrict__ logits,  // [rows x vocab]
    unsigned int* __restrict__ scratch,  // [rows x RK_ROW_WORDS], zeroed before pass 0
    int vocab, int n_out, int pass) {
    __shared__ unsigned int sh_hist[RK_BINS];
    __shared__ int sh_last;
    __shared__ int sh_wave[RK_WAVES];

    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int slices = gridDim.x;
    const float* lrow = logits + (size_t)row * vocab;
    unsigned int* st = scratch + (size_t)row * RK_ROW_WORDS;
    unsigned int* ghist = st + RK_STATE_WORDS + pass * RK_BINS;

    const int shift = (pass == 0) ? 21 : (pass == 1 ? 10 : 0);
    const unsigned int mask = (pass == 2) ? 1023u : 2047u;
    const int nbins = (int)mask + 1;
    const int fshift = (pass == 1) ? 21 : 10;  // pass 1 / 2 only: the prefix already chosen
    const unsigned int prefix =
        (pass == 0) ? 0u : __hip_atomic_load(&st[4], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const int remaining =
        (pass == 0) ? n_out
                    : (int)__hip_atomic_load(&st[5], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    for (int i = tid; i < RK_BINS; i += RK_BLOCK) sh_hist[i] = 0;
    __syncthreads();

    const int chunk = (((vocab + slices - 1) / slices) + 3) & ~3;
    const int begin = blockIdx.x * chunk;
    const int end = min(vocab, begin + chunk);
    for (int i = begin + tid; i < end; i += RK_BLOCK) {
        const unsigned int key = rk_key(lrow[i]);
        if (pass == 0 || (key >> fshift) == prefix) {
            atomicAdd(&sh_hist[(key >> shift) & mask], 1u);
        }
    }
    __syncthreads();
    for (int b = tid; b < nbins; b += RK_BLOCK) {
        const unsigned int c = sh_hist[b];
        if (c) atomicAdd(&ghist[b], c);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int old = atomicAdd(&st[pass], 1u);
        sh_last = (old == (unsigned int)(slices - 1));
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();

    // Last block of the row: the digit at which the descending cumulative count reaches
    // `remaining`. Thread t owns descending positions [8t, 8t+8).
    int c[8];
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int pos = tid * 8 + j;
        c[j] = (pos < nbins) ? (int)__hip_atomic_load(&ghist[nbins - 1 - pos], __ATOMIC_RELAXED,
                                                       __HIP_MEMORY_SCOPE_AGENT)
                             : 0;
        s += c[j];
    }
    int incl = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up(incl, o);
        if (lane >= o) incl += t;
    }
    if (lane == 31) sh_wave[wave] = incl;
    __syncthreads();
    int base = 0;
    for (int w = 0; w < wave; ++w) base += sh_wave[w];
    incl += base;
    const int excl = incl - s;
    if (excl < remaining && remaining <= incl) {
        int cum = excl;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (cum + c[j] >= remaining) {
                const unsigned int digit = (unsigned int)(nbins - 1 - (tid * 8 + j));
                const unsigned int next_prefix = (pass == 0) ? digit
                                                 : (pass == 1) ? ((prefix << 11) | digit)
                                                               : ((prefix << 10) | digit);
                st[4] = next_prefix;
                st[5] = (unsigned int)(remaining - cum);
                if (pass == 2) st[6] = (unsigned int)c[j];
                break;
            }
            cum += c[j];
        }
    }
}

// Writes the selected token ids of each row to cand[row * n_out ..): every key above the
// threshold, then the ties (all of them when the threshold bin holds exactly the ties still
// wanted, else the lowest token ids among them, placed by the last block of the row).
extern "C" __launch_bounds__(RK_BLOCK)
__global__ void rank_head_select_collect(
    const float* __restrict__ logits, unsigned int* __restrict__ scratch,
    int* __restrict__ cand, int vocab, int n_out) {
    __shared__ int sh_last;
    __shared__ int sh_wave[RK_WAVES];

    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int slices = gridDim.x;
    const float* lrow = logits + (size_t)row * vocab;
    unsigned int* st = scratch + (size_t)row * RK_ROW_WORDS;
    int* out = cand + (size_t)row * n_out;

    const unsigned int thr = __hip_atomic_load(&st[4], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const int want = (int)__hip_atomic_load(&st[5], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const int ties = (int)__hip_atomic_load(&st[6], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const bool take_all_ties = (want == ties);

    const int chunk = (((vocab + slices - 1) / slices) + 3) & ~3;
    const int begin = blockIdx.x * chunk;
    const int end = min(vocab, begin + chunk);
    for (int i = begin + tid; i < end; i += RK_BLOCK) {
        const unsigned int key = rk_key(lrow[i]);
        if (key > thr || (take_all_ties && key == thr)) {
            const unsigned int pos = atomicAdd(&st[7], 1u);
            out[pos] = i;
        }
    }
    if (take_all_ties) return;

    // Some ties lose: the last block of the row places the lowest-id `want` of them after the
    // `n_out - want` strictly larger keys, in token order.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int old = atomicAdd(&st[3], 1u);
        sh_last = (old == (unsigned int)(slices - 1));
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();

    const int per = (vocab + RK_BLOCK - 1) / RK_BLOCK;
    const int lo = tid * per;
    const int hi = min(vocab, lo + per);
    int mine = 0;
    for (int i = lo; i < hi; ++i) mine += (rk_key(lrow[i]) == thr);
    int incl = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up(incl, o);
        if (lane >= o) incl += t;
    }
    if (lane == 31) sh_wave[wave] = incl;
    __syncthreads();
    int base = 0;
    for (int w = 0; w < wave; ++w) base += sh_wave[w];
    int before = base + incl - mine;
    const int first = n_out - want;
    for (int i = lo; i < hi && before < want; ++i) {
        if (rk_key(lrow[i]) == thr) {
            out[first + before] = i;
            ++before;
        }
    }
}

// Exact logit of every candidate: one wave per (row, candidate), the dense kernels' dot.
extern "C" __launch_bounds__(256)
__global__ void rank_head_rescore_mq6g256v2_k2048(
    const char* __restrict__ A,      // MQ6G256V2 head, 8 groups x 200 B per row
    const float* __restrict__ x,     // [rows x 2048], FWHT-rotated
    const int* __restrict__ cand,    // [rows x n_out]
    float* __restrict__ exact,       // [rows x n_out]
    int n_out) {
    const int row = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ci = blockIdx.x * 8 + wave;
    if (ci >= n_out) return;
    const int token = cand[(size_t)row * n_out + ci];
    const char* rp = A + (long long)token * (8 * 200);
    const float* xr = x + (size_t)row * 2048;
    const int boff = lane * 6;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const char* gp = rp + g * 200;
        const unsigned int hA = *(const unsigned int*)(gp);
        const unsigned int hB = *(const unsigned int*)(gp + 4);
        const unsigned int hs = (lane < 16) ? hA : hB;
        const float sc = __half2float(__ushort_as_half((unsigned short)(hs & 0xFFFFu)));
        const float zp = __half2float(__ushort_as_half((unsigned short)(hs >> 16)));
        const unsigned char* d = (const unsigned char*)(gp + 8 + boff);
        const unsigned char b0 = d[0], b1 = d[1], b2 = d[2], b3 = d[3], b4 = d[4], b5 = d[5];
        int q[8];
        q[0] = b0 & 63;
        q[1] = (b0 >> 6) | ((b1 & 0xF) << 2);
        q[2] = (b1 >> 4) | ((b2 & 3) << 4);
        q[3] = b2 >> 2;
        q[4] = b3 & 63;
        q[5] = (b3 >> 6) | ((b4 & 0xF) << 2);
        q[6] = (b4 >> 4) | ((b5 & 3) << 4);
        q[7] = b5 >> 2;
        float w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = __builtin_fmaf(sc, (float)q[i], zp);
        const int xb = g * 256 + lane * 8;
        const float4 xa = *(const float4*)(xr + xb);
        const float4 xc = *(const float4*)(xr + xb + 4);
        float dd = xa.y * w[1];
        dd = __builtin_fmaf(xa.x, w[0], dd);
        dd = __builtin_fmaf(xa.z, w[2], dd);
        dd = __builtin_fmaf(xa.w, w[3], dd);
        dd = __builtin_fmaf(xc.x, w[4], dd);
        dd = __builtin_fmaf(xc.y, w[5], dd);
        dd = __builtin_fmaf(xc.z, w[6], dd);
        dd = __builtin_fmaf(xc.w, w[7], dd);
        // Stream g % 4; groups g and g + 4 share one.
        if ((g & 3) == 0) a0 = a0 + dd;
        else if ((g & 3) == 1) a1 = a1 + dd;
        else if ((g & 3) == 2) a2 = a2 + dd;
        else a3 = a3 + dd;
    }
    float acc = (a0 + a1) + (a2 + a3);
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down(acc, offset);
    if (lane == 0) exact[(size_t)row * n_out + ci] = acc;
}

__device__ __forceinline__ bool rk_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

// Top-K of one row's exact candidates by (value desc, token asc). Same output contract as
// `topk_values_regrid_f32`: K sorted values and ids, or top_idx[b*K] = -1 when any of the
// leading K+1 values (padded with -inf) is not strictly larger than its successor.
#define RK_MERGE_BLOCK 256
#define RK_MERGE_ITEMS 16
#define RK_KP 17
extern "C" __launch_bounds__(RK_MERGE_BLOCK)
__global__ void rank_head_topk_merge_f32(
    const float* __restrict__ exact, const int* __restrict__ cand,
    int* __restrict__ top_idx, float* __restrict__ top_val, int n_cand, int K) {
    __shared__ float wave_v[RK_MERGE_BLOCK / 32];
    __shared__ int wave_i[RK_MERGE_BLOCK / 32];
    __shared__ float win_v;
    __shared__ int win_i;
    __shared__ float out_v[RK_KP];
    __shared__ int out_i[RK_KP];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const float* ev = exact + (size_t)b * n_cand;
    const int* ei = cand + (size_t)b * n_cand;

    float v[RK_MERGE_ITEMS];
    int id[RK_MERGE_ITEMS];
#pragma unroll
    for (int j = 0; j < RK_MERGE_ITEMS; ++j) {
        const int p = tid + j * RK_MERGE_BLOCK;
        float x = (p < n_cand) ? ev[p] : -INFINITY;
        if (!(x > -INFINITY)) x = -INFINITY;  // NaN and -inf are never admitted
        v[j] = x;
        id[j] = (p < n_cand) ? ei[p] : 0x7fffffff;
    }

    for (int r = 0; r < K + 1; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < RK_MERGE_ITEMS; ++j) {
            if (rk_better(v[j], id[j], bv, bi)) {
                bv = v[j];
                bi = id[j];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o);
            const int oi = __shfl_xor(bi, o);
            if (rk_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            wave_v[wave] = bv;
            wave_i[wave] = bi;
        }
        __syncthreads();
        if (wave == 0) {
            float fv = (lane < RK_MERGE_BLOCK / 32) ? wave_v[lane] : -INFINITY;
            int fi = (lane < RK_MERGE_BLOCK / 32) ? wave_i[lane] : 0x7fffffff;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(fv, o);
                const int oi = __shfl_xor(fi, o);
                if (rk_better(ov, oi, fv, fi)) {
                    fv = ov;
                    fi = oi;
                }
            }
            if (lane == 0) {
                win_v = fv;
                win_i = fi;
                out_v[r] = fv;
                out_i[r] = (fv > -INFINITY) ? fi : 0;
            }
        }
        __syncthreads();
        const float wv = win_v;
        const int wi = win_i;
        if (wv > -INFINITY) {
#pragma unroll
            for (int j = 0; j < RK_MERGE_ITEMS; ++j) {
                if (id[j] == wi && v[j] == wv) v[j] = -INFINITY;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        bool tie = false;
        for (int j = 0; j < K; ++j) {
            if (!(out_v[j] > out_v[j + 1])) tie = true;
        }
        if (tie) {
            top_idx[(size_t)b * K] = -1;
        } else {
            for (int j = 0; j < K; ++j) {
                top_idx[(size_t)b * K + j] = out_i[j];
                top_val[(size_t)b * K + j] = out_v[j];
            }
        }
    }
}

// Coalesced-LDS K-split WMMA overwrite-only MQ2G256V2 ranking projection for gfx1201
// (`width == 2048`, `1..=16` rows).
//
// Each 4-wave (128-thread) workgroup covers 16 consecutive vocabulary rows:
//   1. Fast path (`row0 + 16 <= vocab`): all 128 threads issue the full 9,216 B contiguous
//      weight slab as one unrolled burst of 5 coalesced `global_load_b128` (`uint4`) loads into
//      flat `sh_w[576]` LDS (zero div/mod).
//   2. Each of the 4 waves processes 2 of the 8 K256 groups (K-split S=4), unpacking 2-bit quants
//      via packed FP16 `0x64006400` bias + `v_pk_fma_f16`, converting F32 `X` inline to F16, and
//      accumulating with `v_wmma_f32_16x16x16_f16_w32_gfx12`.
//   3. The 4 waves fold their partials in the same LDS buffer and write coalesced 64-byte rows
//      directly to `Y` (eliminating `zero_f32`, F32->F16 pre-pass, and output RMW).
typedef _Float16 __attribute__((ext_vector_type(2))) rk_half2_t;
typedef _Float16 __attribute__((ext_vector_type(8))) rk_half8_t;
typedef float    __attribute__((ext_vector_type(8))) rk_float8_t;

__device__ __forceinline__ rk_half8_t rk_dq8_mq2(
    unsigned int pk16, rk_half2_t sc2, rk_half2_t zp2, rk_half2_t bias
) {
    const unsigned int u0 = (pk16 & 0x0003u) | ((pk16 & 0x000Cu) << 14) | 0x64006400u;
    const unsigned int u1 = ((pk16 >> 4) & 0x0003u) | ((pk16 & 0x00C0u) << 10) | 0x64006400u;
    const unsigned int u2 = ((pk16 >> 8) & 0x0003u) | ((pk16 & 0x0C00u) << 6) | 0x64006400u;
    const unsigned int u3 = ((pk16 >> 12) & 0x0003u) | ((pk16 & 0xC000u) << 2) | 0x64006400u;
    const rk_half2_t w0 = (__builtin_bit_cast(rk_half2_t, u0) + bias) * sc2 + zp2;
    const rk_half2_t w1 = (__builtin_bit_cast(rk_half2_t, u1) + bias) * sc2 + zp2;
    const rk_half2_t w2 = (__builtin_bit_cast(rk_half2_t, u2) + bias) * sc2 + zp2;
    const rk_half2_t w3 = (__builtin_bit_cast(rk_half2_t, u3) + bias) * sc2 + zp2;
    rk_half8_t out;
    out[0] = w0[0]; out[1] = w0[1];
    out[2] = w1[0]; out[3] = w1[1];
    out[4] = w2[0]; out[5] = w2[1];
    out[6] = w3[0]; out[7] = w3[1];
    return out;
}

extern "C" __launch_bounds__(256, 2)
__global__ void rank_head_project_mq2g256v2_k2048_wmma_gfx12(
    const char* __restrict__ A,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int vocab,
    int rows
) {
    // 16 rows x 36 uint4 = 9,216 B flat slab; 8 waves (256 threads) split K into 8 groups
    // (1 group per wave), preloading each wave's entire F16 X group into VGPRs (`bx[16]`)
    // and reusing it across 8 consecutive 16-row tiles (128 vocab rows per workgroup).
    __shared__ uint4 sh_w[16 * 36];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;     // 0..7 -> K256 group g = wave
    const int lane = tid & 31;
    const int m_lane = lane & 15;
    const int k_grp = lane >> 4;
    const int block_row0 = blockIdx.x * 128;
    if (block_row0 >= vocab) return;

    const int safe_batch = (m_lane < rows) ? m_lane : 0;
    const float* xg = X + (size_t)safe_batch * 2048u + wave * 256 + k_grp * 8;

    // Load and convert this wave's 256-element K-group of X ONCE into VGPRs.
    rk_half8_t bx[16];
#pragma unroll
    for (int kt = 0; kt < 16; ++kt) {
        const float* xp = xg + kt * 16;
        const float4 xa = *(const float4*)xp;
        const float4 xb = *(const float4*)(xp + 4);
        bx[kt] = (rk_half8_t){
            (_Float16)xa.x, (_Float16)xa.y, (_Float16)xa.z, (_Float16)xa.w,
            (_Float16)xb.x, (_Float16)xb.y, (_Float16)xb.z, (_Float16)xb.w
        };
    }

    const rk_half2_t bias = {(_Float16)(-1024.0f), (_Float16)(-1024.0f)};
    const int sh = k_grp * 16;
    const int g_off_u32 = wave * 18;
    const int total_out = rows * 16;

    // Software-pipelined weight prefetch: load tile 0 into registers up front, then overlap
    // tile t+1's global_load_b128 burst with tile t's WMMA + reduction + output write.
    uint4 v0, v1, v2;
    const bool full_block = (block_row0 + 128 <= vocab);
    if (full_block) {
        const uint4* src0 = (const uint4*)(A + (size_t)block_row0 * 576u);
        v0 = src0[tid];
        v1 = src0[tid + 256];
        if (tid < 64) v2 = src0[tid + 512];
    }

    for (int t = 0; t < 8; ++t) {
        const int row0 = block_row0 + t * 16;
        if (row0 >= vocab) break;
        const int n_rows = min(16, vocab - row0);

        if (full_block) {
            sh_w[tid] = v0;
            sh_w[tid + 256] = v1;
            if (tid < 64) sh_w[tid + 512] = v2;
        } else {
            const uint4* src = (const uint4*)(A + (size_t)row0 * 576u);
            const int total_u4 = n_rows * 36;
            for (int i = tid; i < total_u4; i += 256) sh_w[i] = src[i];
        }
        __syncthreads();

        // Prefetch tile t+1 from GDDR6 into registers while WMMA runs on tile t.
        if (full_block && t + 1 < 8) {
            const uint4* src_next = (const uint4*)(A + (size_t)(row0 + 16) * 576u);
            v0 = src_next[tid];
            v1 = src_next[tid + 256];
            if (tid < 64) v2 = src_next[tid + 512];
        }

        const int safe_m = (m_lane < n_rows) ? m_lane : (n_rows - 1);
        const unsigned int* gp = ((const unsigned int*)(&sh_w[safe_m * 36])) + g_off_u32;
        const unsigned int hA = gp[0];
        const unsigned int hB = gp[1];
        const _Float16 sc0 = __builtin_bit_cast(_Float16, (unsigned short)(hA & 0xFFFFu));
        const _Float16 zp0 = __builtin_bit_cast(_Float16, (unsigned short)(hA >> 16));
        const _Float16 sc1 = __builtin_bit_cast(_Float16, (unsigned short)(hB & 0xFFFFu));
        const _Float16 zp1 = __builtin_bit_cast(_Float16, (unsigned short)(hB >> 16));
        const rk_half2_t sc0_2 = {sc0, sc0}, zp0_2 = {zp0, zp0};
        const rk_half2_t sc1_2 = {sc1, sc1}, zp1_2 = {zp1, zp1};

        rk_float8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            const rk_half2_t sc2 = (kt < 8) ? sc0_2 : sc1_2;
            const rk_half2_t zp2 = (kt < 8) ? zp0_2 : zp1_2;
            const unsigned int q = gp[2 + kt];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                rk_dq8_mq2(q >> sh, sc2, zp2, bias), bx[kt], acc);
        }

        __syncthreads();
        float* red = (float*)sh_w;
        float* dst = red + (wave * 16 + m_lane) * 16 + 8 * k_grp;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = acc[j];
        __syncthreads();

        if (tid < total_out) {
            const int r = tid >> 4;
            const int m = tid & 15;
            if (m < n_rows) {
                const float s0 = red[(0 * 16 + r) * 16 + m] + red[(1 * 16 + r) * 16 + m];
                const float s1 = red[(2 * 16 + r) * 16 + m] + red[(3 * 16 + r) * 16 + m];
                const float s2 = red[(4 * 16 + r) * 16 + m] + red[(5 * 16 + r) * 16 + m];
                const float s3 = red[(6 * 16 + r) * 16 + m] + red[(7 * 16 + r) * 16 + m];
                Y[(size_t)r * vocab + row0 + m] = (s0 + s1) + (s2 + s3);
            }
        }
        __syncthreads();
    }
}
