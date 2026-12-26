// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Single-row MoE GEMV & fused ninepath down kernels for DESIGN F1 drop-zero planar MQ4
// (`MQ4G256V2P` qt=137 gate/up + `MQ4G128V2P` qt=138 down) on gfx1201.
//
// Planar layout ([M, K]):
//   [codes plane: M * (K / 2) bytes][scales plane: M * (K / 128) LE f16]
//   zp = -8.0f * sc (exact in f32 because f16(-8*sc) shifts only the exponent).
//
// Bit-identical arithmetic to the shipped qt44/qt53 kernels, with 128B/64B-aligned
// coalesced nibble loads and compact scalar scale reads.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

static __device__ __forceinline__ float mq4p_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

static __device__ __forceinline__ const char* mq4p_uniform_ptr(const char* p) {
    const unsigned long long v = (unsigned long long)p;
    const unsigned int lo = __builtin_amdgcn_readfirstlane((unsigned int)v);
    const unsigned int hi = __builtin_amdgcn_readfirstlane((unsigned int)(v >> 32));
    return (const char*)(((unsigned long long)hi << 32) | lo);
}

static __device__ __forceinline__ float mq4p_scale_u32(unsigned int h, int shift) {
    return __half2float(__ushort_as_half((unsigned short)((h >> shift) & 0xFFFFu)));
}

template <int UP>
static __device__ __forceinline__ float mq4p_gate_up_chain8(
    float sc, unsigned int pk,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) {
    const float zp = -8.0f * sc;
    const float w0 = __fmaf_rn(sc, (float)(pk & 0xFu), zp);
    const float w1 = __fmaf_rn(sc, (float)((pk >> 4) & 0xFu), zp);
    const float w2 = __fmaf_rn(sc, (float)((pk >> 8) & 0xFu), zp);
    const float w3 = __fmaf_rn(sc, (float)((pk >> 12) & 0xFu), zp);
    const float w4 = __fmaf_rn(sc, (float)((pk >> 16) & 0xFu), zp);
    const float w5 = __fmaf_rn(sc, (float)((pk >> 20) & 0xFu), zp);
    const float w6 = __fmaf_rn(sc, (float)((pk >> 24) & 0xFu), zp);
    const float w7 = __fmaf_rn(sc, (float)((pk >> 28) & 0xFu), zp);
    float e;
    if (UP) {
        e = __fmul_rn(w1, x1);
        e = __fmaf_rn(w0, x0, e);
    } else {
        e = __fmul_rn(w0, x0);
        e = __fmaf_rn(w1, x1, e);
    }
    e = __fmaf_rn(w2, x2, e);
    e = __fmaf_rn(w3, x3, e);
    e = __fmaf_rn(w4, x4, e);
    e = __fmaf_rn(w5, x5, e);
    e = __fmaf_rn(w6, x6, e);
    e = __fmaf_rn(w7, x7, e);
    return e;
}

template <bool BF16RT>
static __device__ __forceinline__ void mq4p_gate_up_k8_indexed_impl(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    const int mi = M >> 1;
    const int row = blockIdx.x;
    const int krank = blockIdx.y;
    const int tid = threadIdx.x;
    if (row >= mi) return;

    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[krank]);
    if ((unsigned)expert_id >= (unsigned)n_experts) {
        if (tid == 0) {
            y_gate[krank * mi + row] = 0.0f;
            y_up[krank * mi + row] = 0.0f;
        }
        return;
    }
    const char* __restrict__ A =
        mq4p_uniform_ptr(reinterpret_cast<const char*>(expert_ptrs[expert_id]));

    const int groups_per_row = K / 256;
    const size_t row_code_bytes = (size_t)(K >> 1);
    const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
    const size_t row_scale_bytes = (size_t)groups_per_row * 4u;

    const char* __restrict__ gate_codes = A + (size_t)row * row_code_bytes;
    const char* __restrict__ up_codes = A + (size_t)(row + mi) * row_code_bytes;
    const char* __restrict__ gate_scales = A + codes_plane_bytes + (size_t)row * row_scale_bytes;
    const char* __restrict__ up_scales = A + codes_plane_bytes + (size_t)(row + mi) * row_scale_bytes;

    const int boff = tid * 4;
    const int shift = (tid < 16) ? 0 : 16;

    float gacc0 = 0.0f, gacc1 = 0.0f, gacc2 = 0.0f, gacc3 = 0.0f;
    float uacc0 = 0.0f, uacc1 = 0.0f, uacc2 = 0.0f, uacc3 = 0.0f;
    const int quads = groups_per_row >> 2;
    const int tail = groups_per_row & 3;

    #define LOAD_X8_INTO(b, pfx) \
        const float4 pfx##v0 = *reinterpret_cast<const float4*>(x + (b)); \
        const float4 pfx##v1 = *reinterpret_cast<const float4*>(x + (b) + 4); \
        const float pfx##0 = pfx##v0.x, pfx##1 = pfx##v0.y, pfx##2 = pfx##v0.z, pfx##3 = pfx##v0.w; \
        const float pfx##4 = pfx##v1.x, pfx##5 = pfx##v1.y, pfx##6 = pfx##v1.z, pfx##7 = pfx##v1.w

    for (int q = 0; q < quads; q++) {
        const int g = q << 2;
        const int base0 = g * 256 + tid * 8;

        const uint4 gh = *reinterpret_cast<const uint4*>(gate_scales + (size_t)g * 4u);
        const uint4 uh = *reinterpret_cast<const uint4*>(up_scales + (size_t)g * 4u);

        const unsigned int gpk0 = *reinterpret_cast<const unsigned int*>(gate_codes + (g + 0) * 128 + boff);
        const unsigned int upk0 = *reinterpret_cast<const unsigned int*>(up_codes   + (g + 0) * 128 + boff);
        const unsigned int gpk1 = *reinterpret_cast<const unsigned int*>(gate_codes + (g + 1) * 128 + boff);
        const unsigned int upk1 = *reinterpret_cast<const unsigned int*>(up_codes   + (g + 1) * 128 + boff);
        const unsigned int gpk2 = *reinterpret_cast<const unsigned int*>(gate_codes + (g + 2) * 128 + boff);
        const unsigned int upk2 = *reinterpret_cast<const unsigned int*>(up_codes   + (g + 2) * 128 + boff);
        const unsigned int gpk3 = *reinterpret_cast<const unsigned int*>(gate_codes + (g + 3) * 128 + boff);
        const unsigned int upk3 = *reinterpret_cast<const unsigned int*>(up_codes   + (g + 3) * 128 + boff);

        LOAD_X8_INTO(base0,       xa);
        LOAD_X8_INTO(base0 + 256, xb);
        LOAD_X8_INTO(base0 + 512, xc);
        LOAD_X8_INTO(base0 + 768, xd);

        gacc0 += mq4p_gate_up_chain8<0>(mq4p_scale_u32(gh.x, shift), gpk0, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7);
        uacc0 += mq4p_gate_up_chain8<1>(mq4p_scale_u32(uh.x, shift), upk0, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7);
        gacc1 += mq4p_gate_up_chain8<0>(mq4p_scale_u32(gh.y, shift), gpk1, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7);
        uacc1 += mq4p_gate_up_chain8<1>(mq4p_scale_u32(uh.y, shift), upk1, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7);
        gacc2 += mq4p_gate_up_chain8<0>(mq4p_scale_u32(gh.z, shift), gpk2, xc0, xc1, xc2, xc3, xc4, xc5, xc6, xc7);
        uacc2 += mq4p_gate_up_chain8<1>(mq4p_scale_u32(uh.z, shift), upk2, xc0, xc1, xc2, xc3, xc4, xc5, xc6, xc7);
        gacc3 += mq4p_gate_up_chain8<0>(mq4p_scale_u32(gh.w, shift), gpk3, xd0, xd1, xd2, xd3, xd4, xd5, xd6, xd7);
        uacc3 += mq4p_gate_up_chain8<1>(mq4p_scale_u32(uh.w, shift), upk3, xd0, xd1, xd2, xd3, xd4, xd5, xd6, xd7);
    }

    for (int t = 0; t < tail; t++) {
        const int g = (quads << 2) + t;
        const int base = g * 256 + tid * 8;
        LOAD_X8_INTO(base, xt);
        const unsigned int gh = *reinterpret_cast<const unsigned int*>(gate_scales + (size_t)g * 4u);
        const unsigned int uh = *reinterpret_cast<const unsigned int*>(up_scales + (size_t)g * 4u);
        const unsigned int gpk = *reinterpret_cast<const unsigned int*>(gate_codes + g * 128 + boff);
        const unsigned int upk = *reinterpret_cast<const unsigned int*>(up_codes + g * 128 + boff);
        const float gv = mq4p_gate_up_chain8<0>(mq4p_scale_u32(gh, shift), gpk, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7);
        const float uv = mq4p_gate_up_chain8<1>(mq4p_scale_u32(uh, shift), upk, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7);
        if (t == 0) { gacc0 += gv; uacc0 += uv; }
        else if (t == 1) { gacc1 += gv; uacc1 += uv; }
        else { gacc2 += gv; uacc2 += uv; }
    }
    #undef LOAD_X8_INTO

    float gacc = (gacc0 + gacc1) + (gacc2 + gacc3);
    float uacc = (uacc0 + uacc1) + (uacc2 + uacc3);
    for (int offset = 16; offset > 0; offset >>= 1)
        gacc += __shfl_down(gacc, offset);
    for (int offset = 16; offset > 0; offset >>= 1)
        uacc += __shfl_down(uacc, offset);

    if (tid == 0) {
        y_gate[krank * mi + row] = BF16RT ? mq4p_bf16_rt(gacc) : gacc;
        y_up[krank * mi + row] = BF16RT ? mq4p_bf16_rt(uacc) : uacc;
    }
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_mq4g256v2p_moe_gate_up_k8_indexed_k2048_nolds_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    mq4p_gate_up_k8_indexed_impl<false>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_mq4g256v2p_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    mq4p_gate_up_k8_indexed_impl<true>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

// ── Nine-path fused MoE activation + down + combine for MQ4G128V2P (qt=138, down_k=512, k=8) ────

template <bool BF16RT>
static __device__ __forceinline__ void mq4p_ninepath_d4_impl(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    float* __restrict__ out,
    int down_m, int down_k, int n_experts
) {
    (void)down_k;
    constexpr int RPB = 16;
    __shared__ float lane_part[8 * RPB * 33];
    __shared__ float part[8][RPB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int d0 = lane * 4;

    float xs[4][4];
    {
        const float4 s1v = *reinterpret_cast<const float4*>(signs1 + d0);
        const float4 s2v = *reinterpret_cast<const float4*>(signs2 + d0);
        const float sg1[4] = {s1v.x, s1v.y, s1v.z, s1v.w};
        const float sg2[4] = {s2v.x, s2v.y, s2v.z, s2v.w};
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const int base = warp * 512 + g * 128 + d0;
            const float4 gv = *reinterpret_cast<const float4*>(gate + base);
            const float4 uv = *reinterpret_cast<const float4*>(up + base);
            const float gg[4] = {gv.x, gv.y, gv.z, gv.w};
            const float uu[4] = {uv.x, uv.y, uv.z, uv.w};
            float a[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const float v = gg[i];
                a[i] = __fmul_rn(v / (1.0f + expf(-v)), uu[i]);
            }
            const float p1 = __fmul_rn(a[1], sg1[1]);
            float v0 = __fmaf_rn(a[0], sg1[0], p1);
            float v1 = __fmaf_rn(a[0], sg1[0], -p1);
            const float p3 = __fmul_rn(a[3], sg1[3]);
            float v2 = __fmaf_rn(a[2], sg1[2], p3);
            float v3 = __fmaf_rn(a[2], sg1[2], -p3);
            float t;
            t = v0; v0 = v0 + v2; v2 = t - v2;
            t = v1; v1 = v1 + v3; v3 = t - v3;
#define HBFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) (v) = _p - (v); else (v) = (v) + _p; \
    } while (0)
#define HBFLY4(pat, str) \
    HBFLY(v0, pat, str); HBFLY(v1, pat, str); HBFLY(v2, pat, str); HBFLY(v3, pat, str)
            HBFLY4(0x041F, 1);
            HBFLY4(0x081F, 2);
            HBFLY4(0x101F, 4);
            HBFLY4(0x201F, 8);
            HBFLY4(0x401F, 16);
#undef HBFLY4
#undef HBFLY
            const float scale = 0.0883883476f;
            float r0 = __fmul_rn(__fmul_rn(v0, scale), sg2[0]);
            float r1 = __fmul_rn(__fmul_rn(v1, scale), sg2[1]);
            float r2 = __fmul_rn(__fmul_rn(v2, scale), sg2[2]);
            float r3 = __fmul_rn(__fmul_rn(v3, scale), sg2[3]);
            xs[g][0] = BF16RT ? mq4p_bf16_rt(r0) : r0;
            xs[g][1] = BF16RT ? mq4p_bf16_rt(r1) : r1;
            xs[g][2] = BF16RT ? mq4p_bf16_rt(r2) : r2;
            xs[g][3] = BF16RT ? mq4p_bf16_rt(r3) : r3;
        }
    }

    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[warp]);
    const bool expert_valid = (unsigned)expert_id < (unsigned)n_experts;
    const char* __restrict__ A = expert_valid
        ? mq4p_uniform_ptr(reinterpret_cast<const char*>(expert_ptrs[expert_id]))
        : nullptr;
    const size_t codes_plane_bytes = (size_t)down_m * 256u;
    const int r0 = blockIdx.x * RPB;
    float* __restrict__ lp = lane_part + (warp * RPB) * 33;

    #pragma unroll 4
    for (int r = 0; r < RPB; r++) {
        float acc = 0.0f;
        if (expert_valid) {
            const int row = r0 + r;
            const char* codes_row = A + (size_t)row * 256u;
            // All 4 f16 scales of this row sit contiguously in 8 bytes.
            const uint2 sc_pair = *reinterpret_cast<const uint2*>(A + codes_plane_bytes + (size_t)row * 8u);
            const float sc[4] = {
                __half2float(__ushort_as_half((unsigned short)(sc_pair.x & 0xFFFFu))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.x >> 16))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.y & 0xFFFFu))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.y >> 16))),
            };
            const unsigned int pk0 = *reinterpret_cast<const unsigned short*>(codes_row + 0   + lane * 2);
            const unsigned int pk1 = *reinterpret_cast<const unsigned short*>(codes_row + 64  + lane * 2);
            const unsigned int pk2 = *reinterpret_cast<const unsigned short*>(codes_row + 128 + lane * 2);
            const unsigned int pk3 = *reinterpret_cast<const unsigned short*>(codes_row + 192 + lane * 2);
            const unsigned int pks[4] = {pk0, pk1, pk2, pk3};
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                const float scale = sc[g];
                const float zero = -8.0f * scale;
                const unsigned int pk = pks[g];
                const float d0f = __fmaf_rn(scale, (float)(pk & 0xFu), zero);
                const float d1f = __fmaf_rn(scale, (float)((pk >> 4) & 0xFu), zero);
                const float d2f = __fmaf_rn(scale, (float)((pk >> 8) & 0xFu), zero);
                const float d3f = __fmaf_rn(scale, (float)((pk >> 12) & 0xFu), zero);
                float s = __fmul_rn(d1f, xs[g][1]);
                s = __fmaf_rn(d0f, xs[g][0], s);
                s = __fmaf_rn(d2f, xs[g][2], s);
                s = __fmaf_rn(d3f, xs[g][3], s);
                acc += s;
            }
        }
        lp[r * 33 + lane] = acc;
    }
    __syncthreads();

    for (int t = tid; t < 8 * RPB; t += 256) {
        const float* __restrict__ a = lane_part + t * 33;
        float s1[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) s1[i] = a[i] + a[i + 16];
        float s2[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) s2[i] = s1[i] + s1[i + 8];
        float s3[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) s3[i] = s2[i] + s2[i + 4];
        const float s4a = s3[0] + s3[2];
        const float s4b = s3[1] + s3[3];
        const float sum = s4a + s4b;
        (&part[0][0])[t] = BF16RT ? mq4p_bf16_rt(sum) : sum;
    }
    __syncthreads();

    if (tid < RPB) {
        float a = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++)
            a = __fmaf_rn(topk_weights[w], part[w][tid], a);
        out[r0 + tid] += a;
    }
}

__launch_bounds__(256, 4)
extern "C" __global__ void gemv_mq4g128v2p_moe_ninepath_d4_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    float* __restrict__ out,
    int down_m, int down_k, int n_experts
) {
    mq4p_ninepath_d4_impl<false>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts);
}

__launch_bounds__(256, 4)
extern "C" __global__ void gemv_mq4g128v2p_moe_ninepath_d4_bf16rt_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    float* __restrict__ out,
    int down_m, int down_k, int n_experts
) {
    mq4p_ninepath_d4_impl<true>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts);
}
