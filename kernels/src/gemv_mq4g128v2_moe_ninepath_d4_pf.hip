// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// Prefetching twin of gemv_mq4g128v2_moe_ninepath_d4 (qt53 routed down + combine,
// routed k=8, decode T=1, down_k=512), BYTE-EXACT with it.
//
// Same arithmetic, same lane-reduction tree, same fold order; only the issue
// order differs. The incumbent resolves topk_indices -> expert_ptrs -> weight
// rows only AFTER the activation prologue (silu*up -> FWHT128, ~1000 VALU per
// wave), so the DRAM stream of the 4.5 MB of weights starts after the ALU
// phase and the two never overlap. This twin
//   1. resolves the expert id and weight pointer first,
//   0. issues the prologue inputs (gate / up / signs, L2 hits) FIRST: loads complete in
//      issue order, and this ordering alone drops the kernel from 101 to 66 VGPRs (occupancy
//      12 -> 14 waves/SIMD, so all 128 workgroups are resident at once instead of 120);
//   2. (optional, default PF=0) issues the loads of the first PF rows (4 scalar header words and 4
//      u16 nibble words per row per lane) before the prologue and keeps them
//      in registers, with a scheduler barrier so the compiler cannot sink
//      them back to their use,
//   3. runs the incumbent's prologue, row loop (rows PF.. streamed as in the
//      incumbent), lane reduction and fold unchanged.
//
// Macros (defaults are the shipped configuration):
//   HIPFIRE_MQ4G128V2_NINEPATH_KERNEL  exported symbol
//   HIPFIRE_MQ4G128V2_NINEPATH_BF16RT  BF16-recipe rounding (the AR route)
//   HIPFIRE_MQ4G128V2_NINEPATH_RPB     output rows per workgroup (grid = down_m / RPB)
//   HIPFIRE_MQ4G128V2_NINEPATH_PF      rows preloaded before the prologue (0..RPB)
//   NINEPATH_UNROLL  unroll of the streamed row loop
//   NINEPATH_GLOBAL  type the weight pointer global (1) or leave it flat (0)
//   NINEPATH_TOUCH   1: touch the wave's weight tile with one dword load per
//                    128 B line before the prologue (cache warm-up, no registers kept)
//   NINEPATH_DIAG_*  lab-only decompositions (NOT exact): skip the activation
//                    math / skip the weight loads
//   NINEPATH_WPE     amdgpu_waves_per_eu minimum (0 = off; caps VGPRs)
//   NINEPATH_MINB    __launch_bounds__ min workgroups per CU hint
// (Lab macros are compile-time defines from the screening example, not environment variables.)
//
// Launch contract is the incumbent's: block 256, no dynamic LDS, 76-byte ABI.

#ifndef HIPFIRE_MQ4G128V2_NINEPATH_KERNEL
#define HIPFIRE_MQ4G128V2_NINEPATH_KERNEL gemv_mq4g128v2_moe_ninepath_d4_pf
#endif
#ifndef HIPFIRE_MQ4G128V2_NINEPATH_RPB
#define HIPFIRE_MQ4G128V2_NINEPATH_RPB 16
#endif
#ifndef HIPFIRE_MQ4G128V2_NINEPATH_PF
#define HIPFIRE_MQ4G128V2_NINEPATH_PF 0
#endif
#ifndef NINEPATH_UNROLL
#define NINEPATH_UNROLL 4
#endif
#ifndef NINEPATH_GLOBAL
#define NINEPATH_GLOBAL 1
#endif
#ifndef NINEPATH_TOUCH
#define NINEPATH_TOUCH 0
#endif
#ifndef NINEPATH_DIAG_NOACT
#define NINEPATH_DIAG_NOACT 0
#endif
#ifndef NINEPATH_DIAG_NOLOAD
#define NINEPATH_DIAG_NOLOAD 0
#endif
#ifndef NINEPATH_WPE
#define NINEPATH_WPE 0
#endif
#ifndef NINEPATH_MINB
#define NINEPATH_MINB 4
#endif

#ifdef HIPFIRE_MQ4G128V2_NINEPATH_BF16RT
static __device__ __forceinline__ float mq4g128v2_np_bf16rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    const unsigned int lsb = (u >> 16) & 1u;
    return __uint_as_float((u + 0x7FFFu + lsb) & 0xFFFF0000u);
}
#define MQ4G128V2_NP_RT(x) mq4g128v2_np_bf16rt(x)
#else
#define MQ4G128V2_NP_RT(x) (x)
#endif

// The weight pointer comes from an integer table, so the compiler types it
// FLAT. Flat loads may alias the __shared__ lane_part the row loop stores to,
// so they cannot be hoisted past those stores and every row pays a full
// memory round trip (and waits on both vmcnt and lgkmcnt). The pointee is
// global memory by construction: type it as such.
#if NINEPATH_GLOBAL
typedef const char __attribute__((address_space(1))) mq4g128v2_np_char;
#else
typedef const char mq4g128v2_np_char;
#endif

static __device__ __forceinline__ mq4g128v2_np_char* mq4g128v2_np_uniform_ptr(const char* p) {
    const unsigned long long v = (unsigned long long)p;
    const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)v);
    const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(v >> 32));
    return (mq4g128v2_np_char*)(((unsigned long long)hi << 32) | lo);
}

// One row of one expert against the register-resident rotated activation:
// the incumbent's per-group chain, verbatim.
static __device__ __forceinline__ float mq4g128v2_np_row_dot(
    const unsigned int (&hdr)[4], const unsigned int (&pk)[4], const float (&xs)[4][4]
) {
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        const float scale = __half2float(__ushort_as_half((unsigned short)(hdr[g] & 0xFFFFu)));
        const float zero = __half2float(__ushort_as_half((unsigned short)(hdr[g] >> 16)));
        const unsigned int p = pk[g];
        const float d0f = __fmaf_rn(scale, (float)(p & 0xFu), zero);
        const float d1f = __fmaf_rn(scale, (float)((p >> 4) & 0xFu), zero);
        const float d2f = __fmaf_rn(scale, (float)((p >> 8) & 0xFu), zero);
        const float d3f = __fmaf_rn(scale, (float)((p >> 12) & 0xFu), zero);
        float s = __fmul_rn(d1f, xs[g][1]);
        s = __fmaf_rn(d0f, xs[g][0], s);
        s = __fmaf_rn(d2f, xs[g][2], s);
        s = __fmaf_rn(d3f, xs[g][3], s);
        acc += s;
    }
    return acc;
}

#if NINEPATH_WPE > 0
__launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(NINEPATH_WPE)))
#else
__launch_bounds__(256, NINEPATH_MINB)
#endif
extern "C" __global__ void HIPFIRE_MQ4G128V2_NINEPATH_KERNEL(
    const unsigned long long* __restrict__ expert_ptrs, // [n_exp] device pointers
    const int* __restrict__ topk_indices,                // [8]
    const float* __restrict__ topk_weights,              // [8]
    const float* __restrict__ gate,                      // [8 x 512] gate rows
    const float* __restrict__ up,                        // [8 x 512] up rows
    const float* __restrict__ signs1,                    // [128] qt53 sign1 (seed 43)
    const float* __restrict__ signs2,                    // [128] qt53 sign2 (seed 1043)
    float* __restrict__ out,                             // [down_m] accumulated
    int down_m, int down_k, int n_experts
) {
    constexpr int RPB = HIPFIRE_MQ4G128V2_NINEPATH_RPB;
    constexpr int PF = HIPFIRE_MQ4G128V2_NINEPATH_PF;
    constexpr int ROW_BYTES = 4 * 68;
    static_assert(PF >= 0 && PF <= RPB, "PF must be within the rows of a workgroup");
    __shared__ float lane_part[8 * RPB * 33];
    __shared__ float part[8][RPB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..7 = krank
    const int d0 = lane * 4;

    // ---- prologue inputs first: they are L2 hits and complete in issue order, so they
    // must be issued before any DRAM-latency load (touch / weight rows) of this wave ----
    const float4 s1v = *reinterpret_cast<const float4*>(signs1 + d0);
    const float4 s2v = *reinterpret_cast<const float4*>(signs2 + d0);
    float4 gate_v[4], up_v[4];
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        const int base = warp * 512 + g * 128 + d0;
        gate_v[g] = *reinterpret_cast<const float4*>(gate + base);
        up_v[g] = *reinterpret_cast<const float4*>(up + base);
    }

    // ---- 0. route: expert id -> weight pointer, then the first PF rows ----
    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[warp]);
    const bool expert_valid = (unsigned)expert_id < (unsigned)n_experts;
    mq4g128v2_np_char* __restrict__ A = expert_valid
        ? mq4g128v2_np_uniform_ptr(reinterpret_cast<const char*>(expert_ptrs[expert_id]))
        : nullptr;
    const int r0 = blockIdx.x * RPB;

    unsigned int hdr_pre[PF > 0 ? PF : 1][4];
    unsigned int pk_pre[PF > 0 ? PF : 1][4];
    if (PF > 0 && expert_valid) {
        #pragma unroll
        for (int r = 0; r < PF; r++) {
            mq4g128v2_np_char* row_ptr = A + (long long)(r0 + r) * ROW_BYTES;
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                mq4g128v2_np_char* gp = row_ptr + g * 68;
                hdr_pre[r][g] = *reinterpret_cast<const unsigned int*>(gp);
                pk_pre[r][g] = *reinterpret_cast<const unsigned short*>(gp + 4 + lane * 2);
            }
        }
    }
#if NINEPATH_TOUCH
    // Pull the wave's weight tile (RPB rows of its expert, contiguous) towards the
    // caches with one dword load per 128 B line, 32 lines per load instruction, so the
    // DRAM stream overlaps the activation prologue; the real row loads then hit cache.
    // No branch and no use until the row loop is done (asm sink below), so the wave
    // does not wait for these loads; lanes past the last line re-touch it.
    constexpr long long TB_LEN = (long long)RPB * ROW_BYTES;
    constexpr int TOUCH_LOADS = (int)((TB_LEN / 128 + 2 + 31) / 32);
    unsigned int touch_sink[TOUCH_LOADS];
    {
        // Branch-free (a conditional load makes the compiler drain vmcnt to 0 at the join):
        // an invalid expert touches the first bytes of `gate` instead.
        mq4g128v2_np_char* const tp = expert_valid
            ? A
            : (mq4g128v2_np_char*)(const char*)gate;
        const long long tb = (long long)r0 * ROW_BYTES;
        const long long te = tb + TB_LEN - 4;
        const long long first_line = tb >> 7;
        const int nl = (int)((te >> 7) - first_line + 1);
        #pragma unroll
        for (int j = 0; j < TOUCH_LOADS; j++) {
            int i = lane + 32 * j;
            i = i < nl ? i : nl - 1;
            long long off = (first_line + i) << 7;
            off = off < tb ? tb : (off > te ? te : off);
            off = expert_valid ? off : 0;
            touch_sink[j] = *reinterpret_cast<const unsigned int*>(tp + off);
        }
    }
#endif
    if (PF > 0 || NINEPATH_TOUCH) __builtin_amdgcn_sched_barrier(0);

    // ---- 1. activation: silu(gate)*up -> FWHT128 (qt53), in registers ----
    float xs[4][4];
    {
        const float sg1[4] = {s1v.x, s1v.y, s1v.z, s1v.w};
        const float sg2[4] = {s2v.x, s2v.y, s2v.z, s2v.w};
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const float4 gv = gate_v[g];
            const float4 uv = up_v[g];
            const float gg[4] = {gv.x, gv.y, gv.z, gv.w};
            const float uu[4] = {uv.x, uv.y, uv.z, uv.w};
#if NINEPATH_DIAG_NOACT
            // DIAGNOSTIC ONLY (not exact): skip the activation math, keep the loads.
            xs[g][0] = gg[0] * uu[0]; xs[g][1] = gg[1] * uu[1]; xs[g][2] = gg[2] * uu[2]; xs[g][3] = gg[3] * uu[3];
            continue;
#endif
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
            xs[g][0] = MQ4G128V2_NP_RT(__fmul_rn(__fmul_rn(v0, scale), sg2[0]));
            xs[g][1] = MQ4G128V2_NP_RT(__fmul_rn(__fmul_rn(v1, scale), sg2[1]));
            xs[g][2] = MQ4G128V2_NP_RT(__fmul_rn(__fmul_rn(v2, scale), sg2[2]));
            xs[g][3] = MQ4G128V2_NP_RT(__fmul_rn(__fmul_rn(v3, scale), sg2[3]));
        }
    }

    // ---- 2. down: RPB rows of this warp's expert ----
    float* __restrict__ lp = lane_part + (warp * RPB) * 33;

    #pragma unroll
    for (int r = 0; r < PF; r++) {
        float acc = 0.0f;
        if (expert_valid) acc = mq4g128v2_np_row_dot(hdr_pre[r], pk_pre[r], xs);
        lp[r * 33 + lane] = acc;
    }
    #pragma unroll NINEPATH_UNROLL
    for (int r = PF; r < RPB; r++) {
        float acc = 0.0f;
        if (expert_valid) {
            mq4g128v2_np_char* row_ptr = A + (long long)(r0 + r) * ROW_BYTES;
            unsigned int hdr[4], pk[4];
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                mq4g128v2_np_char* gp = row_ptr + g * 68;
#if NINEPATH_DIAG_NOLOAD
                // DIAGNOSTIC ONLY (not exact): no weight traffic, same ALU.
                hdr[g] = 0x2c002c00u + (unsigned)(r * 4 + g);
                pk[g] = ((unsigned)lane * 2654435761u + (unsigned)(r * 4 + g) * 40503u) & 0xFFFFu;
                (void)gp;
#else
                hdr[g] = *reinterpret_cast<const unsigned int*>(gp);
                pk[g] = *reinterpret_cast<const unsigned short*>(gp + 4 + lane * 2);
#endif
            }
            acc = mq4g128v2_np_row_dot(hdr, pk, xs);
        }
        lp[r * 33 + lane] = acc;
    }
#if NINEPATH_TOUCH
    #pragma unroll
    for (int j = 0; j < TOUCH_LOADS; j++) asm volatile("" :: "v"(touch_sink[j]));
#endif
    __syncthreads();

    // ---- 3. per-(warp,row) lane reduction, shfl_down tree order ----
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
        (&part[0][0])[t] = MQ4G128V2_NP_RT(s4a + s4b);
    }
    __syncthreads();

    // ---- 4. deterministic weighted fold: ascending slot, single owner ----
    if (tid < RPB) {
        float a = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++)
            a = __fmaf_rn(topk_weights[w], part[w][tid], a);
        out[r0 + tid] += a;
    }
}
