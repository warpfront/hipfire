// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.
//
// Lane-addressed recurrent scan and rollback (HIPF-942 K2): the generic gated
// delta rule with per-key-channel decay (`gated_delta_net_vector_serial.hip`)
// and the depthwise causal short conv (`causal_conv_depthwise_rows.hip`) over
// the rows of several lanes and several layers in ONE launch each.
//
// A lane is one request. Its recurrent state is a slab: every layer's state
// and conv histories sit at the same byte offsets in the slab of every lane.
// Lane `i` owns the rows [row0[i], row0[i] + rows[i]) of the shared row
// planes, reads its state from slab `src[i]` and writes it to slab `dst[i]`:
//   * scan (lane epoch forward, tape armed or not): src == dst, in place;
//   * rollback of a partial accept: src = the pre-verify snapshot slab,
//     dst = the live slab, rows = keep, the row planes are the verify's tape.
//     A null output skips the outputs; the rollback writes only state.
// The tables ride in the kernarg segment BY VALUE (no device table, no
// upload; graph capture and recording see every pointer).
//
// Byte-exactness vs one launch of the serial kernel / the conv kernel per
// lane (and per layer): the per-row arithmetic below is the original's
// VERBATIM (same expressions, same order, same reductions). Only the
// pointers and the row count come from the tables. Lanes and layers touch
// disjoint rows and disjoint state, so running them in one grid changes no
// byte. A rollback that reads the snapshot slab and writes the live slab
// equals a restore copy followed by the in-place scan.

#include <hip/hip_runtime.h>

#define REC_LANES_MAX 16
#define GDV_LAYERS_MAX 24
#define CCD_ENTRIES_MAX 64

#define GDV_D 128
#define GDV_TV 8
#define GDV_LANES 32
#define GDV_KPL (GDV_D / GDV_LANES)  // key columns per lane = 4
#define CCD_KMAX 8

struct RecLanes {
    unsigned long long src[REC_LANES_MAX];  // slab the lane's state is read from
    unsigned long long dst[REC_LANES_MAX];  // slab the lane's state is written to
    int row0[REC_LANES_MAX];                // first row of the lane in the row planes
    int rows[REC_LANES_MAX];                // rows of the lane (keep for a rollback)
};

struct GdvLayers {
    unsigned long long q[GDV_LAYERS_MAX];      // [rows, Hqk, K] at row 0
    unsigned long long k[GDV_LAYERS_MAX];      // [rows, Hqk, K]
    unsigned long long v[GDV_LAYERS_MAX];      // [rows, H, V]
    unsigned long long decay[GDV_LAYERS_MAX];  // log decay, [rows, H, K] or [rows, H]
    unsigned long long beta[GDV_LAYERS_MAX];   // [rows, H]
    unsigned long long out[GDV_LAYERS_MAX];    // [rows, H, V]; 0 = no output
    unsigned long long state[GDV_LAYERS_MAX];  // byte offset of the [H, V, K] state in a slab
};

struct CcdEntries {
    unsigned long long in[CCD_ENTRIES_MAX];      // raw input rows [rows, C] at row 0
    unsigned long long out[CCD_ENTRIES_MAX];     // [rows, C]; 0 = history only
    unsigned long long weight[CCD_ENTRIES_MAX];  // [C, K]; unused without output
    unsigned long long hist[CCD_ENTRIES_MAX];    // byte offset of the [K-1, C] history in a slab
};

// BF16 round to nearest even (NaN passes through): the helper of both
// original kernels, renamed so this file builds next to them in one unit.
static __device__ __forceinline__ float rec_bf16_rn(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;  // NaN passes through
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

static __device__ __forceinline__ float rec_wave_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor(x, o, GDV_LANES);
    return x;
}

// The body of `gated_delta_net_vector_serial_f32` for one (head, value tile)
// of one lane and one layer: `S_src` / `S_dst` are the tile's first state row.
static __device__ __forceinline__ void gdv_scan_tile(
    const float* __restrict__ query, const float* __restrict__ key,
    const float* __restrict__ value, const float* __restrict__ log_decay,
    const float* __restrict__ beta, float* __restrict__ output,
    const float* S_src, float* S_dst, int n, int h, int hq, int vtile,
    int decay_per_key, int round_out_bf16, int q_row_stride, int k_row_stride,
    int v_row_stride, int decay_row_stride, int beta_row_stride, int out_row_stride,
    int state_row_stride) {
    const int lane = threadIdx.x;

    float S[GDV_TV][GDV_KPL];
#pragma unroll
    for (int r = 0; r < GDV_TV; r++) {
#pragma unroll
        for (int i = 0; i < GDV_KPL; i++)
            S[r][i] = S_src[(long long)r * state_row_stride + lane + GDV_LANES * i];
    }

    float kc[GDV_KPL], qc[GDV_KPL], dc[GDV_KPL], vc[GDV_TV];
    float bc = 0.0f;
    if (n > 0) {
        const float* kp = key + hq * GDV_D;
        const float* qp = query + hq * GDV_D;
#pragma unroll
        for (int i = 0; i < GDV_KPL; i++) {
            kc[i] = kp[lane + GDV_LANES * i];
            qc[i] = qp[lane + GDV_LANES * i];
        }
        if (decay_per_key) {
            const float* dp = log_decay + (long long)h * GDV_D;
#pragma unroll
            for (int i = 0; i < GDV_KPL; i++) dc[i] = expf(dp[lane + GDV_LANES * i]);
        } else {
            float d = expf(log_decay[h]);
#pragma unroll
            for (int i = 0; i < GDV_KPL; i++) dc[i] = d;
        }
        const float* vp = value + h * GDV_D + vtile;
#pragma unroll
        for (int r = 0; r < GDV_TV; r++) vc[r] = vp[r];
        bc = beta[h];
    }

    for (int t = 0; t < n; t++) {
        float kn[GDV_KPL], qn[GDV_KPL], dn[GDV_KPL], vn[GDV_TV];
        float bn = 0.0f;
        const bool has_next = (t + 1) < n;
        if (has_next) {
            const int t1 = t + 1;
            const float* kp = key + (long long)t1 * k_row_stride + hq * GDV_D;
            const float* qp = query + (long long)t1 * q_row_stride + hq * GDV_D;
#pragma unroll
            for (int i = 0; i < GDV_KPL; i++) {
                kn[i] = kp[lane + GDV_LANES * i];
                qn[i] = qp[lane + GDV_LANES * i];
            }
            if (decay_per_key) {
                const float* dp = log_decay + (long long)t1 * decay_row_stride + (long long)h * GDV_D;
#pragma unroll
                for (int i = 0; i < GDV_KPL; i++) dn[i] = expf(dp[lane + GDV_LANES * i]);
            } else {
                float d = expf(log_decay[(long long)t1 * decay_row_stride + h]);
#pragma unroll
                for (int i = 0; i < GDV_KPL; i++) dn[i] = d;
            }
            const float* vp = value + (long long)t1 * v_row_stride + h * GDV_D + vtile;
#pragma unroll
            for (int r = 0; r < GDV_TV; r++) vn[r] = vp[r];
            bn = beta[(long long)t1 * beta_row_stride + h];
        }

#pragma unroll
        for (int r = 0; r < GDV_TV; r++) {
            float s0 = S[r][0] * dc[0];
            float s1 = S[r][1] * dc[1];
            float s2 = S[r][2] * dc[2];
            float s3 = S[r][3] * dc[3];
            float pred = rec_wave_sum(s0 * kc[0] + s1 * kc[1] + s2 * kc[2] + s3 * kc[3]);
            float err = vc[r] - pred;
            s0 = s0 + bc * (err * kc[0]);
            s1 = s1 + bc * (err * kc[1]);
            s2 = s2 + bc * (err * kc[2]);
            s3 = s3 + bc * (err * kc[3]);
            S[r][0] = s0; S[r][1] = s1; S[r][2] = s2; S[r][3] = s3;
            if (output != nullptr) {
                float* out_row = output + (long long)t * out_row_stride + h * GDV_D + vtile;
                float y = rec_wave_sum(s0 * qc[0] + s1 * qc[1] + s2 * qc[2] + s3 * qc[3]);
                if (lane == 0) out_row[r] = round_out_bf16 ? rec_bf16_rn(y) : y;
            }
        }

        if (has_next) {
#pragma unroll
            for (int i = 0; i < GDV_KPL; i++) { kc[i] = kn[i]; qc[i] = qn[i]; dc[i] = dn[i]; }
#pragma unroll
            for (int r = 0; r < GDV_TV; r++) vc[r] = vn[r];
            bc = bn;
        }
    }

#pragma unroll
    for (int r = 0; r < GDV_TV; r++) {
#pragma unroll
        for (int i = 0; i < GDV_KPL; i++)
            S_dst[(long long)r * state_row_stride + lane + GDV_LANES * i] = S[r][i];
    }
}

// Grid (n_heads, 128 / GDV_TV, n_lanes * n_layers), block 32 (one wave32 per
// head and 8-row value tile, as the serial kernel). blockIdx.z = layer *
// n_lanes + lane. The row strides hold for every layer.
// The second bound targets at least 8 waves per execution unit by limiting
// VGPR use. Each thread holds 8 x 4 state floats; wave shuffles need no LDS.
extern "C" __launch_bounds__(GDV_LANES, 8)
__global__ void gated_delta_net_vector_lanes_f32(
    const GdvLayers layers,
    const RecLanes lanes,
    int n_lanes,
    int n_heads,
    int qk_group,
    int decay_per_key,
    int round_out_bf16,
    int q_row_stride,
    int k_row_stride,
    int v_row_stride,
    int decay_row_stride,
    int beta_row_stride,
    int out_row_stride,
    int state_head_stride,
    int state_row_stride
) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int vtile = blockIdx.y * GDV_TV;
    const int layer = blockIdx.z / n_lanes;
    const int li = blockIdx.z - layer * n_lanes;
    const long long r0 = lanes.row0[li];
    const long long tile = (long long)h * state_head_stride + (long long)vtile * state_row_stride;
    const float* S_src = (const float*)(lanes.src[li] + layers.state[layer]) + tile;
    float* S_dst = (float*)(lanes.dst[li] + layers.state[layer]) + tile;
    float* output = layers.out[layer] == 0ull
        ? nullptr
        : (float*)layers.out[layer] + r0 * out_row_stride;
    gdv_scan_tile(
        (const float*)layers.q[layer] + r0 * q_row_stride,
        (const float*)layers.k[layer] + r0 * k_row_stride,
        (const float*)layers.v[layer] + r0 * v_row_stride,
        (const float*)layers.decay[layer] + r0 * decay_row_stride,
        (const float*)layers.beta[layer] + r0 * beta_row_stride,
        output, S_src, S_dst, lanes.rows[li], h, h / qk_group, vtile, decay_per_key,
        round_out_bf16, q_row_stride, k_row_stride, v_row_stride, decay_row_stride,
        beta_row_stride, out_row_stride, state_row_stride);
}

// `causal_conv_depthwise_silu_rows_f32` with one row chunk for every
// (channel, lane, entry): padded = [hist_in[0..K-2], in[0..n-1]],
// out[r] = act(sum_j w[j] * padded[r + j]), hist_out[j] = padded[n + j].
// Without an output it only writes the history: the rollback's rebuild of
// the last K - 1 rows of `snapshot history ++ kept raw rows`.
// Grid (ceil(C / 128), n_lanes, n_entries), block 128.
extern "C" __global__ void causal_conv_depthwise_rows_lanes_f32(
    const CcdEntries entries,
    const RecLanes lanes,
    int n_channels,
    int ksize,
    int in_row_stride,
    int out_row_stride,
    int w_ch_stride,
    int w_tap_stride,
    int hist_tap_stride,
    int apply_silu,
    int round_bf16
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_channels) return;
    const int li = blockIdx.y;
    const int e = blockIdx.z;
    const int km1 = ksize - 1;
    const int n_rows = lanes.rows[li];
    const long long r0 = lanes.row0[li];
    const float* in = (const float*)entries.in[e] + r0 * in_row_stride;
    float* out = entries.out[e] == 0ull ? nullptr : (float*)entries.out[e] + r0 * out_row_stride;
    const float* weight = (const float*)entries.weight[e];
    const float* hist_in = (const float*)(lanes.src[li] + entries.hist[e]);
    float* hist_out = (float*)(lanes.dst[li] + entries.hist[e]);

    if (out != nullptr) {
        float w[CCD_KMAX];
        float win[CCD_KMAX];
#pragma unroll
        for (int j = 0; j < CCD_KMAX; j++) {
            w[j] = (j < ksize) ? weight[(long long)c * w_ch_stride + (long long)j * w_tap_stride] : 0.0f;
            float v = 0.0f;
            if (j < km1) {
                const int p = j;  // padded index of window slot j
                v = (p < km1) ? hist_in[(long long)p * hist_tap_stride + c]
                              : in[(long long)(p - km1) * in_row_stride + c];
            }
            win[j] = v;
        }

        for (int r = 0; r < n_rows; r++) {
            const float x = in[(long long)r * in_row_stride + c];
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < CCD_KMAX - 1; j++) {
                if (j < km1) acc = __fadd_rn(acc, __fmul_rn(w[j], win[j]));
            }
            acc = __fadd_rn(acc, __fmul_rn(w[km1], x));
            float y = apply_silu ? acc / (1.0f + expf(-acc)) : acc;
            out[(long long)r * out_row_stride + c] = round_bf16 ? rec_bf16_rn(y) : y;
#pragma unroll
            for (int j = 0; j < CCD_KMAX - 2; j++) {
                if (j + 1 < km1) win[j] = win[j + 1];
            }
            win[km1 - 1] = x;
        }
    }

    // Ascending j reads padded[n + j] at or after the history row it writes,
    // so the in-place update (src == dst) reads no row it has overwritten.
    for (int j = 0; j < km1; j++) {
        const int p = n_rows + j;
        float v = (p < km1) ? hist_in[(long long)p * hist_tap_stride + c]
                            : in[(long long)(p - km1) * in_row_stride + c];
        hist_out[(long long)j * hist_tap_stride + c] = v;
    }
}
