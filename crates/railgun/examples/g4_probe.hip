// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// G4 cache-visibility probe kernels (railgun design §5 G4, §7 M2).
//
// Compiled by `examples/g4_probe.rs` with hipcc for one arch and dispatched
// from one retained PM4 IB per batch of trials. Every kernel takes one
// by-value `P` (64 explicit bytes) and never touches the hidden kernarg suffix
// (no blockDim/gridDim), so the PM4 lowering needs only the kernarg pointer.
//
// Data word i of trial epoch e is `val(e, i)`; e-1 is the "old" value a stale
// cache line would return, `val(e, i) ^ FIRST` is the first writer's value of
// a WAW pair. Each reader classifies every dword it loads into per-trial
// counters (see `Slot`).
#include <hip/hip_runtime.h>

typedef unsigned int u32;
typedef unsigned long long u64;
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef u32 u32x8 __attribute__((ext_vector_type(8)));
#define CONST_AS __attribute__((address_space(4)))

struct P {
    u32* data;     // probe allocation (footprint `n` dwords)
    u32* result;   // this trial's counter row (SLOTS dwords)
    u32* keys;     // this trial's placement keys (3 * nwg dwords) or null
    u32* aux;      // unrelated allocation for the independent node
    u32 n;         // footprint in dwords
    u32 cover;     // dwords each reader workgroup reads (n, or n / nwg)
    u32 epoch;
    u32 rot;       // producer partition rotation (placement)
    u32 flags;
    u32 delay;     // s_sleep rounds per load/store batch (race widening)
    u32 nwg;
    u32 layout;    // 0 = contiguous partitions, 1 = 32-byte interleave
};

enum Flag : u32 { FIRST_WRITER = 1, RECORD_KEYS = 2, CLASSIFY_OLD = 4 };
// Counter slots per trial.
enum Slot : u32 { OK = 0, OLD = 1, FUTURE = 2, FIRSTV = 3, OTHER = 4, CHECKED = 5, SLOTS = 16 };
#define FIRST_XOR 0x5a5a5a5au
#define WG 256

__device__ __forceinline__ u32 val(u32 e, u32 i) { return (e * 0x9E3779B1u) ^ (i * 0x85EBCA77u); }

// Hardware placement key: HW_ID1 without the wave/SIMD fields, i.e.
// (SE, SA, WGP). Read with s_getreg (hwreg id 23, bits [31:0]).
__device__ __forceinline__ u32 hw_key() {
    return __builtin_amdgcn_s_getreg(23 | (31 << 11)) & ~0x3ffu;
}

__device__ __forceinline__ void record_key(const P& p, u32 role, u32 index) {
    if ((p.flags & RECORD_KEYS) && threadIdx.x == 0) p.keys[role * p.nwg + index] = hw_key();
}

__device__ __forceinline__ void spin(u32 rounds) {
    for (u32 r = 0; r < rounds; ++r) __builtin_amdgcn_s_sleep(8);
}

// Classify `v` loaded from index `i` against trial epoch `e`.
// `expect_old`: the reader runs before this trial's writer (WAR reader).
__device__ __forceinline__ void classify(u32 v, u32 i, u32 e, bool expect_old, u32 c[6]) {
    u32 now = val(e, i), old = val(e - 1, i);
    u32 want = expect_old ? old : now;
    if (v == want) c[OK]++;
    else if (!expect_old && v == old) c[OLD]++;
    else if (expect_old && v == now) c[FUTURE]++;
    else if (v == (now ^ FIRST_XOR)) c[FIRSTV]++;
    else c[OTHER]++;
    c[CHECKED]++;
}

// Wave-level reduction and one global atomic per wave and slot. Deliberately
// no __syncthreads(): in WGP mode its workgroup acquire emits an L0
// invalidate (global_inv / buffer_gl0_inv), which would erase the very cache
// lines the probe is trying to observe.
__device__ __forceinline__ u32 wave_sum(u32 x) {
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor(x, o, 32);
    return x;
}

__device__ void flush_counts(const P& p, const u32 c[6]) {
    // Slots OLD..CHECKED (1..5); OK is implied by CHECKED minus the rest.
#pragma unroll
    for (int k = 1; k < 6; ++k) {
        u32 t = wave_sum(c[k]);
        if ((threadIdx.x & 31) == 0 && t) atomicAdd(&p.result[k], t);
    }
}

__device__ __forceinline__ u32 region_base(const P& p, u32 w) { return p.cover == p.n ? 0u : w * p.cover; }

// Index of the k-th dword written by producer workgroup w.
__device__ __forceinline__ u32 produce_index(const P& p, u32 part, u32 j) {
    u32 per = p.n / p.nwg;
    if (p.layout == 0) return part * per + j;
    // 32-byte interleave: chunk c (8 dwords) belongs to partition c % nwg.
    u32 chunk = j / 8, lane = j % 8;
    return (chunk * p.nwg + part) * 8 + lane;
}

extern "C" __global__ __launch_bounds__(WG) void g4_zero(P p) {
    // Zero `n` result dwords (the batch's counter rows); `data` unused.
    for (u32 i = blockIdx.x * WG + threadIdx.x; i < p.n; i += p.nwg * WG) p.result[i] = 0;
}

extern "C" __global__ __launch_bounds__(WG) void g4_init(P p) {
    for (u32 i = blockIdx.x * WG + threadIdx.x; i < p.n; i += p.nwg * WG) p.data[i] = val(p.epoch, i);
}

// Writer. Workgroup w writes partition (w + rot) % nwg; each thread stores 8
// consecutive dwords per step, the store shape of the rotate kernels.
extern "C" __global__ __launch_bounds__(WG) void g4_produce(P p) {
    u32 w = blockIdx.x;
    u32 part = (w + p.rot) % p.nwg;
    record_key(p, 1, part);
    u32 per = p.n / p.nwg;
    u32 x = (p.flags & FIRST_WRITER) ? FIRST_XOR : 0u;
    for (u32 j0 = threadIdx.x * 8; j0 < per; j0 += WG * 8) {
        spin(p.delay);
#pragma unroll
        for (u32 k = 0; k < 8; ++k) {
            u32 i = produce_index(p, part, j0 + k);
            p.data[i] = val(p.epoch, i) ^ x;
        }
    }
}

// VMEM reader: 128-bit loads over the workgroup's region. With CLASSIFY_OLD
// it is a checked WAR/pre-writer reader (expects e-1, counts FUTURE); without
// it, it only warms caches.
extern "C" __global__ __launch_bounds__(WG) void g4_read_v(P p) {
    u32 w = blockIdx.x;
    record_key(p, 0, w);
    u32 base = region_base(p, w);
    u32 c[6] = {0, 0, 0, 0, 0, 0};
    u32 sink = 0;
    const u32x4* d = reinterpret_cast<const u32x4*>(p.data + base);
    for (u32 q = threadIdx.x; q < p.cover / 4; q += WG) {
        spin(p.delay);
        u32x4 v = d[q];
        if (p.flags & CLASSIFY_OLD) {
            u32 i = base + q * 4;
            classify(v.x, i, p.epoch, true, c);
            classify(v.y, i + 1, p.epoch, true, c);
            classify(v.z, i + 2, p.epoch, true, c);
            classify(v.w, i + 3, p.epoch, true, c);
        } else {
            sink ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (p.flags & CLASSIFY_OLD) {
        flush_counts(p, c);
    } else if (sink == 0x13579bdfu && threadIdx.x == 0) {
        p.result[7] = sink;  // keep the loads live
    }
}

// VMEM consumer: expects this trial's value.
extern "C" __global__ __launch_bounds__(WG) void g4_consume_v(P p) {
    u32 w = blockIdx.x;
    record_key(p, 2, w);
    u32 base = region_base(p, w);
    u32 c[6] = {0, 0, 0, 0, 0, 0};
    const u32x4* d = reinterpret_cast<const u32x4*>(p.data + base);
    for (u32 q = threadIdx.x; q < p.cover / 4; q += WG) {
        u32x4 v = d[q];
        u32 i = base + q * 4;
        classify(v.x, i, p.epoch, false, c);
        classify(v.y, i + 1, p.epoch, false, c);
        classify(v.z, i + 2, p.epoch, false, c);
        classify(v.w, i + 3, p.epoch, false, c);
    }
    flush_counts(p, c);
}

// SMEM (scalar cache) reader: each wave s_loads 1/8 of the region in 32-byte
// chunks through a constant-address-space pointer (uniform address).
__device__ __forceinline__ void scalar_pass(const P& p, bool check) {
    u32 w = blockIdx.x;
    u32 wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
    u32 base = region_base(p, w);
    u32 per_wave = p.cover / 8;
    u32 start = __builtin_amdgcn_readfirstlane(base + wave * per_wave);
    const CONST_AS u32x8* d = (const CONST_AS u32x8*)(p.data + start);
    u32 c[6] = {0, 0, 0, 0, 0, 0};
    u32 sink = 0;
    for (u32 q = 0; q < per_wave / 8; ++q) {
        u32x8 v = d[q];
        u32 i = start + q * 8;
        if (check) {
#pragma unroll
            for (u32 k = 0; k < 8; ++k) classify(v[k], i + k, p.epoch, false, c);
        } else {
            sink ^= v[0] ^ v[1] ^ v[2] ^ v[3] ^ v[4] ^ v[5] ^ v[6] ^ v[7];
        }
    }
    if (check) {
        // Scalar counts are wave-uniform: only lane 0 contributes.
        if ((threadIdx.x & 31) != 0)
            for (int k = 0; k < 6; ++k) c[k] = 0;
        flush_counts(p, c);
    } else if (sink == 0x13579bdfu && threadIdx.x == 0) {
        p.result[7] = sink;
    }
}

extern "C" __global__ __launch_bounds__(WG) void g4_read_s(P p) {
    record_key(p, 0, blockIdx.x);
    scalar_pass(p, false);
}

extern "C" __global__ __launch_bounds__(WG) void g4_consume_s(P p) {
    record_key(p, 2, blockIdx.x);
    scalar_pass(p, true);
}

// Independent node (the MQ4R `moe_router` position): touches only `aux`.
extern "C" __global__ __launch_bounds__(WG) void g4_indep(P p) {
    u32 i = blockIdx.x * WG + threadIdx.x;
    if (i < 4096) p.aux[i] = p.aux[i] * 1664525u + 1013904223u + p.epoch;
}

// Plant: `g4_produce` with one wrong word (word 5 of the footprint written as
// `val ^ 1`), synchronization intact. The independent checker must report
// exactly that word as OTHER in every consumer that covers it; it is never a
// cache control. A separate kernel so `g4_produce` is unchanged.
extern "C" __global__ __launch_bounds__(WG) void g4_produce_plant(P p) {
    u32 w = blockIdx.x;
    u32 part = (w + p.rot) % p.nwg;
    record_key(p, 1, part);
    u32 per = p.n / p.nwg;
    u32 x = (p.flags & FIRST_WRITER) ? FIRST_XOR : 0u;
    for (u32 j0 = threadIdx.x * 8; j0 < per; j0 += WG * 8) {
        spin(p.delay);
#pragma unroll
        for (u32 k = 0; k < 8; ++k) {
            u32 i = produce_index(p, part, j0 + k);
            p.data[i] = val(p.epoch, i) ^ x ^ (i == 5u ? 1u : 0u);
        }
    }
}

// ───────────────────────── A8 sidecar motif (audit GFX12-WAR-AUDIT §4) ─────────────────────────
//
// The row falsifier for the gfx12 `war_pre_writer` boundary on the store shape of the real A8
// sidecar writer (`ffn_situ_grouped_rotate_i8_gfx1201` -> `emit_i8_sidecar_from_producer8`,
// block_i8_128 = 136 B = {f32 d, i32 s, i8 qs[128]}):
//   * one wave (32 lanes) per (token, 256-group); half-wave h = lane >> 4 owns block
//     (2 * group + h) * ntok + token; lane j stores one b64 at qs bytes 8j (dword 2 + 2j of the
//     block) and lane 0 also the b64 header {d, s} at dword 0;
//   * blocks are 136 B apart, so every 128 B line holds pieces of several blocks, and tokens
//     t, t+1 (adjacent blocks) belong to waves `groups` apart in the grid (other WGPs): the
//     hot overlapping subline. The real decode launch is ntok 8, groups 5: 80 blocks, 10880 B.
// Dword i of the hot region holds val(e, i) at epoch e, as in the single-hop rows.
//
// Neighbour canaries: MCL dwords before and MCH after the hot region share its first and last
// lines. A separate wave (rotated placement) rewrites them with cval(e, i) at the start of every
// motif; they are never touched by the overwriter. A stale or clobbering line shows up as CBAD.
//
// Motif m (no System between motifs; one System opens a chain):
//   canary(e); RAW; read_chk(e-1, delayed); X; produce_a8(e); RAW; consume_chk(e)
// Every checked reader writes its own result row; rows are read only after completion.
#define MCL 12u  // 48 B: canary-lo shares the first line with the first blocks
#define MCH 32u  // 128 B: canary-hi shares the last line with the last block(s)
#define BLK 34u  // dwords of one block_i8_128
#define M_CBAD 8
#define M_CCHK 9
enum MFlag : u32 { M_CLASSIFY = 1, M_RECORD = 2, M_PLANT = 4 };

struct M {
    u32* data;    // hot region base (canary-lo first); hot dwords start at MCL
    u32* result;  // this motif's counter row
    u32* keys;    // placement keys (3 * nrd dwords) or null
    u32* spare;
    u32 nblk;     // blocks = 2 * groups * ntok
    u32 ntok;
    u32 groups;
    u32 epoch;
    u32 rot;      // producer / canary wave placement rotation
    u32 rrot;     // reader / consumer region rotation
    u32 flags;
    u32 delay;
    u32 nrd;      // reader / consumer workgroups
    u32 total;    // MCL + BLK * nblk + MCH dwords
    u32 cover;    // dwords per reader workgroup (total, or a slice)
    u32 pad;
};

__device__ __forceinline__ u32 cval(u32 e, u32 i) { return val(e ^ 0xA5A5A5A5u, i) ^ 0x3C3C3C3Cu; }

__device__ __forceinline__ void classify_m(u32 v, u32 i, u32 e, bool expect_old, const M& p, u32 c[10]) {
    if (i < MCL || i >= p.total - MCH) {
        c[M_CCHK]++;
        if (v != cval(e, i)) c[M_CBAD]++;
        return;
    }
    u32 now = val(e, i), old = val(e - 1, i);
    u32 want = expect_old ? old : now;
    if (v == want) c[OK]++;
    else if (!expect_old && v == old) c[OLD]++;
    else if (expect_old && v == now) c[FUTURE]++;
    else if (v == (now ^ FIRST_XOR)) c[FIRSTV]++;
    else c[OTHER]++;
    c[CHECKED]++;
}

__device__ void m_flush(const M& p, const u32 c[10]) {
#pragma unroll
    for (int k = 1; k < 10; ++k) {
        if (k == 6 || k == 7) continue;  // 7 is the warm-read sink
        u32 t = wave_sum(c[k]);
        if ((threadIdx.x & 31) == 0 && t) atomicAdd(&p.result[k], t);
    }
}

__device__ __forceinline__ bool m_is_canary(const M& p, u32 i) { return i < MCL || i >= p.total - MCH; }

extern "C" __global__ __launch_bounds__(WG) void g4_m_init(M p) {
    for (u32 i = blockIdx.x * WG + threadIdx.x; i < p.total; i += p.nrd * WG)
        p.data[i] = m_is_canary(p, i) ? (0xDEAD0000u ^ i) : val(p.epoch, i);
}

// Canary writer: one workgroup, chosen by the rotation, rewrites both canary ranges.
extern "C" __global__ __launch_bounds__(WG) void g4_m_canary(M p) {
    if (blockIdx.x != p.rot % p.nrd) return;
    for (u32 k = threadIdx.x; k < MCL + MCH; k += WG) {
        u32 i = k < MCL ? k : p.total - MCH + (k - MCL);
        p.data[i] = cval(p.epoch, i);
    }
}

// Placement key + 1 (the low 10 bits of HW_ID1 are masked off, so the shift loses nothing): the
// host zeroes the keys per IB and treats 0 as "no wave wrote this entry".
__device__ __forceinline__ void m_record(const M& p, u32 role, u32 index) {
    if ((p.flags & M_RECORD) && p.keys && (threadIdx.x & 31) == 0 && index < p.nrd)
        p.keys[role * p.nrd + index] = (hw_key() >> 10) + 1u;
}

// Checked (M_CLASSIFY: expects e-1 on the hot dwords, FUTURE if it sees e) or warm-only reader.
extern "C" __global__ __launch_bounds__(WG) void g4_m_read(M p) {
    u32 w = blockIdx.x;
    m_record(p, 0, w);
    u32 w2 = (w + p.rrot) % p.nrd;
    u32 lo = p.cover == p.total ? 0u : w2 * p.cover;
    u32 hi = lo + p.cover < p.total ? lo + p.cover : p.total;
    u32 c[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    u32 sink = 0;
    const u32x4* d = reinterpret_cast<const u32x4*>(p.data);
    for (u32 q = lo / 4 + threadIdx.x; q < hi / 4; q += WG) {
        spin(p.delay);
        u32x4 v = d[q];
        if (p.flags & M_CLASSIFY) {
            u32 i = q * 4;
            classify_m(v.x, i, p.epoch, true, p, c);
            classify_m(v.y, i + 1, p.epoch, true, p, c);
            classify_m(v.z, i + 2, p.epoch, true, p, c);
            classify_m(v.w, i + 3, p.epoch, true, p, c);
        } else {
            sink ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (p.flags & M_CLASSIFY) {
        m_flush(p, c);
    } else if (sink == 0x13579bdfu && threadIdx.x == 0) {
        p.result[7] = sink;
    }
}

// Checked consumer: expects this motif's value on the hot dwords and cval(e) on the canaries.
extern "C" __global__ __launch_bounds__(WG) void g4_m_consume(M p) {
    u32 w = blockIdx.x;
    m_record(p, 2, w);
    u32 w2 = (w + p.rrot) % p.nrd;
    u32 lo = p.cover == p.total ? 0u : w2 * p.cover;
    u32 hi = lo + p.cover < p.total ? lo + p.cover : p.total;
    u32 c[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const u32x4* d = reinterpret_cast<const u32x4*>(p.data);
    for (u32 q = lo / 4 + threadIdx.x; q < hi / 4; q += WG) {
        u32x4 v = d[q];
        u32 i = q * 4;
        classify_m(v.x, i, p.epoch, false, p, c);
        classify_m(v.y, i + 1, p.epoch, false, p, c);
        classify_m(v.z, i + 2, p.epoch, false, p, c);
        classify_m(v.w, i + 3, p.epoch, false, p, c);
    }
    m_flush(p, c);
}

// A8 sidecar overwriter: the store shape of `emit_i8_sidecar_from_producer8`, one wave per
// (token, group), grid = ntok * groups, wave `blockIdx.x` rotated by `rot`. With M_PLANT the
// word at hot dword 5 (qs piece j = 1 of block 0) is written `val ^ 1`.
extern "C" __global__ __launch_bounds__(32) void g4_m_produce(M p) {
    u32 nw = p.ntok * p.groups;
    u32 w = (blockIdx.x + p.rot) % nw;
    u32 token = w / p.groups;
    u32 group = w % p.groups;
    u32 lane = threadIdx.x;
    u32 half = lane >> 4;
    u32 j = lane & 15;
    m_record(p, 1, blockIdx.x);
    u32 b0 = MCL + BLK * ((2 * group + half) * p.ntok + token);
    u32 i0 = b0 + 2 + 2 * j;
    spin(p.delay);
    uint2 v = make_uint2(val(p.epoch, i0), val(p.epoch, i0 + 1));
    if (p.flags & M_PLANT) {
        if (i0 == MCL + 5u) v.x ^= 1u;
        if (i0 + 1 == MCL + 5u) v.y ^= 1u;
    }
    *reinterpret_cast<uint2*>(p.data + i0) = v;
    if (j == 0) *reinterpret_cast<uint2*>(p.data + b0) = make_uint2(val(p.epoch, b0), val(p.epoch, b0 + 1));
}
