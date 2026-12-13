// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Set-emit rank stage for long-prompt QSA prefill (module qsa_long_setemit_gfx1201), gfx1201 only, wave32.
//
// One kernel replaces the exact filter trio (qsa_filter_select.hip) as the rank stage of the both-arms route.
// For every row it finds the chosen-th largest block key, then writes the row's selection as the exact SET of
//   winners   chosen = min(budget, rbc) blocks, score descending / block id ascending ties (the incumbent's key
//             u64(bits(score)) << 32 | (0xffffffff - block)), each expanded to `compress` consecutive tokens,
//   tail      the unscored tokens [rbc * compress, visible),
// in ASCENDING physical token id, then -1 up to `capacity`. Only the order inside the row differs from the
// incumbent's ordered selection: the id set, the length L(v) and the -1 padding are identical. The persistent
// final row is NOT written here (no mirror): the caller selects that row once more with the existing one-row
// mirrored call, exactly as the dense route does, so persisted state stays byte-identical.
//
// Input layout (same contract as the filter trio and the scorers):
//   scores   const float*, row r at scores + r * score_stride, nonnegative non-NaN f32 (+inf allowed); only the
//            first rbc(r) = min((position_start + r + 1) / compress, block_count) entries are read.
//
// Algorithm (one 256-thread workgroup per row, no scratch memory, one launch per row group):
//   * rbc <= chosen          every block wins, ids are 0..rbc-1, scores are not read.
//   * rbc <= CAND            candidates = all rbc blocks.
//   * otherwise              the (2 * chosen * 1024 / rbc)-th largest of a strided sample of 1024 scores (two
//                            LDS radix passes, 21 bits) sets a score floor; one coalesced pass over the row
//                            collects every block at or above the floor into LDS (wave ballot + one LDS
//                            atomic per wave step).
//   * 1 <= chosen <= count <= CAND  the exact chosen-th largest score is the result of three LDS radix passes
//                            (11 + 10 + 10 bits); `krem` of the winning bin is the number of equal-score
//                            blocks to keep (the lowest ids). Otherwise (floor too high, or too many
//                            candidates) the same three passes run over the whole row in global memory (exact
//                            repair; counted in stats[0]).
//   * winners are marked in a block bitmap (strictly greater scores), the equal-score blocks in a second bitmap
//     that is cut to its lowest-id `krem` members by a popcount scan only when it holds more than `krem`.
//     Scanning the final bitmap in word order with a block exclusive scan yields the winner ids in ascending
//     order, which expand to the row.
//
// ABI (module qsa_long_setemit_gfx1201, kernel qsa_long_set_emit_gfx1201), grid [rows], block [256]:
//   (const float* scores, int* selected, unsigned int* stats /* may be null */,
//    int score_stride, int rows, int block_count, int budget, int compress, int position_start, int capacity)
// Preconditions (host-checked): 1 <= budget <= 512, block_count <= 32768, compress >= 1,
// budget * compress <= capacity. stats, when non-null, is 3 words the kernel adds to: [0] repaired rows,
// [1] sum of collected candidate counts over non-trivial rows, [2] non-trivial rows.
#include <hip/hip_runtime.h>

#define SE_THREADS 256
#define SE_MAX_WIN 512
#define SE_CAND 2048
#define SE_SAMPLES 1024
#define SE_WORDS 1024          // bitmap words: 32768 blocks
#define SE_BINS 2048           // 11-bit first digit; the 10-bit passes use the low half
#define SE_MAX_BLOCKS (SE_WORDS * 32)

static __device__ __forceinline__ unsigned int se_bits(float v) { return __float_as_uint(v); }

// Inclusive scan over a wave32 and exclusive prefix over the 8 waves of the workgroup. `ws` holds 8 words and is
// written once per call; callers use distinct arrays for calls that are not separated by a barrier. Returns the
// thread's exclusive prefix; `total` receives the workgroup sum.
static __device__ __forceinline__ unsigned int se_scan_excl(
    unsigned int v, unsigned int* ws, unsigned int& total) {
    const int lane = (int)(threadIdx.x & 31);
    const int wave = (int)(threadIdx.x >> 5);
    unsigned int x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned int n = __shfl_up(x, off, 32);
        if (lane >= off) x += n;
    }
    if (lane == 31) ws[wave] = x;
    __syncthreads();
    unsigned int base = 0, sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const unsigned int t = ws[w];
        if (w < wave) base += t;
        sum += t;
    }
    total = sum;
    return base + x - v;
}

// One radix digit of an exact top-k threshold search over n keys src(i) (nonnegative f32 bit patterns, 31 used
// bits). Keys whose bits above `shift + width` differ from `prefix` are ignored. On return prefix has the new
// digit appended and krem is the rank (1-based, descending) of the target inside the chosen digit bin.
// hist must be zero on entry and is zero on exit. Block-uniform; every thread calls it. 3 barriers.
template <typename Src>
static __device__ __forceinline__ void se_radix_pass(
    Src src, int n, int shift, int width, unsigned int& prefix, unsigned int& krem,
    unsigned int* hist, unsigned int* ws, unsigned int* sel) {
    const int tid = (int)threadIdx.x;
    const unsigned int above = (unsigned int)(shift + width);
    const unsigned int dmask = (1u << width) - 1u;
    for (int i = tid; i < n; i += SE_THREADS) {
        const unsigned int v = src(i);
        if ((v >> above) == prefix) atomicAdd(&hist[(v >> shift) & dmask], 1u);
    }
    __syncthreads();
    // Thread t owns the eight bins [(255 - t) * 8, +8): ascending t walks the bins in descending order.
    const int g = (SE_THREADS - 1 - tid) * 8;
    const uint4 lo = *reinterpret_cast<const uint4*>(&hist[g]);
    const uint4 hi = *reinterpret_cast<const uint4*>(&hist[g + 4]);
    *reinterpret_cast<uint4*>(&hist[g]) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&hist[g + 4]) = make_uint4(0, 0, 0, 0);
    const unsigned int s = lo.x + lo.y + lo.z + lo.w + hi.x + hi.y + hi.z + hi.w;
    unsigned int total;
    const unsigned int excl = se_scan_excl(s, ws, total);
    if (excl < krem && krem <= excl + s) {
        const unsigned int c[8] = {hi.w, hi.z, hi.y, hi.x, lo.w, lo.z, lo.y, lo.x};  // descending bins g+7 .. g
        unsigned int acc = excl;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (krem <= acc + c[j]) {
                sel[0] = (unsigned int)(g + 7 - j);
                sel[1] = krem - acc;
                break;
            }
            acc += c[j];
        }
    }
    __syncthreads();
    prefix = (prefix << width) | sel[0];
    krem = sel[1];
}

extern "C" __global__ __launch_bounds__(256) void qsa_long_set_emit_gfx1201(
    const float* scores, int* selected, unsigned int* stats,
    int score_stride, int rows, int block_count, int budget, int compress, int position_start,
    int capacity) {
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    __shared__ __attribute__((aligned(16))) unsigned int hist[SE_BINS];
    __shared__ unsigned int wbits[SE_WORDS];   // blocks with a strictly greater score than the threshold
    __shared__ unsigned int tbits[SE_WORDS];   // blocks with exactly the threshold score
    __shared__ unsigned int cbits[SE_CAND];    // candidate score bits (also the sample staging)
    __shared__ unsigned short cid[SE_CAND];    // candidate block ids
    __shared__ int idl[SE_MAX_WIN];            // winner ids, ascending
    __shared__ unsigned int ws0[8], ws1[8], ws2[8];
    __shared__ unsigned int sel[2];
    __shared__ unsigned int cnt, neq;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int visible = position_start + row + 1;
    const int rbc = min(visible / compress, block_count);
    const int chosen = min(min(budget, rbc), SE_MAX_WIN);
    int* output = selected + (size_t)row * (size_t)capacity;
    const float* rs = scores + (size_t)row * (size_t)score_stride;
    const bool identity = rbc <= chosen;

    if (!identity) {
        // ---- zero the bitmaps and the histogram (hist stays zero between radix passes)
#pragma unroll
        for (int i = 0; i < SE_BINS / SE_THREADS; ++i) hist[tid + i * SE_THREADS] = 0;
#pragma unroll
        for (int i = 0; i < SE_WORDS / SE_THREADS; ++i) {
            wbits[tid + i * SE_THREADS] = 0;
            tbits[tid + i * SE_THREADS] = 0;
        }
        if (tid == 0) { cnt = 0; neq = 0; }
        __syncthreads();

        // ---- score floor from a strided sample (only when the row does not fit the candidate list)
        unsigned int floor_bits = 0;
        if (rbc > SE_CAND) {
#pragma unroll
            for (int m = 0; m < SE_SAMPLES / SE_THREADS; ++m) {
                const int i = tid + m * SE_THREADS;
                cbits[i] = se_bits(rs[(int)(((long long)i * (long long)rbc) / SE_SAMPLES)]);
            }
            __syncthreads();
            unsigned int prefix = 0;
            unsigned int krem = (unsigned int)(((long long)SE_SAMPLES * 2ll * chosen + rbc - 1) / rbc);
            krem = min(max(krem, 1u), (unsigned int)SE_SAMPLES);
            auto sample = [&](int i) -> unsigned int { return cbits[i]; };
            se_radix_pass(sample, SE_SAMPLES, 20, 11, prefix, krem, hist, ws0, sel);
            se_radix_pass(sample, SE_SAMPLES, 10, 10, prefix, krem, hist, ws0, sel);
            floor_bits = prefix << 10;
        }

        // ---- collect every block at or above the floor into LDS
        for (int base = 0; base < rbc; base += 4 * SE_THREADS) {
            float f[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int id = base + u * SE_THREADS + tid;
                f[u] = id < rbc ? rs[id] : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int id = base + u * SE_THREADS + tid;
                const unsigned int v = se_bits(f[u]);
                const bool hit = id < rbc && v >= floor_bits;
                const unsigned int mask = (unsigned int)__ballot(hit);
                if (mask != 0) {
                    const int leader = __ffs((int)mask) - 1;
                    unsigned int first = 0;
                    if (lane == leader) first = atomicAdd(&cnt, (unsigned int)__popc(mask));
                    first = __shfl(first, leader, 32);
                    if (hit) {
                        const unsigned int slot = first + (unsigned int)__popc(mask & ((1u << lane) - 1u));
                        if (slot < (unsigned int)SE_CAND) {
                            cbits[slot] = v;
                            cid[slot] = (unsigned short)id;
                        }
                    }
                }
            }
        }
        __syncthreads();
        const unsigned int count = cnt;
        const bool repair = count < (unsigned int)chosen || count > (unsigned int)SE_CAND;

        unsigned int prefix = 0;
        unsigned int krem = (unsigned int)chosen;
        if (!repair) {
            const int n = (int)count;
            auto key = [&](int i) -> unsigned int { return cbits[i]; };
            se_radix_pass(key, n, 20, 11, prefix, krem, hist, ws0, sel);
            se_radix_pass(key, n, 10, 10, prefix, krem, hist, ws0, sel);
            se_radix_pass(key, n, 0, 10, prefix, krem, hist, ws0, sel);
            for (int i = tid; i < n; i += SE_THREADS) {
                const unsigned int v = cbits[i];
                const int id = (int)cid[i];
                if (v > prefix) atomicOr(&wbits[id >> 5], 1u << (id & 31));
                else if (v == prefix) {
                    atomicOr(&tbits[id >> 5], 1u << (id & 31));
                    atomicAdd(&neq, 1u);
                }
            }
        } else {
            auto key = [&](int i) -> unsigned int { return se_bits(rs[i]); };
            se_radix_pass(key, rbc, 20, 11, prefix, krem, hist, ws0, sel);
            se_radix_pass(key, rbc, 10, 10, prefix, krem, hist, ws0, sel);
            se_radix_pass(key, rbc, 0, 10, prefix, krem, hist, ws0, sel);
            // Bitmaps straight from the row: one 32-block tile per wave step, the ballot is the word.
            for (int base = 0; base < rbc; base += SE_THREADS) {
                const int id = base + tid;
                const bool valid = id < rbc;
                const unsigned int v = valid ? se_bits(rs[id]) : 0u;
                const unsigned int gt = (unsigned int)__ballot(valid && v > prefix);
                const unsigned int eq = (unsigned int)__ballot(valid && v == prefix);
                if (lane == 0) {
                    const int word = (base >> 5) + wave;
                    wbits[word] = gt;
                    tbits[word] = eq;
                    if (eq != 0) atomicAdd(&neq, (unsigned int)__popc(eq));
                }
            }
            if (tid == 0 && stats != nullptr) atomicAdd(&stats[0], 1u);
        }
        if (tid == 0 && stats != nullptr) {
            atomicAdd(&stats[1], count);
            atomicAdd(&stats[2], 1u);
        }
        __syncthreads();

        // ---- cut the equal-score bitmap to its lowest-id `krem` members (only when it holds more)
        unsigned int tw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) tw[i] = tbits[tid * 4 + i];
        if (neq > krem) {
            const unsigned int c = (unsigned int)(__popc(tw[0]) + __popc(tw[1]) + __popc(tw[2]) + __popc(tw[3]));
            unsigned int total;
            const unsigned int excl = se_scan_excl(c, ws1, total);
            unsigned int rem = excl >= krem ? 0u : krem - excl;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned int p = (unsigned int)__popc(tw[i]);
                if (rem >= p) {
                    rem -= p;
                } else {
                    unsigned int w = tw[i], keep = 0;
                    for (unsigned int r = rem; r > 0; --r) {
                        const unsigned int low = w & (0u - w);
                        keep |= low;
                        w ^= low;
                    }
                    tw[i] = keep;
                    rem = 0;
                }
            }
        }

        // ---- winners in ascending id: exclusive scan of per-thread popcounts over the final bitmap words
        unsigned int fw[4];
        unsigned int c = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            fw[i] = wbits[tid * 4 + i] | tw[i];
            c += (unsigned int)__popc(fw[i]);
        }
        unsigned int total;
        unsigned int rank = se_scan_excl(c, ws2, total);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int w = fw[i];
            while (w != 0) {
                const int b = __ffs((int)w) - 1;
                idl[rank++] = ((tid * 4 + i) << 5) + b;
                w &= w - 1;
            }
        }
        __syncthreads();
    }

    // ---- emit: winners (expanded), tail, -1 padding; coalesced over the row
    const int tail_start = rbc * compress;
    const int offset = chosen * compress;
    const int written = min(capacity, offset + (visible - tail_start));
    for (int i = tid; i < capacity; i += SE_THREADS) {
        int value = -1;
        if (i < offset) {
            const int rk = i / compress;
            const int slot = i - rk * compress;
            const int token = (identity ? rk : idl[rk]) * compress + slot;
            if (token < visible) value = token;
        } else if (i < written) {
            value = tail_start + (i - offset);
        }
        output[i] = value;
    }
}
