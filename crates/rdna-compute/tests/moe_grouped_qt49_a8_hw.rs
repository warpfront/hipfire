// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! G3K hardware gate: the native qt49 (`MQ3G256V2`, 104 B per K256) grouped / one-row W3A8 expert kernels
//! (`kernels/src/moe_grouped_qt49_a8_sym{.gfx11,.gfx12,_m1,_xlds.gfx12}.hip`), fed the load-time repacked qt49p
//! table (`repack_planes` of the wire), against
//!   (1) the qt44 incumbent run on the EMULATION table (`c44 = c3 + 4`, same `d`, `z = f16(-8 d)`), and
//!   (2) a CPU reference built from the same integer math (exact int32 dot per K128 epoch, then
//!       `sum = fma(RN(sc_h * d_x_h), float(C_h), sum)` ascending `h` from +0),
//! compared BITWISE (every F32 word of the grouped `Y`, pads and untouched sentinel tiles included), for
//! every grouped `(nt, rf)` entry of the running arch at a prefill-like shape and at the one-row decode
//! shape, the one-row M1 twin at its bound shape `(2304, 2304, 128, 8, 1)`, the M1 planted defects
//! (each must differ from the reference), the negative control (the same launches on the un-repacked wire
//! table must differ from the emulation), and the public `gemm_mq3g256v2_moe_grouped_a8_sym` launcher against
//! `gemm_mq4g256v2_moe_grouped_a8_sym` (qt44 emulation) through the qt44 selectors.
//!
//! Runs on exactly gfx1201 / gfx1100 / gfx1151 (any other arch: prints SKIP and passes):
//!
//!   cargo test -p rdna-compute --release --test moe_grouped_qt49_a8_hw -- --ignored --nocapture

use rdna_compute::moe_grouped_qt44_iu4 as q44;
use rdna_compute::moe_grouped_qt49_a8 as q49;
use rdna_compute::{Gpu, GpuTensor};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    if h & 0x7fff == 0 {
        return f32::from_bits((sign) << 31);
    }
    assert!(exp != 0 && exp != 31, "the fixtures only use normal f16");
    f32::from_bits((sign << 31) | (((exp - 15 + 127) as u32) << 23) | (man << 13))
}

/// Exact f16 bits of `v` (a normal f16 value times a power of two stays exactly representable here).
fn f32_to_f16_exact(v: f32) -> u16 {
    if v == 0.0 {
        return if v.is_sign_negative() { 0x8000 } else { 0 };
    }
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7fffff;
    assert!(
        (1..31).contains(&exp) && man & 0x1fff == 0,
        "not an exact normal f16: {v}"
    );
    sign | ((exp as u16) << 10) | (man >> 13) as u16
}

const BLOCK_X: usize = 136;

/// One expert set: the same logical weights as qt49 (native) and qt44 (emulation) tables plus the CPU view.
struct Experts {
    m: usize,
    k: usize,
    /// qt49 wire tables (`qt49-sym-v1`, the on-disk layout)
    qt49: Vec<Vec<u8>>,
    /// the same tables after `repack_planes` (qt49p, the layout the kernels read)
    qt49p: Vec<Vec<u8>>,
    qt44: Vec<Vec<u8>>,
    /// `c3 - 4` per `[row][k]`, i8.
    wv: Vec<Vec<i8>>,
    /// f16 bits of `d_h` per `[row][k / 128]`.
    dh: Vec<Vec<u16>>,
}

fn build_experts(n: usize, m: usize, k: usize, rng: &mut Rng) -> Experts {
    let g = k / 256;
    let mut e = Experts {
        m,
        k,
        qt49: Vec::new(),
        qt49p: Vec::new(),
        qt44: Vec::new(),
        wv: Vec::new(),
        dh: Vec::new(),
    };
    for _ in 0..n {
        let mut a = vec![0u8; m * g * 104];
        let mut b = vec![0u8; m * g * 136];
        let mut wv = vec![0i8; m * k];
        let mut dh = vec![0u16; m * (k / 128)];
        for row in 0..m {
            for grp in 0..g {
                let (oa, ob) = ((row * g + grp) * 104, (row * g + grp) * 136);
                let mut codes = [0u8; 256];
                for half in 0..2 {
                    // d_h: random normal f16 in [2^-7, 2); one in twelve halves is d = +0 (codes forced to 4)
                    let zero = rng.below(12) == 0;
                    let d_bits: u16 = if zero {
                        0
                    } else {
                        ((8 + rng.below(8)) as u16) << 10 | rng.below(1024) as u16
                    };
                    let d = if zero { 0.0 } else { f16_to_f32(d_bits) };
                    let z49 = f32_to_f16_exact(-4.0 * d);
                    let z44 = f32_to_f16_exact(-8.0 * d);
                    a[oa + 4 * half..oa + 4 * half + 2].copy_from_slice(&d_bits.to_le_bytes());
                    a[oa + 4 * half + 2..oa + 4 * half + 4].copy_from_slice(&z49.to_le_bytes());
                    b[ob + 4 * half..ob + 4 * half + 2].copy_from_slice(&d_bits.to_le_bytes());
                    b[ob + 4 * half + 2..ob + 4 * half + 4].copy_from_slice(&z44.to_le_bytes());
                    dh[row * (k / 128) + grp * 2 + half] = d_bits;
                    for j in 0..128 {
                        let c3 = if zero {
                            4
                        } else {
                            match rng.below(16) {
                                0 => 0,
                                1 => 7,
                                _ => rng.below(8) as u8,
                            }
                        };
                        codes[half * 128 + j] = c3;
                        wv[row * k + grp * 256 + half * 128 + j] = c3 as i8 - 4;
                    }
                }
                // qt49: LSB-first 3-bit bitstream, code i of the group at bit 3 i
                for (i, &c3) in codes.iter().enumerate() {
                    for bit in 0..3 {
                        if (c3 >> bit) & 1 == 1 {
                            let p = 3 * i + bit;
                            a[oa + 8 + p / 8] |= 1 << (p % 8);
                        }
                    }
                }
                // qt44 emulation: c44 = c3 + 4, byte i of a half = code 2i | code 2i+1 << 4
                for half in 0..2 {
                    for i in 0..64 {
                        let lo = codes[half * 128 + 2 * i] + 4;
                        let hi = codes[half * 128 + 2 * i + 1] + 4;
                        b[ob + 8 + half * 64 + i] = lo | (hi << 4);
                    }
                }
            }
        }
        let mut ap = vec![0u8; a.len()];
        q49::repack_planes(&a, &mut ap);
        e.qt49.push(a);
        e.qt49p.push(ap);
        e.qt44.push(b);
        e.wv.push(wv);
        e.dh.push(dh);
    }
    e
}

/// The `block_i8_128` sidecar `[K/128][rows]` x 136 B (`[f32 d][i32 s][128 i8 in nibble-pair order]`) and the
/// logical activations / scales for the CPU reference.
struct Xs {
    rows: usize,
    bytes: Vec<u8>,
    xl: Vec<i8>,
    dx: Vec<f32>,
}

fn build_x(rows: usize, k: usize, rng: &mut Rng) -> Xs {
    let ne = k / 128;
    let mut bytes = vec![0u8; ne * rows * BLOCK_X];
    let mut xl = vec![0i8; rows * k];
    let mut dx = vec![0f32; rows * ne];
    for r in 0..rows {
        for h in 0..ne {
            let d = 1e-4 + 0.1 * ((rng.next() >> 40) as f32 / (1u64 << 24) as f32);
            let mut s = 0i32;
            let o = (h * rows + r) * BLOCK_X;
            let mut logical = [0i8; 128];
            for v in logical.iter_mut() {
                *v = match (r % 5, rng.below(24)) {
                    (3, _) => 127,
                    (4, _) => -127,
                    (_, 0) => 127,
                    (_, 1) => -127,
                    _ => (rng.below(255) as i32 - 127) as i8,
                };
                s += *v as i32;
            }
            bytes[o..o + 4].copy_from_slice(&d.to_le_bytes());
            bytes[o + 4..o + 8].copy_from_slice(&s.to_le_bytes());
            for a in 0..16 {
                for kk in 0..8 {
                    // nibble-pair order: logical element 8a + kk sits at byte 8a + (kk & 1) * 4 + kk / 2
                    bytes[o + 8 + 8 * a + (kk & 1) * 4 + kk / 2] = logical[8 * a + kk] as u8;
                }
            }
            xl[r * k + h * 128..r * k + h * 128 + 128].copy_from_slice(&logical);
            dx[r * ne + h] = d;
        }
    }
    Xs {
        rows,
        bytes,
        xl,
        dx,
    }
}

struct Route {
    tiles: Vec<i32>,
    offs: Vec<i32>,
    sorted: Vec<i32>,
}

/// Prefill-like grouped route: runs of 1..=max_run tiles per expert (last tile of a run partially filled), sentinel
/// tiles (-1 and an out-of-table id) between runs and at the end, pads -1.
fn route_prefill(
    m_total: usize,
    n_experts: usize,
    slot_range: i32,
    max_run: u64,
    rng: &mut Rng,
) -> Route {
    let nt = m_total / 16;
    let mut tiles = vec![-1i32; nt];
    let mut offs = vec![0i32; n_experts + 1];
    let mut sorted = vec![-1i32; m_total];
    let (mut t, mut next_e) = (0usize, 0usize);
    while t < nt && next_e < n_experts {
        if rng.below(9) == 0 {
            tiles[t] = if rng.below(2) == 0 { -1 } else { 1000 };
            t += 1;
            continue;
        }
        let len = (1 + rng.below(max_run) as usize).min(nt - t);
        offs[next_e] = (16 * t) as i32;
        for i in 0..len {
            tiles[t + i] = next_e as i32;
            let live = if i + 1 == len {
                1 + rng.below(16) as usize
            } else {
                16
            };
            for j in 0..live {
                sorted[16 * (t + i) + j] = rng.below(slot_range as u64) as i32;
            }
        }
        t += len;
        next_e += 1;
    }
    Route {
        tiles,
        offs,
        sorted,
    }
}

/// One-row decode route (`m_total = 128`): tile t = expert 2t + 1 with ONE live slot at row 16 t, an all-pad
/// valid tile and a sentinel tile.
fn route_decode(n_experts: usize, rng: &mut Rng) -> Route {
    let m_total = 128;
    let mut tiles = vec![-1i32; 8];
    let mut offs = vec![0i32; n_experts + 1];
    let mut sorted = vec![-1i32; m_total];
    for t in 0..7 {
        let e = 2 * t + 1;
        tiles[t] = e as i32;
        offs[e] = (16 * t) as i32;
        if t != 5 {
            // tile 5 is the all-pad valid tile
            sorted[16 * t] = rng.below(8) as i32;
        }
    }
    // make sure some live tile has slot != t (the plant-6 control) and tile 7 is a sentinel
    sorted[0] = 5;
    sorted[16 * 3] = 6;
    tiles[7] = -1;
    Route {
        tiles,
        offs,
        sorted,
    }
}

/// CPU reference words of the grouped Y: untouched tiles stay 0xFFFF_FFFF, pad / dead rows of valid tiles are +0.
fn reference(
    ex: &Experts,
    xs: &Xs,
    r: &Route,
    m_total: usize,
    x_row_div: usize,
    n_experts: usize,
) -> Vec<u32> {
    let (m, k) = (ex.m, ex.k);
    let ne = k / 128;
    let mut y = vec![0xFFFF_FFFFu32; m_total * m];
    let mut jobs: Vec<(usize, Option<usize>, usize)> = Vec::new();
    for t in 0..m_total / 16 {
        let e = r.tiles[t];
        if e < 0 || e as usize >= n_experts {
            continue;
        }
        for j in 0..16 {
            let pos = 16 * t + j;
            let s = r.sorted[pos];
            jobs.push((pos, (s >= 0).then(|| s as usize / x_row_div), e as usize));
        }
    }
    let nthreads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(16);
    let results: Vec<Vec<(usize, Vec<u32>)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nthreads)
            .map(|ti| {
                let jobs = &jobs;
                sc.spawn(move || {
                    let mut out = Vec::new();
                    for &(pos, tok, e) in jobs.iter().skip(ti).step_by(nthreads) {
                        let mut row = vec![0u32; m];
                        if let Some(tok) = tok {
                            let x = &xs.xl[tok * k..(tok + 1) * k];
                            for (c, o) in row.iter_mut().enumerate() {
                                let w = &ex.wv[e][c * k..(c + 1) * k];
                                let mut sum = 0.0f32;
                                for h in 0..ne {
                                    let mut acc = 0i32;
                                    for j in h * 128..(h + 1) * 128 {
                                        acc += w[j] as i32 * x[j] as i32;
                                    }
                                    let sc_h = f16_to_f32(ex.dh[e][c * ne + h]);
                                    let p = sc_h * xs.dx[tok * ne + h];
                                    sum = p.mul_add(acc as f32, sum);
                                }
                                *o = sum.to_bits();
                            }
                        }
                        out.push((pos, row));
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for part in results {
        for (pos, row) in part {
            y[pos * m..(pos + 1) * m].copy_from_slice(&row);
        }
    }
    y
}

fn i32s(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Dev {
    /// pointer table of the qt49p (repacked) experts: what every qt49 kernel reads
    ptrs49: GpuTensor,
    /// pointer table of the same experts in the on-disk wire layout (negative control only)
    ptrs49w: GpuTensor,
    ptrs44: GpuTensor,
    tiles: GpuTensor,
    offs: GpuTensor,
    sorted: GpuTensor,
    xq: GpuTensor,
    tensors: Vec<GpuTensor>,
}

fn upload_set(gpu: &mut Gpu, ex: &Experts, xs: &Xs, r: &Route) -> Dev {
    let mut tensors = Vec::new();
    let (mut p49, mut p49w, mut p44) = (Vec::new(), Vec::new(), Vec::new());
    for e in 0..ex.qt49.len() {
        let a = gpu.upload_raw(&ex.qt49p[e], &[ex.qt49p[e].len()]).unwrap();
        let aw = gpu.upload_raw(&ex.qt49[e], &[ex.qt49[e].len()]).unwrap();
        let b = gpu.upload_raw(&ex.qt44[e], &[ex.qt44[e].len()]).unwrap();
        assert_eq!(a.buf.as_ptr() as usize % 8, 0);
        assert_eq!(aw.buf.as_ptr() as usize % 8, 0);
        p49.extend_from_slice(&(a.buf.as_ptr() as u64).to_le_bytes());
        p49w.extend_from_slice(&(aw.buf.as_ptr() as u64).to_le_bytes());
        p44.extend_from_slice(&(b.buf.as_ptr() as u64).to_le_bytes());
        tensors.push(a);
        tensors.push(aw);
        tensors.push(b);
    }
    Dev {
        ptrs49: gpu.upload_raw(&p49, &[p49.len()]).unwrap(),
        ptrs49w: gpu.upload_raw(&p49w, &[p49w.len()]).unwrap(),
        ptrs44: gpu.upload_raw(&p44, &[p44.len()]).unwrap(),
        tiles: gpu
            .upload_raw(&i32s(&r.tiles), &[r.tiles.len() * 4])
            .unwrap(),
        offs: gpu.upload_raw(&i32s(&r.offs), &[r.offs.len() * 4]).unwrap(),
        sorted: gpu
            .upload_raw(&i32s(&r.sorted), &[r.sorted.len() * 4])
            .unwrap(),
        xq: gpu.upload_raw(&xs.bytes, &[xs.bytes.len()]).unwrap(),
        tensors,
    }
}

fn free_set(gpu: &mut Gpu, d: Dev) {
    for t in d.tensors {
        gpu.free_tensor(t).unwrap();
    }
    for t in [
        d.ptrs49, d.ptrs49w, d.ptrs44, d.tiles, d.offs, d.sorted, d.xq,
    ] {
        gpu.free_tensor(t).unwrap();
    }
}

fn poisoned_y(gpu: &mut Gpu, n: usize) -> GpuTensor {
    let b = vec![0xFFu8; n * 4];
    gpu.upload_raw(&b, &[b.len()]).unwrap()
}

fn read_y(gpu: &Gpu, y: &GpuTensor, n: usize) -> Vec<u32> {
    let mut raw = vec![0u8; n * 4];
    gpu.hip.memcpy_dtoh(&mut raw, &y.buf).unwrap();
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[derive(Clone, Copy)]
struct Shape {
    m: usize,
    k: usize,
    x_row_div: usize,
    m_total: usize,
    x_src_rows: usize,
    nev: i32,
}

/// Raw launch of one symbol (the 72-byte grouped ABI) with `grid_x` weight-row CTAs; returns the F32 words of Y.
#[allow(clippy::too_many_arguments)]
fn qt49_hw_launch(
    gpu: &mut Gpu,
    module: &str,
    src: &str,
    sym: &str,
    grid_x: usize,
    ptrs: &GpuTensor,
    d: &Dev,
    s: Shape,
) -> Vec<u32> {
    hw_launch_cfg(gpu, module, src, sym, grid_x, [128, 0], ptrs, d, s)
}

/// [`qt49_hw_launch`] with an explicit `[block threads, dynamic LDS bytes]` (the xlds entries: 256, 17920).
#[allow(clippy::too_many_arguments)]
fn hw_launch_cfg(
    gpu: &mut Gpu,
    module: &str,
    src: &str,
    sym: &str,
    grid_x: usize,
    cfg: [u32; 2],
    ptrs: &GpuTensor,
    d: &Dev,
    s: Shape,
) -> Vec<u32> {
    gpu.ensure_kernel_public(module, src, sym).unwrap();
    let y = poisoned_y(gpu, s.m_total * s.m);
    let mut b = hip_bridge::KernargBlob::new();
    b.push_ptr(ptrs.buf.as_ptr());
    b.push_ptr(d.tiles.buf.as_ptr());
    b.push_ptr(d.offs.buf.as_ptr());
    b.push_ptr(d.sorted.buf.as_ptr());
    b.push_ptr(d.xq.buf.as_ptr());
    b.push_ptr(y.buf.as_ptr());
    for v in [
        s.m as i32,
        s.k as i32,
        s.x_row_div as i32,
        s.m_total as i32,
        s.x_src_rows as i32,
        s.nev,
    ] {
        b.push_i32(v);
    }
    assert_eq!(b.len(), 72);
    gpu.launch_kernel_blob(
        sym,
        [grid_x as u32, (s.m_total / 16) as u32, 1],
        [cfg[0], 1, 1],
        cfg[1],
        b.as_mut_slice(),
    )
    .unwrap();
    gpu.hip.device_synchronize().unwrap();
    let out = read_y(gpu, &y, s.m_total * s.m);
    gpu.free_tensor(y).unwrap();
    out
}

fn ndiff(a: &[u32], b: &[u32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn first_diff(a: &[u32], b: &[u32], m: usize) -> String {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .map(|i| {
            format!(
                "row {} col {}: {:#010x} vs {:#010x}",
                i / m,
                i % m,
                a[i],
                b[i]
            )
        })
        .unwrap_or_default()
}

struct Tally {
    entries: usize,
    words: usize,
    bad: usize,
    /// wire-layout (un-repacked) negative controls launched, and how many words of them differ from the emulation
    neg_entries: usize,
    neg_words: usize,
}

#[test]
#[ignore = "needs a gfx1201 / gfx1100 / gfx1151 GPU and hipcc"]
fn qt49_native_is_bitwise_equal_to_the_qt44_emulation_and_the_cpu_reference() {
    let mut gpu = Gpu::init().expect("gpu init");
    let arch = gpu.arch.clone();
    if !matches!(arch.as_str(), "gfx1201" | "gfx1100" | "gfx1151") {
        println!("SKIP: {arch} has no qt49 W3A8 kernels");
        return;
    }
    let gfx11 = arch != "gfx1201";
    println!("ARCH {arch}");
    let (m, k) = (2304usize, 2304usize);
    let n_experts = 24usize;
    let mut rng = Rng(0x3B17_49A8_5EED_0001);
    let ex = build_experts(n_experts, m, k, &mut rng);
    let mut tally = Tally {
        entries: 0,
        words: 0,
        bad: 0,
        neg_entries: 0,
        neg_words: 0,
    };

    let grouped_entries: Vec<(usize, usize, &'static str, &'static str)> = q49::a8_entries(&arch)
        .iter()
        .map(|&(nt, rf)| {
            let (s49, s44) = if gfx11 {
                (
                    q49::symbol_a8_gfx11(nt, rf).unwrap(),
                    q44::symbol_a8_gfx11(nt, rf).unwrap(),
                )
            } else {
                (
                    q49::symbol_a8(nt, rf).unwrap(),
                    q44::symbol_a8(nt, rf).unwrap(),
                )
            };
            (nt, rf, s49, s44)
        })
        .collect();
    assert_eq!(grouped_entries.len(), if gfx11 { 5 } else { 4 });
    let (mod49, src49, mod44, src44) = if gfx11 {
        (
            q49::A8_GFX11_MODULE,
            q49::A8_GFX11_SRC,
            q44::A8_GFX11_MODULE,
            q44::A8_GFX11_SRC,
        )
    } else {
        (
            q49::A8_GFX12_MODULE,
            q49::A8_GFX12_SRC,
            q44::A8_MODULE,
            q44::A8_SRC,
        )
    };

    // ---- (1) grouped entries at the prefill-like shape and at the one-row decode shape ----
    struct Case {
        name: &'static str,
        s: Shape,
        route: Route,
        xs: Xs,
    }
    let prefill = {
        let (m_total, x_row_div, x_src_rows) = (1536usize, 8usize, 128usize);
        let route = route_prefill(
            m_total,
            n_experts,
            (x_src_rows * x_row_div) as i32,
            5,
            &mut rng,
        );
        let xs = build_x(x_src_rows, k, &mut rng);
        Case {
            name: "prefill",
            s: Shape {
                m,
                k,
                x_row_div,
                m_total,
                x_src_rows,
                nev: n_experts as i32,
            },
            route,
            xs,
        }
    };
    let decode = {
        let route = route_decode(n_experts, &mut rng);
        let xs = build_x(8, k, &mut rng);
        Case {
            name: "decode",
            s: Shape {
                m,
                k,
                x_row_div: 1,
                m_total: 128,
                x_src_rows: 8,
                nev: n_experts as i32,
            },
            route,
            xs,
        }
    };
    let mut refs = Vec::new();
    for c in [&prefill, &decode] {
        let t0 = std::time::Instant::now();
        let r = reference(&ex, &c.xs, &c.route, c.s.m_total, c.s.x_row_div, n_experts);
        let live = r.iter().filter(|&&w| w != 0xFFFF_FFFF && w != 0).count();
        println!(
            "CPUREF {} words={} nonzero_live={} ({:.1}s)",
            c.name,
            r.len(),
            live,
            t0.elapsed().as_secs_f32()
        );
        assert!(live > 1000, "reference degenerate");
        refs.push(r);
    }
    let mut grouped_out: Vec<(usize, Vec<u32>)> = Vec::new(); // (case, y) of the first entry, for the final cross-check
    for (ci, c) in [&prefill, &decode].into_iter().enumerate() {
        let dev = upload_set(&mut gpu, &ex, &c.xs, &c.route);
        for &(nt, rf, s49, s44) in &grouped_entries {
            if m % (64 * rf) != 0 {
                continue;
            }
            let grid_x = m / (64 * rf);
            let native =
                qt49_hw_launch(&mut gpu, mod49, src49, s49, grid_x, &dev.ptrs49, &dev, c.s);
            let emu = qt49_hw_launch(&mut gpu, mod44, src44, s44, grid_x, &dev.ptrs44, &dev, c.s);
            let (d_ne, d_nr, d_er) = (
                ndiff(&native, &emu),
                ndiff(&native, &refs[ci]),
                ndiff(&emu, &refs[ci]),
            );
            println!(
                "ENTRY grouped {} {} words={} native_vs_emu={} native_vs_cpu={} emu_vs_cpu={} untouched_words={}",
                s49,
                c.name,
                native.len(),
                d_ne,
                d_nr,
                d_er,
                native.iter().filter(|&&w| w == 0xFFFF_FFFF).count()
            );
            tally.entries += 1;
            tally.words += native.len();
            tally.bad += d_ne + d_nr + d_er;
            assert_eq!(
                d_ne,
                0,
                "{s49} {}: native vs emulation: {}",
                c.name,
                first_diff(&native, &emu, m)
            );
            assert_eq!(
                d_nr,
                0,
                "{s49} {}: native vs CPU: {}",
                c.name,
                first_diff(&native, &refs[ci], m)
            );
            assert_eq!(
                d_er,
                0,
                "{s49} {}: emulation vs CPU: {}",
                c.name,
                first_diff(&emu, &refs[ci], m)
            );
            // negative control: the same launch on the un-repacked wire table must differ from the emulation
            let neg = qt49_hw_launch(&mut gpu, mod49, src49, s49, grid_x, &dev.ptrs49w, &dev, c.s);
            let dneg = ndiff(&neg, &emu);
            println!("NEGCTL grouped {s49} {} wire_table_vs_emu={dneg}", c.name);
            assert!(
                dneg > 0,
                "{s49} {}: the wire-layout table reproduces the emulation",
                c.name
            );
            tally.neg_entries += 1;
            tally.neg_words += dneg;
            if grouped_out.len() == ci {
                grouped_out.push((ci, native));
            }
        }
        if ci == 1 {
            // ---- (2) the one-row M1 twin at its bound shape, and its planted defects ----
            let s = c.s;
            assert!(q49::expert_m1_qt49::bound_shape((
                s.m,
                s.k,
                s.m_total,
                s.x_src_rows,
                s.x_row_div
            )));
            let native = qt49_hw_launch(
                &mut gpu,
                q49::expert_m1_qt49::MODULE,
                q49::expert_m1_qt49::SRC,
                q49::expert_m1_qt49::SYMBOL_GU,
                m / 16,
                &dev.ptrs49,
                &dev,
                s,
            );
            let emu_sym = q44::expert_m1::symbol(2304, 0).unwrap();
            let emu = qt49_hw_launch(
                &mut gpu,
                q44::expert_m1::MODULE,
                q44::expert_m1::SRC,
                emu_sym,
                m / 16,
                &dev.ptrs44,
                &dev,
                s,
            );
            let (d_ne, d_nr, d_er) = (
                ndiff(&native, &emu),
                ndiff(&native, &refs[1]),
                ndiff(&emu, &refs[1]),
            );
            println!(
                "ENTRY m1 {} decode words={} native_vs_emu={} native_vs_cpu={} emu_vs_cpu={} untouched_words={}",
                q49::expert_m1_qt49::SYMBOL_GU,
                native.len(),
                d_ne,
                d_nr,
                d_er,
                native.iter().filter(|&&w| w == 0xFFFF_FFFF).count()
            );
            tally.entries += 1;
            tally.words += native.len();
            tally.bad += d_ne + d_nr + d_er;
            assert_eq!(
                d_ne,
                0,
                "m1 native vs emulation: {}",
                first_diff(&native, &emu, m)
            );
            assert_eq!(
                d_nr,
                0,
                "m1 native vs CPU: {}",
                first_diff(&native, &refs[1], m)
            );
            assert_eq!(
                d_er,
                0,
                "m1 emulation vs CPU: {}",
                first_diff(&emu, &refs[1], m)
            );
            // M1 equals every grouped entry on the one-row contract
            assert_eq!(ndiff(&native, &grouped_out[1].1), 0, "m1 vs grouped entry");
            for plant in 1..=10u8 {
                let sym = q49::expert_m1_qt49::symbol(plant).unwrap();
                let p = qt49_hw_launch(
                    &mut gpu,
                    q49::expert_m1_qt49::MODULE,
                    q49::expert_m1_qt49::SRC,
                    sym,
                    m / 16,
                    &dev.ptrs49,
                    &dev,
                    s,
                );
                let dn = ndiff(&p, &refs[1]);
                println!("PLANT {sym} differs_from_reference_words={dn}");
                assert!(
                    dn > 0,
                    "planted defect {sym} is indistinguishable from the reference"
                );
            }
            // negative control: the un-repacked wire table must not reproduce the emulation
            let neg = qt49_hw_launch(
                &mut gpu,
                q49::expert_m1_qt49::MODULE,
                q49::expert_m1_qt49::SRC,
                q49::expert_m1_qt49::SYMBOL_GU,
                m / 16,
                &dev.ptrs49w,
                &dev,
                s,
            );
            let dneg = ndiff(&neg, &emu);
            println!("NEGCTL m1 wire_table_vs_emu={dneg}");
            assert!(
                dneg > 0,
                "m1: the wire-layout table reproduces the emulation"
            );
            tally.neg_entries += 1;
            tally.neg_words += dneg;
        }
        free_set(&mut gpu, dev);
    }

    // ---- (3) the public launcher against the qt44 launcher on the emulation table, through the qt44 selectors ----
    gpu.note_experts_symmetric(true);
    for c in [&prefill, &decode] {
        let dev = upload_set(&mut gpu, &ex, &c.xs, &c.route);
        let s = c.s;
        let (nt, rf) = if gfx11 {
            q44::select_entry_a8_gfx11(&arch, s.m_total, s.m)
        } else {
            q44::select_entry_a8(s.m_total, s.m)
        };
        let n = s.m_total * s.m;
        let y49 = poisoned_y(&mut gpu, n);
        let y44 = poisoned_y(&mut gpu, n);
        q49::expert_m1_qt49::reset_bound();
        q44::expert_m1::reset_bound();
        gpu.gemm_mq3g256v2_moe_grouped_a8_sym(
            &dev.ptrs49,
            &dev.tiles,
            &dev.offs,
            &dev.sorted,
            dev.xq.buf.as_ptr(),
            &y49,
            s.m,
            s.k,
            s.x_row_div,
            s.m_total,
            s.x_src_rows,
            nt,
            rf,
        )
        .unwrap();
        gpu.gemm_mq4g256v2_moe_grouped_a8_sym(
            &dev.ptrs44,
            &dev.tiles,
            &dev.offs,
            &dev.sorted,
            dev.xq.buf.as_ptr(),
            &y44,
            s.m,
            s.k,
            s.x_row_div,
            s.m_total,
            s.x_src_rows,
            nt,
            rf,
        )
        .unwrap();
        gpu.hip.device_synchronize().unwrap();
        let (a, b) = (read_y(&gpu, &y49, n), read_y(&gpu, &y44, n));
        let d = ndiff(&a, &b);
        let (b49, b44) = (
            q49::expert_m1_qt49::bound_count(),
            q44::expert_m1::bound_counts()[0],
        );
        // The qt49 M1 binds on the decode tuple on exact gfx1100 / gfx1201 / gfx1151 (attested); the qt44 M1 only on
        // gfx1100 / gfx1201 (on gfx1151 it binds inside an owned scope only)
        let want_bound49 = u64::from(c.name == "decode");
        let want_bound44 = u64::from(c.name == "decode" && arch != "gfx1151");
        println!(
            "API {} nt{nt}r{rf} words={} qt49_vs_qt44={} qt49_m1_bound={} qt44_m1_bound={}",
            c.name, n, d, b49, b44
        );
        assert_eq!(d, 0, "API {}: {}", c.name, first_diff(&a, &b, s.m));
        assert_eq!(b49, want_bound49, "qt49 M1 bound count {}", c.name);
        assert_eq!(b44, want_bound44, "qt44 M1 bound count {}", c.name);
        tally.entries += 1;
        tally.words += n;
        gpu.free_tensor(y49).unwrap();
        gpu.free_tensor(y44).unwrap();
        free_set(&mut gpu, dev);
    }

    // ---- (4) gfx1201: the qt49 xlds twin against qt49 nt2r2, the qt44 xlds entry on the emulation table and the
    //      CPU reference, across the xlds admission edge, plus planted defects; then the public launchers ----
    if !gfx11 {
        xlds_section(&mut gpu, &ex, n_experts, &mut rng, &mut tally);
    }
    println!(
        "SUMMARY arch={arch} entries_checked={} words_compared={} mismatching_words={} negctl_entries={} negctl_mismatching_words={}",
        tally.entries, tally.words, tally.bad, tally.neg_entries, tally.neg_words
    );
    assert_eq!(tally.bad, 0);
    assert!(tally.neg_entries > 0 && tally.neg_words > 0);
}

/// gfx1201 xlds oracle: `m_total` 2288 (one tile below `MOE_A8_XLDS_MIN_ROWS`), 2304 (the floor) and 18304 (the
/// Inkling-2-Mini pp2048 gate/up launch: 2048 tokens x top-8, 128-expert padding), each compared BITWISE:
/// qt49 xlds == qt49 nt2r2 == qt44 xlds (emulation) [== CPU reference where it is cheap enough]. Planted defects of
/// the qt49 xlds source must each differ. The public qt49 launcher must equal the qt44 launcher (which itself takes
/// the qt44 xlds entry from 2304) at every size.
fn xlds_section(gpu: &mut Gpu, ex: &Experts, n_experts: usize, rng: &mut Rng, tally: &mut Tally) {
    let (m, k) = (2304usize, 2304usize);
    let xcfg = [q44::A8_XLDS_BLOCK, q44::A8_XLDS_LDS];
    let (s2r2_49, s2r2_44) = (q49::symbol_a8(2, 2).unwrap(), q44::symbol_a8(2, 2).unwrap());
    let plants: [(&str, &str, &str); 6] = [
        (
            "bias",
            "return lo + hi + 0x44444444u;",
            "return lo + hi + 0x44444445u;",
        ),
        ("lane_half", "p + 16 * hi + 8 * s)", "p + 8 * hi + 8 * s)"),
        ("scale_z", "g + 4 * (h & 1))", "g + 2 + 4 * (h & 1))"),
        (
            "hi_plane_shift",
            "r[4 + (j >> 2)] >> (j & 3)",
            "r[4 + (j >> 2)] >> 0",
        ),
        (
            "row_stride",
            "(size_t)(K >> 8) * A8_QBLOCK_BYTES;",
            "(size_t)(K >> 8) * 96;",
        ),
        ("h_lane", "p + 32 + 8 * hi)", "p + 32)"),
    ];
    for (name, m_total, x_src_rows, x_row_div, max_run, cpu) in [
        ("below_floor", 2288usize, 512usize, 8usize, 9u64, true),
        ("floor", 2304, 512, 8, 9, true),
        ("pp2048", 18304, 2048, 8, 95, false),
    ] {
        let route = route_prefill(
            m_total,
            n_experts,
            (x_src_rows * x_row_div) as i32,
            max_run,
            rng,
        );
        let xs = build_x(x_src_rows, k, rng);
        let s = Shape {
            m,
            k,
            x_row_div,
            m_total,
            x_src_rows,
            nev: n_experts as i32,
        };
        let dev = upload_set(gpu, ex, &xs, &route);
        let x49 = hw_launch_cfg(
            gpu,
            q49::A8_XLDS_MODULE,
            q49::A8_XLDS_SRC,
            q49::A8_XLDS_SYMBOL,
            m / 128,
            xcfg,
            &dev.ptrs49,
            &dev,
            s,
        );
        let x44 = hw_launch_cfg(
            gpu,
            q44::A8_XLDS_MODULE,
            q44::A8_XLDS_SRC,
            q44::A8_XLDS_SYMBOL,
            m / 128,
            xcfg,
            &dev.ptrs44,
            &dev,
            s,
        );
        let n49 = qt49_hw_launch(
            gpu,
            q49::A8_GFX12_MODULE,
            q49::A8_GFX12_SRC,
            s2r2_49,
            m / 128,
            &dev.ptrs49,
            &dev,
            s,
        );
        let n44 = qt49_hw_launch(
            gpu,
            q44::A8_MODULE,
            q44::A8_SRC,
            s2r2_44,
            m / 128,
            &dev.ptrs44,
            &dev,
            s,
        );
        let live = x49.iter().filter(|&&w| w != 0xFFFF_FFFF && w != 0).count();
        let (d_xn, d_xe, d_nn) = (ndiff(&x49, &n49), ndiff(&x49, &x44), ndiff(&n49, &n44));
        let d_cpu = if cpu {
            let r = reference(ex, &xs, &route, m_total, x_row_div, n_experts);
            Some(ndiff(&x49, &r))
        } else {
            None
        };
        println!(
            "XLDS {name} m_total={m_total} words={} nonzero_live={live} xlds49_vs_nt2r2_49={d_xn} xlds49_vs_xlds44_emu={d_xe} nt2r2_49_vs_nt2r2_44_emu={d_nn} xlds49_vs_cpu={}",
            x49.len(),
            d_cpu.map_or("skipped".to_string(), |d| d.to_string())
        );
        assert!(live > 100_000, "{name}: degenerate route");
        tally.entries += 1;
        tally.words += x49.len();
        tally.bad += d_xn + d_xe + d_nn + d_cpu.unwrap_or(0);
        assert_eq!(
            d_xn,
            0,
            "{name}: xlds49 vs nt2r2: {}",
            first_diff(&x49, &n49, m)
        );
        assert_eq!(
            d_xe,
            0,
            "{name}: xlds49 vs xlds44 emu: {}",
            first_diff(&x49, &x44, m)
        );
        assert_eq!(
            d_nn,
            0,
            "{name}: nt2r2 qt49 vs emu: {}",
            first_diff(&n49, &n44, m)
        );
        assert_eq!(d_cpu.unwrap_or(0), 0, "{name}: xlds49 vs CPU");
        // negative control: the same launches on the UN-repacked wire table must NOT reproduce the emulation
        // (proves the kernels read the qt49p layout, not the wire bit stream)
        {
            let nx = hw_launch_cfg(
                gpu,
                q49::A8_XLDS_MODULE,
                q49::A8_XLDS_SRC,
                q49::A8_XLDS_SYMBOL,
                m / 128,
                xcfg,
                &dev.ptrs49w,
                &dev,
                s,
            );
            let nn = qt49_hw_launch(
                gpu,
                q49::A8_GFX12_MODULE,
                q49::A8_GFX12_SRC,
                s2r2_49,
                m / 128,
                &dev.ptrs49w,
                &dev,
                s,
            );
            let (dx, dn) = (ndiff(&nx, &x44), ndiff(&nn, &n44));
            println!("NEGCTL xlds {name} wire_table_vs_emu xlds={dx} nt2r2={dn}");
            assert!(
                dx > 0 && dn > 0,
                "{name}: the wire-layout table reproduces the emulation"
            );
            tally.neg_entries += 2;
            tally.neg_words += dx + dn;
        }
        if name == "floor" {
            for (i, (pname, from, to)) in plants.iter().enumerate() {
                assert_eq!(
                    q49::A8_XLDS_SRC.matches(from).count(),
                    1,
                    "plant {pname} site"
                );
                let sym = format!("{}_p{}", q49::A8_XLDS_SYMBOL, i + 1);
                let module = format!("{}_p{}", q49::A8_XLDS_MODULE, i + 1);
                let src = q49::A8_XLDS_SRC
                    .replace(from, to)
                    .replace(q49::A8_XLDS_SYMBOL, &sym);
                let p = hw_launch_cfg(
                    gpu,
                    &module,
                    &src,
                    &sym,
                    m / 128,
                    xcfg,
                    &dev.ptrs49,
                    &dev,
                    s,
                );
                let dn = ndiff(&p, &n49);
                println!("PLANT xlds {pname} differs_from_nt2r2_words={dn}");
                assert!(dn > 0, "planted xlds defect {pname} is indistinguishable");
            }
        }
        // public launchers (qt44 takes its xlds entry from MOE_A8_XLDS_MIN_ROWS, the qt49 twin must follow)
        let (nt, rf) = q44::select_entry_a8(m_total, m);
        let n = m_total * m;
        let (y49, y44) = (poisoned_y(gpu, n), poisoned_y(gpu, n));
        gpu.gemm_mq3g256v2_moe_grouped_a8_sym(
            &dev.ptrs49,
            &dev.tiles,
            &dev.offs,
            &dev.sorted,
            dev.xq.buf.as_ptr(),
            &y49,
            m,
            k,
            x_row_div,
            m_total,
            x_src_rows,
            nt,
            rf,
        )
        .unwrap();
        gpu.gemm_mq4g256v2_moe_grouped_a8_sym(
            &dev.ptrs44,
            &dev.tiles,
            &dev.offs,
            &dev.sorted,
            dev.xq.buf.as_ptr(),
            &y44,
            m,
            k,
            x_row_div,
            m_total,
            x_src_rows,
            nt,
            rf,
        )
        .unwrap();
        gpu.hip.device_synchronize().unwrap();
        let (a, b) = (read_y(gpu, &y49, n), read_y(gpu, &y44, n));
        let d = ndiff(&a, &b);
        println!(
            "API xlds {name} nt{nt}r{rf} words={n} qt49_vs_qt44={d} qt49_vs_raw_xlds49={}",
            ndiff(&a, &x49)
        );
        assert_eq!(d, 0, "API xlds {name}: {}", first_diff(&a, &b, m));
        assert_eq!(ndiff(&a, &x49), 0, "API xlds {name} vs raw xlds49");
        tally.entries += 1;
        tally.words += n;
        gpu.free_tensor(y49).unwrap();
        gpu.free_tensor(y44).unwrap();
        free_set(gpu, dev);
    }
}
