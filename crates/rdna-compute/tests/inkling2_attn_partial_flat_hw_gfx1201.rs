// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware gate (exact gfx1201, R9 W3) of the FLAT device-position FA2 partials
//! (`inkling2_attn_fa2_partial_pos_flat_gfx1201[_q8]`, objects `1e58772a…` / `df3affd9…`): bitwise
//! against the incumbent `Gpu::inkling2_attn_decode_fa2_pos[_q8]` (stock gfx1201 partial, by-value
//! `KvPlanes`) on the same operands, through `Gpu::inkling2_attn_decode_fa2_pos[_q8]_owned`.
//!
//! `oracle`: the 48 attention occurrences of one decode token (visit `v` is a
//! global layer with ring = cap iff `v % 6 == 5`, else a 1024-row SWA ring: the
//! M4b slice 1 manifest's 8 global + 40 SWA visits, each its own K/V planes, rel
//! table and sink), for caps 2053 / 4100 / 8200 at the bucket edges, ring wraps,
//! first-token-after-prefill positions and `cap - 1`, both codecs (F16: eight
//! independent head planes per K/V; Q8: one shared plane, head stride 136 B), with
//! the bucket's split cap (4 / 8 / 16 via `inkling2_attn_fa2_splits` and the long
//! cap) and the 32-split overlaunch cap, `n_rel 16 / n_extent 1024`. Every cell
//! compares BOTH scratch buffers (`lse`, `oacc`, whole, incl. the guard words past
//! the grid) and `out` byte for byte, with all three prefilled with a NaN pattern,
//! checks the owned arm leaves every word past the live splits and its guard
//! untouched, and at the end of every cap re-reads every input (planes, tables,
//! sinks, q, rel, pos) and requires it unchanged. Extra cells: dirty (NaN) rows
//! past the live window, nonfinite / signed-zero operands (K, V, q, rel, table,
//! sink, Q8 scales), and planted faults the comparison must catch (swapped head
//! planes, shifted position). `launches_match_the_incumbent_kernargs` records both
//! arms' launches and requires identical grid / block / shared / kernarg bytes.
//!
//! `time`: launcher microseconds (partial + the shared merge), incumbent vs flat,
//! ABBA inside one process; info only (run it in >= 3 fresh processes). The census
//! cost row is `C` over the 48 sites (stock 0.10 ms F16 / 0.26 ms Q8).
//!
//! `#[ignore]`d: needs an exact gfx1201 card. Run through the GPU fabric, one thread:
//!
//!   cargo test -p rdna-compute --release --test inkling2_attn_partial_flat_hw_gfx1201 -- --ignored --nocapture --test-threads=1

use rdna_compute::inkling2_attention::{
    inkling2_attn_fa2_long_splits, inkling2_attn_fa2_splits, Inkling2Fa2DecodePos,
    INKLING2_Q8_HEAD_BYTES, INKLING2_Q8_ROW_BYTES,
};
use rdna_compute::inkling2_attention::{
    INKLING2_ATTN_FA2_MERGE_POS, INKLING2_ATTN_FA2_PARTIAL_POS,
    INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201, INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8,
};
use rdna_compute::inkling2_fuse_post::Inkling2DecodeAddr;
use rdna_compute::plan_sink::{PlanSink, PlannedOp};
use rdna_compute::{Gpu, GpuTensor};

const H: usize = 24;
const KVH: usize = 8;
const D: usize = 128;
const NREL: usize = 16;
const EXT: usize = 1024;
const SWA_RING: usize = 1024;
const MAX_SPLITS: usize = 32;
const GUARD: usize = 64;
const VISITS: usize = 48;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Codec {
    F16,
    Q8,
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / 4294967296.0) * 2.0 - 1.0
    }
    /// Approximately N(0, 1). The scale is the literal the recorded M4b inputs were generated with (not the
    /// exact `FRAC_1_SQRT_2`): keeping it keeps every arm's inputs reproducible.
    #[allow(clippy::approx_constant)]
    fn gauss(&mut self) -> f32 {
        (0..6).map(|_| self.unit()).sum::<f32>() * 0.7071
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.gauss() * scale).collect()
    }
}

fn card() -> Option<Gpu> {
    let gpu = Gpu::init().expect("GPU required");
    if gpu.arch != "gfx1201" || !gpu.arch_caps.is_gfx1201() {
        eprintln!("skip: {} is not exact gfx1201", gpu.arch);
        return None;
    }
    Some(gpu)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn put(gpu: &Gpu, t: &GpuTensor, bytes: &[u8]) {
    gpu.memcpy_htod_auto(&t.buf, bytes).expect("htod");
}

fn get(gpu: &Gpu, t: &GpuTensor) -> Vec<u8> {
    gpu.hip.device_synchronize().expect("sync");
    gpu.download_raw_bytes(t).expect("dtoh")
}

fn raw(gpu: &Gpu, bytes: &[u8]) -> GpuTensor {
    gpu.upload_raw(bytes, &[bytes.len()]).expect("upload raw")
}

fn f32t(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    gpu.upload_f32(v, &[v.len()]).expect("upload f32")
}

fn poison_f32(len: usize, tag: u32) -> Vec<u8> {
    (0..len as u32)
        .flat_map(|i| {
            (0x7fc0_0000u32 | ((i.wrapping_mul(2654435761) ^ tag) & 0x003f_ffff)).to_le_bytes()
        })
        .collect()
}

fn pos_bytes(pos: usize) -> [u8; 16] {
    // One u32 then 12 bytes of non-zero padding the kernels must never read.
    let mut b = [0xABu8; 16];
    b[..4].copy_from_slice(&(pos as u32).to_le_bytes());
    b
}

fn f16_bits(x: f32) -> [u8; 2] {
    half::f16::from_f32(x).to_bits().to_le_bytes()
}

// ---------------------------------------------------------------------------
// fixtures
// ---------------------------------------------------------------------------

/// One visit's host operands: K/V planes (F16: eight per side, `ring * 256` B;
/// Q8: one per side, `ring * 1088` B), rel table `[NREL, EXT]`, sink `[H]`.
#[derive(Clone)]
struct HostVisit {
    ring: usize,
    k: Vec<Vec<u8>>,
    v: Vec<Vec<u8>>,
    table: Vec<f32>,
    sink: Vec<f32>,
}

fn f16_plane(rng: &mut Lcg, rows: usize, scale: f32) -> Vec<u8> {
    (0..rows * D)
        .flat_map(|_| f16_bits(rng.gauss() * scale))
        .collect()
}

/// `[rows][8][4][34]`: f16 scale then 32 int8 per block.
fn q8_plane(rng: &mut Lcg, rows: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(rows * INKLING2_Q8_ROW_BYTES);
    for _ in 0..rows * KVH * 4 {
        let scale = 0.002 + 0.03 * (rng.unit() * 0.5 + 0.5);
        b.extend_from_slice(&f16_bits(scale));
        for _ in 0..32 {
            b.push((rng.gauss() * 40.0).clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    b
}

fn host_visit(rng: &mut Lcg, codec: Codec, ring: usize) -> HostVisit {
    let (k, v) = match codec {
        Codec::F16 => (
            (0..KVH).map(|_| f16_plane(rng, ring, 1.0)).collect(),
            (0..KVH).map(|_| f16_plane(rng, ring, 1.0)).collect(),
        ),
        Codec::Q8 => (vec![q8_plane(rng, ring)], vec![q8_plane(rng, ring)]),
    };
    HostVisit {
        ring,
        k,
        v,
        table: rng.vec(NREL * EXT, 0.5),
        sink: rng.vec(H, 1.0),
    }
}

struct DevVisit {
    ring: usize,
    k: Vec<GpuTensor>,
    v: Vec<GpuTensor>,
    table: GpuTensor,
    sink: GpuTensor,
}

fn dev_visit(gpu: &mut Gpu, h: &HostVisit) -> DevVisit {
    DevVisit {
        ring: h.ring,
        k: h.k.iter().map(|b| raw(gpu, b)).collect(),
        v: h.v.iter().map(|b| raw(gpu, b)).collect(),
        table: f32t(gpu, &h.table),
        sink: f32t(gpu, &h.sink),
    }
}

fn free_visit(gpu: &mut Gpu, v: DevVisit) {
    for t in v.k.into_iter().chain(v.v).chain([v.table, v.sink]) {
        gpu.free_tensor(t).unwrap();
    }
}

/// Re-read every device buffer of `v` and require it equal to the host copy.
fn visit_unchanged(gpu: &Gpu, v: &DevVisit, h: &HostVisit, ctx: &str) {
    for (i, (d, hb)) in v.k.iter().zip(&h.k).enumerate() {
        assert!(get(gpu, d) == *hb, "K plane {i} modified [{ctx}]");
    }
    for (i, (d, hb)) in v.v.iter().zip(&h.v).enumerate() {
        assert!(get(gpu, d) == *hb, "V plane {i} modified [{ctx}]");
    }
    assert!(
        get(gpu, &v.table) == f32_bytes(&h.table),
        "table modified [{ctx}]"
    );
    assert!(
        get(gpu, &v.sink) == f32_bytes(&h.sink),
        "sink modified [{ctx}]"
    );
}

/// q, rel, pos and the two scratch sets (arm 0 incumbent, arm 1 owned).
struct Common {
    q_host: Vec<f32>,
    rel_host: Vec<f32>,
    q: GpuTensor,
    rel: GpuTensor,
    pos: GpuTensor,
    lse: [GpuTensor; 2],
    oacc: [GpuTensor; 2],
    out: [GpuTensor; 2],
}

const LSE_WORDS: usize = MAX_SPLITS * H + GUARD;
const OACC_WORDS: usize = MAX_SPLITS * H * D + GUARD;
const OUT_WORDS: usize = H * D + GUARD;

impl Common {
    fn new(gpu: &mut Gpu, rng: &mut Lcg) -> Self {
        // q after the QK clip (|q| <= 4), rel after the rel clip (|rel| <= 1.5).
        let q_host: Vec<f32> = rng
            .vec(H * D, 1.5)
            .iter()
            .map(|x| x.clamp(-4.0, 4.0))
            .collect();
        let rel_host: Vec<f32> = rng
            .vec(H * NREL, 0.8)
            .iter()
            .map(|x| x.clamp(-1.5, 1.5))
            .collect();
        let z = |gpu: &mut Gpu, n: usize| f32t(gpu, &vec![0.0f32; n]);
        let lse = [z(gpu, LSE_WORDS), z(gpu, LSE_WORDS)];
        let oacc = [z(gpu, OACC_WORDS), z(gpu, OACC_WORDS)];
        let out = [z(gpu, OUT_WORDS), z(gpu, OUT_WORDS)];
        Self {
            q: f32t(gpu, &q_host),
            rel: f32t(gpu, &rel_host),
            q_host,
            rel_host,
            pos: raw(gpu, &pos_bytes(0)),
            lse,
            oacc,
            out,
        }
    }

    fn set_q(&mut self, gpu: &Gpu, q: &[f32]) {
        self.q_host = q.to_vec();
        put(gpu, &self.q, &f32_bytes(q));
    }

    fn set_rel(&mut self, gpu: &Gpu, rel: &[f32]) {
        self.rel_host = rel.to_vec();
        put(gpu, &self.rel, &f32_bytes(rel));
    }

    fn free(self, gpu: &mut Gpu) {
        let Common {
            q,
            rel,
            pos,
            lse,
            oacc,
            out,
            ..
        } = self;
        for t in [q, rel, pos].into_iter().chain(lse).chain(oacc).chain(out) {
            gpu.free_tensor(t).unwrap();
        }
    }
}

fn launch(
    gpu: &mut Gpu,
    owned: bool,
    codec: Codec,
    v: &DevVisit,
    c: &Common,
    ring: usize,
    cap: usize,
    arm: usize,
) {
    let a = Inkling2Fa2DecodePos {
        q: &c.q,
        k_cache: &v.k,
        v_cache: &v.v,
        rel: &c.rel,
        table: &v.table,
        sink: &v.sink,
        lse: &c.lse[arm],
        oacc: &c.oacc[arm],
        out: &c.out[arm],
        addr: Inkling2DecodeAddr {
            pos: &c.pos,
            ring_rows: ring as u32,
        },
        n_rel: NREL,
        n_extent: EXT,
        split_cap: cap,
    };
    let r = match (codec, owned) {
        (Codec::F16, false) => gpu.inkling2_attn_decode_fa2_pos(&a),
        (Codec::F16, true) => gpu.inkling2_attn_decode_fa2_pos_owned(&a),
        (Codec::Q8, false) => gpu.inkling2_attn_decode_fa2_pos_q8(&a),
        (Codec::Q8, true) => gpu.inkling2_attn_decode_fa2_pos_q8_owned(&a),
    };
    r.expect("fa2 pos launch");
}

#[derive(Default)]
struct Stats {
    cells: usize,
    words: u64,
    mismatched_words: u64,
    guard_violations: u64,
    own_launches: usize,
    first: Vec<String>,
}

impl Stats {
    fn note(&mut self, msg: String) {
        if self.first.len() < 8 {
            self.first.push(msg);
        }
    }
}

struct Poison {
    lse: Vec<u8>,
    oacc: Vec<u8>,
    out: Vec<u8>,
}

fn poison(tag: u32) -> Poison {
    Poison {
        lse: poison_f32(LSE_WORDS, tag),
        oacc: poison_f32(OACC_WORDS, tag),
        out: poison_f32(OUT_WORDS, tag),
    }
}

/// Word-compare two buffers; returns the number of differing words.
fn diff_words(a: &[u8], b: &[u8]) -> u64 {
    assert_eq!(a.len(), b.len());
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(x, y)| x != y)
        .count() as u64
}

/// Run one cell: both arms from identical poisoned scratch; compare everything.
/// Returns the mismatched words of the cell (also accumulated in `st`).
#[allow(clippy::too_many_arguments)]
fn cell(
    gpu: &mut Gpu,
    st: &mut Stats,
    codec: Codec,
    v: &DevVisit,
    c: &Common,
    pos: usize,
    cap: usize,
    ctx: &str,
) -> u64 {
    let ring = v.ring;
    let pz = poison(pos as u32 ^ ((cap as u32) << 16));
    put(gpu, &c.pos, &pos_bytes(pos));
    let mut res: Vec<[Vec<u8>; 3]> = Vec::new();
    for arm in 0..2 {
        put(gpu, &c.lse[arm], &pz.lse);
        put(gpu, &c.oacc[arm], &pz.oacc);
        put(gpu, &c.out[arm], &pz.out);
        launch(gpu, arm == 1, codec, v, c, ring, cap, arm);
        res.push([
            get(gpu, &c.lse[arm]),
            get(gpu, &c.oacc[arm]),
            get(gpu, &c.out[arm]),
        ]);
    }
    st.own_launches += 1;
    let mut bad = 0u64;
    for (i, name) in ["lse", "oacc", "out"].into_iter().enumerate() {
        let d = diff_words(&res[0][i], &res[1][i]);
        st.words += (res[0][i].len() / 4) as u64;
        if d != 0 {
            st.note(format!("[{ctx}] {name}: {d} words differ"));
        }
        bad += d;
    }
    st.mismatched_words += bad;
    // The owned arm touches nothing past the written region: the words past the
    // grid's `cap * records` and the guard stay the prefill pattern.
    let n = (pos + 1).min(ring);
    let live = inkling2_attn_fa2_splits(n, inkling2_attn_fa2_long_splits(&gpu.arch_caps)).min(cap);
    let past = |buf: &[u8], pat: &[u8], from_words: usize| {
        diff_words(&buf[from_words * 4..], &pat[from_words * 4..])
    };
    let gv = past(&res[1][0], &pz.lse, live * H)
        + past(&res[1][1], &pz.oacc, live * H * D)
        + past(&res[1][2], &pz.out, H * D);
    if gv != 0 {
        st.note(format!(
            "[{ctx}] owned wrote past its live region: {gv} words"
        ));
    }
    st.guard_violations += gv;
    st.cells += 1;
    bad + gv
}

fn bucket_cap(n_full: usize, ring: usize, long: usize) -> usize {
    let cuts = [128usize, 192, 2048, 4096, 8192];
    let hi = *cuts.iter().find(|&&c| n_full <= c).unwrap_or(&n_full);
    let lo = cuts
        .iter()
        .rev()
        .find(|&&c| c < n_full)
        .map_or(1, |&c| c + 1);
    (lo..=hi)
        .map(|n| inkling2_attn_fa2_splits(n.min(ring), long))
        .max()
        .unwrap()
}

fn positions(cap: usize) -> Vec<usize> {
    let mut p = vec![0usize, 1, 2, 62, 63, 64, 65, 127, 511, 512, 513, 1000];
    for r in [
        126..=130usize,
        190..=194,
        1022..=1026,
        2046..=2050,
        3071..=3073,
        4094..=4098,
        8190..=8194,
    ] {
        p.extend(r);
    }
    p.extend([cap - 3, cap - 2, cap - 1]);
    p.retain(|&x| x < cap);
    p.sort_unstable();
    p.dedup();
    p
}

fn is_global(visit: usize) -> bool {
    visit % 6 == 5
}

// ---------------------------------------------------------------------------
// oracle
// ---------------------------------------------------------------------------

fn main_matrix(gpu: &mut Gpu, st: &mut Stats, codec: Codec, cap: usize, rng: &mut Lcg) {
    let long = inkling2_attn_fa2_long_splits(&gpu.arch_caps);
    let hosts: Vec<HostVisit> = (0..VISITS)
        .map(|v| host_visit(rng, codec, if is_global(v) { cap } else { SWA_RING }))
        .collect();
    let devs: Vec<DevVisit> = hosts.iter().map(|h| dev_visit(gpu, h)).collect();
    let c = Common::new(gpu, rng);
    let before = st.mismatched_words + st.guard_violations;
    let pos_list = positions(cap);
    for (pi, &pos) in pos_list.iter().enumerate() {
        for (vi, dv) in devs.iter().enumerate() {
            let bc = bucket_cap(pos + 1, dv.ring, long);
            let n = (pos + 1).min(dv.ring);
            let mut caps = vec![bc.max(inkling2_attn_fa2_splits(n, long))];
            if (pi + vi) % 5 == 0 {
                caps.push(MAX_SPLITS);
            }
            for cp in caps {
                let ctx = format!(
                    "{codec:?} cap {cap} pos {pos} visit {vi} ring {} split_cap {cp}",
                    dv.ring
                );
                cell(gpu, st, codec, dv, &c, pos, cp, &ctx);
            }
        }
    }
    // Inputs are read only: every plane, table and sink, q, rel, pos unchanged.
    for (vi, (dv, hv)) in devs.iter().zip(&hosts).enumerate() {
        visit_unchanged(gpu, dv, hv, &format!("{codec:?} cap {cap} visit {vi}"));
    }
    assert!(get(gpu, &c.q) == f32_bytes(&c.q_host), "q modified");
    assert!(get(gpu, &c.rel) == f32_bytes(&c.rel_host), "rel modified");
    println!(
        "ORACLE {codec:?} cap {cap}: {} positions x {VISITS} visits, mismatched+guard words {}",
        pos_list.len(),
        st.mismatched_words + st.guard_violations - before
    );
    for d in devs {
        free_visit(gpu, d);
    }
    c.free(gpu);
}

/// Dirty rows past the live window (NaN planes), per position, one global and one SWA visit.
fn dirty_rows(gpu: &mut Gpu, st: &mut Stats, codec: Codec, rng: &mut Lcg) {
    let long = inkling2_attn_fa2_long_splits(&gpu.arch_caps);
    let c = Common::new(gpu, rng);
    let nan_f16 = 0x7e01u16.to_le_bytes();
    for ring in [2053usize, SWA_RING] {
        let base = host_visit(rng, codec, ring);
        for pos in [
            0usize, 1, 63, 64, 100, 127, 128, 190, 700, 1023, 1024, 1500, 2052,
        ] {
            if pos >= ring && ring == 2053 {
                continue;
            }
            let mut hv = base.clone();
            // Rows `pos + 1 ..` are never-written rows while the ring has not wrapped.
            let first_dirty = pos + 1;
            if first_dirty < ring {
                for r in first_dirty..ring {
                    for planes in [&mut hv.k, &mut hv.v] {
                        for pl in planes.iter_mut() {
                            match codec {
                                Codec::F16 => {
                                    for w in pl[r * D * 2..(r + 1) * D * 2].chunks_exact_mut(2) {
                                        w.copy_from_slice(&nan_f16);
                                    }
                                }
                                Codec::Q8 => {
                                    // NaN scales, saturated payload.
                                    let row = &mut pl[r * INKLING2_Q8_ROW_BYTES
                                        ..(r + 1) * INKLING2_Q8_ROW_BYTES];
                                    for blk in row.chunks_exact_mut(34) {
                                        blk[..2].copy_from_slice(&nan_f16);
                                        blk[2..].fill(0x80);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let dv = dev_visit(gpu, &hv);
            let n = (pos + 1).min(ring);
            let cp = bucket_cap(pos + 1, ring, long).max(inkling2_attn_fa2_splits(n, long));
            let ctx = format!("dirty {codec:?} ring {ring} pos {pos} split_cap {cp}");
            let bad = cell(gpu, st, codec, &dv, &c, pos, cp, &ctx);
            // Dirty rows are never read: the output stays finite in the incumbent arm.
            if first_dirty < ring {
                let out = get(gpu, &c.out[0]);
                let finite = out[..H * D * 4]
                    .chunks_exact(4)
                    .all(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]).is_finite());
                assert!(finite, "{ctx}: dirty rows reached the output");
            }
            assert_eq!(bad, 0, "{ctx}");
            free_visit(gpu, dv);
        }
    }
    c.free(gpu);
}

/// Nonfinite and signed-zero operands.
fn nonfinite(gpu: &mut Gpu, st: &mut Stats, codec: Codec, rng: &mut Lcg) {
    let long = inkling2_attn_fa2_long_splits(&gpu.arch_caps);
    let mut c = Common::new(gpu, rng);
    let q0 = c.q_host.clone();
    let rel0 = c.rel_host.clone();
    let poss = [0usize, 63, 64, 1023, 1024, 1500, 2052];

    // (name, host mutation of the visit, q, rel)
    type Mutator = Box<dyn Fn(&mut HostVisit, &mut Vec<f32>, &mut Vec<f32>)>;
    let mut cases: Vec<(&str, Mutator)> = Vec::new();
    match codec {
        Codec::F16 => {
            cases.push((
                "K all -0.0",
                Box::new(|h, _, _| {
                    h.k.iter_mut().for_each(|p| {
                        p.chunks_exact_mut(2)
                            .for_each(|w| w.copy_from_slice(&0x8000u16.to_le_bytes()))
                    })
                }),
            ));
            cases.push((
                "V all -0.0",
                Box::new(|h, _, _| {
                    h.v.iter_mut().for_each(|p| {
                        p.chunks_exact_mut(2)
                            .for_each(|w| w.copy_from_slice(&0x8000u16.to_le_bytes()))
                    })
                }),
            ));
            cases.push((
                "K and V all +0.0",
                Box::new(|h, _, _| h.k.iter_mut().chain(h.v.iter_mut()).for_each(|p| p.fill(0))),
            ));
            cases.push((
                "K +inf row 5 head 3",
                Box::new(|h, _, _| {
                    for r in [0usize, 5, 63] {
                        h.k[3][(r * D + 7) * 2..(r * D + 7) * 2 + 2]
                            .copy_from_slice(&0x7c00u16.to_le_bytes());
                    }
                }),
            ));
            cases.push((
                "K -inf and +inf",
                Box::new(|h, _, _| {
                    h.k[6][(2 * D + 9) * 2..(2 * D + 9) * 2 + 2]
                        .copy_from_slice(&0xfc00u16.to_le_bytes());
                    h.k[6][(2 * D + 10) * 2..(2 * D + 10) * 2 + 2]
                        .copy_from_slice(&0x7c00u16.to_le_bytes());
                }),
            ));
            cases.push((
                "V NaN row 7 head 1",
                Box::new(|h, _, _| {
                    for r in [0usize, 7, 64] {
                        h.v[1][(r * D + 3) * 2..(r * D + 3) * 2 + 2]
                            .copy_from_slice(&0x7e01u16.to_le_bytes());
                    }
                }),
            ));
            cases.push((
                "K and V subnormals",
                Box::new(|h, _, _| {
                    for (i, p) in h.k.iter_mut().chain(h.v.iter_mut()).enumerate() {
                        for (j, w) in p.chunks_exact_mut(2).enumerate() {
                            let m = ((i + j) % 1023 + 1) as u16;
                            w.copy_from_slice(
                                &(m | if j % 2 == 0 { 0 } else { 0x8000 }).to_le_bytes(),
                            );
                        }
                    }
                }),
            ));
        }
        Codec::Q8 => {
            cases.push((
                "scale NaN block row 5",
                Box::new(|h, _, _| {
                    for r in [0usize, 5, 63] {
                        let at = r * INKLING2_Q8_ROW_BYTES + 3 * 4 * 34 + 34;
                        h.k[0][at..at + 2].copy_from_slice(&0x7e01u16.to_le_bytes());
                    }
                }),
            ));
            cases.push((
                "V scale +inf",
                Box::new(|h, _, _| {
                    for r in [1usize, 64] {
                        let at = r * INKLING2_Q8_ROW_BYTES + 2 * 4 * 34;
                        h.v[0][at..at + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
                    }
                }),
            ));
            cases.push((
                "all scales -0.0",
                Box::new(|h, _, _| {
                    for p in h.k.iter_mut().chain(h.v.iter_mut()) {
                        for blk in p.chunks_exact_mut(34) {
                            blk[..2].copy_from_slice(&0x8000u16.to_le_bytes());
                        }
                    }
                }),
            ));
            cases.push((
                "scale 0 with int8 payload and int8 -128",
                Box::new(|h, _, _| {
                    for (i, p) in h.k.iter_mut().chain(h.v.iter_mut()).enumerate() {
                        for (j, blk) in p.chunks_exact_mut(34).enumerate() {
                            if (i + j) % 3 == 0 {
                                blk[..2].fill(0);
                            }
                            if j % 7 == 0 {
                                blk[2..].fill(0x80);
                            }
                        }
                    }
                }),
            ));
        }
    }
    // Operand-side nonfinite cases (both codecs).
    cases.push(("q head 4 NaN", Box::new(|_, q, _| q[4 * D + 17] = f32::NAN)));
    cases.push((
        "q head 0 -0.0 / +inf",
        Box::new(|_, q, _| {
            q[..D].fill(-0.0);
            q[D + 3] = f32::INFINITY;
        }),
    ));
    cases.push((
        "rel NaN head 2",
        Box::new(|_, _, r| r[2 * NREL + 3] = f32::NAN),
    ));
    cases.push((
        "rel -inf head 20",
        Box::new(|_, _, r| r[20 * NREL] = f32::NEG_INFINITY),
    ));
    cases.push((
        "table +inf / NaN",
        Box::new(|h, _, _| {
            h.table[5] = f32::INFINITY;
            h.table[EXT + 1] = f32::NAN;
            h.table[3 * EXT + 2] = f32::NEG_INFINITY;
        }),
    ));
    cases.push((
        "sink +inf head 5",
        Box::new(|h, _, _| h.sink[5] = f32::INFINITY),
    ));
    cases.push((
        "sink -inf head 9",
        Box::new(|h, _, _| h.sink[9] = f32::NEG_INFINITY),
    ));
    cases.push((
        "sink NaN head 23",
        Box::new(|h, _, _| h.sink[23] = f32::NAN),
    ));
    cases.push((
        "sink -0.0 and zero rel/table",
        Box::new(|h, _, r| {
            h.sink.fill(-0.0);
            h.table.fill(0.0);
            r.fill(-0.0);
        }),
    ));

    let mut total_bad = 0u64;
    for ring in [2053usize, SWA_RING] {
        let base = host_visit(rng, codec, ring);
        for (name, mutate) in &cases {
            let mut hv = base.clone();
            let mut q = q0.clone();
            let mut rel = rel0.clone();
            mutate(&mut hv, &mut q, &mut rel);
            c.set_q(gpu, &q);
            c.set_rel(gpu, &rel);
            let dv = dev_visit(gpu, &hv);
            for &pos in &poss {
                if ring == 2053 && pos >= ring {
                    continue;
                }
                let n = (pos + 1).min(ring);
                let cp = bucket_cap(pos + 1, ring, long).max(inkling2_attn_fa2_splits(n, long));
                let ctx = format!("nonfinite {codec:?} [{name}] ring {ring} pos {pos}");
                total_bad += cell(gpu, st, codec, &dv, &c, pos, cp, &ctx);
            }
            free_visit(gpu, dv);
        }
    }
    println!("ORACLE {codec:?} nonfinite/signed-zero: {} cases x {} positions x 2 rings, bad words {total_bad}", cases.len(), poss.len());
    assert_eq!(total_bad, 0);
    c.free(gpu);
}

/// Planted faults the comparison must catch: owned arm run on swapped head
/// planes (K head 2 <-> 5) and on a position shifted by one.
fn plants(gpu: &mut Gpu, codec: Codec, rng: &mut Lcg) -> usize {
    let long = inkling2_attn_fa2_long_splits(&gpu.arch_caps);
    let c = Common::new(gpu, rng);
    let ring = 2053usize;
    let hv = host_visit(rng, codec, ring);
    let mut swapped = hv.clone();
    match codec {
        Codec::F16 => swapped.k.swap(2, 5),
        Codec::Q8 => {
            let rows = ring;
            let pl = &mut swapped.k[0];
            for r in 0..rows {
                for b in 0..4 {
                    let a = r * INKLING2_Q8_ROW_BYTES + 2 * INKLING2_Q8_HEAD_BYTES + b * 34;
                    let z = r * INKLING2_Q8_ROW_BYTES + 5 * INKLING2_Q8_HEAD_BYTES + b * 34;
                    for i in 0..34 {
                        pl.swap(a + i, z + i);
                    }
                }
            }
        }
    }
    let good = dev_visit(gpu, &hv);
    let bad_dev = dev_visit(gpu, &swapped);
    let mut caught = 0usize;
    // Plant 1: owned launch on the swapped planes vs incumbent on the true ones.
    for pos in [100usize, 1500, 2052] {
        let n = (pos + 1).min(ring);
        let cp = bucket_cap(pos + 1, ring, long).max(inkling2_attn_fa2_splits(n, long));
        let pz = poison(pos as u32);
        put(gpu, &c.pos, &pos_bytes(pos));
        for arm in 0..2 {
            put(gpu, &c.lse[arm], &pz.lse);
            put(gpu, &c.oacc[arm], &pz.oacc);
            put(gpu, &c.out[arm], &pz.out);
        }
        launch(gpu, false, codec, &good, &c, ring, cp, 0);
        launch(gpu, true, codec, &bad_dev, &c, ring, cp, 1);
        let d = diff_words(&get(gpu, &c.out[0]), &get(gpu, &c.out[1]));
        println!("PLANT {codec:?} swapped K planes 2<->5 pos {pos}: {d} words differ");
        assert!(d > 0, "planted plane swap not caught at pos {pos}");
        caught += 1;
    }
    // Plant 2: owned arm one position later.
    for pos in [100usize, 1500] {
        let n = (pos + 1).min(ring);
        let cp = bucket_cap(pos + 2, ring, long).max(inkling2_attn_fa2_splits(n + 1, long));
        let pz = poison(7);
        for arm in 0..2 {
            put(gpu, &c.lse[arm], &pz.lse);
            put(gpu, &c.oacc[arm], &pz.oacc);
            put(gpu, &c.out[arm], &pz.out);
        }
        put(gpu, &c.pos, &pos_bytes(pos));
        launch(gpu, false, codec, &good, &c, ring, cp, 0);
        put(gpu, &c.pos, &pos_bytes(pos + 1));
        launch(gpu, true, codec, &good, &c, ring, cp, 1);
        let d = diff_words(&get(gpu, &c.out[0]), &get(gpu, &c.out[1]));
        println!(
            "PLANT {codec:?} shifted position {pos}->{}: {d} words differ",
            pos + 1
        );
        assert!(d > 0, "planted position shift not caught at pos {pos}");
        caught += 1;
    }
    // Negative control of the plant machinery: the unmodified pair is clean.
    let mut clean = Stats::default();
    let bad = cell(gpu, &mut clean, codec, &good, &c, 1500, 8, "plant control");
    assert_eq!(bad, 0, "control cell must be clean: {:?}", clean.first);
    free_visit(gpu, good);
    free_visit(gpu, bad_dev);
    c.free(gpu);
    caught
}

#[test]
#[ignore = "requires gfx1201"]
fn oracle() {
    let Some(mut gpu) = card() else { return };
    let caps: Vec<usize> = std::env::var("M4B2_CAPS")
        .ok()
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![2053, 4100, 8200]);
    let mut rng = Lcg(0x4d34_4232_5041_5254);
    let mut st = Stats::default();
    let mut planted = 0usize;
    for codec in [Codec::F16, Codec::Q8] {
        for &cap in &caps {
            main_matrix(&mut gpu, &mut st, codec, cap, &mut rng);
        }
        dirty_rows(&mut gpu, &mut st, codec, &mut rng);
        nonfinite(&mut gpu, &mut st, codec, &mut rng);
        planted += plants(&mut gpu, codec, &mut rng);
    }
    println!(
        "ORACLE-TOTAL cells {} owned launches {} words compared {} mismatched words {} guard/untouched violations {} plants caught {planted}",
        st.cells, st.own_launches, st.words, st.mismatched_words, st.guard_violations
    );
    for f in &st.first {
        println!("FIRST-FAIL {f}");
    }
    assert_eq!(st.mismatched_words, 0, "owned != incumbent: {:?}", st.first);
    assert_eq!(st.guard_violations, 0, "{:?}", st.first);
}

// ---------------------------------------------------------------------------
// launch records: the owned launcher issues the incumbent's launch
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
struct Rec {
    kernel: String,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    kernarg: Vec<u8>,
}

/// The launches the launcher issues, collected through the plan sink (the Redline recorder is not a Halo
/// facility); nothing runs.
fn record(gpu: &mut Gpu, body: impl FnOnce(&mut Gpu)) -> Vec<Rec> {
    let mut sink = PlanSink::default();
    gpu.with_plan_sink(&mut sink, |g| {
        body(g);
        Ok(())
    })
    .expect("plan collection");
    sink.ops
        .iter()
        .map(|op| match op {
            PlannedOp::Kernel(k) => Rec {
                kernel: k.symbol.clone(),
                grid: k.grid,
                block: k.block,
                shared: k.dynamic_lds,
                kernarg: k.kernarg.clone(),
            },
            other => panic!("planned a non-kernel op: {other:?}"),
        })
        .collect()
}

/// The owned launcher records exactly two launches, the owned partial then the
/// incumbent's merge, whose geometry, LDS and kernarg BYTES equal the incumbent
/// launcher's (same operands): the ABI is untouched and the incumbent launch is
/// still the one the PM4 tapes record. Each owned tape is also identical across
/// two positions of one bucket (a recording stays valid across the bucket).
#[test]
#[ignore = "requires gfx1201"]
fn launches_match_the_incumbent_kernargs() {
    let Some(mut gpu) = card() else { return };
    let long = inkling2_attn_fa2_long_splits(&gpu.arch_caps);
    let mut rng = Lcg(0x7265_636f_7264);
    for codec in [Codec::F16, Codec::Q8] {
        let c = Common::new(&mut gpu, &mut rng);
        for (ring, p1, p2) in [
            (SWA_RING, 300usize, 700usize),
            (SWA_RING, 1023, 1024),
            (2053, 200, 2000),
            (4100, 2049, 4095),
            (8200, 8193, 8199),
        ] {
            let hv = host_visit(&mut rng, codec, ring);
            let dv = dev_visit(&mut gpu, &hv);
            let cap = bucket_cap(p1 + 1, ring, long).max(bucket_cap(p2 + 1, ring, long));
            assert_eq!(
                bucket_cap(p1 + 1, ring, long),
                bucket_cap(p2 + 1, ring, long)
            );
            let mut own_tapes = Vec::new();
            for p in [p1, p2] {
                put(&gpu, &c.pos, &pos_bytes(p));
                // Load both modules outside the recording window.
                launch(&mut gpu, false, codec, &dv, &c, ring, cap, 0);
                launch(&mut gpu, true, codec, &dv, &c, ring, cap, 0);
                gpu.hip.device_synchronize().unwrap();
                let inc = record(&mut gpu, |g| launch(g, false, codec, &dv, &c, ring, cap, 0));
                let own = record(&mut gpu, |g| launch(g, true, codec, &dv, &c, ring, cap, 0));
                let ctx = format!("{codec:?} ring {ring} pos {p} cap {cap}");
                let (inc_partial, own_partial) = match codec {
                    Codec::F16 => (
                        INKLING2_ATTN_FA2_PARTIAL_POS,
                        INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201,
                    ),
                    Codec::Q8 => (
                        "inkling2_attn_fa2_partial_pos_gfx1201_q8",
                        INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8,
                    ),
                };
                let names = |t: &[Rec]| t.iter().map(|r| r.kernel.clone()).collect::<Vec<_>>();
                assert_eq!(
                    names(&inc),
                    [inc_partial, INKLING2_ATTN_FA2_MERGE_POS],
                    "{ctx}"
                );
                assert_eq!(
                    names(&own),
                    [own_partial, INKLING2_ATTN_FA2_MERGE_POS],
                    "{ctx}"
                );
                assert_eq!(own[0].grid, [cap as u32, 8, 1], "{ctx}");
                assert_eq!(own[0].block, [128, 1, 1], "{ctx}");
                for (i, o) in inc.iter().zip(&own) {
                    assert_eq!(
                        (i.grid, i.block, i.shared, &i.kernarg),
                        (o.grid, o.block, o.shared, &o.kernarg),
                        "{ctx}: {} vs {}",
                        i.kernel,
                        o.kernel
                    );
                    assert_eq!(i.kernarg.len() % 16, 0);
                }
                assert_eq!(own[0].kernarg.len(), 208, "200 B ABI padded to 16");
                own_tapes.push(own);
            }
            assert_eq!(
                own_tapes[0], own_tapes[1],
                "owned tape differs across positions of one bucket"
            );
            println!("RECORD {codec:?} ring {ring} pos {p1}/{p2} cap {cap}: owned == incumbent launch bytes");
            free_visit(&mut gpu, dv);
        }
        c.free(&mut gpu);
    }
}

// ---------------------------------------------------------------------------
// timing (info only)
// ---------------------------------------------------------------------------

fn us_per_call(gpu: &mut Gpu, iters: usize, mut f: impl FnMut(&mut Gpu)) -> f64 {
    for _ in 0..8 {
        f(gpu);
    }
    gpu.hip.device_synchronize().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..iters {
        f(gpu);
    }
    gpu.hip.device_synchronize().unwrap();
    t.elapsed().as_secs_f64() * 1e6 / iters as f64
}

#[test]
#[ignore = "requires gfx1201 (timing, info only)"]
fn time() {
    let Some(mut gpu) = card() else { return };
    let long = inkling2_attn_fa2_long_splits(&gpu.arch_caps);
    let mut rng = Lcg(0x7469_6d65);
    let iters: usize = std::env::var("M4B2_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(400);
    for codec in [Codec::F16, Codec::Q8] {
        let c = Common::new(&mut gpu, &mut rng);
        for (ring, pos) in [
            (2053usize, 127usize),
            (2053, 2052),
            (4100, 4099),
            (8200, 8199),
            (SWA_RING, 5000),
        ] {
            let hv = host_visit(&mut rng, codec, ring);
            let dv = dev_visit(&mut gpu, &hv);
            put(&gpu, &c.pos, &pos_bytes(pos));
            let n = (pos + 1).min(ring);
            let cp = bucket_cap(pos + 1, ring, long).max(inkling2_attn_fa2_splits(n, long));
            let mut inc = Vec::new();
            let mut own = Vec::new();
            for rep in 0..6 {
                let mut run = |owned: bool, gpu: &mut Gpu| {
                    us_per_call(gpu, iters, |g| {
                        launch(g, owned, codec, &dv, &c, ring, cp, owned as usize)
                    })
                };
                // ABBA
                if rep % 2 == 0 {
                    inc.push(run(false, &mut gpu));
                    own.push(run(true, &mut gpu));
                } else {
                    own.push(run(true, &mut gpu));
                    inc.push(run(false, &mut gpu));
                }
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                (v[2] + v[3]) / 2.0
            };
            println!(
                "TIME {codec:?} ring {ring} pos {pos} split_cap {cp}: incumbent {:.2} us, owned {:.2} us (partial+merge launcher, median of 6 x {iters})",
                med(&mut inc),
                med(&mut own)
            );
            free_visit(&mut gpu, dv);
        }
        c.free(&mut gpu);
    }
}
