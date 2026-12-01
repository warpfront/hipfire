// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware oracle (exact gfx1151, Halo slice-D W6): the owned flat segs GEMV
//! (`inkling2_fz_gemv_mq4v2_segs_flat`, selected by the owned Halo scope) against the incumbent
//! `inkling2_fz_gemv_mq4v2_segs` (by-value segment table), through the same launcher
//! `Gpu::inkling2_fz_gemv_segs`, on the same operands.
//!
//! The segs launch is the same symbol, shape and kernarg image in the F16 and the Q8 frozen body (the
//! KV codec does not enter it: the two bodies differ in the KV writers and the FA2 partial), so one
//! operand family covers both; the test says so instead of repeating itself.
//!
//! Every output word of every segment's `y` (plus `GUARD` poisoned words past the live rows) is compared
//! bit for bit; every `y` is NaN-poisoned before each arm, so a missing or stray write cannot match. All
//! inputs (weights, activations) are re-read after each arm and must be unchanged. Cases:
//!
//! * the five real projections of a visit (q, k, v, rel, gate: 3072/1024/1024/384/3072 rows, K 2304) on
//!   every weight x activation data class pair (random, wide dynamic range, denormals / extremes,
//!   non-finite headers),
//! * every prefix of the five segments, K in {256, 2304, 4608}, and ragged row counts (odd, one row).
//!
//! Plants the comparison must catch: segment activations swapped between two equal-row segments, the last
//! segment omitted from the owned launch, and one flipped output bit. A launch-record test pins that the
//! two arms issue the same grid, block, dynamic LDS and kernarg bytes (only the symbol differs).
//!
//! `#[ignore]`d: needs an exact gfx1151 card. Run through the GPU fabric, one thread:
//!
//!   cargo test -p rdna-compute --release --test inkling2_segs_flat_hw -- --ignored --nocapture --test-threads=1

use std::sync::Arc;

use rdna_compute::inkling2_fuse_row::{
    FzGemvSeg, INKLING2_FZ_GEMV_SEGS, INKLING2_FZ_GEMV_SEGS_FLAT,
};
use rdna_compute::owned_subst::{OwnedSubstSet, OwnedTables};
use rdna_compute::plan_sink::{PlanSink, PlannedOp};
use rdna_compute::{Gpu, GpuTensor};

/// Poisoned words past the live rows of every `y`.
const GUARD: usize = 64;
const REAL_ROWS: [usize; 5] = [3072, 1024, 1024, 384, 3072];
const REAL_K: usize = 2304;
const CLASSES: usize = 4;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

fn halo() -> Option<Gpu> {
    let gpu = Gpu::init().expect("GPU required");
    if gpu.arch != "gfx1151" || !gpu.arch_caps.is_gfx1151() {
        eprintln!("skip: {} is not exact gfx1151", gpu.arch);
        return None;
    }
    Some(gpu)
}

/// MQ4-G256-v2 weights `[m, k]`: 136 B per group, f32 scale + f32 zero header then 128 nibble bytes.
/// Data class: 0 plain, 1 wide dynamic range, 2 denormals / extremes, 3 non-finite headers in some groups.
fn weights(g: &mut Lcg, class: usize, m: usize, k: usize) -> Vec<u8> {
    let groups = m * (k / 256);
    let mut out = Vec::with_capacity(groups * 136);
    for i in 0..groups {
        let (scale, zero): (f32, f32) = match class {
            0 => (g.unit() * 0.05, g.unit() * 0.4),
            1 => {
                let e = (g.next() % 24) as i32 - 12;
                (g.unit() * 2f32.powi(e), g.unit() * 2f32.powi(e + 3))
            }
            2 => [
                (1.0e-39, -1.0e-39),
                (65504.0, 3.0e38),
                (0.0, -0.0),
                (f32::MIN_POSITIVE, 1.0e-30),
            ][(g.next() % 4) as usize],
            _ => {
                if i % 97 == 7 {
                    [
                        (f32::NAN, 0.0),
                        (f32::INFINITY, 1.0),
                        (1.0, f32::NEG_INFINITY),
                    ][(i / 97) % 3]
                } else {
                    (g.unit() * 0.05, g.unit() * 0.4)
                }
            }
        };
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend_from_slice(&zero.to_le_bytes());
        for _ in 0..128 {
            out.push(g.next() as u8);
        }
    }
    out
}

fn activations(g: &mut Lcg, class: usize, k: usize) -> Vec<f32> {
    (0..k)
        .map(|_| match class {
            0 => g.unit(),
            1 => g.unit() * 2f32.powi((g.next() % 40) as i32 - 20),
            2 => [65504.0f32, -65504.0, 1.0e-39, -1.0e-39, 0.0, -0.0, 3.0e38]
                [(g.next() % 7) as usize],
            _ => {
                if g.next() % 211 == 0 {
                    [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][(g.next() % 3) as usize]
                } else {
                    g.unit()
                }
            }
        })
        .collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

fn poison(len: usize, tag: u32) -> Vec<u8> {
    (0..len as u32)
        .flat_map(|i| {
            (0x7fc0_0000u32 | ((i.wrapping_mul(2654435761) ^ tag) & 0x003f_ffff)).to_le_bytes()
        })
        .collect()
}

struct Seg {
    m: usize,
    w: GpuTensor,
    x: GpuTensor,
    y: GpuTensor,
    w_host: Vec<u8>,
    x_host: Vec<u8>,
}

fn make_segs(
    gpu: &mut Gpu,
    g: &mut Lcg,
    rows: &[usize],
    k: usize,
    wc: usize,
    xc: usize,
) -> Vec<Seg> {
    rows.iter()
        .enumerate()
        .map(|(i, &m)| {
            let w_host = weights(g, (wc + i) % CLASSES, m, k);
            let x_host = f32_bytes(&activations(g, (xc + i) % CLASSES, k));
            Seg {
                m,
                w: gpu.upload_raw(&w_host, &[w_host.len()]).expect("w"),
                x: gpu.upload_raw(&x_host, &[x_host.len()]).expect("x"),
                y: gpu
                    .upload_raw(&poison(m + GUARD, 1), &[(m + GUARD) * 4])
                    .expect("y"),
                w_host,
                x_host,
            }
        })
        .collect()
}

fn dtoh(gpu: &Gpu, t: &GpuTensor) -> Vec<u8> {
    gpu.hip.device_synchronize().expect("sync");
    gpu.download_raw_bytes(t).expect("dtoh")
}

fn repoison(gpu: &Gpu, segs: &[Seg], tag: u32) {
    for s in segs {
        gpu.memcpy_htod_auto(&s.y.buf, &poison(s.m + GUARD, tag))
            .expect("poison");
    }
    gpu.hip.device_synchronize().expect("sync");
}

/// One launch of the segs launcher over `order` (indices into `segs`) with segment `i`'s activations taken
/// from `xs[i]`. `owned` enters the Halo scope around the launch.
fn launch(
    gpu: &mut Gpu,
    tables: &Arc<OwnedTables>,
    owned: bool,
    segs: &[Seg],
    order: &[usize],
    xs: &[usize],
    k: usize,
) {
    let v: Vec<FzGemvSeg<'_>> = order
        .iter()
        .map(|&i| FzGemvSeg {
            w: &segs[i].w,
            x_rot: &segs[xs[i]].x,
            y: &segs[i].y,
            m: segs[i].m,
        })
        .collect();
    let _scope = owned.then(|| {
        gpu.owned_subst_enter(OwnedSubstSet::HALO, Arc::clone(tables))
            .expect("enter the Halo owned scope")
    });
    gpu.inkling2_fz_gemv_segs(&v, k).expect("segs launch");
    drop(_scope);
    gpu.hip.device_synchronize().expect("sync");
}

#[derive(Default)]
struct Stats {
    cases: usize,
    words: usize,
    mismatched: usize,
    unwritten: usize,
    guard_bad: usize,
    inputs_modified: usize,
    nonfinite: usize,
    first: Option<String>,
}

fn run_case(
    gpu: &mut Gpu,
    tables: &Arc<OwnedTables>,
    st: &mut Stats,
    name: &str,
    segs: &[Seg],
    k: usize,
) {
    let n = segs.len();
    let order: Vec<usize> = (0..n).collect();
    let id: Vec<usize> = (0..n).collect();
    let mut outs: [Vec<Vec<u8>>; 2] = [Vec::new(), Vec::new()];
    for (arm, owned) in [false, true].into_iter().enumerate() {
        repoison(gpu, segs, 0x1000 + arm as u32);
        launch(gpu, tables, owned, segs, &order, &id, k);
        outs[arm] = segs.iter().map(|s| dtoh(gpu, &s.y)).collect();
        for s in segs {
            if dtoh(gpu, &s.w) != s.w_host || dtoh(gpu, &s.x) != s.x_host {
                st.inputs_modified += 1;
            }
        }
    }
    st.cases += 1;
    for (i, s) in segs.iter().enumerate() {
        let (a, b) = (&outs[0][i], &outs[1][i]);
        let live = s.m * 4;
        st.words += s.m;
        for w in 0..s.m {
            let (wa, wb) = (&a[w * 4..w * 4 + 4], &b[w * 4..w * 4 + 4]);
            if wa != wb {
                st.mismatched += 1;
                st.first.get_or_insert_with(|| {
                    format!("{name} seg {i} row {w}: incumbent {wa:02x?} owned {wb:02x?}")
                });
            }
            let f = f32::from_le_bytes(wb.try_into().unwrap());
            if !f.is_finite() {
                st.nonfinite += 1;
            }
            // Both arms were poisoned with a tag-dependent NaN: a word still equal to its poison was
            // never written by that arm.
            if wb == &poison(s.m + GUARD, 0x1001)[w * 4..w * 4 + 4] {
                st.unwritten += 1;
            }
        }
        // Guard words past the live rows keep their poison in both arms.
        if a[live..] != poison(s.m + GUARD, 0x1000)[live..]
            || b[live..] != poison(s.m + GUARD, 0x1001)[live..]
        {
            st.guard_bad += 1;
        }
    }
}

/// Plants the oracle must catch: returns how many of the three differ.
fn plants(gpu: &mut Gpu, tables: &Arc<OwnedTables>, g: &mut Lcg) -> usize {
    let segs = make_segs(gpu, g, &REAL_ROWS, REAL_K, 0, 0);
    let n = segs.len();
    let order: Vec<usize> = (0..n).collect();
    let id: Vec<usize> = (0..n).collect();
    let read = |gpu: &Gpu, segs: &[Seg]| -> Vec<Vec<u8>> {
        segs.iter().map(|s| dtoh(gpu, &s.y)).collect()
    };
    repoison(gpu, &segs, 7);
    launch(gpu, tables, false, &segs, &order, &id, REAL_K);
    let reference = read(gpu, &segs);
    let mut caught = 0;
    // 1. activations of segments 0 and 4 (both 3072 rows) swapped on the owned arm.
    repoison(gpu, &segs, 7);
    let mut xs = id.clone();
    xs.swap(0, 4);
    launch(gpu, tables, true, &segs, &order, &xs, REAL_K);
    if read(gpu, &segs) != reference {
        caught += 1;
    } else {
        eprintln!("PLANT 1 (swapped activations) NOT caught");
    }
    // 2. the last segment omitted from the owned launch.
    repoison(gpu, &segs, 7);
    launch(gpu, tables, true, &segs, &order[..n - 1], &id, REAL_K);
    if read(gpu, &segs) != reference {
        caught += 1;
    } else {
        eprintln!("PLANT 2 (omitted segment) NOT caught");
    }
    // 3. one flipped output bit after a correct owned launch.
    repoison(gpu, &segs, 7);
    launch(gpu, tables, true, &segs, &order, &id, REAL_K);
    let mut flipped = read(gpu, &segs);
    flipped[2][5 * 4 + 1] ^= 0x10;
    if flipped != reference {
        caught += 1;
    } else {
        eprintln!("PLANT 3 (flipped bit) NOT caught");
    }
    // The unplanted owned launch itself must match, so the plants above are the only difference.
    assert_eq!(
        read(gpu, &segs),
        reference,
        "control: the unplanted owned launch must equal the incumbent"
    );
    caught
}

#[test]
#[ignore = "requires exact gfx1151"]
fn segs_flat_is_bitwise_the_incumbent_gfx1151() {
    let Some(mut gpu) = halo() else { return };
    let tables = gpu.owned_subst_register().expect("owned registration");
    let mut g = Lcg(0x5e65_0000_0001);
    let mut st = Stats::default();

    // The five real projections on every weight x activation class pair.
    for wc in 0..CLASSES {
        for xc in 0..CLASSES {
            let segs = make_segs(&mut gpu, &mut g, &REAL_ROWS, REAL_K, wc, xc);
            run_case(
                &mut gpu,
                &tables,
                &mut st,
                &format!("real w{wc} x{xc}"),
                &segs,
                REAL_K,
            );
        }
    }
    // Prefixes of the five segments and other K.
    for k in [256usize, 2304, 4608] {
        for n in 1..=REAL_ROWS.len() {
            let segs = make_segs(&mut gpu, &mut g, &REAL_ROWS[..n], k, n, 0);
            run_case(&mut gpu, &tables, &mut st, &format!("k{k} n{n}"), &segs, k);
        }
    }
    // Ragged rows: odd counts and a single row (the second row of a block is masked).
    for rows in [[1usize, 3, 5, 7, 2049], [3071, 1, 1023, 383, 3]] {
        let segs = make_segs(&mut gpu, &mut g, &rows, REAL_K, 0, 1);
        run_case(
            &mut gpu,
            &tables,
            &mut st,
            &format!("ragged {rows:?}"),
            &segs,
            REAL_K,
        );
    }
    let caught = plants(&mut gpu, &tables, &mut g);
    println!(
        "SEGS-FLAT ORACLE cases {} words {} mismatches={} unwritten_words={} guard_violations={} modified_inputs={} nonfinite_words {} plants_caught {caught}/3",
        st.cases, st.words, st.mismatched, st.unwritten, st.guard_bad, st.inputs_modified, st.nonfinite
    );
    assert_eq!(st.mismatched, 0, "owned != incumbent: {:?}", st.first);
    assert_eq!(st.unwritten, 0);
    assert_eq!(st.guard_bad, 0);
    assert_eq!(st.inputs_modified, 0);
    assert_eq!(caught, 3, "every plant must be caught");
}

#[derive(Debug, PartialEq)]
struct Rec {
    symbol: String,
    grid: [u32; 3],
    block: [u32; 3],
    lds: u32,
    kernarg: Vec<u8>,
}

fn plan(gpu: &mut Gpu, tables: &Arc<OwnedTables>, owned: bool, segs: &[Seg], k: usize) -> Vec<Rec> {
    let order: Vec<usize> = (0..segs.len()).collect();
    // Load the module outside plan mode (a module load is refused inside it).
    launch(gpu, tables, owned, segs, &order, &order, k);
    let mut sink = PlanSink::default();
    let _scope = owned.then(|| {
        gpu.owned_subst_enter(OwnedSubstSet::HALO, Arc::clone(tables))
            .expect("enter the Halo owned scope")
    });
    gpu.with_plan_sink(&mut sink, |g| {
        let v: Vec<FzGemvSeg<'_>> = order
            .iter()
            .map(|&i| FzGemvSeg {
                w: &segs[i].w,
                x_rot: &segs[i].x,
                y: &segs[i].y,
                m: segs[i].m,
            })
            .collect();
        g.inkling2_fz_gemv_segs(&v, k)
    })
    .expect("plan collection");
    drop(_scope);
    sink.ops
        .iter()
        .map(|op| match op {
            PlannedOp::Kernel(kn) => Rec {
                symbol: kn.symbol.clone(),
                grid: kn.grid,
                block: kn.block,
                lds: kn.dynamic_lds,
                kernarg: kn.kernarg.clone(),
            },
            other => panic!("segs planned a non-kernel op: {other:?}"),
        })
        .collect()
}

#[test]
#[ignore = "requires exact gfx1151"]
fn segs_flat_launch_carries_the_incumbent_kernarg_gfx1151() {
    let Some(mut gpu) = halo() else { return };
    let tables = gpu.owned_subst_register().expect("owned registration");
    let mut g = Lcg(0x5e65_0000_0002);
    let segs = make_segs(&mut gpu, &mut g, &REAL_ROWS, REAL_K, 0, 0);
    let inc = plan(&mut gpu, &tables, false, &segs, REAL_K);
    let own = plan(&mut gpu, &tables, true, &segs, REAL_K);
    assert_eq!((inc.len(), own.len()), (1, 1));
    assert_eq!(inc[0].symbol, INKLING2_FZ_GEMV_SEGS);
    assert_eq!(own[0].symbol, INKLING2_FZ_GEMV_SEGS_FLAT);
    assert_eq!(inc[0].grid, own[0].grid);
    assert_eq!(inc[0].block, own[0].block);
    assert_eq!(inc[0].lds, own[0].lds);
    assert_eq!(inc[0].kernarg, own[0].kernarg, "kernarg image differs");
    assert_eq!(own[0].kernarg.len(), 240, "228 B ABI padded to 16");
    println!(
        "SEGS-FLAT RECORD grid {:?} block {:?} lds {} kernarg {} B equal, symbols {} vs {}",
        own[0].grid,
        own[0].block,
        own[0].lds,
        own[0].kernarg.len(),
        inc[0].symbol,
        own[0].symbol
    );
}

fn pass_us(gpu: &mut Gpu, launches: &[Rec]) -> f64 {
    const BATCH: usize = 64;
    const SAMPLES: usize = 40;
    let pass = |gpu: &mut Gpu| {
        for r in launches {
            gpu.launch_kernel_blob(&r.symbol, r.grid, r.block, r.lds, &mut r.kernarg.clone())
                .expect("launch");
        }
    };
    for _ in 0..8 {
        pass(gpu);
    }
    gpu.hip.device_synchronize().unwrap();
    let start = gpu.hip.event_create().unwrap();
    let stop = gpu.hip.event_create().unwrap();
    let mut s = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        gpu.hip.event_record(&start, None).unwrap();
        for _ in 0..BATCH {
            pass(gpu);
        }
        gpu.hip.event_record(&stop, None).unwrap();
        gpu.hip.event_synchronize(&stop).unwrap();
        s.push(gpu.hip.event_elapsed_ms(&start, &stop).unwrap() as f64 * 1000.0 / BATCH as f64);
    }
    gpu.hip.event_destroy(start).unwrap();
    gpu.hip.event_destroy(stop).unwrap();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// Kernel microseconds of the five-projection launch, incumbent vs flat, hot back to back, ABBA. Information
/// only; run in three fresh processes.
#[test]
#[ignore = "requires exact gfx1151 (timing, info only)"]
fn segs_flat_kernel_us_info_gfx1151() {
    let Some(mut gpu) = halo() else { return };
    let tables = gpu.owned_subst_register().expect("owned registration");
    let mut g = Lcg(0x5e65_0000_0003);
    let segs = make_segs(&mut gpu, &mut g, &REAL_ROWS, REAL_K, 0, 0);
    let inc = plan(&mut gpu, &tables, false, &segs, REAL_K);
    let own = plan(&mut gpu, &tables, true, &segs, REAL_K);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..3 {
        a.push(pass_us(&mut gpu, &inc));
        b.push(pass_us(&mut gpu, &own));
        b.push(pass_us(&mut gpu, &own));
        a.push(pass_us(&mut gpu, &inc));
    }
    a.sort_by(f64::total_cmp);
    b.sort_by(f64::total_cmp);
    println!(
        "segs kernel us (median of 6 x 40 x 64 back-to-back, five projections K 2304): incumbent {:.2} | flat {:.2}",
        a[a.len() / 2],
        b[b.len() / 2]
    );
}
