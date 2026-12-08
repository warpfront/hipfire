// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! A/B byte oracle and timer of the gfx1201 dispatch-cliff pad (`dispatch_cliff`).
//!
//! For every audited launch shape below the example runs the production launcher with the pad
//! switched off and on and compares, word for word, the live output and the 64 guard words on each
//! side of it (a stray store of the extra workgroup lands in a guard and fails the run). It then
//! times the launch eager (HIP stream, `n` back-to-back launches on a ring of weight copies) and
//! as one retained PM4 body (the launches recorded with the manual PM4 controller, lowered, and
//! replayed), pad off and on, and compares the replayed outputs with the eager unpadded ones.
//!
//!   cargo run --release -p rdna-compute --features lab --example dispatch_cliff_pad -- [--reps N]
//!
//! Exit nonzero on any mismatch or on a non-gfx1201 device. Timing is diagnostic only.

use rdna_compute::dispatch_cliff::lab_set_disabled;
use rdna_compute::replay::{ReplayBackendRequest, ReplayController, ReplayQuiescence};
use rdna_compute::tensor_ops::{hyper_read_projected, hyper_write, HyperReadProjected, HyperWrite};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::time::Instant;

const GUARD: usize = 64;
const SENTINEL: u32 = 0x7fc0_beef;
const RING: usize = 24;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32
    }
}

fn upload_f32(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut t = gpu.alloc_tensor(&[bytes.len()], DType::Raw).expect("alloc");
    gpu.hip.memcpy_htod(&t.buf, &bytes).expect("htod");
    t.dtype = DType::F32;
    t.shape = vec![v.len()];
    t
}

fn upload_raw(gpu: &mut Gpu, bytes: &[u8]) -> GpuTensor {
    let t = gpu.alloc_tensor(&[bytes.len()], DType::Raw).expect("alloc");
    gpu.hip.memcpy_htod(&t.buf, bytes).expect("htod");
    t
}

fn rand_f32(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.unit() * 2.0 - 1.0) * scale).collect()
}

/// `[GUARD][n][GUARD]` F32 output; `live` is the window the launcher sees.
struct Out {
    whole: GpuTensor,
    live: GpuTensor,
    n: usize,
}

fn alloc_out(gpu: &mut Gpu, n: usize) -> Out {
    let whole = gpu
        .alloc_tensor(&[n + 2 * GUARD], DType::F32)
        .expect("alloc out");
    let live = whole.sub_offset(GUARD, n);
    let o = Out { whole, live, n };
    reset(gpu, &o);
    o
}

fn reset(gpu: &Gpu, o: &Out) {
    gpu.hip.device_synchronize().expect("sync");
    let bytes: Vec<u8> = (0..o.n + 2 * GUARD)
        .flat_map(|_| SENTINEL.to_le_bytes())
        .collect();
    gpu.hip.memcpy_htod(&o.whole.buf, &bytes).expect("reset");
}

fn fetch(gpu: &Gpu, o: &Out) -> Vec<u32> {
    gpu.hip.device_synchronize().expect("sync");
    gpu.download_f32(&o.whole)
        .expect("download")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

struct Case<'a> {
    name: String,
    threads: usize,
    outs: Vec<&'a Out>,
    /// One launch of the case; `i` selects the weight copy of the ring.
    launch: Box<dyn FnMut(&mut Gpu, usize) + 'a>,
}

fn timed_eager(gpu: &mut Gpu, c: &mut Case, reps: usize) -> f64 {
    let n = RING * 12;
    for i in 0..RING {
        (c.launch)(gpu, i);
    }
    gpu.hip.device_synchronize().expect("sync");
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        for i in 0..n {
            (c.launch)(gpu, i);
        }
        gpu.hip.device_synchronize().expect("sync");
        best = best.min(t.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    best
}

/// Record `n` launches with the manual PM4 controller, lower them, replay the body `reps` times;
/// returns (best us per launch, output words after one replay from poisoned outputs).
fn pm4_run(
    gpu: &mut Gpu,
    c: &mut Case,
    n: usize,
    reps: usize,
) -> Result<(f64, Vec<Vec<u32>>), String> {
    gpu.replay = ReplayController::new(ReplayBackendRequest::Hip);
    for i in 0..RING {
        (c.launch)(gpu, i); // load every kernel before the capture opens
    }
    gpu.hip.device_synchronize().expect("sync");
    gpu.replay = ReplayController::new_manual_pm4();
    gpu.replay.set_forward_eligible(true);
    gpu.replay.begin_capture().map_err(|e| e.to_string())?;
    for i in 0..n {
        (c.launch)(gpu, i);
    }
    gpu.replay.finish_capture().map_err(|e| e.to_string())?;
    gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))?;
    let (dispatches, _, _) = gpu
        .replay
        .prepare_pm4_prefix(gpu.device_id as usize, n)
        .map_err(|e| format!("prepare_pm4_prefix: {e}"))?;
    if dispatches != n || !gpu.replay.prepared_pm4_plan_ready() {
        return Err(format!("PM4 prepare census {dispatches}/{n}"));
    }
    for o in &c.outs {
        reset(gpu, o);
    }
    let replay = |gpu: &mut Gpu| -> Result<(), String> {
        // SAFETY: every captured operand stays allocated and unmoved until after synchronisation.
        match unsafe { gpu.replay.replay_pm4_checked(0) } {
            Ok(_) => Ok(()),
            Err(f) => Err(format!(
                "PM4 replay: {}; quiescence proven {}",
                f.error,
                f.quiescence == ReplayQuiescence::Proven
            )),
        }
    };
    replay(gpu)?;
    gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))?;
    let words: Vec<Vec<u32>> = c.outs.iter().map(|o| fetch(gpu, o)).collect();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        replay(gpu)?;
        gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))?;
        best = best.min(t.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    gpu.replay = ReplayController::new(ReplayBackendRequest::Hip);
    Ok((best, words))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let reps: usize = args
        .iter()
        .position(|a| a == "--reps")
        .and_then(|i| args.get(i + 1))
        .map_or(7, |s| s.parse().expect("--reps"));
    let mut gpu = Gpu::init().expect("gpu init");
    println!("arch={} device={}", gpu.arch, gpu.device_id);
    if !gpu.arch_caps.is_gfx1201() {
        println!("FAIL: the pad is gfx1201-only");
        std::process::exit(2);
    }
    let mut rng = Rng(0x5eed_c11f);
    let mut failures = 0usize;

    // ---- operands -------------------------------------------------------------------------
    // HC write, DFlash R8 shape: 8 rows x 4 branches x 2048 hidden.
    const BR: usize = 4;
    const HID: usize = 2048;
    let wide = BR * HID;
    let hw_rows = 8;
    let hw_input = upload_f32(&mut gpu, &rand_f32(&mut rng, hw_rows * wide, 1.0));
    let hw_norm = upload_f32(&mut gpu, &rand_f32(&mut rng, hw_rows * wide, 1.0));
    let hw_mixed = upload_f32(&mut gpu, &rand_f32(&mut rng, hw_rows * HID, 1.0));
    let hw_gates = upload_f32(&mut gpu, &rand_f32(&mut rng, hw_rows * BR, 2.0));
    let hw_out = alloc_out(&mut gpu, hw_rows * wide);
    // HC read (hidden-only grid vs the former full-width grid)
    let hr_up = upload_f32(&mut gpu, &rand_f32(&mut rng, hw_rows * wide, 2.0));
    let hr_norm_w = {
        let bytes: Vec<u8> = (0..wide).flat_map(|_| 0x3f80u16.to_le_bytes()).collect();
        let mut t = upload_raw(&mut gpu, &bytes);
        t.dtype = DType::BF16;
        t.shape = vec![wide];
        t
    };
    let hr_normalized = upload_f32(&mut gpu, &rand_f32(&mut rng, hw_rows * wide, 1.0));
    let hr_mixed = alloc_out(&mut gpu, hw_rows * HID);
    // add_f32 at 65536 elements
    let ad_a = upload_f32(&mut gpu, &rand_f32(&mut rng, 65536, 1.0));
    let ad_b = upload_f32(&mut gpu, &rand_f32(&mut rng, 65536, 1.0));
    let ad_c = alloc_out(&mut gpu, 65536);

    // ---- cases ------------------------------------------------------------------------------
    let mut cases: Vec<Case> = Vec::new();
    {
        let (i, n, m, g, o) = (&hw_input, &hw_norm, &hw_mixed, &hw_gates, &hw_out);
        cases.push(Case {
            name: "hyper_write_f32 R8 (4x2048)".into(),
            threads: hw_rows * wide,
            outs: vec![o],
            launch: Box::new(move |gpu, _| {
                hyper_write(
                    gpu,
                    &HyperWrite {
                        input: i,
                        normalized: n,
                        mixed: m,
                        gates: g,
                        output: &o.live,
                        branches: BR,
                        hidden: HID,
                        state_bf16: false,
                    },
                )
                .expect("hyper_write")
            }),
        });
    }
    {
        let (i, w, u, n, o) = (&hw_input, &hr_norm_w, &hr_up, &hr_normalized, &hr_mixed);
        cases.push(Case {
            name: "hyper_read_projected_f32 R8 (hidden-only grid, pad n/a)".into(),
            threads: hw_rows * HID,
            outs: vec![o],
            launch: Box::new(move |gpu, _| {
                hyper_read_projected(
                    gpu,
                    &HyperReadProjected {
                        input: i,
                        norm_weight: w,
                        up: u,
                        normalized: n,
                        mixed: &o.live,
                        branches: BR,
                        hidden: HID,
                    },
                )
                .expect("hyper_read_projected")
            }),
        });
    }
    {
        let (a, b, c) = (&ad_a, &ad_b, &ad_c);
        cases.push(Case {
            name: "add_f32 65536".into(),
            threads: 65536,
            outs: vec![c],
            launch: Box::new(move |gpu, _| gpu.add_f32(a, b, &c.live).expect("add_f32")),
        });
    }

    // ---- run --------------------------------------------------------------------------------
    println!(
        "{:<56} {:>8} | eager us off/on | pm4 us off/on | byte(eager) byte(pm4)",
        "case", "threads"
    );
    for c in &mut cases {
        // unpadded reference
        lab_set_disabled(true);
        for o in &c.outs {
            reset(&gpu, o);
        }
        (c.launch)(&mut gpu, 0);
        let want: Vec<Vec<u32>> = c.outs.iter().map(|o| fetch(&gpu, o)).collect();
        // padded eager
        lab_set_disabled(false);
        for o in &c.outs {
            reset(&gpu, o);
        }
        (c.launch)(&mut gpu, 0);
        let got: Vec<Vec<u32>> = c.outs.iter().map(|o| fetch(&gpu, o)).collect();
        let eager_ok = want == got;
        lab_set_disabled(true);
        let e_off = timed_eager(&mut gpu, c, reps);
        lab_set_disabled(false);
        let e_on = timed_eager(&mut gpu, c, reps);
        lab_set_disabled(true);
        let off = pm4_run(&mut gpu, c, RING * 4, reps);
        lab_set_disabled(false);
        let on = pm4_run(&mut gpu, c, RING * 4, reps);
        let (p_off, p_on, pm4_ok) = match (off, on) {
            (Ok((a, wa)), Ok((b, wb))) => (a, b, wa == want && wb == want),
            (Err(e), _) | (_, Err(e)) => {
                println!("  PM4 error: {e}");
                (f64::NAN, f64::NAN, false)
            }
        };
        // the ring-of-weights cases write the same output every launch, so the last replayed
        // output equals launch (n-1) of the ring; compare only for rings of one weight.
        let pm4_note = if pm4_ok { "ok" } else { "DIFF" };
        if !eager_ok || (pm4_note == "DIFF") {
            failures += 1;
        }
        println!(
            "{:<56} {:>8} | {:>6.2} {:>6.2} | {:>6.2} {:>6.2} | {:<11} {}",
            c.name,
            c.threads,
            e_off,
            e_on,
            p_off,
            p_on,
            if eager_ok { "ok" } else { "DIFF" },
            pm4_note
        );
    }
    // hyper_read_projected: the hidden-only grid against the former full-width grid (the extra
    // columns of a row exit at the kernel's `column < hidden` arm).
    {
        let old = alloc_out(&mut gpu, hw_rows * HID);
        reset(&gpu, &hr_mixed);
        hyper_read_projected(
            &mut gpu,
            &HyperReadProjected {
                input: &hw_input,
                norm_weight: &hr_norm_w,
                up: &hr_up,
                normalized: &hr_normalized,
                mixed: &hr_mixed.live,
                branches: BR,
                hidden: HID,
            },
        )
        .expect("hyper_read_projected");
        let new_words = fetch(&gpu, &hr_mixed);
        let mut args = hip_bridge::KernargBlob::new();
        for t in [&hw_input, &hr_norm_w, &hr_up, &hr_normalized, &old.live] {
            args.push_ptr(t.buf.as_ptr());
        }
        args.push_i32(BR as i32);
        args.push_i32(HID as i32);
        args.push_i32(hw_rows as i32);
        args.pad_to(16);
        gpu.launch_blob_recorded(
            "hyper_read_projected_f32",
            [(wide / 256) as u32, hw_rows as u32, 1],
            [256, 1, 1],
            0,
            args.as_mut_slice(),
            rdna_compute::ReplayLaunchBindings::NONE,
        )
        .expect("full-width launch");
        let old_words = fetch(&gpu, &old);
        let same = new_words == old_words;
        println!(
            "hyper_read_projected hidden-only grid vs full-width grid: {}",
            if same { "ok" } else { "DIFF" }
        );
        if !same {
            failures += 1;
        }
    }
    // Negative controls: the comparison must see a one-word change in the live window and in either
    // guard (a stray store of the extra workgroup would land there).
    {
        lab_set_disabled(true);
        reset(&gpu, &hw_out);
        let (i, n, m, g) = (&hw_input, &hw_norm, &hw_mixed, &hw_gates);
        hyper_write(
            &mut gpu,
            &HyperWrite {
                input: i,
                normalized: n,
                mixed: m,
                gates: g,
                output: &hw_out.live,
                branches: BR,
                hidden: HID,
                state_bf16: false,
            },
        )
        .expect("hyper_write");
        let reference = fetch(&gpu, &hw_out);
        for (idx, label) in [
            (GUARD + 5, "live word"),
            (3, "head guard"),
            (GUARD + hw_out.n + 7, "tail guard"),
        ] {
            let word = hw_out.whole.sub_offset(idx, 1);
            gpu.hip
                .memcpy_htod(&word.buf, &0x1234_5678u32.to_le_bytes())
                .expect("corrupt");
            let detected = fetch(&gpu, &hw_out) != reference;
            println!(
                "negative control {label}: {}",
                if detected { "detected" } else { "NOT detected" }
            );
            if !detected {
                failures += 1;
            }
            gpu.hip
                .memcpy_htod(&word.buf, &reference[idx].to_le_bytes())
                .expect("restore");
        }
    }
    lab_set_disabled(false);
    if failures != 0 {
        println!("FAIL: {failures} case(s) differ");
        std::process::exit(1);
    }
    println!("PASS");
}
