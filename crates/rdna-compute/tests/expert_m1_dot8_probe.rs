// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! EXPERT-M1 S1 silicon probe (verdict change 10): `v_dot8_i32_iu4` (`__builtin_amdgcn_sudot8`) over all
//! four (W, X) signedness pairs x nibbles {0,7,8,15} (full 4x4 cross product, uniform words), plus
//! position-rotated mixed words and non-zero / wrapping accumulators, compared bit-for-bit against the
//! CPU oracle (`expert_m1_oracle::dot8_ref`). Lab-only, eager, one correctness job per arch:
//!
//!   cargo test -p rdna-compute --features lab --release --test expert_m1_dot8_probe -- --ignored --nocapture
//!
//! Needs a gfx1100 / gfx1151 / gfx1201 GPU and `hipcc` on PATH at run time. Probe work dir: `$EXPERT_M1_PROBE_DIR`
//! or the current directory.
#![cfg(feature = "lab")]

#[path = "expert_m1_oracle/mod.rs"]
mod expert_m1_oracle;
use expert_m1_oracle::dot8_ref;
use rdna_compute::Gpu;

const SRC: &str = r#"
#include <hip/hip_runtime.h>
// out[4*i + p]: p = 0 (W u, X u), 1 (W u, X s), 2 (W s, X u), 3 (W s, X s). clamp = 0.
extern "C" __global__ void em1_dot8_probe(const unsigned* w, const unsigned* x, const int* acc, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[4 * i + 0] = __builtin_amdgcn_sudot8(false, (int)w[i], false, (int)x[i], acc[i], false);
    out[4 * i + 1] = __builtin_amdgcn_sudot8(false, (int)w[i], true,  (int)x[i], acc[i], false);
    out[4 * i + 2] = __builtin_amdgcn_sudot8(true,  (int)w[i], false, (int)x[i], acc[i], false);
    out[4 * i + 3] = __builtin_amdgcn_sudot8(true,  (int)w[i], true,  (int)x[i], acc[i], false);
}
"#;

const NIB: [u32; 4] = [0, 7, 8, 15];
const PAIR: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

fn cases() -> Vec<(u32, u32, i32, String)> {
    let mut v = Vec::new();
    let uni = |n: u32| n * 0x1111_1111;
    let rot = |r: usize| -> u32 { (0..8).fold(0u32, |a, i| a | NIB[(i + r) % 4] << (4 * i)) };
    for &acc in &[0i32, -12345, i32::MAX, i32::MIN] {
        for &a in &NIB {
            for &b in &NIB {
                v.push((uni(a), uni(b), acc, format!("uni w={a} x={b} acc={acc}")));
            }
        }
        for r in 0..4 {
            for s in 0..4 {
                v.push((rot(r), rot(s), acc, format!("rot w={r} x={s} acc={acc}")));
            }
        }
        // single-nibble position sweep: W nibble 15 at position p against X nibble 8 at position p
        for p in 0..8 {
            v.push((
                15 << (4 * p),
                8 << (4 * p),
                acc,
                format!("pos {p} w=15 x=8 acc={acc}"),
            ));
            v.push((
                8 << (4 * p),
                15 << (4 * p),
                acc,
                format!("pos {p} w=8 x=15 acc={acc}"),
            ));
        }
    }
    v
}

#[test]
#[ignore = "needs a gfx1100 / gfx1151 / gfx1201 GPU and hipcc"]
fn dot8_iu4_signedness_matches_cpu_oracle() {
    let gpu = Gpu::init().expect("gpu init");
    let arch = gpu.arch.clone();
    assert!(
        matches!(arch.as_str(), "gfx1100" | "gfx1151" | "gfx1201"),
        "needs gfx1100 / gfx1151 / gfx1201, got {arch}"
    );
    let dir = std::path::PathBuf::from(
        std::env::var("EXPERT_M1_PROBE_DIR").unwrap_or_else(|_| ".".into()),
    )
    .join(format!("em1_probe_{}_{}", arch, std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("probe.hip");
    let obj = dir.join("probe.hsaco");
    std::fs::write(&src, SRC).unwrap();
    let st = std::process::Command::new("hipcc")
        .args([
            "--genco",
            &format!("--offload-arch={arch}"),
            "-O3",
            "--no-offload-compress",
            "-fuse-cuid=none",
            "-mcode-object-version=6",
            "-o",
        ])
        .arg(&obj)
        .arg(&src)
        .status()
        .expect("hipcc");
    assert!(st.success(), "hipcc failed");
    let module = gpu.hip.module_load(obj.to_str().unwrap()).expect("module");
    let func = gpu
        .hip
        .module_get_function(&module, "em1_dot8_probe")
        .expect("function");

    let cs = cases();
    let n = cs.len();
    let bytes = |f: &dyn Fn(&(u32, u32, i32, String)) -> [u8; 4]| -> Vec<u8> {
        cs.iter().flat_map(|c| f(c)).collect()
    };
    let wb = bytes(&|c| c.0.to_le_bytes());
    let xb = bytes(&|c| c.1.to_le_bytes());
    let ab = bytes(&|c| c.2.to_le_bytes());
    let dw = gpu.hip.malloc(wb.len()).unwrap();
    let dx = gpu.hip.malloc(xb.len()).unwrap();
    let da = gpu.hip.malloc(ab.len()).unwrap();
    let dout = gpu.hip.malloc(16 * n).unwrap();
    gpu.hip.memcpy_htod(&dw, &wb).unwrap();
    gpu.hip.memcpy_htod(&dx, &xb).unwrap();
    gpu.hip.memcpy_htod(&da, &ab).unwrap();
    gpu.hip.memcpy_htod(&dout, &vec![0xA5u8; 16 * n]).unwrap();
    let (mut pw, mut px, mut pa, mut po, mut pn) = (
        dw.as_ptr(),
        dx.as_ptr(),
        da.as_ptr(),
        dout.as_ptr(),
        n as i32,
    );
    let mut params: Vec<*mut std::ffi::c_void> = vec![
        &mut pw as *mut _ as *mut _,
        &mut px as *mut _ as *mut _,
        &mut pa as *mut _ as *mut _,
        &mut po as *mut _ as *mut _,
        &mut pn as *mut _ as *mut _,
    ];
    // SAFETY: signature (const u32*, const u32*, const i32*, i32*, int); all buffers live and sized.
    unsafe {
        gpu.hip
            .launch_kernel(
                &func,
                [(n as u32).div_ceil(64), 1, 1],
                [64, 1, 1],
                0,
                None,
                &mut params,
            )
            .expect("launch");
    }
    gpu.hip.device_synchronize().unwrap();
    let mut raw = vec![0u8; 16 * n];
    gpu.hip.memcpy_dtoh(&mut raw, &dout).unwrap();

    let mut bad = 0usize;
    for (i, c) in cs.iter().enumerate() {
        for (p, &(ws, xs)) in PAIR.iter().enumerate() {
            let got =
                i32::from_le_bytes(raw[16 * i + 4 * p..16 * i + 4 * p + 4].try_into().unwrap());
            let want = dot8_ref(ws, c.0, xs, c.1, c.2);
            if got != want {
                bad += 1;
                if bad <= 64 {
                    eprintln!(
                        "MISMATCH {arch} pair(W {} X {}) {} w={:#010x} x={:#010x}: silicon={got} oracle={want}",
                        if ws { "s" } else { "u" },
                        if xs { "s" } else { "u" },
                        c.3,
                        c.0,
                        c.1
                    );
                }
            }
        }
    }
    let total = 4 * n;
    if bad == 0 {
        eprintln!("PROBE {arch} PASS: {total} (pair,case) results over {n} cases x 4 signedness pairs, 0 mismatches");
    } else {
        eprintln!("PROBE {arch} MISMATCH: {bad}/{total}");
    }
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(bad, 0, "dot8 signedness mismatch on {arch}");
}
