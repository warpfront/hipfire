// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Byte-check the gfx1151 2048-wide BF16 specialization against the generic
//! body compiled from the same `tensor_ops.hip` source.
//!
//! Run on gfx1151 with hipcc:
//!
//!   cargo test -p rdna-compute --release --test hyper_norm_gate_outputs_gfx1151 -- --ignored --nocapture

use hip_bridge::{DeviceBuffer, Function, Module};
use rdna_compute::{Gpu, KernelCompiler};
use std::{ffi::c_void, path::Path};

const HIDDEN: usize = 2048;
const BRANCHES: usize = 4;
const WIDE: usize = HIDDEN * BRANCHES;
const ROWS: usize = 1;
const LDS_BYTES: u32 = (HIDDEN * 8 + 4 * 256 * 4) as u32;

struct Outputs {
    gates: Vec<u8>,
    normalized: Vec<u8>,
    inv4: Vec<u8>,
}

fn compile_variant(gpu: &Gpu, dir: &Path, stem: &str, flags: &str) -> (Module, Function) {
    let compiler = KernelCompiler::new(&gpu.arch, flags.to_owned()).expect("HIP compiler");
    let entry = rdna_compute::kernel_registry::lookup(&gpu.arch, "tensor_ops", flags)
        .expect("runtime tensor_ops source");
    let source = dir.join(format!("{stem}.hip"));
    let object = dir.join(format!("{stem}.hsaco"));
    compiler
        .compile_to_paths("tensor_ops", entry.source(), &source, &object)
        .expect("compile tensor_ops.hip");
    let module = gpu
        .hip
        .module_load(object.to_str().expect("object path"))
        .expect("load tensor_ops module");
    let function = gpu
        .hip
        .module_get_function(&module, "hyper_norm_gate_outputs")
        .expect("load hyper_norm_gate_outputs");
    (module, function)
}

fn upload(gpu: &Gpu, bytes: &[u8]) -> DeviceBuffer {
    let buffer = gpu.hip.malloc(bytes.len()).expect("device allocation");
    gpu.hip.memcpy_htod(&buffer, bytes).expect("upload");
    buffer
}

fn run(
    gpu: &Gpu,
    function: &Function,
    input: &DeviceBuffer,
    norm_weight: &DeviceBuffer,
    gate_weight: &DeviceBuffer,
    poison: i32,
) -> Outputs {
    let gates = gpu
        .hip
        .malloc(ROWS * BRANCHES * 4)
        .expect("gate allocation");
    let normalized = gpu
        .hip
        .malloc(ROWS * WIDE * 2)
        .expect("normalized allocation");
    let inv4 = gpu
        .hip
        .malloc(ROWS * BRANCHES * 4)
        .expect("inv4 allocation");
    for buffer in [&gates, &normalized, &inv4] {
        gpu.hip
            .memset(buffer, poison, buffer.size())
            .expect("poison output");
    }

    let (mut p_input, mut p_norm, mut p_gate) =
        (input.as_ptr(), norm_weight.as_ptr(), gate_weight.as_ptr());
    let (mut p_gates, mut p_normalized, mut p_inv4) =
        (gates.as_ptr(), normalized.as_ptr(), inv4.as_ptr());
    let mut p_normalized32 = std::ptr::null_mut::<c_void>();
    let (mut p_hidden, mut p_state_bf16) = (HIDDEN as i32, 1i32);
    let mut params: [*mut c_void; 9] = [
        (&mut p_input as *mut *mut c_void).cast(),
        (&mut p_norm as *mut *mut c_void).cast(),
        (&mut p_gate as *mut *mut c_void).cast(),
        (&mut p_gates as *mut *mut c_void).cast(),
        (&mut p_normalized as *mut *mut c_void).cast(),
        (&mut p_normalized32 as *mut *mut c_void).cast(),
        (&mut p_inv4 as *mut *mut c_void).cast(),
        (&mut p_hidden as *mut i32).cast(),
        (&mut p_state_bf16 as *mut i32).cast(),
    ];
    // SAFETY: the parameter order and types match tensor_ops.hip; buffers live through synchronization.
    unsafe {
        gpu.hip
            .launch_kernel(
                function,
                [ROWS as u32, 1, 1],
                [256, 1, 1],
                LDS_BYTES,
                None,
                &mut params,
            )
            .expect("launch hyper_norm_gate_outputs");
    }
    gpu.hip.device_synchronize().expect("synchronize");

    let mut gate_bytes = vec![0; ROWS * BRANCHES * 4];
    let mut normalized_bytes = vec![0; ROWS * WIDE * 2];
    let mut inv4_bytes = vec![0; ROWS * BRANCHES * 4];
    gpu.hip
        .memcpy_dtoh(&mut gate_bytes, &gates)
        .expect("download gates");
    gpu.hip
        .memcpy_dtoh(&mut normalized_bytes, &normalized)
        .expect("download normalized values");
    gpu.hip
        .memcpy_dtoh(&mut inv4_bytes, &inv4)
        .expect("download inv4");
    for buffer in [gates, normalized, inv4] {
        gpu.hip.free(buffer).expect("free output");
    }
    Outputs {
        gates: gate_bytes,
        normalized: normalized_bytes,
        inv4: inv4_bytes,
    }
}

fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn bf16_wave(len: usize, seed: usize, scale: f32) -> Vec<u16> {
    (0..len)
        .map(|i| {
            let h = i.wrapping_mul(2_654_435_761).wrapping_add(seed * 131) % 8191;
            bf16_bits((h as f32 - 4095.0) / 4095.0 * scale)
        })
        .collect()
}

fn bf16_bytes(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn assert_bytes_equal(label: &str, specialized: &[u8], generic: &[u8]) {
    assert_eq!(specialized.len(), generic.len(), "{label}: length differs");
    if let Some((byte, (a, b))) = specialized
        .iter()
        .zip(generic)
        .enumerate()
        .find(|(_, (a, b))| a != b)
    {
        panic!("{label}: byte {byte} differs: specialization {a:#04x}, generic {b:#04x}");
    }
}

fn f32_is_finite(bytes: &[u8]) -> bool {
    bytes
        .chunks_exact(4)
        .all(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_finite())
}

fn has_f32_nan(bytes: &[u8]) -> bool {
    bytes
        .chunks_exact(4)
        .any(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_nan())
}

fn has_f16_nan(bytes: &[u8]) -> bool {
    bytes.chunks_exact(2).any(|b| {
        let bits = u16::from_le_bytes([b[0], b[1]]);
        bits & 0x7c00 == 0x7c00 && bits & 0x03ff != 0
    })
}

#[test]
#[ignore = "requires gfx1151 and hipcc; compiles the generic and specialized tensor_ops.hip variants"]
fn hyper_norm_gate_outputs_2048_bf16_matches_generic_bytes() {
    let gpu = Gpu::init().expect("GPU init");
    assert_eq!(gpu.arch, "gfx1151", "requires gfx1151, found {}", gpu.arch);

    let dir = std::env::temp_dir().join(format!(
        "hipfire-hc-norm-gate-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos()
    ));
    std::fs::create_dir(&dir).expect("create compiler directory");
    let (_specialized_module, specialized) = compile_variant(&gpu, &dir, "specialized", "");
    let (_generic_module, generic) = compile_variant(&gpu, &dir, "generic", "-U__gfx1151__");

    let norm = upload(&gpu, &bf16_bytes(&bf16_wave(WIDE, 2, 0.5)));
    let gate_weight = upload(&gpu, &bf16_bytes(&bf16_wave(BRANCHES * WIDE, 3, 0.05)));
    let mut signed_nan = bf16_wave(WIDE, 1, 3.0);
    signed_nan[0] = 0x7fc0;
    signed_nan[3] = 0xffc0;
    signed_nan[2 * HIDDEN] = 0x7f80;
    signed_nan[3 * HIDDEN] = 0xff80;
    let cases = [
        ("finite", bf16_wave(WIDE, 1, 3.0)),
        ("signed_nan", signed_nan),
    ];

    for (name, values) in cases {
        let input = upload(&gpu, &bf16_bytes(&values));
        let a = run(&gpu, &specialized, &input, &norm, &gate_weight, 0xa5);
        let b = run(&gpu, &generic, &input, &norm, &gate_weight, 0x5a);
        assert_bytes_equal(&format!("{name} gate"), &a.gates, &b.gates);
        assert_bytes_equal(&format!("{name} normalized"), &a.normalized, &b.normalized);
        assert_bytes_equal(&format!("{name} inv4"), &a.inv4, &b.inv4);
        if name == "finite" {
            assert!(f32_is_finite(&a.gates), "finite case has a non-finite gate");
            assert!(f32_is_finite(&a.inv4), "finite case has a non-finite inv4");
            assert!(
                a.normalized
                    .chunks_exact(2)
                    .all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00),
                "finite case has a non-finite normalized value"
            );
        } else {
            assert!(has_f32_nan(&a.gates), "signed-NaN case has no NaN gate");
            assert!(
                has_f16_nan(&a.normalized),
                "signed-NaN case has no NaN normalized value"
            );
            assert!(has_f32_nan(&a.inv4), "signed-NaN case has no NaN inv4");
        }
        gpu.hip.free(input).expect("free input");
    }
    gpu.hip.free(norm).expect("free norm weight");
    gpu.hip.free(gate_weight).expect("free gate weight");
    std::fs::remove_dir_all(&dir).expect("remove compiler directory");
}
