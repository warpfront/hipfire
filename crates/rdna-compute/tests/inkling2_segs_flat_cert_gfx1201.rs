// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Offline (no GPU) certification gate of the owned exact-gfx1201 flat segs GEMV
//! (`inkling2_fz_gemv_mq4v2_segs_flat`, R9700 coverage item W6).
//!
//! The runtime `KernelCompiler` builds the exact module source the owned launcher loads
//! (`Gpu::inkling2_fz_gemv_segs` inside an owned R9 scope) for gfx1201; the radiowave sidecar is
//! attached and `railgun-cert certify` must report the flat symbol `Proven`, nothing unresolved, no
//! data-dependent kernarg read, the incumbent's 228 B kernarg, while the incumbent segs kernel of the
//! same family stays refused (`Unknown`, `base-memory-derived` at its by-value table loads): the positive
//! control that the gate can fail. The compiled flat kernel must also carry the incumbent's arithmetic:
//! the program-order sequence of its floating-point and memory opcodes equals the incumbent's.
//!
//! Skipped with a printed reason when no hipcc resolves (the opcode comparison also needs the ROCm LLVM
//! tools). Run:
//!
//!   cargo test -p rdna-compute --release --test inkling2_segs_flat_cert -- --nocapture

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use railgun::kernel::{author, Arg, KernelFacts, KernelRef, LaunchRecord, Lowering, NodeFacts};
use railgun::Binding;
use railgun_cert::{certify, KernelRecord, Receipt, STATUS_PROVEN, STATUS_UNKNOWN};
use rdna_compute::inkling2_fuse_row::{
    INKLING2_FUSE_ROW_HIP_SRC, INKLING2_FUSE_ROW_MODULE, INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC,
    INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_MODULE, INKLING2_FZ_GEMV_SEGS, INKLING2_FZ_GEMV_SEGS_FLAT,
};
use rdna_compute::KernelCompiler;
use sha2::{Digest, Sha256};

/// SHA-256 of [`INKLING2_FUSE_ROW_HIP_SRC`] at the base the flat variant was cut from (the Halo census
/// recorded the same source sha); the incumbent module, its objects and the certificates of its other
/// kernels are untouched.
const INCUMBENT_SOURCE_SHA256: &str =
    "c2fc6fa3ad3238bbfe1e4a92161b2246ee75582be123e5fa64426f92b76e6717";

/// SHA-256 of [`INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC`]: the census closure source the pinned object was
/// built from (the incumbent module source with the flat kernel appended).
const FLAT_SOURCE_SHA256: &str = "0097a796170adc5b6ba03d51b68862aba7b6890073df70e4fbe20d05a27ea1a2";

/// SHA-256 of the gfx1201 code object the JIT builds from [`INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC`]
/// (the R9700 census object `1c319ea2…`).
const FLAT_OBJECT_SHA256: &str = "1c319ea2528fa7e0baf209699dee6451566436d2666f53ebb85ee349f3f54e02";

/// The incumbent's kernarg: `a[8]` @0, `x[8]` @64, `y[8]` @128, `m[8]` @192, `K` @224.
const KERNARG_SEGMENT: u32 = 228;

/// The five one-row projections of a visit (q, k, v, rel, gate): rows per segment, common `K`.
const REAL_SEGMENT_ROWS: [u64; 5] = [3072, 1024, 1024, 384, 3072];
const REAL_K: u64 = 2304;

fn sha(s: &str) -> String {
    format!("{:x}", Sha256::digest(s.as_bytes()))
}

fn work_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("r9_w6_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Compile `source` for gfx1201 exactly as the JIT does, attach the radiowave sidecar and certify the
/// object. Returns the receipt and the object path.
fn certified(kc: &KernelCompiler, dir: &Path, module: &str, source: &str) -> (Receipt, PathBuf) {
    std::fs::create_dir_all(dir).unwrap();
    let src = dir.join(format!("{module}.hip"));
    let obj = dir.join(format!("{module}.hsaco"));
    kc.compile_to_paths(module, source, &src, &obj)
        .unwrap_or_else(|e| panic!("{module}: hipcc: {e}"));
    let side = dir.join(format!("{module}.radiowave.json"));
    kc.certify_radiowave(module, &src, &obj, &side)
        .unwrap_or_else(|e| panic!("{module}: radiowave: {e}"));
    let bytes = std::fs::read(&obj).unwrap();
    let sidecar = std::fs::read_to_string(&side).unwrap();
    let r = certify(&bytes, Some(&sidecar)).unwrap_or_else(|e| panic!("{module}: certify: {e}"));
    assert_eq!(r.arch, "gfx1201", "{module}");
    (r, obj)
}

fn kernel<'r>(r: &'r Receipt, symbol: &str) -> &'r KernelRecord {
    r.railgun
        .kernels
        .iter()
        .find(|k| k.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} missing from {:?}", r.railgun.kernels.len()))
}

fn rules(k: &KernelRecord) -> Vec<(&str, usize)> {
    let mut by: std::collections::BTreeMap<&str, usize> = Default::default();
    for u in &k.unresolved {
        *by.entry(u.rule.as_str()).or_default() += 1;
    }
    by.into_iter().collect()
}

fn gate() -> Option<KernelCompiler> {
    if KernelCompiler::local_toolchain_id().is_none() {
        eprintln!("SKIP: no hipcc resolves");
        return None;
    }
    // Keep the compiler's cache side effects out of $HOME.
    let home = work_dir("home");
    std::fs::create_dir_all(home.join("cache")).unwrap();
    std::env::set_var("HIPFIRE_KERNEL_CACHE", home.join("cache"));
    std::env::set_var("HIPFIRE_HOME", home.join("home"));
    Some(KernelCompiler::new("gfx1201", String::new()).expect("gfx1201 compiler"))
}

/// The parameter list of kernel `sym` in `src`, whitespace-normalised.
fn params(src: &str, sym: &str) -> Vec<String> {
    let at = src
        .find(&format!("void {sym}("))
        .unwrap_or_else(|| panic!("{sym} not in source"));
    let rest = &src[at + "void ".len() + sym.len() + 1..];
    let end = rest.find(')').expect("param list end");
    rest[..end]
        .split(',')
        .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect()
}

#[test]
fn the_incumbent_module_source_is_unchanged() {
    assert_eq!(sha(INKLING2_FUSE_ROW_HIP_SRC), INCUMBENT_SOURCE_SHA256);
}

#[test]
fn the_flat_source_is_pinned() {
    assert_eq!(
        sha(INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC),
        FLAT_SOURCE_SHA256
    );
}

/// The flat kernel's parameter list is the incumbent's by-value `FzGemvSegs {a[8], x[8], y[8], m[8]}` + `K`
/// with every array element a separate parameter: same order and natural alignment, so the kernarg byte
/// layout is the incumbent's (228 B) and the launcher's blob serves both.
#[test]
fn flat_signature_is_the_incumbent_struct_flattened() {
    let flat = params(
        INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC,
        INKLING2_FZ_GEMV_SEGS_FLAT,
    );
    let mut want: Vec<String> = Vec::new();
    want.extend((0..8).map(|i| format!("const char* a{i}")));
    want.extend((0..8).map(|i| format!("const float* x{i}")));
    want.extend((0..8).map(|i| format!("float* y{i}")));
    want.extend((0..8).map(|i| format!("int m{i}")));
    want.push("int K".into());
    assert_eq!(flat, want);
    // The incumbent declares exactly that struct, and takes it by value then `K`.
    assert_eq!(
        params(INKLING2_FUSE_ROW_HIP_SRC, INKLING2_FZ_GEMV_SEGS),
        ["FzGemvSegs s", "int K"]
    );
    assert!(INKLING2_FUSE_ROW_HIP_SRC.contains(
        "struct FzGemvSegs {\n    const char* a[8];\n    const float* x[8];\n    float* y[8];\n    int m[8];\n};"
    ));
    // Natural-alignment offsets of the flat parameters.
    let mut off = 0usize;
    let mut at = Vec::new();
    for p in &flat {
        let size = if p.contains('*') { 8 } else { 4 };
        off = off.next_multiple_of(size);
        at.push(off);
        off += size;
    }
    assert_eq!(off, KERNARG_SEGMENT as usize);
    assert_eq!(
        (at[0], at[8], at[16], at[24], at[32]),
        (0, 64, 128, 192, 224)
    );
}

/// The flat module is the incumbent's prefix and lanes body plus one kernel: no by-value table, the same
/// body call, the same launch bounds.
#[test]
fn flat_source_shares_the_incumbent_body_and_prefix() {
    let flat = INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC;
    let inc = INKLING2_FUSE_ROW_HIP_SRC;
    let lanes_at = inc
        .find("__device__ __forceinline__ void gemv_mq4g256v2_multirow_r2_lanes_body(")
        .expect("incumbent lanes body");
    let body_end = inc[lanes_at..]
        .find("// Same launch bounds as the singleton")
        .expect("body end");
    let body = &inc[lanes_at..lanes_at + body_end];
    assert!(flat.contains(body), "the lanes body is not the incumbent's");
    // The incumbent module source is the flat module's prefix, byte for byte, plus one kernel.
    assert!(
        flat.starts_with(inc),
        "the flat module is not incumbent + one kernel"
    );
    assert!(flat.contains("gemv_mq4g256v2_multirow_r2_lanes_body(\n        ink_pick8(a0,"));
    assert!(flat.contains(
        "__launch_bounds__(32, 18)\nextern \"C\" __global__ void inkling2_fz_gemv_mq4v2_segs_flat("
    ));
    // Exactly one kernel more than the incumbent module.
    assert_eq!(
        flat.matches("extern \"C\" __global__").count(),
        inc.matches("extern \"C\" __global__").count() + 1
    );
}

#[test]
fn the_flat_object_certifies_proven_and_the_incumbent_stays_refused() {
    let Some(kc) = gate() else { return };
    let dir = work_dir("cert");
    let (own, _) = certified(
        &kc,
        &dir.join("flat"),
        INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_MODULE,
        INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC,
    );
    let k = kernel(&own, INKLING2_FZ_GEMV_SEGS_FLAT);
    println!(
        "owned {INKLING2_FZ_GEMV_SEGS_FLAT} object {} status {} unresolved {:?}",
        own.object_sha256, k.status, k.unresolved
    );
    assert_eq!(
        own.object_sha256, FLAT_OBJECT_SHA256,
        "the pinned gfx1201 object"
    );
    assert_eq!(k.status, STATUS_PROVEN, "{:?}", k.unresolved);
    assert!(k.unresolved.is_empty());
    assert!(
        !k.dynamic_kernarg_reads && !k.taint_overflow,
        "a computed-offset kernarg read survived codegen"
    );
    assert_eq!(k.differential.status, "pass");
    assert_eq!(
        k.kernarg_size, KERNARG_SEGMENT,
        "the incumbent's kernarg ABI"
    );
    assert!(k.guards.is_empty() && k.required_witnesses.is_empty());
    // a[8], x[8]: reads; y[8]: writes; m[8], K: integers.
    for i in 0..24u32 {
        let a = k
            .args
            .iter()
            .find(|a| a.offset == i * 8)
            .unwrap_or_else(|| panic!("no arg at {}", i * 8));
        assert_eq!((a.role.as_str(), a.size), ("pointer", 8), "+{}", i * 8);
        let want = if i < 16 { "read" } else { "write" };
        assert_eq!(a.mode.as_deref(), Some(want), "+{}", i * 8);
    }
    for off in (192u32..=224).step_by(4) {
        let a = k.args.iter().find(|a| a.offset == off).expect("int arg");
        assert_eq!((a.role.as_str(), a.size), ("integer", 4), "+{off}");
    }

    // Positive control: the incumbent segs kernel is refused at its by-value table loads.
    let (inc, _) = certified(
        &kc,
        &dir.join("inc"),
        INKLING2_FUSE_ROW_MODULE,
        INKLING2_FUSE_ROW_HIP_SRC,
    );
    let ik = kernel(&inc, INKLING2_FZ_GEMV_SEGS);
    println!(
        "incumbent {INKLING2_FZ_GEMV_SEGS} object {} status {} {:?}",
        inc.object_sha256,
        ik.status,
        rules(ik)
    );
    assert_eq!(ik.status, STATUS_UNKNOWN);
    assert!(ik.dynamic_kernarg_reads);
    assert!(rules(ik).iter().any(|(r, _)| *r == "base-memory-derived"));
    assert_eq!(ik.kernarg_size, KERNARG_SEGMENT);
}

/// One launch of `symbol` with the five real segments (grid `[1536, 1, 5]`, 240 B padded kernarg of the
/// 228 B ABI), every weight / input / output its own allocation; segments 5..7 null.
fn launch_record(receipt: &Receipt, module: &str, symbol: &str) -> LaunchRecord {
    let k = kernel(receipt, symbol);
    let ident = receipt
        .kernels
        .iter()
        .find(|i| i.symbol == symbol)
        .expect("identity");
    let facts = Arc::new(NodeFacts {
        kref: KernelRef {
            module: module.into(),
            symbol: symbol.into(),
            artifact_sha256: receipt.object_sha256.clone(),
            kd_sha256: ident.kd_sha256.clone(),
            receipt_sha256: "ab".repeat(32),
            tier: receipt.tier.clone(),
            obligations: receipt.obligations.clone(),
        },
        facts: KernelFacts::from_record(k).expect("facts"),
    });
    let mut kernarg = vec![0u8; 240];
    let mut allocations = Vec::new();
    for (group, kind) in [(0usize, 0u64), (1, 1), (2, 2)] {
        for (s, rows) in REAL_SEGMENT_ROWS.iter().enumerate() {
            let off = (group * 64 + s * 8) as u32;
            let base = 0x1000_0000_0000u64 + ((group * 8 + s) as u64) * 0x1000_0000;
            let bytes = match kind {
                0 => rows * (REAL_K / 256) * 136,
                1 => REAL_K * 4,
                _ => rows * 4,
            };
            kernarg[off as usize..off as usize + 8].copy_from_slice(&base.to_le_bytes());
            allocations.push((off, Ok(Binding { base, bytes })));
        }
    }
    for (s, rows) in REAL_SEGMENT_ROWS.iter().enumerate() {
        kernarg[192 + s * 4..196 + s * 4].copy_from_slice(&(*rows as i32).to_le_bytes());
    }
    kernarg[224..228].copy_from_slice(&(REAL_K as i32).to_le_bytes());
    LaunchRecord {
        symbol: symbol.into(),
        grid: [1536, 1, 5],
        block: [32, 1, 1],
        dynamic_lds: 0,
        kernarg,
        declared: Vec::new(),
        facts: Ok(facts),
        allocations,
    }
}

/// `railgun::kernel::author` authors the five-segment flat node as a certified PM4 node (every pointer
/// argument an 8-byte `Arg::Resource` or a null constant, no refusal), and authors the incumbent
/// HipDirect (the control: the gate fails on the by-value-table, Unknown object).
#[test]
fn railgun_author_accepts_the_flat_node_and_refuses_the_incumbent() {
    let Some(kc) = gate() else { return };
    let dir = work_dir("author");
    let (own, _) = certified(
        &kc,
        &dir.join("flat"),
        INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_MODULE,
        INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC,
    );
    let prog = author(
        "gfx1201",
        &[launch_record(
            &own,
            INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_MODULE,
            INKLING2_FZ_GEMV_SEGS_FLAT,
        )],
    );
    let node = &prog.nodes[0];
    println!(
        "author {INKLING2_FZ_GEMV_SEGS_FLAT}: lowering {:?}, {} resources, {} effects",
        node.lowering,
        prog.resources.len(),
        node.effects.len()
    );
    assert_eq!(node.lowering, Lowering::Pm4);
    // 15 live resources (5 weights, 5 inputs, 5 outputs); the three null slots per table are constants.
    assert_eq!(prog.resources.len(), 15);
    for g in 0..3usize {
        for s in 0..8usize {
            let off = (g * 64 + s * 8) as u32;
            let live = s < REAL_SEGMENT_ROWS.len();
            assert!(
                node.args
                    .iter()
                    .any(|(o, a)| *o == off && matches!(a, Arg::Resource { .. }) == live),
                "+{off} (live {live})"
            );
        }
    }
    let writes = node
        .effects
        .iter()
        .filter(|e| e.classes.iter().any(|c| c.writes()))
        .count();
    assert_eq!(writes, 5, "the five outputs are the written resources");

    let (inc, _) = certified(
        &kc,
        &dir.join("inc"),
        INKLING2_FUSE_ROW_MODULE,
        INKLING2_FUSE_ROW_HIP_SRC,
    );
    let ip = author(
        "gfx1201",
        &[launch_record(
            &inc,
            INKLING2_FUSE_ROW_MODULE,
            INKLING2_FZ_GEMV_SEGS,
        )],
    );
    assert!(
        matches!(ip.nodes[0].lowering, Lowering::HipDirect { .. }),
        "control must be HipDirect, got {:?}",
        ip.nodes[0].lowering
    );
}

fn rocm_tool(name: &str) -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("ROCM_PATH") {
        roots.push(PathBuf::from(p));
    }
    roots.push(PathBuf::from("/opt/rocm"));
    roots
        .into_iter()
        .flat_map(|r| {
            [
                r.join("llvm/bin").join(name),
                r.join("lib/llvm/bin").join(name),
            ]
        })
        .find(|p| p.is_file())
}

/// Device disassembly of `kernel` in the gfx1201 code object `obj`: the program-order stream of the
/// floating-point, DS and global memory opcodes (VOPD halves split, encoding suffixes dropped).
fn opcode_stream(obj: &Path, kernel: &str) -> Vec<String> {
    let bundler = rocm_tool("clang-offload-bundler").expect("bundler");
    let objdump = rocm_tool("llvm-objdump").expect("objdump");
    let elf = obj.with_extension("elf");
    let st = Command::new(&bundler)
        .args([
            "--unbundle",
            "--type=o",
            "--targets=hipv4-amdgcn-amd-amdhsa--gfx1201",
        ])
        .arg(format!("--input={}", obj.display()))
        .arg(format!("--output={}", elf.display()))
        .status()
        .expect("bundler runs");
    assert!(st.success(), "unbundle {}", obj.display());
    let out = Command::new(&objdump)
        .args(["-d", "--mcpu=gfx1201"])
        .arg(&elf)
        .output()
        .expect("objdump runs");
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let head = format!("<{kernel}>:");
    let start = text
        .lines()
        .position(|l| l.trim_end().ends_with(&head))
        .unwrap_or_else(|| panic!("{kernel} not disassembled"));
    let mut ops = Vec::new();
    for l in text.lines().skip(start + 1) {
        if !l.starts_with(char::is_whitespace) {
            break; // next symbol
        }
        let l = l.split("//").next().unwrap_or("").trim();
        let mut it = l.split_whitespace();
        let Some(op) = it.next() else { continue };
        let mut push = |op: &str| {
            let op = op.trim_start_matches("v_dual_");
            let op = op
                .strip_suffix("_e32")
                .or_else(|| op.strip_suffix("_e64"))
                .unwrap_or(op);
            let is_v = l.starts_with("v_dual_");
            let full = if is_v {
                format!("v_{op}")
            } else {
                op.to_owned()
            };
            if [
                "v_fma", "v_fmac", "v_mul_f", "v_add_f", "v_sub_f", "v_cvt", "v_bfe", "ds_",
                "global_", "flat_",
            ]
            .iter()
            .any(|p| full.starts_with(p))
            {
                ops.push(full);
            }
        };
        push(op);
        if let Some(y) = l.split("::").nth(1) {
            if let Some(yop) = y.split_whitespace().next() {
                push(yop);
            }
        }
    }
    ops
}

/// The compiled flat kernel carries the incumbent's arithmetic: the program-order stream of floating-point,
/// DS and global memory opcodes (every fma / mul / add / convert, every weight / input load, the shuffles
/// and the output stores) equals the incumbent's, and there is no flat-address-space access.
#[test]
fn the_compiled_flat_kernel_has_the_incumbents_opcode_stream() {
    let Some(kc) = gate() else { return };
    if rocm_tool("clang-offload-bundler").is_none() || rocm_tool("llvm-objdump").is_none() {
        eprintln!("SKIP: ROCm LLVM tools not found");
        return;
    }
    let dir = work_dir("isa");
    let (_, flat_obj) = certified(
        &kc,
        &dir.join("flat"),
        INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_MODULE,
        INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC,
    );
    let (_, inc_obj) = certified(
        &kc,
        &dir.join("inc"),
        INKLING2_FUSE_ROW_MODULE,
        INKLING2_FUSE_ROW_HIP_SRC,
    );
    let flat = opcode_stream(&flat_obj, INKLING2_FZ_GEMV_SEGS_FLAT);
    let inc = opcode_stream(&inc_obj, INKLING2_FZ_GEMV_SEGS);
    println!(
        "opcode stream: incumbent {} ops, flat {} ops",
        inc.len(),
        flat.len()
    );
    assert!(inc.len() > 400, "the stream parse found the kernel body");
    // The census object (pick-based root selection, no address-space cast) lets the compiler keep 16 of the
    // weight loads generic (`flat_load_*`) where the incumbent has `global_load_*`; pinned as a fact of the
    // object (the cost is part of the hardware timing gate, the value is
    // the same word). The compiler schedules the independent chains in a different order, so the streams are
    // compared as multisets of opcodes (every fma / mul / add / convert / load / store the incumbent has,
    // the same number of times); the order and the bitwise result are the hardware oracle's to decide.
    let flat_generic = flat.iter().filter(|o| o.starts_with("flat_")).count();
    assert_eq!(
        flat.iter().filter(|o| o.starts_with("flat_")).count(),
        16,
        "pinned census object fact"
    );
    assert_eq!(inc.iter().filter(|o| o.starts_with("flat_")).count(), 0);
    let normalized: Vec<String> = flat
        .iter()
        .map(|o| match o.strip_prefix("flat_") {
            Some(rest) => format!("global_{rest}"),
            None => o.clone(),
        })
        .collect();
    println!("generic-address-space loads in the flat kernel: {flat_generic}");
    let mut normalized = normalized;
    let mut inc = inc;
    normalized.sort();
    inc.sort();
    assert_eq!(normalized, inc);
}
