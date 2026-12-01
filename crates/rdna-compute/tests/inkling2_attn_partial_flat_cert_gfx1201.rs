// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Offline (no GPU) certification gate of the FLAT gfx1201 device-position FA2 partials
//! (`inkling2_attn_fa2_partial_pos_flat_gfx1201[_q8]`, R9 W3).
//!
//! The runtime `KernelCompiler` builds the exact module source the owned launcher loads
//! (`Gpu::inkling2_attn_decode_fa2_pos_owned` / `_q8_owned` on exact gfx1201) for gfx1201, the radiowave
//! sidecar is attached, and `railgun-cert certify` must report the flat symbol `Proven` with nothing
//! unresolved and no dynamic kernarg read, the object sha256 must equal the pin of the census closure
//! (`1e58772a…` F16, `df3affd9…` Q8), while the stock partial of the same family stays refused (the positive
//! control that the gate can fail). The kernarg ABI of each flat symbol must be the incumbent's, and the
//! flat kernel's parameter list is the incumbent's with each by-value `KvPlanes` table replaced by eight
//! separate 8-byte pointer parameters.
//!
//! Skipped with a printed reason when no hipcc resolves. Run:
//!
//!   cargo test -p rdna-compute --release --test inkling2_attn_partial_flat_cert_gfx1201 -- --nocapture

use std::path::PathBuf;
use std::sync::Arc;

use railgun::kernel::{author, Arg, KernelFacts, KernelRef, LaunchRecord, Lowering, NodeFacts};
use railgun::Binding;
use railgun_cert::{certify, KernelRecord, Receipt, STATUS_PROVEN};
use rdna_compute::inkling2_attention::{
    INKLING2_ATTN_FA2_MERGE_POS, INKLING2_ATTN_FA2_PARTIAL_POS,
    INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201, INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8,
    INKLING2_ATTN_FA2_POS_FLAT_GFX1201_HIP_SRC, INKLING2_ATTN_FA2_POS_FLAT_GFX1201_MODULE,
    INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_HIP_SRC, INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_MODULE,
    INKLING2_ATTN_FA2_POS_HIP_SRC, INKLING2_ATTN_FA2_POS_MODULE, INKLING2_ATTN_FA2_POS_Q8_HIP_SRC,
    INKLING2_ATTN_FA2_POS_Q8_MODULE,
};
use rdna_compute::KernelCompiler;

const STOCK_Q8_PARTIAL: &str = "inkling2_attn_fa2_partial_pos_gfx1201_q8";

/// The 200 B kernarg the stock and flat launches share: `q`, two 8-pointer plane tables, `rel`, `table`,
/// `sink`, `pos`, `lse`, `oacc`, then `ring`, `n_rel`, `n_extent`, `inv_sqrt_d`.
const KERNARG_SEGMENT: u32 = 200;

const F16_SHA: &str = "1e58772a2a54f2a6091bfceb78ecaa5cd56566ca86f667dbfb5a8b9985dfa6f7";
const Q8_SHA: &str = "df3affd93408a1c357bb25826574dca5c683245c693a1eff36740e4c5100331a";

fn work_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("r9w3part_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Compile `source` for gfx1201 exactly as the JIT does, attach the radiowave sidecar and certify.
fn certified(kc: &KernelCompiler, dir: &std::path::Path, module: &str, source: &str) -> Receipt {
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
    r
}

fn kernel<'r>(r: &'r Receipt, symbol: &str) -> &'r KernelRecord {
    r.railgun
        .kernels
        .iter()
        .find(|k| k.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} missing from {:?}", r.railgun.kernels.len()))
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

#[allow(clippy::type_complexity)]
fn cases() -> [(
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    bool,
); 2] {
    [
        (
            "f16",
            INKLING2_ATTN_FA2_POS_FLAT_GFX1201_MODULE,
            INKLING2_ATTN_FA2_POS_FLAT_GFX1201_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201,
            F16_SHA,
            INKLING2_ATTN_FA2_POS_MODULE,
            INKLING2_ATTN_FA2_POS_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS,
            false,
        ),
        (
            "q8",
            INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_MODULE,
            INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8,
            Q8_SHA,
            INKLING2_ATTN_FA2_POS_Q8_MODULE,
            INKLING2_ATTN_FA2_POS_Q8_HIP_SRC,
            STOCK_Q8_PARTIAL,
            true,
        ),
    ]
}

#[test]
fn the_flat_partials_certify_proven_at_the_pinned_objects_and_the_stock_stays_refused() {
    let Some(kc) = gate() else { return };
    let dir = work_dir("cert");
    for (tag, module, src, sym, sha, stock_module, stock_src, stock_sym, _q8) in cases() {
        let flat = certified(&kc, &dir.join(tag), module, src);
        let k = kernel(&flat, sym);
        println!(
            "{tag}: flat {sym} object {} status {} unresolved {:?}",
            flat.object_sha256, k.status, k.unresolved
        );
        assert_eq!(flat.object_sha256, sha, "{sym}: the pinned object");
        assert_eq!(k.status, STATUS_PROVEN, "{sym}: {:?}", k.unresolved);
        assert!(k.unresolved.is_empty(), "{sym}");
        assert!(
            !k.dynamic_kernarg_reads && !k.taint_overflow,
            "{sym}: a computed-offset kernarg read survived codegen"
        );
        assert_eq!(k.differential.status, "pass", "{sym}");
        assert_eq!(k.kernarg_size, KERNARG_SEGMENT, "{sym}: ABI");
        assert_eq!(k.side.scratch, 0, "{sym}: scratch instructions");
        // q / 16 plane roots / rel / table / sink: vector loads; pos: the scalar load of the position
        // word; lse / oacc: vector stores, at the incumbent's offsets.
        for off in (0u32..=176).step_by(8) {
            let a = k
                .args
                .iter()
                .find(|a| a.offset == off)
                .unwrap_or_else(|| panic!("{sym}: no arg at {off}: {:?}", k.args));
            assert_eq!(a.role, "pointer", "{sym} arg {off}");
            assert_eq!(a.size, 8, "{sym} arg {off}");
            let want = match off {
                160 => "smem_load",
                168 | 176 => "vmem_store",
                _ => "vmem_load",
            };
            assert!(
                a.classes.iter().any(|c| c == want),
                "{sym} {off}: {:?}",
                a.classes
            );
        }

        // Positive control: the stock partial of the same family is not certifiable.
        let stock = certified(
            &kc,
            &dir.join(format!("{tag}_stock")),
            stock_module,
            stock_src,
        );
        let sk = kernel(&stock, stock_sym);
        println!(
            "{tag}: stock {stock_sym} object {} status {} dynamic {}",
            stock.object_sha256, sk.status, sk.dynamic_kernarg_reads
        );
        assert_ne!(sk.status, STATUS_PROVEN, "{stock_sym}");
        assert_eq!(sk.kernarg_size, KERNARG_SEGMENT, "{stock_sym}");
        if tag == "f16" {
            assert_eq!(
                kernel(&stock, INKLING2_ATTN_FA2_MERGE_POS).status,
                STATUS_PROVEN
            );
        }
    }
}

/// The flat kernel's parameter list is the stock one with each by-value `KvPlanes` table replaced by
/// eight separate 8-byte pointer parameters, in order (the kernarg byte layout is the incumbent's).
#[test]
fn flat_signature_is_the_stock_signature_with_flattened_tables() {
    fn params(src: &str, sym: &str) -> Vec<String> {
        let at = src
            .find(&format!("INK_SYM({sym})("))
            .unwrap_or_else(|| panic!("{sym} not in source"));
        let rest = &src[at + sym.len() + "INK_SYM()(".len()..];
        let end = rest.find(')').expect("param list end");
        rest[..end]
            .split(',')
            .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect()
    }
    let inc = params(
        INKLING2_ATTN_FA2_POS_HIP_SRC,
        "inkling2_attn_fa2_partial_pos_gfx1201",
    );
    let flat = params(
        INKLING2_ATTN_FA2_POS_FLAT_GFX1201_HIP_SRC,
        "inkling2_attn_fa2_partial_pos_flat_gfx1201",
    );
    assert_eq!(inc.len(), 13, "{inc:?}");
    let mut want: Vec<String> = Vec::new();
    for p in &inc {
        match p.as_str() {
            "KvPlanes kp" => want.extend((0..8).map(|i| format!("const unsigned short* k{i}"))),
            "KvPlanes vp" => want.extend((0..8).map(|i| format!("const unsigned short* v{i}"))),
            _ => want.push(p.clone()),
        }
    }
    assert_eq!(flat.len(), 27);
    assert_eq!(flat, want);
    // The Q8 source prepends a define only.
    assert!(
        INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_HIP_SRC.ends_with(include_str!(
            "../../../kernels/src/inkling2_attn_fa2_decode_flat.gfx1201.hip"
        ))
    );
}

/// One launch of `symbol` as the owned launcher issues it (208 B padded kernarg of the 200 B ABI), with
/// every pointer's allocation reported. F16: eight K and eight V allocations; Q8: one K and one V
/// allocation, root `h` at `+h * 136`.
fn launch_record(receipt: &Receipt, module: &str, symbol: &str, q8: bool) -> LaunchRecord {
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
    let ring = 2053u64;
    let mut kernarg: Vec<u8> = Vec::new();
    let mut allocations = Vec::new();
    let mut ptr = |kernarg: &mut Vec<u8>, base: u64, bytes: u64, interior: u64| {
        allocations.push((kernarg.len() as u32, Ok(Binding { base, bytes })));
        kernarg.extend((base + interior).to_le_bytes());
    };
    ptr(&mut kernarg, 0x1000_0000, 24 * 128 * 4, 0);
    for side_base in [0x2000_0000u64, 0x3000_0000] {
        for h in 0..8u64 {
            if q8 {
                ptr(&mut kernarg, side_base, ring * 1088, h * 136);
            } else {
                ptr(&mut kernarg, side_base + h * 0x10_0000, ring * 256, 0);
            }
        }
    }
    ptr(&mut kernarg, 0x4000_0000, 24 * 16 * 4, 0); // rel
    ptr(&mut kernarg, 0x4100_0000, 16 * 1024 * 4, 0); // table
    ptr(&mut kernarg, 0x4200_0000, 24 * 4, 0); // sink
    ptr(&mut kernarg, 0x4300_0000, 16, 0); // pos record
    ptr(&mut kernarg, 0x4400_0000, 32 * 24 * 4, 0); // lse
    ptr(&mut kernarg, 0x4500_0000, 32 * 24 * 128 * 4, 0); // oacc
    kernarg.extend((ring as i32).to_le_bytes());
    kernarg.extend(16i32.to_le_bytes());
    kernarg.extend(1024i32.to_le_bytes());
    kernarg.extend((1.0f32 / 128f32.sqrt()).to_le_bytes());
    assert_eq!(kernarg.len(), KERNARG_SEGMENT as usize);
    kernarg.resize(208, 0);
    LaunchRecord {
        symbol: symbol.into(),
        grid: [8, 8, 1],
        block: [128, 1, 1],
        dynamic_lds: 0,
        kernarg,
        declared: Vec::new(),
        facts: Ok(facts),
        allocations,
    }
}

/// `railgun::kernel::author` authors both flat nodes as certified nodes (every pointer argument an 8-byte
/// `Arg::Resource`, no refusal) and still authors the stock partial HipDirect (the control: the gate fails
/// on the by-value, Unknown object).
#[test]
fn railgun_author_accepts_both_flat_nodes() {
    let Some(kc) = gate() else { return };
    let dir = work_dir("author");
    for (tag, module, src, sym, _sha, stock_module, stock_src, stock_sym, q8) in cases() {
        let flat = certified(&kc, &dir.join(tag), module, src);
        let k = kernel(&flat, sym);
        let ptrs: Vec<u32> = k
            .args
            .iter()
            .filter(|a| a.role == "pointer")
            .map(|a| a.offset)
            .collect();
        assert!(k.args.iter().all(|a| a.role != "pointer" || a.size == 8));
        let want: Vec<u32> = (0..=22).map(|i| i * 8).collect();
        assert_eq!(ptrs, want, "{sym}: pointer args at 0, 8, ..., 176");

        let prog = author("gfx1201", &[launch_record(&flat, module, sym, q8)]);
        let node = &prog.nodes[0];
        println!(
            "{tag}: author {sym}: lowering {:?}, {} resources, {} effects",
            node.lowering,
            prog.resources.len(),
            node.effects.len()
        );
        assert!(
            !matches!(node.lowering, Lowering::HipDirect { .. }),
            "{sym}: refused: {:?}",
            node.lowering
        );
        for off in &want {
            assert!(
                node.args
                    .iter()
                    .any(|(o, a)| o == off && matches!(a, Arg::Resource { .. })),
                "{sym}: pointer +{off} is not a resource argument"
            );
        }
        // 16 plane roots + q, rel, table, sink, pos, lse, oacc: Q8's K/V roots share one allocation each.
        assert_eq!(prog.resources.len(), if q8 { 9 } else { 23 }, "{sym}");

        let stock = certified(
            &kc,
            &dir.join(format!("{tag}_stock")),
            stock_module,
            stock_src,
        );
        let sp = author(
            "gfx1201",
            &[launch_record(&stock, stock_module, stock_sym, q8)],
        );
        assert!(
            matches!(sp.nodes[0].lowering, Lowering::HipDirect { .. }),
            "{stock_sym}: control must be HipDirect, got {:?}",
            sp.nodes[0].lowering
        );
    }
}
