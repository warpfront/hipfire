// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Offline (no GPU) certification gate of the OWNED gfx1151 (Halo) device-position FA2
//! partials (`inkling2_attn_fa2_partial_pos_own_gfx11[_q8]`, halo slice-D closure W2: the
//! same objects `inkling2_attn_partial_own_cert` certifies for gfx1100, built for gfx1151).
//!
//! The runtime `KernelCompiler` builds the exact module source the owned launcher
//! loads (`Gpu::inkling2_attn_decode_fa2_pos_owned` / `_q8_owned`) for gfx1151, the
//! radiowave sidecar is attached, and `railgun-cert certify` must report the owned
//! symbol `Proven` with nothing unresolved and no dynamic kernarg read, while the
//! incumbent partial of the same family stays refused (`Unknown`, `base-memory-derived`
//! at its K/V vector loads): the positive control that the gate can fail. The
//! kernarg ABI (explicit-argument layout and segment size) of each owned symbol must be
//! the incumbent's, and the incumbent module source must not have changed.
//!
//! Skipped with a printed reason when no hipcc resolves. Run:
//!
//!   cargo test -p rdna-compute --release --test inkling2_attn_partial_own_cert -- --nocapture

use std::path::PathBuf;
use std::sync::Arc;

use peacemaker_ir::envelope::Source as IrSource;
use peacemaker_ir::inst::Arch as IrArch;
use peacemaker_lift::bundle::SourceCodec;
use railgun::kernel::{author, Arg, KernelFacts, KernelRef, LaunchRecord, Lowering, NodeFacts};
use railgun::Binding;
use railgun_cert::{certify, KernelRecord, Receipt, STATUS_PROVEN, STATUS_UNKNOWN};
use rdna_compute::inkling2_attention::{
    INKLING2_ATTN_FA2_GFX11_POS_HIP_SRC, INKLING2_ATTN_FA2_GFX11_POS_MODULE,
    INKLING2_ATTN_FA2_GFX11_POS_Q8_HIP_SRC, INKLING2_ATTN_FA2_GFX11_POS_Q8_MODULE,
    INKLING2_ATTN_FA2_MERGE_POS_GFX11, INKLING2_ATTN_FA2_PARTIAL_POS_GFX11,
    INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11, INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8,
    INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC, INKLING2_ATTN_FA2_POS_OWN_GFX11_MODULE,
    INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC, INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_MODULE,
};
use rdna_compute::KernelCompiler;
use redline_rocr::packet::LaunchGeometry;
use redline_rocr::{Gfx10KernelImage, Gfx10Pm4BuildError, Gfx10Pm4CommandBuffer};

const INCUMBENT_Q8_PARTIAL: &str = "inkling2_attn_fa2_partial_pos_gfx11_q8";

/// The 200 B kernarg the three launches share: `q`, two 8-pointer plane tables,
/// `rel`, `table`, `sink`, `pos`, `lse`, `oacc`, then `ring`, `n_rel`, `n_extent`,
/// `inv_sqrt_d`.
const KERNARG_SEGMENT: u32 = 200;

/// Object digests of the Halo toolchain's build of the two owned partials (CENSUS closure pins).
const PIN_F16: &str = "aab718aac4ab719f27760447c0d92f62ee541669d9b94023a2901e374f456a4a";
const PIN_Q8: &str = "c4ac6afbdf8117afcbd354c1e54080c0addc450948dde69338ab1bac7aeca789";

fn work_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("halod_w2part_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Compile `source` for gfx1151 exactly as the JIT does, attach the radiowave
/// sidecar and certify the object.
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
    assert_eq!(r.arch, "gfx1151", "{module}");
    r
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
    // Keep the compiler's cache side effects out of $HOME (the only test of this
    // file that builds a KernelCompiler).
    let home = work_dir("home");
    std::fs::create_dir_all(home.join("cache")).unwrap();
    std::env::set_var("HIPFIRE_KERNEL_CACHE", home.join("cache"));
    std::env::set_var("HIPFIRE_HOME", home.join("home"));
    Some(KernelCompiler::new("gfx1151", String::new()).expect("gfx1151 compiler"))
}

#[test]
fn the_owned_partials_certify_proven_and_the_incumbents_stay_refused() {
    let Some(kc) = gate() else { return };
    let dir = work_dir("cert");
    for (tag, own_module, own_src, own_sym, inc_module, inc_src, inc_sym, inc_sites) in [
        (
            "f16",
            INKLING2_ATTN_FA2_POS_OWN_GFX11_MODULE,
            INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11,
            INKLING2_ATTN_FA2_GFX11_POS_MODULE,
            INKLING2_ATTN_FA2_GFX11_POS_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_GFX11,
            4usize,
        ),
        (
            "q8",
            INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_MODULE,
            INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8,
            INKLING2_ATTN_FA2_GFX11_POS_Q8_MODULE,
            INKLING2_ATTN_FA2_GFX11_POS_Q8_HIP_SRC,
            INCUMBENT_Q8_PARTIAL,
            8usize,
        ),
    ] {
        let own = certified(&kc, &dir.join(tag), own_module, own_src);
        let k = kernel(&own, own_sym);
        println!(
            "{tag}: owned {own_sym} object {} status {} unresolved {:?}",
            own.object_sha256, k.status, k.unresolved
        );
        assert_eq!(k.status, STATUS_PROVEN, "{own_sym}: {:?}", k.unresolved);
        // Pin: the object the Halo toolchain builds from the registered source.
        assert_eq!(
            own.object_sha256,
            if tag == "f16" { PIN_F16 } else { PIN_Q8 },
            "{own_sym}: object sha"
        );
        assert!(k.unresolved.is_empty(), "{own_sym}");
        assert!(
            !k.dynamic_kernarg_reads && !k.taint_overflow,
            "{own_sym}: a computed-offset kernarg read survived codegen"
        );
        assert_eq!(k.differential.status, "pass", "{own_sym}");
        assert_eq!(k.kernarg_size, KERNARG_SEGMENT, "{own_sym}: ABI");
        // Every pointer argument is an 8-byte pointer: q, 8 K roots, 8 V roots, rel,
        // table, sink, pos, lse, oacc at the incumbent's offsets.
        for off in (0u32..=176).step_by(8) {
            let a = k
                .args
                .iter()
                .find(|a| a.offset == off)
                .unwrap_or_else(|| panic!("{own_sym}: no arg at {off}: {:?}", k.args));
            assert_eq!(a.role, "pointer", "{own_sym} arg {off}");
            assert_eq!(a.size, 8, "{own_sym} arg {off}");
            // q / 16 plane roots / rel / table / sink: vector loads; pos: the scalar load
            // of the position word; lse / oacc: vector stores.
            let want = match off {
                160 => "smem_load",
                168 | 176 => "vmem_store",
                _ => "vmem_load",
            };
            assert!(
                a.classes.iter().any(|c| c == want),
                "{own_sym} {off}: {:?}",
                a.classes
            );
        }

        // Positive control: the incumbent of the same family is refused at its
        // K/V vector loads.
        let inc = certified(&kc, &dir.join(format!("{tag}_inc")), inc_module, inc_src);
        let ik = kernel(&inc, inc_sym);
        println!(
            "{tag}: incumbent {inc_sym} object {} status {} {:?}",
            inc.object_sha256,
            ik.status,
            rules(ik)
        );
        assert_eq!(ik.status, STATUS_UNKNOWN, "{inc_sym}");
        assert!(ik.dynamic_kernarg_reads, "{inc_sym}");
        assert_eq!(rules(ik), [("base-memory-derived", inc_sites)], "{inc_sym}");
        assert_eq!(ik.kernarg_size, KERNARG_SEGMENT, "{inc_sym}");
        // The incumbent object's other kernel (the merge, F16 module only) stays Proven.
        if tag == "f16" {
            assert_eq!(
                kernel(&inc, INKLING2_ATTN_FA2_MERGE_POS_GFX11).status,
                STATUS_PROVEN
            );
        }
    }
}

/// The owned kernel's parameter list is the incumbent's with each by-value
/// `KvPlanes` table replaced by eight separate 8-byte pointer parameters (railgun's
/// `author` accepts only 8-byte pointer arguments): same order, so the kernarg byte
/// layout is the incumbent's (the launcher bytes are compared on hardware).
#[test]
fn owned_signature_is_the_incumbent_signature_with_flattened_tables() {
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
        INKLING2_ATTN_FA2_GFX11_POS_HIP_SRC,
        "inkling2_attn_fa2_partial_pos_gfx11",
    );
    let own = params(
        INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC,
        "inkling2_attn_fa2_partial_pos_own_gfx11",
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
    assert_eq!(own.len(), 27);
    assert_eq!(own, want);
    // Q8 sources prepend a define only; the kernel text is the same.
    assert!(INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC
        .ends_with(INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC));
}

/// One launch of `symbol` as the owned launcher issues it (208 B padded kernarg of the
/// 200 B ABI), with every pointer's allocation reported. F16: eight K and eight V
/// allocations; Q8: one K and one V allocation, root `h` at `+h * 136`.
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

/// `railgun::kernel::author` authors both owned nodes as certified PM4 nodes (every
/// pointer argument an 8-byte `Arg::Resource`, no refusal) and still authors the
/// incumbent HipDirect (the control: the gate fails on the 64-byte-table, Unknown
/// object).
#[test]
fn railgun_author_accepts_both_owned_nodes() {
    let Some(kc) = gate() else { return };
    let dir = work_dir("author");
    for (tag, own_module, own_src, own_sym, inc_module, inc_src, inc_sym, q8) in [
        (
            "f16",
            INKLING2_ATTN_FA2_POS_OWN_GFX11_MODULE,
            INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11,
            INKLING2_ATTN_FA2_GFX11_POS_MODULE,
            INKLING2_ATTN_FA2_GFX11_POS_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_GFX11,
            false,
        ),
        (
            "q8",
            INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_MODULE,
            INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8,
            INKLING2_ATTN_FA2_GFX11_POS_Q8_MODULE,
            INKLING2_ATTN_FA2_GFX11_POS_Q8_HIP_SRC,
            INCUMBENT_Q8_PARTIAL,
            true,
        ),
    ] {
        let own = certified(&kc, &dir.join(tag), own_module, own_src);
        let k = kernel(&own, own_sym);
        // Every pointer argument of the certified facts is 8 bytes.
        let ptrs: Vec<u32> = k
            .args
            .iter()
            .filter(|a| a.role == "pointer")
            .map(|a| a.offset)
            .collect();
        assert!(k.args.iter().all(|a| a.role != "pointer" || a.size == 8));
        let want: Vec<u32> = (0..=22).map(|i| i * 8).collect();
        assert_eq!(ptrs, want, "{own_sym}: pointer args at 0, 8, ..., 176");

        let prog = author("gfx1151", &[launch_record(&own, own_module, own_sym, q8)]);
        let node = &prog.nodes[0];
        println!(
            "{tag}: author {own_sym}: lowering {:?}, {} resources, {} effects",
            node.lowering,
            prog.resources.len(),
            node.effects.len()
        );
        assert_eq!(node.lowering, Lowering::Pm4, "{own_sym}");
        for off in &want {
            assert!(
                node.args
                    .iter()
                    .any(|(o, a)| o == off && matches!(a, Arg::Resource { .. })),
                "{own_sym}: pointer +{off} is not a resource argument"
            );
        }
        // 16 plane roots + q, rel, table, sink, pos, lse, oacc: Q8's K/V roots share
        // one allocation each.
        assert_eq!(prog.resources.len(), if q8 { 9 } else { 23 }, "{own_sym}");

        let inc = certified(&kc, &dir.join(format!("{tag}_inc")), inc_module, inc_src);
        let ip = author("gfx1151", &[launch_record(&inc, inc_module, inc_sym, q8)]);
        assert!(
            matches!(ip.nodes[0].lowering, Lowering::HipDirect { .. }),
            "{inc_sym}: control must be HipDirect, got {:?}",
            ip.nodes[0].lowering
        );
    }
}

/// The kernel image of `symbol` in the compiled object at `path` as the GFX11 PM4
/// command buffer sees it (descriptor resources, group / private segment sizes), with a
/// synthetic aligned code entry.
fn pm4_image(path: &std::path::Path, symbol: &str) -> (Gfx10KernelImage, u32, u32) {
    let bytes = std::fs::read(path).unwrap();
    let (_, images) = IrSource::read(&bytes, IrArch::Gfx1151).expect("object envelope");
    let k = images
        .into_iter()
        .find(|k| k.name == symbol)
        .unwrap_or_else(|| panic!("{symbol} not in {}", path.display()));
    let d = &k.descriptor;
    let meta_private = k.metadata.parsed.private_segment_fixed_size;
    (
        Gfx10KernelImage {
            code_entry: 0x1000,
            compute_pgm_rsrc1: d.compute_pgm_rsrc1.0,
            compute_pgm_rsrc2: d.compute_pgm_rsrc2.0,
            compute_pgm_rsrc3: d.compute_pgm_rsrc3.0,
            group_segment_size: d.group_segment_fixed_size,
            private_segment_size: d.private_segment_fixed_size,
            dynamic_callstack: false,
            wave32: d.kernel_code_properties.wave32(),
            kernel_code_properties: d.kernel_code_properties.0,
        },
        d.private_segment_fixed_size,
        meta_private,
    )
}

/// The GFX10/GFX11 PM4 command buffer has no scratch ring: a kernel with a private
/// segment is refused at lowering (`ScratchNotProvisioned`). Both owned partials must
/// have no private segment (no spill: `.private_segment_fixed_size` 0 in the descriptor
/// and the metadata, zero scratch instructions in the receipt) and lower to a PM4
/// dispatch on a bare command buffer; the incumbents (which spill) are the control.
#[test]
fn owned_partials_lower_to_pm4_without_a_scratch_ring() {
    let Some(kc) = gate() else { return };
    let dir = work_dir("scratch");
    let geometry = LaunchGeometry::new([8 * 128, 8, 1], [128, 1, 1]).unwrap();
    for (tag, own_module, own_src, own_sym, inc_module, inc_src, inc_sym) in [
        (
            "f16",
            INKLING2_ATTN_FA2_POS_OWN_GFX11_MODULE,
            INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11,
            INKLING2_ATTN_FA2_GFX11_POS_MODULE,
            INKLING2_ATTN_FA2_GFX11_POS_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_GFX11,
        ),
        (
            "q8",
            INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_MODULE,
            INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC,
            INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8,
            INKLING2_ATTN_FA2_GFX11_POS_Q8_MODULE,
            INKLING2_ATTN_FA2_GFX11_POS_Q8_HIP_SRC,
            INCUMBENT_Q8_PARTIAL,
        ),
    ] {
        let own_dir = dir.join(tag);
        let own = certified(&kc, &own_dir, own_module, own_src);
        assert_eq!(kernel(&own, own_sym).status, STATUS_PROVEN, "{own_sym}");
        assert_eq!(
            kernel(&own, own_sym).side.scratch,
            0,
            "{own_sym}: scratch instructions in the receipt"
        );
        let (image, private, meta_private) =
            pm4_image(&own_dir.join(format!("{own_module}.hsaco")), own_sym);
        assert_eq!(
            (private, meta_private),
            (0, 0),
            "{own_sym}: private segment"
        );
        let mut commands = Gfx10Pm4CommandBuffer::new();
        commands
            .dispatch_image(&image, geometry, 0, &[0u32; 6])
            .unwrap_or_else(|e| panic!("{own_sym}: PM4 lowering refused: {e}"));
        assert!(!commands.is_empty());
        println!(
            "{tag}: {own_sym}: private 0, scratch insts 0, PM4 dispatch ok, group {} B",
            image.group_segment_size
        );

        // Control: the incumbent spills and the same lowering refuses it.
        let inc_dir = dir.join(format!("{tag}_inc"));
        let inc = certified(&kc, &inc_dir, inc_module, inc_src);
        assert!(kernel(&inc, inc_sym).side.scratch > 0, "{inc_sym}");
        let (iimage, iprivate, _) =
            pm4_image(&inc_dir.join(format!("{inc_module}.hsaco")), inc_sym);
        assert!(
            iprivate > 0,
            "{inc_sym}: control must have a private segment"
        );
        let err = Gfx10Pm4CommandBuffer::new()
            .dispatch_image(&iimage, geometry, 0, &[0u32; 6])
            .unwrap_err();
        assert_eq!(
            err,
            Gfx10Pm4BuildError::ScratchNotProvisioned {
                private_bytes: iprivate
            },
            "{inc_sym}"
        );
    }
}
