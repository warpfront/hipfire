// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Certification of the exact gfx1151 (Halo) owned route-row pair that the Inkling-2-Mini owned decode
//! launches in place of the incumbent one-launch `inkling2_fz_route_row_f32` (Halo slice-D closure, W8).
//!
//! The fixture is the hipcc object of module `inkling2_fuse_row_route_own_gfx11` built from the same
//! `INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC` the gfx1100 program loads, by the product flags
//! (`--genco --offload-arch=gfx1151 -O3 --no-offload-compress -fuse-cuid=none -mcode-object-version=6`);
//! its sha256 is pinned below.
//!
//! * `inkling2_fz_route_topk_own_gfx11` is **Proven** (one block; no table read).
//! * `inkling2_fz_route_prod_own_gfx11` is **Conditional** with one `sealed_table` witness: the 48 per-layer AWQ
//!   scale-pointer tables (table argument at kernarg +16, bound `n_experts` kernarg u32 at +48, 8-byte
//!   entries), the entry fetched by a scalar load behind the scalar `id < n_experts` guard and read
//!   through by two `flat_load_b128`.
//! * Control: the incumbent fused kernel of the same toolchain (`inkling2_fuse_row` module) stays
//!   `Unknown` (`base-memory-derived` x2: the table index is a vector value read from LDS), so the split is
//!   what makes the family certifiable; it is the reason for the +48 launches.
use railgun_cert::{
    certify, KernelRecord, Receipt, SEALED_BOUND_KERNARG, STATUS_CONDITIONAL, STATUS_PROVEN,
    STATUS_UNKNOWN, WITNESS_SEALED_TABLE,
};

const SPLIT: &[u8] = include_bytes!("fixtures/inkling2_route_row_split.gfx1151.hsaco");
const SPLIT_SHA: &str = "ccdd0fcb1ab52c7d94dfed2cc1c54971390910d318ed2f492cb0d38e3258f943";
const SPLIT_ELF_SHA: &str = "a53217bba8a4fc54850808dbbad50cdae733341b3552e94efc48865e622de68c";
const FUSED: &[u8] = include_bytes!("fixtures/inkling2_fuse_row_fused.gfx1151.hsaco");
const FUSED_SHA: &str = "b0d05b246628daea39a1b73c31a3cc2b111002ced5b5f87f7d7845fd28252e24";

const TOPK: &str = "inkling2_fz_route_topk_own_gfx11";
const PROD: &str = "inkling2_fz_route_prod_own_gfx11";
const FUSED_SYMBOL: &str = "inkling2_fz_route_row_f32";

fn kernel<'r>(r: &'r Receipt, symbol: &str) -> &'r KernelRecord {
    r.railgun
        .kernels
        .iter()
        .find(|k| k.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} missing"))
}

fn admits(r: &Receipt, k: &KernelRecord) -> bool {
    k.validate_case(&r.object_sha256, &r.device_elf_sha256, &r.arch)
        .is_ok()
}

#[test]
fn the_split_pair_is_the_pinned_gfx1151_object() {
    let r = certify(SPLIT, None).expect("certifies");
    assert_eq!(r.arch, "gfx1151");
    assert_eq!(r.object_sha256, SPLIT_SHA);
    assert_eq!(r.device_elf_sha256, SPLIT_ELF_SHA);
    assert_eq!(r.railgun.kernels.len(), 2);
}

#[test]
fn topk_is_proven_and_prod_is_the_sealed_table_conditional() {
    let r = certify(SPLIT, None).expect("certifies");

    let k = kernel(&r, TOPK);
    assert_eq!(k.status, STATUS_PROVEN, "{:?}", k.unresolved);
    assert!(k.unresolved.is_empty());
    assert!(k.required_witnesses.is_empty() && k.sealed_tables.is_empty());
    assert_eq!(k.kernarg_size, 96);
    assert_eq!(k.differential.status, "pass");
    assert!(!k.dynamic_kernarg_reads && !k.taint_overflow);
    assert_eq!(k.side.scratch, 0);
    assert!(admits(&r, k));

    let k = kernel(&r, PROD);
    assert_eq!(k.status, STATUS_CONDITIONAL, "{:?}", k.unresolved);
    assert_ne!(k.status, STATUS_PROVEN);
    assert!(k.unresolved.is_empty());
    assert_eq!(k.required_witnesses, [WITNESS_SEALED_TABLE]);
    assert!(k.guards.is_empty() && k.indexed_effects.is_empty());
    assert_eq!(k.kernarg_size, 60);
    assert_eq!(k.differential.status, "pass");
    assert!(!k.dynamic_kernarg_reads && !k.taint_overflow);
    assert_eq!(k.side.scratch, 0);
    assert!(admits(&r, k));
    let [t] = &k.sealed_tables[..] else {
        panic!("one table, got {:?}", k.sealed_tables)
    };
    assert_eq!(t.table_arg_offset, 16);
    assert_eq!(
        (t.bound_kind.as_str(), t.bound_value, t.entry_bytes),
        (SEALED_BOUND_KERNARG, 48, 8)
    );
    assert!(!t.null_guarded);
    // One scalar entry fetch, two 16-byte flat reads linked to it.
    let [e] = &t.entries[..] else {
        panic!("one entry load, got {:?}", t.entries)
    };
    assert_eq!(
        (e.class.as_str(), e.path.as_str(), e.width),
        ("smem_load", "smem", 8)
    );
    assert_eq!(t.accesses.len(), 2);
    assert!(t.accesses.iter().all(|a| a.class == "vmem_load"
        && a.path == "flat"
        && a.width == 16
        && a.entry_pcs == [e.pc]));
    // Without the table witness the two reads are exactly the refusals the fused kernel has.
    assert_eq!(k.unguarded_unresolved.len(), 2);
    assert!(k
        .unguarded_unresolved
        .iter()
        .all(|u| u.rule == "base-memory-derived"));
    // The table argument is read, never written.
    let table_arg = k.args.iter().find(|a| a.offset == 16).expect("arg 16");
    assert_eq!(table_arg.mode.as_deref(), Some("read"));
    assert!(r.obligations.iter().any(|o| o == "SealedTableWitness"));
}

#[test]
fn a_changed_table_site_breaks_the_case_digest() {
    // The witness is bound to this object: a receipt re-pointed at another object or arch is refused.
    let r = certify(SPLIT, None).expect("certifies");
    let k = kernel(&r, PROD);
    assert!(admits(&r, k));
    assert!(k
        .validate_case(&FUSED_SHA, &r.device_elf_sha256, &r.arch)
        .is_err());
    assert!(k
        .validate_case(&r.object_sha256, &r.device_elf_sha256, "gfx1100")
        .is_err());
    assert!(k
        .validate_case(&r.object_sha256, FUSED_SHA, &r.arch)
        .is_err());
}

#[test]
fn the_fused_incumbent_stays_unknown() {
    let r = certify(FUSED, None).expect("certifies");
    assert_eq!(r.arch, "gfx1151");
    assert_eq!(r.object_sha256, FUSED_SHA);
    let k = kernel(&r, FUSED_SYMBOL);
    assert_eq!(k.status, STATUS_UNKNOWN);
    assert_eq!(k.kernarg_size, 400);
    assert!(k.sealed_tables.is_empty());
    assert_eq!(k.unresolved.len(), 2);
    assert!(k
        .unresolved
        .iter()
        .all(|u| u.rule == "base-memory-derived"));
}
