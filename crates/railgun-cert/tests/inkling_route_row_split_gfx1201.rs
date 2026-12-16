// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Certification of the exact gfx1201 (R9700) owned route-row split pair that the Inkling-2-Mini owned decode
//! launches in place of the incumbent one-launch `inkling2_fz_route_row_f32` (R9 W8, the fallback closure of
//! the route row; the fused closure is `route_row_loaded_object.rs`).
//!
//! The fixture is the hipcc object of module `inkling2_fuse_row_route_own_gfx11` built from the same
//! `INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC` the gfx1100 and gfx1151 programs load, by the product flags
//! (`--genco --offload-arch=gfx1201 -O3 --no-offload-compress -fuse-cuid=none -mcode-object-version=6`), built
//! offline by the r9cov census seat; its sha256 is pinned below. It is NOT yet compared with an object a
//! runtime load wrote (the W11 coverage gate does that for every occurrence, the fused row's loaded object
//! is already pinned in `route_row_loaded_object.rs`).
//!
//! * `inkling2_fz_route_topk_own_gfx11` is **Proven** (one block; no table read).
//! * `inkling2_fz_route_prod_own_gfx11` is **Conditional** with one `sealed_table` witness: the 48 per-layer AWQ
//!   scale-pointer tables (table argument at kernarg +16, bound `n_experts` kernarg u32 at +48, 8-byte
//!   entries), the entry fetched by a scalar load behind the scalar `id < n_experts` guard and read through by
//!   two `flat_load_b128`.
//! * The two closures of the route row are two distinct certified objects: the pair here (table at +16, bound
//!   at +48) and the fused row (table at +80, bound at +112), so the sealed-table bind of the owned program
//!   reads each launch's own table offset.
use railgun_cert::{
    certify, KernelRecord, Receipt, SEALED_BOUND_KERNARG, STATUS_CONDITIONAL, STATUS_PROVEN,
    WITNESS_SEALED_TABLE,
};

const SPLIT: &[u8] = include_bytes!("fixtures/inkling2_route_row_split.gfx1201.hsaco");
const SPLIT_SHA: &str = "3e95edcdeee057b6e66d737d1032aea56deaab238c2301dc0fef0176c2be45af";
const SPLIT_ELF_SHA: &str = "1d4475a9744fa93580a968ee8d0bf72d94856f54059e118322baec36870d6f6c";
const FUSED: &[u8] = include_bytes!("fixtures/inkling2_route_row_fused_loaded.gfx1201.hsaco");
const FUSED_SHA: &str = "1eea98c5d920f8b99baea5200c6ddb0edea8c794994e2fd1455f450775fafa14";

const TOPK: &str = "inkling2_fz_route_topk_own_gfx11";
const PROD: &str = "inkling2_fz_route_prod_own_gfx11";
const FUSED_SYMBOL: &str = "inkling2_fz_route_row_f32_own_gfx11";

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
fn the_split_pair_is_the_pinned_gfx1201_object() {
    let r = certify(SPLIT, None).expect("certifies");
    assert_eq!(r.arch, "gfx1201");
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
    // Without the table witness the two reads are exactly the refusals the incumbent has.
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
        .validate_case(FUSED_SHA, &r.device_elf_sha256, &r.arch)
        .is_err());
    assert!(k
        .validate_case(&r.object_sha256, &r.device_elf_sha256, "gfx1100")
        .is_err());
    assert!(k
        .validate_case(&r.object_sha256, FUSED_SHA, &r.arch)
        .is_err());
}

#[test]
fn the_fused_row_is_the_other_sealed_table_closure_of_the_same_seam() {
    // The fused closure's table is a different argument of a different kernarg image (400 bytes, table +80,
    // bound +112): the owned program reads each node's own table offset, so the two closures never share a
    // seal site, and the same 14-pointer ABI as the incumbent is what the fused launcher builds.
    let r = certify(FUSED, None).expect("certifies");
    assert_eq!(r.arch, "gfx1201");
    assert_eq!(r.object_sha256, FUSED_SHA);
    let k = kernel(&r, FUSED_SYMBOL);
    assert_eq!(k.status, STATUS_CONDITIONAL, "{:?}", k.unresolved);
    assert_eq!(k.kernarg_size, 400);
    assert_eq!(k.required_witnesses, [WITNESS_SEALED_TABLE]);
    let [t] = &k.sealed_tables[..] else {
        panic!("one table, got {:?}", k.sealed_tables)
    };
    assert_eq!(t.table_arg_offset, 80);
    assert_eq!(
        (t.bound_kind.as_str(), t.bound_value, t.entry_bytes),
        (SEALED_BOUND_KERNARG, 112, 8)
    );
    let split = certify(SPLIT, None).expect("certifies");
    let prod = kernel(&split, PROD);
    assert_ne!(prod.sealed_tables[0].table_arg_offset, t.table_arg_offset);
    assert_ne!(split.object_sha256, r.object_sha256);
}
