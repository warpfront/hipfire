// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt

//! Sidecar failures of the explicit Inkling-2-Mini draft head, at source
//! admission: read-only, CPU only, before any model teardown and any GPU
//! allocation. Needs the real artifact-C trunk and the real sidecars (set
//! `INKLING2_SPEC_TRUNK`, `INKLING2_SPEC_SIDECAR` and, for the mismatch arms,
//! `INKLING2_SPEC_OTHER_SIDECAR`, a sidecar built for another trunk), so every
//! test is `#[ignore]`d.
//!
//! The arms (each in its own scratch directory of symlinks, never beside the
//! artifacts):
//!   - `--spec mtp` / `--spec dspark` with no sidecar: refused, naming the path;
//!   - the paired sidecar under another name (renamed): refused as missing;
//!   - another trunk's sidecar under the paired name (mismatched): refused by
//!     the pin / digest check;
//!   - the paired sidecar: admitted;
//!   - `auto` / `off` with the paired sidecar present: admitted, and the
//!     admission opened exactly the files it opens with no sidecar at all (no
//!     probe of the sidecar).

use hipfire_loader::admission::{
    admit_source_with_options, KvBackendHints, KvBackendRequest, SourceAdmissionOptions,
};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::loader_api::SpecLoadCfg;
use std::path::{Path, PathBuf};

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// A scratch directory under the cargo test tmpdir holding `trunk` as
/// `inkling2-mini-xts-c.hfq` and, if given, `sidecar` under `sidecar_name`.
fn scratch(tag: &str, trunk: &Path, sidecar: Option<(&Path, &str)>) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "inkling2-spec-admission-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::os::unix::fs::symlink(trunk, dir.join("inkling2-mini-xts-c.hfq")).unwrap();
    if let Some((sidecar, name)) = sidecar {
        std::os::unix::fs::symlink(sidecar, dir.join(name)).unwrap();
    }
    dir
}

fn admit(dir: &Path, spec: SpecLoadCfg) -> Result<(), String> {
    let trunk = dir.join("inkling2-mini-xts-c.hfq");
    admit_source_with_options(
        trunk.to_str().unwrap(),
        1,
        1,
        KvBackendRequest::Automatic,
        None,
        "gfx1201",
        None,
        "auto",
        None,
        4096,
        KvBackendHints::without_device(),
        SourceAdmissionOptions {
            spec,
            ..SourceAdmissionOptions::default()
        },
    )
    .map(|_| ())
}

fn mtp_on() -> SpecLoadCfg {
    SpecLoadCfg {
        mtp: Some(true),
        dspark: Some(false),
        ..SpecLoadCfg::default()
    }
}

fn dspark_on() -> SpecLoadCfg {
    SpecLoadCfg {
        mtp: Some(false),
        dspark: Some(true),
        ..SpecLoadCfg::default()
    }
}

#[test]
#[ignore = "needs the artifact-C trunk (INKLING2_SPEC_TRUNK)"]
fn missing_sidecar_is_refused_before_anything_loads() {
    let trunk = env_path("INKLING2_SPEC_TRUNK");
    let dir = scratch("missing", &trunk, None);
    for spec in [mtp_on(), dspark_on()] {
        let error = admit(&dir, spec).expect_err("a missing sidecar must refuse");
        assert!(
            error.contains("inkling2-mini-xts-c-dspark.hfq") && error.contains("sidecar"),
            "{error}"
        );
    }
}

#[test]
#[ignore = "needs the artifact-C trunk and its sidecar"]
fn renamed_sidecar_is_refused_as_missing() {
    let trunk = env_path("INKLING2_SPEC_TRUNK");
    let sidecar = env_path("INKLING2_SPEC_SIDECAR");
    for name in [
        "inkling2-mini-xts-c.dspark.hfq",
        "inkling2-mini-xts-c-dspark",
        "inkling2-mini-xts-b-dspark.hfq",
        "inkling2-mini-xts-c.mtp",
    ] {
        let dir = scratch("renamed", &trunk, Some((&sidecar, name)));
        let error = admit(&dir, mtp_on()).expect_err(name);
        assert!(
            error.contains("inkling2-mini-xts-c-dspark.hfq"),
            "{name}: {error}"
        );
    }
}

#[test]
#[ignore = "needs the artifact-C trunk and a sidecar built for another trunk"]
fn mismatched_sidecar_is_refused_by_the_pin_and_digests() {
    let trunk = env_path("INKLING2_SPEC_TRUNK");
    let other = env_path("INKLING2_SPEC_OTHER_SIDECAR");
    let dir = scratch(
        "mismatch",
        &trunk,
        Some((&other, "inkling2-mini-xts-c-dspark.hfq")),
    );
    for spec in [mtp_on(), dspark_on()] {
        let error = admit(&dir, spec).expect_err("a foreign sidecar must refuse");
        assert!(error.contains("dspark"), "{error}");
        eprintln!("mismatch refusal: {error}");
    }
    // Not a sidecar at all: the trunk itself under the paired name.
    let dir = scratch(
        "trunk-as-sidecar",
        &trunk,
        Some((&trunk, "inkling2-mini-xts-c-dspark.hfq")),
    );
    let error = admit(&dir, mtp_on()).expect_err("the trunk is not its own sidecar");
    eprintln!("trunk-as-sidecar refusal: {error}");
}

#[test]
#[ignore = "needs the artifact-C trunk and its sidecar"]
fn paired_sidecar_is_admitted_and_auto_off_never_open_it() {
    let trunk = env_path("INKLING2_SPEC_TRUNK");
    let sidecar = env_path("INKLING2_SPEC_SIDECAR");
    let with = scratch(
        "paired",
        &trunk,
        Some((&sidecar, "inkling2-mini-xts-c-dspark.hfq")),
    );
    admit(&with, mtp_on()).expect("the paired sidecar is admitted (mtp)");
    admit(&with, dspark_on()).expect("the paired sidecar is admitted (dspark)");

    let without = scratch("alone", &trunk, None);
    let auto = SpecLoadCfg::default();
    let off = SpecLoadCfg {
        mtp: Some(false),
        dspark: Some(false),
        ..SpecLoadCfg::default()
    };
    for (name, spec) in [("auto", auto), ("off", off)] {
        let before = HfqFile::open_count();
        admit(&without, spec).unwrap_or_else(|e| panic!("{name} without a sidecar: {e}"));
        let alone = HfqFile::open_count() - before;
        let before = HfqFile::open_count();
        admit(&with, spec).unwrap_or_else(|e| panic!("{name} with a sidecar: {e}"));
        let paired = HfqFile::open_count() - before;
        assert_eq!(
            alone, paired,
            "{name} must open the same files with and without the sidecar beside it"
        );
    }
}
