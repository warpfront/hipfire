// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! A receipt is a pure function of the object and the certifier's code. Its bytes are hashed into a node's
//! `receipt_sha256`, which the pinned mixed-profile digests cover (`railgun::g4::mixed_profile_digest`), so a
//! receipt that read the repository (the old `git rev-parse HEAD` of the build-time source directory) made a
//! pin hold only in the worktree, at the commit, where it was captured. CPU only.
//!
//! One test (it sets process environment, which other tests of this binary must not race).
use railgun_jitcorpus::native_receipt_digests;

const ARCHS: [&str; 3] = ["gfx1100", "gfx1151", "gfx1201"];

fn digests() -> Vec<String> {
    ARCHS
        .iter()
        .flat_map(|a| native_receipt_digests(a, 4).expect("native receipts"))
        .collect()
}

#[test]
fn native_receipts_do_not_depend_on_the_repository_or_the_host() {
    let here = digests();
    assert!(!here.is_empty(), "no embedded native object on any arch");
    assert!(
        here.iter().all(|l| !l.ends_with(" rejected")),
        "a native object was rejected by the certifier:\n{}",
        here.join("\n")
    );

    // The runtime lookup the old code did: `git -C <build-time manifest dir> rev-parse HEAD`. Point git at the
    // repository this test runs in (a different answer than "unknown" on a host with no such directory), then at
    // nothing, then make `git` unfindable: all three must print the same lines.
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::env::set_var("GIT_DIR", repo.join(".git"));
    let with_repo = digests();
    std::env::set_var("GIT_DIR", "/nonexistent-git-dir");
    let with_broken_git = digests();
    std::env::remove_var("GIT_DIR");
    let path = std::env::var_os("PATH");
    std::env::set_var("PATH", "");
    let without_git = digests();
    match path {
        Some(p) => std::env::set_var("PATH", p),
        None => std::env::remove_var("PATH"),
    }
    assert_eq!(here, with_repo, "receipts follow the git repository");
    assert_eq!(here, with_broken_git, "receipts follow git's state");
    assert_eq!(
        here, without_git,
        "receipts depend on `git` being installed"
    );
}
