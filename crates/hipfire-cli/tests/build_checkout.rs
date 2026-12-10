//! `hipfire` finds its build checkout from the path of the running executable
//! (HIPF-1051). Unit tests run from `target/debug/deps/`, so only a copy of the
//! binary in another place reaches the call sites of `build_checkout()`.
#![cfg(target_os = "linux")]
use std::{fs, path::Path, process::Command};

/// Copy the binary with `cp`, so this process never holds a write descriptor on a file that it
/// then executes (`ETXTBSY`, see `run_stats.rs`).
fn place_binary(dir: &Path) -> std::path::PathBuf {
    fs::create_dir_all(dir).unwrap();
    let copy = dir.join("hipfire");
    let status = Command::new("cp")
        .arg(env!("CARGO_BIN_EXE_hipfire"))
        .arg(&copy)
        .status()
        .unwrap();
    assert!(status.success());
    copy
}

/// Install an executable that exits 0, with `sh` doing the write (see `place_binary`).
fn place_tui(dir: &Path) {
    let tui = dir.join("hipfire-tui");
    let status = Command::new("sh")
        .args([
            "-c",
            "printf '#!/bin/sh\\nexit 0\\n' > \"$1\" && chmod 755 \"$1\"",
        ])
        .arg("sh")
        .arg(&tui)
        .status()
        .unwrap();
    assert!(status.success());
}

fn cli(exe: &Path, home: &Path) -> Command {
    let mut c = Command::new(exe);
    c.env("HIPFIRE_HOME", home)
        .env("HIPFIRE_NO_REGISTRY_FETCH", "1")
        .env("ROCR_VISIBLE_DEVICES", "-1")
        .env("HIP_VISIBLE_DEVICES", "-1");
    c
}

fn source(exe: &Path, home: &Path) -> serde_json::Value {
    let out = cli(exe, home).args(["version", "--json"]).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap()["source"].clone()
}

#[test]
fn version_and_update_find_the_checkout_only_beside_a_hipfire_target_dir() {
    let tmp = std::env::temp_dir().join(format!("hipfire-build-checkout-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let home = tmp.join("home");
    fs::create_dir_all(&home).unwrap();

    // A hipfire checkout: `crates/hipfire-cli/Cargo.toml` plus the binary in `target/release`.
    let checkout = tmp.join("co");
    fs::create_dir_all(checkout.join("crates/hipfire-cli")).unwrap();
    fs::write(checkout.join("crates/hipfire-cli/Cargo.toml"), "").unwrap();
    let in_checkout = place_binary(&checkout.join("target/release"));
    let found = source(&in_checkout, &home);
    assert_eq!(found["kind"], "build checkout");
    assert_eq!(
        Path::new(found["path"].as_str().unwrap()),
        fs::canonicalize(&checkout).unwrap()
    );

    // The TUI lookup probes `<checkout>/target/release`, and nowhere else here.
    place_tui(&checkout.join("target/release"));
    assert!(cli(&in_checkout, &home)
        .arg("tui")
        .status()
        .unwrap()
        .success());

    // Not under a `target/<profile>/` dir, or under the `target/` of another project.
    let elsewhere = [
        place_binary(&tmp.join("x")),
        place_binary(&tmp.join("other/target/release")),
    ];
    for exe in &elsewhere {
        let found = source(exe, &home);
        assert_eq!(found["kind"], "unknown", "{}", exe.display());
        assert!(found["path"].is_null());
        assert!(!cli(exe, &home).arg("tui").status().unwrap().success());
        let out = cli(exe, &home).arg("update").output().unwrap();
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("does not run from a build checkout"),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // A managed install (`<home>/src/Cargo.toml`) wins over the executable's place.
    fs::create_dir_all(home.join("src")).unwrap();
    fs::write(home.join("src/Cargo.toml"), "").unwrap();
    assert_eq!(source(&elsewhere[0], &home)["kind"], "managed");

    fs::remove_dir_all(&tmp).unwrap();
}
