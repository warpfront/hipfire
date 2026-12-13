//! The card check of `hipfire qualify --owned <MODEL>` (hardware: an exact gfx1100 or gfx1201 card and an
//! Inkling-2 model). Ignored by default; the CPU contract is `qualify_owned.rs` and the unit tests.
//!
//! On a FRESH `HOME` and `HIPFIRE_HOME` (isolated; the run must not touch the user's memo):
//!
//! 1. `hipfire qualify --owned MODEL --kv f16` exits 0 and runs N >= 1 device checks (`ran (` lines; the rest
//!    of the programs are memo hits);
//! 2. the same command again exits 0 and runs 0 checks (every program a memo hit);
//! 3. a daemon load of the same home reports the same N programs, every one decided by the memo (0 checks),
//!    which is what a normal serve of a qualified install pays before `loaded`.
//!
//! ```text
//! INKLING2_MQ4=.../inkling2-mini.mq4-xts HIPFIRE_DAEMON_BIN=.../daemon \
//!   cargo test -p hipfire-cli --test qualify_owned_hw -- --ignored --nocapture
//! ```
//!
//! Run it through the lab fabric (one card, the `INKLING2_KV=q8` leg as a second run with `--kv q8`), not by
//! hand. `ROCR_VISIBLE_DEVICES` picks the card as for any other hardware test.
#![cfg(unix)]
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("{key} is not set")))
}

fn fresh_home() -> PathBuf {
    let home = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "hipfire-qualify-owned-hw-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&home).unwrap();
    home
}

fn qualify(home: &Path, model: &Path, kv: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_hipfire"))
        .env("HOME", home)
        .env("HIPFIRE_HOME", home)
        .env("HIPFIRE_NO_REGISTRY_FETCH", "1")
        .args(["qualify", "--owned"])
        .arg(model)
        .args(["--kv", kv])
        .output()
        .unwrap()
}

/// `(programs, device checks, memo hits)` of one leg's report.
fn counts(stdout: &str) -> (usize, usize, usize) {
    let lines = || stdout.lines().filter(|l| l.contains("  bucket "));
    let ran = lines().filter(|l| l.contains("ran (")).count();
    let hits = lines().filter(|l| l.contains("memo hit")).count();
    (lines().count(), ran, hits)
}

#[test]
#[ignore = "needs an exact gfx1100 or gfx1201 card, INKLING2_MQ4 and HIPFIRE_DAEMON_BIN"]
fn qualify_owned_vets_once_and_the_daemon_load_then_runs_no_check_hw() {
    let model = env_path("INKLING2_MQ4");
    let daemon = env_path("HIPFIRE_DAEMON_BIN");
    let kv = std::env::var("INKLING2_KV").unwrap_or_else(|_| "f16".to_owned());
    let home = fresh_home();

    // 1. A fresh home: the programs are checked on the device.
    let first = qualify(&home, &model, &kv);
    let text = String::from_utf8_lossy(&first.stdout).into_owned();
    assert_eq!(
        first.status.code(),
        Some(0),
        "{text}\n{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let (programs, ran, hits) = counts(&text);
    assert!(
        programs >= 1 && ran >= 1,
        "a fresh home runs device checks:\n{text}"
    );
    assert_eq!(
        ran + hits,
        programs,
        "every program is a run or a memo hit:\n{text}"
    );

    // 2. The memo is written: the same command checks nothing.
    let second = qualify(&home, &model, &kv);
    let text = String::from_utf8_lossy(&second.stdout).into_owned();
    assert_eq!(
        second.status.code(),
        Some(0),
        "{text}\n{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert_eq!(
        counts(&text),
        (programs, 0, programs),
        "second run: 0 checks:\n{text}"
    );

    // 3. A daemon load of the same home decides every program by the memo.
    let env = BTreeMap::from([
        ("HOME".to_owned(), home.display().to_string()),
        ("HIPFIRE_HOME".to_owned(), home.display().to_string()),
    ]);
    let engine = hipfire_client::Engine::spawn_with_stderr(&daemon, &env, Stdio::null())
        .expect("spawn the daemon");
    engine.ping().expect("ping");
    let ack = engine
        .load(
            &model,
            serde_json::json!({"kv_mode": kv, "vision_mode": "off"}),
        )
        .expect("daemon load");
    let _ = engine.unload();
    let owned = &ack["owned_load"];
    assert_eq!(owned["state"], "ran", "{ack}");
    let loaded = owned["programs"].as_array().expect("programs");
    assert_eq!(loaded.len(), programs, "the same bucket programs: {ack}");
    assert!(
        loaded.iter().all(|p| p["outcome"] == "memo_clean"),
        "a daemon load of a qualified home runs 0 checks: {ack}"
    );
}
