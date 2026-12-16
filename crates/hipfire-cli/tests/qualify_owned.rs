//! `hipfire qualify --owned <MODEL>` end to end against a scripted daemon: the load per KV codec, the
//! per-program report on stdout and the exit codes (0 clean or no owned route, 3 veto, 4 incomplete, 1 any
//! other failure). CPU only; the card check is `qualify_owned_hw.rs`.
#![cfg(unix)]
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

/// The scripted daemon: its answer to `load` is chosen by the model path (`clean`, `veto-q8`, `unchecked`,
/// `abandoned`, `no-route`, `not-applicable`, `load-fail`) and logs the KV mode it was asked for.
const DAEMON: &str = r#"#!/usr/bin/env python3
import json, os, sys

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "loads.log")

def out(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()

def program(lo, hi, outcome):
    p = {"bucket": [lo, hi], "digest": "0123456789abcdef" * 4, "outcome": outcome, "ms": 12.0}
    if outcome == "ran":
        p["steps"] = 32
        p["memo"] = True
    if outcome == "veto":
        p["detail"] = "the admitted plan differs from the strict plan after 3 steps"
    if outcome == "unchecked":
        p["digest"] = None
        p["detail"] = "the bucket's program was not prepared at the load"
    return p

def report(kv, kinds, abandoned=None):
    progs = [program(1 + 128 * i, 128 * (i + 1), k) for i, k in enumerate(kinds)]
    return {"state": "ran", "kv": kv, "resident": len(progs), "ms": 4000.0,
            "abandoned": abandoned, "programs": progs}

for line in sys.stdin:
    req = json.loads(line)
    ty = req.get("type")
    if ty == "configure":
        out({"type": "configured"})
    elif ty == "ping":
        out({"type": "pong"})
    elif ty == "unload":
        out({"type": "unloaded"})
    elif ty == "load":
        model = str(req.get("model"))
        kv = (req.get("params") or {}).get("kv_mode")
        with open(LOG, "a") as f:
            f.write("%s\n" % kv)
        if "load-fail" in model:
            out({"type": "error", "message": "load failed: fixture", "class": "validation",
                 "retryable": False, "rolled_back": False})
            continue
        ack = {"type": "loaded", "arch": "fake", "dim": 1, "layers": 1, "vocab": 1, "vl": False,
               "cache_capable": True, "retry_reset_eligible": True, "max_seq": 4096}
        if "no-route" in model:
            pass
        elif "not-applicable" in model:
            ack["owned_load"] = {"state": "not_applicable",
                                 "reason": "exact gfx1151 runs the strict Halo window"}
        elif "veto-q8" in model and kv == "q8":
            ack["owned_load"] = report(kv, ["veto", "unchecked"], "took Pm4")
        elif "unchecked" in model:
            ack["owned_load"] = report(kv, ["memo_clean", "unchecked"])
        elif "abandoned" in model:
            ack["owned_load"] = report(kv, ["ran"], "the synthetic token at position 1 failed")
        else:
            ack["owned_load"] = report(kv, ["ran", "memo_clean", "memo_clean"])
        out(ack)
"#;

fn root(label: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "hipfire-qualify-owned-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

/// Install the script without this process holding a write descriptor on it (`ETXTBSY`, see `run_stats.rs`).
fn write_executable(path: &Path, text: &str) {
    let status = Command::new("sh")
        .args(["-c", "printf %s \"$1\" > \"$2\" && chmod 755 \"$2\"", "sh"])
        .arg(text)
        .arg(path)
        .status()
        .expect("spawn sh to install the script");
    assert!(status.success(), "installing {}: {status}", path.display());
}

struct Rig {
    root: PathBuf,
    daemon: PathBuf,
}

impl Rig {
    fn new(label: &str) -> Self {
        let root = root(label);
        let daemon = root.join("daemon.py");
        write_executable(&daemon, DAEMON);
        Self { root, daemon }
    }

    /// `hipfire qualify --owned <a model file named `name`> <flags>`.
    fn qualify(&self, name: &str, flags: &[&str]) -> Output {
        let model = self.root.join(name);
        fs::write(&model, b"fixture").unwrap();
        self.qualify_path(&model, flags)
    }

    fn qualify_path(&self, model: &Path, flags: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_hipfire"))
            .env("HIPFIRE_HOME", &self.root)
            .env("HIPFIRE_NO_REGISTRY_FETCH", "1")
            .env("HIPFIRE_DAEMON_BIN", &self.daemon)
            .env("ROCR_VISIBLE_DEVICES", "-1")
            .env("HIP_VISIBLE_DEVICES", "-1")
            .args(["qualify", "--owned"])
            .arg(model)
            .args(flags)
            .output()
            .unwrap()
    }

    /// The KV modes the daemon was asked to load, in order.
    fn loads(&self) -> Vec<String> {
        fs::read_to_string(self.root.join("loads.log"))
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect()
    }
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn clean_vets_both_codecs_and_exits_zero() {
    let rig = Rig::new("clean");
    let o = rig.qualify("clean.mq4", &[]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_eq!(rig.loads(), ["f16", "q8"], "one load per codec");
    let text = stdout(&o);
    for needle in [
        "f16 KV: 3 bucket program(s)",
        "q8 KV: 3 bucket program(s)",
        "program 0123456789ab",
        "memo hit",
        "ran (12 ms, 32 steps x 2 plans bitwise equal, memo written)",
        "q8 KV: clean, 3 of 3 program(s) vetted (1 ran, 2 memo hit(s))",
    ] {
        assert!(text.contains(needle), "{needle:?} missing from:\n{text}");
    }
}

#[test]
fn kv_flag_selects_one_codec() {
    let rig = Rig::new("kv");
    let o = rig.qualify("clean.mq4", &["--kv", "q8"]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_eq!(rig.loads(), ["q8"]);
    assert!(stdout(&o).contains("q8 KV: clean"), "{}", stdout(&o));
    assert!(!stdout(&o).contains("f16 KV"), "{}", stdout(&o));
}

#[test]
fn a_veto_exits_three_after_vetting_every_codec() {
    let rig = Rig::new("veto");
    let o = rig.qualify("veto-q8.mq4", &[]);
    assert_eq!(o.status.code(), Some(3), "{}", stderr(&o));
    assert_eq!(rig.loads(), ["f16", "q8"]);
    let text = stdout(&o);
    assert!(text.contains("f16 KV: clean"), "{text}");
    assert!(
        text.contains("VETO (12 ms): the admitted plan differs"),
        "{text}"
    );
    assert!(
        text.contains("NOT CHECKED: the bucket's program was not prepared"),
        "{text}"
    );
    assert!(text.contains("q8 KV: VETO"), "{text}");
    assert!(
        stderr(&o).contains("owned decode self-check: VETO"),
        "{}",
        stderr(&o)
    );
}

#[test]
fn an_unchecked_program_or_an_early_end_exits_four() {
    for name in ["unchecked.mq4", "abandoned.mq4"] {
        let rig = Rig::new("incomplete");
        let o = rig.qualify(name, &["--kv", "f16"]);
        assert_eq!(o.status.code(), Some(4), "{name}: {}", stderr(&o));
        assert!(
            stdout(&o).contains("f16 KV: incomplete"),
            "{name}: {}",
            stdout(&o)
        );
    }
}

#[test]
fn no_owned_route_is_said_and_exits_zero() {
    let rig = Rig::new("no-route");
    let o = rig.qualify("no-route.mq4", &[]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_eq!(rig.loads(), ["f16"], "the other codec cannot differ");
    assert_eq!(
        stdout(&o),
        "no owned decode route for this model: nothing to vet\n"
    );

    let rig = Rig::new("not-applicable");
    let o = rig.qualify("not-applicable.mq4", &[]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_eq!(
        stdout(&o),
        "no owned decode route on this load: exact gfx1151 runs the strict Halo window; nothing to vet\n"
    );
}

#[test]
fn a_failed_load_or_a_missing_model_exits_one() {
    let rig = Rig::new("fail");
    let o = rig.qualify("load-fail.mq4", &[]);
    assert_eq!(o.status.code(), Some(1), "{}", stdout(&o));
    assert!(
        stderr(&o).contains("loading the model with f16 KV"),
        "{}",
        stderr(&o)
    );

    let loads_before = rig.loads().len();
    let o = rig.qualify_path(&rig.root.join("absent.mq4"), &[]);
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(
        rig.loads().len(),
        loads_before,
        "a missing model is never loaded or pulled"
    );
}

#[test]
fn flags_that_do_not_belong_together_exit_two() {
    let rig = Rig::new("usage");
    for flags in [&["--probe", "/p"][..], &["--out", "/o"][..]] {
        let o = rig.qualify("clean.mq4", flags);
        assert_eq!(o.status.code(), Some(2), "{flags:?}: {}", stderr(&o));
    }
    let o = Command::new(env!("CARGO_BIN_EXE_hipfire"))
        .env("HIPFIRE_HOME", &rig.root)
        .args(["qualify", "--kv", "q8"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2), "{}", stderr(&o));
    assert!(rig.loads().is_empty());
}
