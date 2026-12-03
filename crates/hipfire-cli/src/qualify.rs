// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `hipfire qualify`: on-request host qualifiers.
//!
//! * `--g4`: run the G4 sentinel probe on this host's GPU. The sentinel
//!   (`railgun::g4_sentinel`) runs the admitted barrier rungs, their stale controls and the planted faults
//!   at 2^14 trials on a prebuilt code object. It can only *veto* owned decode: a veto is recorded in the
//!   local memo (`<hipfire_home>/g4-veto/`), a clean run is a note and admits nothing. No other command or
//!   load path requires this to have been run. The probe is the `g4_probe` binary (`cargo build --release
//!   -p railgun --features g4-probe --example g4_probe`), found via `--probe` or next to this executable.
//!   It exits 0 (clean), 3 (veto), 4 (incomplete: no evidence, no memo) or 2 (error).
//! * `--owned <MODEL>`: load the model on this host's GPU exactly as `hipfire run` / `serve` would and let
//!   the daemon run what it runs before it reports `loaded`: the owned decode program of every position
//!   bucket is prepared and self-checked, and the verdict is written to the local memo
//!   (`<hipfire_home>/g4-veto/`). A normal install can do this once, ahead of the first serve, so no
//!   later load or request pays a check. The per-program report is the `owned_load` object of the
//!   daemon's `loaded` acknowledgement; this command only prints it and maps it to an exit code.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use hipfire_client::Engine;
use serde_json::Value;

use crate::Paths;

/// `--owned`: a program's self-check recorded a veto, or a veto memo already applies to it.
pub(crate) const EXIT_VETO: i32 = 3;
/// `--owned`: some bucket program has no verdict (not prepared, check unavailable, memo not written) or the
/// preparation ended early.
pub(crate) const EXIT_INCOMPLETE: i32 = 4;

#[derive(Args, Debug)]
#[command(
    after_long_help = "Exit codes for --owned: 0 every owned decode program is clean or memo-clean, or \
there is no owned route to vet on this model/GPU; 3 a program was vetoed (owned decode stays off for the \
load; delete the memo under g4-veto/ in the hipfire home to re-run); 4 incomplete (a program has no \
verdict, or the preparation ended early); 1 any other failure (model not found, daemon or load error)."
)]
pub(crate) struct QualifyArgs {
    /// Run the G4 sentinel probe (veto-only; never required by any other command).
    #[arg(long, conflicts_with = "owned")]
    g4: bool,
    /// Vet the owned decode programs of MODEL (a tag, file or path, as for `hipfire run`) on this GPU: load
    /// it as the daemon would, prepare and self-check every bucket's program on a memo miss, write the
    /// memo, and print one line per program (digest prefix; memo hit, ran with ms, or veto). Never pulls a
    /// model. Needs the daemon binary; run it once after `hipfire pull` so the first serve pays nothing.
    #[arg(long, value_name = "MODEL")]
    owned: Option<String>,
    /// KV codec(s) to vet with `--owned`: `f16`, `q8`, or `both` (default; a load is one codec and the
    /// two have different programs).
    #[arg(
        long,
        value_name = "KV",
        value_parser = ["f16", "q8", "both"],
        default_value = "both",
        requires = "owned",
        conflicts_with = "g4"
    )]
    kv: String,
    /// KFD unique id of the GPU to use (`GPU-…`); sets `ROCR_VISIBLE_DEVICES` for the probe or the daemon.
    /// Without it `--g4` needs exactly one visible GPU and `--owned` uses the GPU `hipfire run` would.
    #[arg(long, value_name = "UID")]
    device: Option<String>,
    /// The `g4_probe` binary (default: beside this executable).
    #[arg(long, value_name = "PATH", requires = "g4", conflicts_with = "owned")]
    probe: Option<PathBuf>,
    /// Directory for the probe's receipts (default: `<hipfire_home>/g4-sentinel`).
    #[arg(long, value_name = "DIR", requires = "g4", conflicts_with = "owned")]
    out: Option<PathBuf>,
}

/// A failure that sets the process exit code (`main` reads it; any other error exits 1).
#[derive(Debug)]
pub(crate) struct QualifyExit {
    pub(crate) code: i32,
    message: String,
}

impl fmt::Display for QualifyExit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for QualifyExit {}

/// The probe argv after the program name.
fn probe_argv(args: &QualifyArgs) -> Vec<String> {
    let mut v = vec!["--sentinel".to_owned()];
    if let Some(out) = &args.out {
        v.push("--out".into());
        v.push(out.display().to_string());
    }
    v
}

/// Where the probe binary is: the explicit flag, else a sibling of `exe`.
fn probe_path(flag: Option<&Path>, exe: &Path) -> PathBuf {
    flag.map(Path::to_path_buf)
        .unwrap_or_else(|| exe.with_file_name("g4_probe"))
}

pub(crate) fn qualify_command(paths: &Paths, args: QualifyArgs) -> Result<()> {
    match args.owned.as_deref() {
        Some(model) => qualify_owned(paths, &args, model),
        None if args.g4 => qualify_g4(&args),
        None => bail!("nothing to qualify: pass --g4 or --owned <MODEL>"),
    }
}

fn qualify_g4(args: &QualifyArgs) -> Result<()> {
    let exe = std::env::current_exe().context("locating this executable")?;
    let probe = probe_path(args.probe.as_deref(), &exe);
    if !probe.is_file() {
        bail!(
            "{}: the G4 probe binary is missing (build `cargo build --release -p railgun \
             --features g4-probe --example g4_probe`, or pass --probe)",
            probe.display()
        );
    }
    let mut cmd = Command::new(&probe);
    cmd.args(probe_argv(args));
    if let Some(uid) = &args.device {
        cmd.env("ROCR_VISIBLE_DEVICES", uid);
    }
    let status = cmd
        .status()
        .with_context(|| format!("running {}", probe.display()))?;
    match status.code() {
        Some(0) => {
            println!("G4 sentinel: clean (a note; it does not admit owned decode)");
            Ok(())
        }
        Some(3) => {
            bail!("G4 sentinel: VETO recorded; owned decode stays off on this GPU and stack")
        }
        Some(4) => bail!("G4 sentinel: incomplete; no memo written"),
        other => bail!("G4 sentinel probe failed ({other:?})"),
    }
}

// ------------------------------------------------------------------ --owned

/// What one KV leg came to; the worst of the legs is the command's result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Verdict {
    /// Every program is clean or memo-clean, or there is nothing to vet.
    Clean,
    /// Some program has no verdict ([`EXIT_INCOMPLETE`]).
    Incomplete,
    /// Some program was vetoed ([`EXIT_VETO`]); outranks `Incomplete`.
    Veto,
}

impl Verdict {
    fn exit_code(self) -> i32 {
        match self {
            Self::Clean => 0,
            Self::Incomplete => EXIT_INCOMPLETE,
            Self::Veto => EXIT_VETO,
        }
    }
}

/// One bucket program of the daemon's `owned_load.programs`.
#[derive(Debug, PartialEq)]
struct Program {
    bucket: (u64, u64),
    digest: Option<String>,
    outcome: String,
    ms: Option<f64>,
    steps: Option<u64>,
    memo: Option<bool>,
    detail: Option<String>,
}

/// The daemon's `owned_load` object of a `loaded` acknowledgement.
#[derive(Debug, PartialEq)]
enum OwnedLoad {
    /// Nothing to vet: the reason.
    NotApplicable(String),
    Ran {
        kv: String,
        resident: u64,
        ms: f64,
        abandoned: Option<String>,
        programs: Vec<Program>,
    },
}

fn field_u64(v: &Value, key: &str) -> Result<u64> {
    v.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("owned_load: missing or non-numeric `{key}`"))
}

fn field_str(v: &Value, key: &str) -> Result<String> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("owned_load: missing or non-string `{key}`"))
}

fn parse_program(v: &Value) -> Result<Program> {
    let bucket = v
        .get("bucket")
        .and_then(Value::as_array)
        .and_then(|b| Some((b.first()?.as_u64()?, b.get(1)?.as_u64()?)))
        .ok_or_else(|| anyhow!("owned_load: a program has no `bucket` [lo, hi]"))?;
    Ok(Program {
        bucket,
        digest: v.get("digest").and_then(Value::as_str).map(str::to_owned),
        outcome: field_str(v, "outcome")?,
        ms: v.get("ms").and_then(Value::as_f64),
        steps: v.get("steps").and_then(Value::as_u64),
        memo: v.get("memo").and_then(Value::as_bool),
        detail: v.get("detail").and_then(Value::as_str).map(str::to_owned),
    })
}

/// The `owned_load` of a `loaded` ack: `None` when the daemon sent none (a model with no owned route).
fn parse_owned_load(ack: &Value) -> Result<Option<OwnedLoad>> {
    let Some(o) = ack.get("owned_load").filter(|o| !o.is_null()) else {
        return Ok(None);
    };
    match field_str(o, "state")?.as_str() {
        "not_applicable" => Ok(Some(OwnedLoad::NotApplicable(field_str(o, "reason")?))),
        "ran" => Ok(Some(OwnedLoad::Ran {
            kv: field_str(o, "kv")?,
            resident: field_u64(o, "resident")?,
            ms: o.get("ms").and_then(Value::as_f64).unwrap_or(0.0),
            abandoned: o
                .get("abandoned")
                .and_then(Value::as_str)
                .map(str::to_owned),
            programs: o
                .get("programs")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow!("owned_load: missing `programs`"))?
                .iter()
                .map(parse_program)
                .collect::<Result<_>>()?,
        })),
        other => bail!(
            "owned_load: unknown state `{other}` (the daemon is newer or older than this hipfire)"
        ),
    }
}

/// Programs the next load serves without a device run: a memo hit, or a run whose memo is in place.
fn is_clean(p: &Program) -> bool {
    matches!(p.outcome.as_str(), "memo_clean" | "ran")
}

fn verdict_of(load: &OwnedLoad) -> Verdict {
    let OwnedLoad::Ran {
        abandoned,
        programs,
        ..
    } = load
    else {
        return Verdict::Clean;
    };
    if programs
        .iter()
        .any(|p| matches!(p.outcome.as_str(), "veto" | "memo_veto"))
    {
        Verdict::Veto
    } else if abandoned.is_some() || programs.is_empty() || !programs.iter().all(is_clean) {
        Verdict::Incomplete
    } else {
        Verdict::Clean
    }
}

fn digest_prefix(p: &Program) -> &str {
    p.digest
        .as_deref()
        .map_or("-", |d| d.get(..12).unwrap_or(d))
}

/// One line per bucket program, then the leg's summary line.
fn render(load: &OwnedLoad) -> Vec<String> {
    let OwnedLoad::Ran {
        kv,
        resident,
        ms,
        abandoned,
        programs,
    } = load
    else {
        return Vec::new();
    };
    let mut lines = vec![format!(
        "{kv} KV: {} bucket program(s), {resident} resident after the load's preparation ({ms:.0} ms)",
        programs.len()
    )];
    for p in programs {
        let what = match p.outcome.as_str() {
            "memo_clean" => format!("memo hit ({:.1} ms)", p.ms.unwrap_or(0.0)),
            "ran" | "ran_unrecorded" => {
                let steps = p.steps.unwrap_or(0);
                let note = match (p.outcome.as_str(), p.memo) {
                    ("ran_unrecorded", _) => {
                        "clean memo NOT written: it runs again at the next load"
                    }
                    (_, Some(true)) => "memo written",
                    _ => "short run: no memo by design, it runs again at every load",
                };
                format!(
                    "ran ({:.0} ms, {steps} steps x 2 plans bitwise equal, {note})",
                    p.ms.unwrap_or(0.0)
                )
            }
            "veto" => format!(
                "VETO ({:.0} ms): {}",
                p.ms.unwrap_or(0.0),
                p.detail.as_deref().unwrap_or("")
            ),
            "memo_veto" => format!("VETO by memo: {}", p.detail.as_deref().unwrap_or("")),
            _ => format!(
                "NOT CHECKED: {}",
                p.detail.as_deref().unwrap_or("no verdict")
            ),
        };
        lines.push(format!(
            "  bucket {:>5}-{:<5} program {:<12}  {what}",
            p.bucket.0,
            p.bucket.1,
            digest_prefix(p)
        ));
    }
    if let Some(why) = abandoned {
        lines.push(format!("  the preparation ended early: {why}"));
    }
    let clean = programs.iter().filter(|p| is_clean(p)).count();
    let ran = programs.iter().filter(|p| p.outcome == "ran").count();
    let hits = programs
        .iter()
        .filter(|p| p.outcome == "memo_clean")
        .count();
    lines.push(match verdict_of(load) {
        Verdict::Clean => format!(
            "{kv} KV: clean, {clean} of {} program(s) vetted ({ran} ran, {hits} memo hit(s))",
            programs.len()
        ),
        Verdict::Veto => format!(
            "{kv} KV: VETO, owned decode stays off for this load; delete the memo under g4-veto/ in the \
             hipfire home to re-run the check"
        ),
        Verdict::Incomplete => format!(
            "{kv} KV: incomplete, {clean} of {} program(s) vetted",
            programs.len()
        ),
    });
    lines
}

/// The KV legs `--kv` names, in the order they run.
fn legs(kv: &str) -> Vec<&'static str> {
    match kv {
        "f16" => vec!["f16"],
        "q8" => vec!["q8"],
        _ => vec!["f16", "q8"],
    }
}

/// Run the legs through `load` (the seam: one model load per KV codec, returning the `loaded` ack) and print
/// each report to `out`. A model or GPU with no owned route is said once and ends the run (the other codec
/// cannot differ). Returns the worst verdict; a failed load is the caller's error.
fn run_legs(
    kvs: &[&str],
    mut load: impl FnMut(&str) -> Result<Value>,
    out: &mut impl Write,
) -> Result<Verdict> {
    let mut worst = Verdict::Clean;
    for kv in kvs {
        let ack = load(kv).with_context(|| format!("loading the model with {kv} KV"))?;
        match parse_owned_load(&ack)? {
            None => {
                writeln!(out, "no owned decode route for this model: nothing to vet")?;
                return Ok(worst);
            }
            Some(OwnedLoad::NotApplicable(why)) => {
                writeln!(
                    out,
                    "no owned decode route on this load: {why}; nothing to vet"
                )?;
                return Ok(worst);
            }
            Some(load @ OwnedLoad::Ran { .. }) => {
                for line in render(&load) {
                    writeln!(out, "{line}")?;
                }
                worst = worst.max(verdict_of(&load));
            }
        }
    }
    Ok(worst)
}

fn exit_for(verdict: Verdict) -> Result<()> {
    let message = match verdict {
        Verdict::Clean => return Ok(()),
        Verdict::Veto => "owned decode self-check: VETO (see the report above)",
        Verdict::Incomplete => "owned decode self-check: incomplete (see the report above)",
    };
    Err(anyhow::Error::new(QualifyExit {
        code: verdict.exit_code(),
        message: message.to_owned(),
    }))
}

fn qualify_owned(paths: &Paths, args: &QualifyArgs, model: &str) -> Result<()> {
    let registry = crate::load_registry(&paths.registry).registry;
    let (tag, entry) = crate::registry_entry_for_path(paths, &registry, model)
        .map(|(tag, entry)| (Some(tag.to_owned()), Some(entry.clone())))
        .unwrap_or((None, None));
    let path = crate::resolve_model_path(paths, &registry, model)?
        .ok_or_else(|| crate::model_not_found_error(paths, &registry, model))?;
    let resolved = crate::resolved_for_model(paths, model, tag.as_deref(), entry.as_ref())?;
    crate::ple::ensure_ple_sidecar(
        entry.as_ref(),
        tag.as_deref(),
        &path,
        crate::ple::request_from_config(&resolved),
        &crate::ple::load_target_arch(&resolved),
        true,
    )?;
    let daemon = crate::find_daemon(paths).ok_or_else(|| crate::daemon_not_found_error(paths))?;
    let process_config = hipfire_config::ProcessConfig::from_resolved(&resolved)?;
    let mut environment = BTreeMap::new();
    if let Some(uid) = &args.device {
        environment.insert("ROCR_VISIBLE_DEVICES".to_owned(), uid.clone());
    }
    let max_tokens = crate::config_u64(&resolved, "generation.max_tokens")?;
    let stdout = std::io::stdout();
    let verdict = run_legs(
        &legs(&args.kv),
        |kv| {
            // One daemon per codec: a load is one codec, and a fresh process is what a real serve starts from.
            let engine =
                Engine::spawn_configured(&daemon, &environment, &process_config, Some(&path))?;
            engine.ping()?;
            let mut params = crate::load_params_with_overrides(
                &resolved,
                entry.as_ref(),
                &paths.models,
                &path,
                max_tokens,
                tag.as_deref(),
                &crate::LoadOverrides {
                    kv_mode: Some(kv),
                    ..Default::default()
                },
            )?;
            // No media input is vetted here; do not pay for the vision tower.
            crate::pin_bench_text_only(&mut params);
            let loaded = engine.load(&path, params)?;
            let _ = engine.unload();
            Ok(loaded)
        },
        &mut stdout.lock(),
    )?;
    exit_for(verdict)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Commands};
    use clap::Parser;
    use serde_json::json;

    fn parse(argv: &[&str]) -> Result<QualifyArgs, clap::Error> {
        let mut v = vec!["hipfire", "qualify"];
        v.extend_from_slice(argv);
        Cli::try_parse_from(v).map(|cli| match cli.command {
            Some(Commands::Qualify(a)) => a,
            _ => panic!("not qualify"),
        })
    }

    #[test]
    fn qualify_g4_parses_with_and_without_options() {
        let cli = Cli::try_parse_from(["hipfire", "qualify", "--g4"]).unwrap();
        let Some(Commands::Qualify(a)) = cli.command else {
            panic!("not qualify")
        };
        assert!(a.g4 && a.device.is_none() && a.probe.is_none() && a.out.is_none());
        assert_eq!(probe_argv(&a), ["--sentinel"]);

        let cli = Cli::try_parse_from([
            "hipfire",
            "qualify",
            "--g4",
            "--device",
            "GPU-1",
            "--probe",
            "/p/g4_probe",
            "--out",
            "/o",
        ])
        .unwrap();
        let Some(Commands::Qualify(a)) = cli.command else {
            panic!("not qualify")
        };
        assert_eq!(a.device.as_deref(), Some("GPU-1"));
        assert_eq!(probe_argv(&a), ["--sentinel", "--out", "/o"]);

        assert!(Cli::try_parse_from(["hipfire", "qualify", "--bogus"]).is_err());
    }

    #[test]
    fn probe_path_prefers_the_flag_then_a_sibling() {
        let exe = Path::new("/bin/hipfire");
        assert_eq!(probe_path(Some(Path::new("/a")), exe), PathBuf::from("/a"));
        assert_eq!(probe_path(None, exe), PathBuf::from("/bin/g4_probe"));
    }

    #[test]
    fn qualify_owned_parses_a_model_a_codec_and_a_device() {
        let a = parse(&["--owned", "inkling-2-mini"]).unwrap();
        assert_eq!(a.owned.as_deref(), Some("inkling-2-mini"));
        assert!(!a.g4);
        assert_eq!(a.kv, "both", "both codecs by default");
        assert_eq!(legs(&a.kv), ["f16", "q8"]);

        let a = parse(&["--owned", "/m/x.mq4", "--kv", "q8", "--device", "GPU-9"]).unwrap();
        assert_eq!(legs(&a.kv), ["q8"]);
        assert_eq!(a.device.as_deref(), Some("GPU-9"));
        assert_eq!(
            legs(&parse(&["--owned", "m", "--kv", "f16"]).unwrap().kv),
            ["f16"]
        );
    }

    #[test]
    fn qualify_owned_refuses_inconsistent_flags() {
        // A codec, a probe or a receipts dir without what they belong to.
        assert!(parse(&["--kv", "q8"]).is_err());
        assert!(parse(&["--g4", "--kv", "q8"]).is_err());
        assert!(parse(&["--owned", "m", "--probe", "/p"]).is_err());
        assert!(parse(&["--owned", "m", "--out", "/o"]).is_err());
        // The two modes are exclusive, a codec must be one of the three, a model is required.
        assert!(parse(&["--g4", "--owned", "m"]).is_err());
        assert!(parse(&["--owned", "m", "--kv", "fp8"]).is_err());
        assert!(parse(&["--owned"]).is_err());
    }

    #[test]
    fn the_help_states_the_exit_codes() {
        use clap::CommandFactory;
        let mut cmd = Cli::command();
        let sub = cmd.find_subcommand_mut("qualify").expect("qualify");
        let help = sub.render_long_help().to_string();
        // Help wraps to the terminal; compare on words.
        let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
        for needle in [
            "--owned <MODEL>",
            "--kv <KV>",
            "both",
            "Exit codes for --owned",
            "0 every",
            "3 a program",
            "4 incomplete",
            "1 any other",
        ] {
            assert!(help.contains(needle), "{needle:?} missing from:\n{help}");
        }
    }

    fn program(lo: u64, hi: u64, outcome: &str) -> Value {
        let mut p = json!({
            "bucket": [lo, hi],
            "digest": "0123456789abcdef".repeat(4),
            "outcome": outcome,
            "ms": 12.0,
        });
        match outcome {
            "ran" => {
                p["steps"] = json!(32);
                p["memo"] = json!(true);
            }
            "veto" | "memo_veto" => p["detail"] = json!("differs at step 3"),
            "unchecked" => {
                p["digest"] = Value::Null;
                p["detail"] = json!("not prepared");
            }
            _ => {}
        }
        p
    }

    fn ack(kv: &str, programs: &[Value], abandoned: Option<&str>) -> Value {
        json!({"type": "loaded", "owned_load": {
            "state": "ran", "kv": kv, "resident": programs.len(), "ms": 4000.0,
            "abandoned": abandoned, "programs": programs,
        }})
    }

    fn run(kvs: &[&str], acks: Vec<Value>) -> (Verdict, String, Vec<String>) {
        let mut asked = Vec::new();
        let mut acks = acks.into_iter();
        let mut out = Vec::new();
        let v = run_legs(
            kvs,
            |kv| {
                asked.push(kv.to_owned());
                Ok(acks.next().expect("one ack per leg"))
            },
            &mut out,
        )
        .unwrap();
        (v, String::from_utf8(out).unwrap(), asked)
    }

    #[test]
    fn a_clean_run_lists_every_program_and_exits_zero() {
        let progs = [
            program(1, 128, "ran"),
            program(129, 192, "memo_clean"),
            program(193, 256, "memo_clean"),
        ];
        let (v, text, asked) = run(
            &["f16", "q8"],
            vec![ack("f16", &progs, None), ack("q8", &progs, None)],
        );
        assert_eq!(v, Verdict::Clean);
        assert_eq!(v.exit_code(), 0);
        assert_eq!(asked, ["f16", "q8"], "both codecs are loaded");
        assert!(exit_for(v).is_ok());
        assert!(text.contains("f16 KV: 3 bucket program(s)"), "{text}");
        assert!(text.contains("program 0123456789ab"), "{text}");
        assert!(text.contains("memo hit"), "{text}");
        assert!(
            text.contains("ran (12 ms, 32 steps x 2 plans bitwise equal, memo written)"),
            "{text}"
        );
        assert!(
            text.contains("q8 KV: clean, 3 of 3 program(s) vetted (1 ran, 2 memo hit(s))"),
            "{text}"
        );
    }

    #[test]
    fn a_veto_exits_three_and_outranks_an_incomplete_leg() {
        let progs = [program(1, 128, "veto"), program(129, 192, "unchecked")];
        let (v, text, _) = run(
            &["f16", "q8"],
            vec![
                ack("f16", &progs, Some("took Pm4")),
                ack("q8", &[program(1, 128, "memo_clean")], None),
            ],
        );
        assert_eq!(v, Verdict::Veto);
        assert_eq!(v.exit_code(), EXIT_VETO);
        assert_eq!(EXIT_VETO, 3);
        assert!(text.contains("VETO (12 ms): differs at step 3"), "{text}");
        assert!(text.contains("NOT CHECKED: not prepared"), "{text}");
        assert!(
            text.contains("the preparation ended early: took Pm4"),
            "{text}"
        );
        assert!(text.contains("f16 KV: VETO"), "{text}");
        assert!(
            text.contains("q8 KV: clean"),
            "the second codec is still vetted: {text}"
        );
        let err = exit_for(v).unwrap_err();
        assert_eq!(err.downcast_ref::<QualifyExit>().unwrap().code, 3);
    }

    #[test]
    fn a_memo_veto_is_a_veto() {
        let (v, text, _) = run(
            &["q8"],
            vec![ack("q8", &[program(1, 128, "memo_veto")], None)],
        );
        assert_eq!(v, Verdict::Veto);
        assert!(text.contains("VETO by memo: differs at step 3"), "{text}");
    }

    #[test]
    fn an_unchecked_program_an_unrecorded_memo_or_an_early_end_is_incomplete() {
        for progs in [
            vec![
                program(1, 128, "memo_clean"),
                program(129, 192, "unchecked"),
            ],
            vec![program(1, 128, "ran_unrecorded")],
            vec![],
        ] {
            let (v, text, _) = run(&["f16"], vec![ack("f16", &progs, None)]);
            assert_eq!(v, Verdict::Incomplete, "{text}");
            assert_eq!(v.exit_code(), EXIT_INCOMPLETE);
            assert!(text.contains("f16 KV: incomplete"), "{text}");
        }
        let (v, _, _) = run(
            &["f16"],
            vec![ack(
                "f16",
                &[program(1, 128, "ran")],
                Some("the second synthetic token failed"),
            )],
        );
        assert_eq!(
            v,
            Verdict::Incomplete,
            "an abandoned preparation is never clean"
        );
        let err = exit_for(Verdict::Incomplete).unwrap_err();
        assert_eq!(err.downcast_ref::<QualifyExit>().unwrap().code, 4);
    }

    #[test]
    fn a_short_run_without_a_memo_is_still_clean() {
        let mut short = program(2049, 2053, "ran");
        short["steps"] = json!(5);
        short["memo"] = json!(false);
        let (v, text, _) = run(&["f16"], vec![ack("f16", &[short], None)]);
        assert_eq!(v, Verdict::Clean);
        assert!(text.contains("short run: no memo by design"), "{text}");
    }

    #[test]
    fn no_owned_route_is_said_once_and_exits_zero() {
        // A model the daemon sent no report for: one load, one message.
        let (v, text, asked) = run(&["f16", "q8"], vec![json!({"type": "loaded"})]);
        assert_eq!(v, Verdict::Clean);
        assert_eq!(asked, ["f16"], "the other codec cannot differ");
        assert_eq!(
            text,
            "no owned decode route for this model: nothing to vet\n"
        );

        // The daemon's own reason (exact gfx1151 strict, the route switched off, ...).
        let reason =
            "exact gfx1151 runs the strict Halo window: it has no queue program to self-check";
        let (v, text, asked) = run(
            &["f16", "q8"],
            vec![
                json!({"type": "loaded", "owned_load": {"state": "not_applicable", "reason": reason}}),
            ],
        );
        assert_eq!(v, Verdict::Clean);
        assert_eq!(asked, ["f16"]);
        assert_eq!(
            text,
            format!("no owned decode route on this load: {reason}; nothing to vet\n")
        );
        assert_eq!(exit_for(v).ok(), Some(()));
    }

    #[test]
    fn a_failed_load_is_an_error_not_a_verdict() {
        let mut out = Vec::new();
        let err = run_legs(&["q8"], |_| Err(anyhow!("out of memory")), &mut out).unwrap_err();
        assert!(
            format!("{err:#}").contains("loading the model with q8 KV"),
            "{err:#}"
        );
        assert!(err.downcast_ref::<QualifyExit>().is_none(), "exits 1");
    }

    #[test]
    fn a_malformed_report_is_refused_by_name() {
        for bad in [
            json!({"owned_load": {"state": "weird"}}),
            json!({"owned_load": {"state": "ran", "kv": "f16", "resident": 1}}),
            json!({"owned_load": {"state": "ran", "kv": "f16", "resident": 1,
                "programs": [{"outcome": "ran"}]}}),
            json!({"owned_load": {"state": "not_applicable"}}),
        ] {
            assert!(parse_owned_load(&bad).is_err(), "{bad}");
        }
        assert_eq!(
            parse_owned_load(&json!({"owned_load": null})).unwrap(),
            None
        );
    }
}
