// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `hipfire qualify --g4`: run the G4 sentinel probe on this host's GPU, on request.
//!
//! The sentinel (`railgun::g4_sentinel`) runs the admitted barrier rungs, their
//! stale controls and the planted faults at 2^14 trials on a prebuilt code
//! object. It can only *veto* owned decode: a veto is recorded in the local memo
//! (`<hipfire_home>/g4-veto/`), a clean run is a note and admits nothing. No
//! other command or load path requires this to have been run.
//!
//! The probe is the `g4_probe` binary (`cargo build --release -p railgun
//! --features g4-probe --example g4_probe`), found via `--probe`,
//! `HIPFIRE_G4_PROBE`, or next to this executable. It exits 0 (clean),
//! 3 (veto), 4 (incomplete: no evidence, no memo) or 2 (error).

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use clap::Args;

use crate::Paths;

#[derive(Args, Debug)]
pub(crate) struct QualifyArgs {
    /// Run the G4 sentinel probe (veto-only; never required by any other command).
    #[arg(long)]
    g4: bool,
    /// KFD unique id of the GPU to probe (`GPU-…`); sets `ROCR_VISIBLE_DEVICES` for the probe.
    /// Without it the probe needs exactly one visible GPU.
    #[arg(long, value_name = "UID")]
    device: Option<String>,
    /// The `g4_probe` binary (default: `HIPFIRE_G4_PROBE`, else beside this executable).
    #[arg(long, value_name = "PATH")]
    probe: Option<PathBuf>,
    /// Directory for the probe's receipts (default: `<hipfire_home>/g4-sentinel`).
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
}

/// The probe argv after the program name.
fn probe_argv(args: &QualifyArgs) -> Vec<String> {
    let mut v = vec!["--sentinel".to_owned()];
    if let Some(out) = &args.out {
        v.push("--out".into());
        v.push(out.display().to_string());
    }
    v
}

/// Where the probe binary is: explicit flag, then the env override, then a sibling of `exe`.
fn probe_path(flag: Option<&Path>, env: Option<&str>, exe: &Path) -> PathBuf {
    flag.map(Path::to_path_buf)
        .or_else(|| env.filter(|s| !s.is_empty()).map(PathBuf::from))
        .unwrap_or_else(|| exe.with_file_name("g4_probe"))
}

pub(crate) fn qualify_command(_paths: &Paths, args: QualifyArgs) -> Result<()> {
    if !args.g4 {
        bail!("nothing to qualify: pass --g4");
    }
    let exe = std::env::current_exe().context("locating this executable")?;
    let env = std::env::var("HIPFIRE_G4_PROBE").ok();
    let probe = probe_path(args.probe.as_deref(), env.as_deref(), &exe);
    if !probe.is_file() {
        bail!(
            "{}: the G4 probe binary is missing (build `cargo build --release -p railgun \
             --features g4-probe --example g4_probe`, or pass --probe / set HIPFIRE_G4_PROBE)",
            probe.display()
        );
    }
    let mut cmd = Command::new(&probe);
    cmd.args(probe_argv(&args));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Commands};
    use clap::Parser;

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
    fn probe_path_prefers_flag_then_env_then_sibling() {
        let exe = Path::new("/bin/hipfire");
        assert_eq!(
            probe_path(Some(Path::new("/a")), Some("/b"), exe),
            PathBuf::from("/a")
        );
        assert_eq!(probe_path(None, Some("/b"), exe), PathBuf::from("/b"));
        assert_eq!(
            probe_path(None, Some(""), exe),
            PathBuf::from("/bin/g4_probe")
        );
        assert_eq!(probe_path(None, None, exe), PathBuf::from("/bin/g4_probe"));
    }
}
