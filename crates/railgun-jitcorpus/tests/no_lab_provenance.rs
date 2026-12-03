// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The checked corpus program lists (`programs/*.jsonl`, comment lines included) and the admitted
//! programs manifest (`programs.json`) ship in the binary and the source tree: provenance in them
//! names a commit, an arch and a census run, never a lab host, an absolute home path or a
//! scheduler job id. CPU only.
use std::path::Path;

/// Every lab-provenance token of `text`, as `(line, token)`.
fn lab_tokens(text: &str) -> Vec<(usize, String)> {
    const HOSTS: [&str; 2] = ["hipx", "hiptrx"];
    const HOME_PREFIXES: [&str; 3] = ["/home/", "/users/", "/root/"];
    let mut found = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let lower = line.to_ascii_lowercase();
        for p in HOME_PREFIXES {
            if lower.contains(p) {
                found.push((n + 1, p.to_string()));
            }
        }
        for word in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
            let job_id = word.len() >= 5
                && word.starts_with('j')
                && word[1..].bytes().all(|b| b.is_ascii_digit());
            if HOSTS.contains(&word) || job_id {
                found.push((n + 1, word.to_string()));
            }
        }
    }
    found
}

#[test]
fn the_guard_catches_hosts_home_paths_and_job_ids() {
    for planted in [
        "# census run on hipx xtx",
        "# hiptrx card A",
        "# census run hiptrx-j12189",
        "# capture /home/someone/run/ctx512.json",
        "# job j7105",
    ] {
        assert!(!lab_tokens(planted).is_empty(), "missed: {planted}");
    }
    for clean in [
        "# pin origin/beta 14b9e97f59, exact gfx1201 (R9700) census run",
        r#"{"kind": "kernel", "symbol": "inkling2_embed_qt44_rows", "module": "inkling2_embed", "sha256": "05a6d1743a56460ee0e33f21c529de970784660be851448ff8046906bdbce8eb", "launches": 1}"#,
    ] {
        assert_eq!(lab_tokens(clean), Vec::new(), "false positive: {clean}");
    }
}

#[test]
fn no_corpus_program_list_names_a_lab_host_home_path_or_job_id() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("programs");
    let mut files = 0;
    let mut bad = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        files += 1;
        let text = std::fs::read_to_string(&path).unwrap();
        for (line, token) in lab_tokens(&text) {
            bad.push(format!(
                "{}:{line}: {token}",
                path.file_name().unwrap().to_string_lossy()
            ));
        }
    }
    assert!(files > 0, "no program lists under {}", dir.display());
    assert!(
        bad.is_empty(),
        "lab provenance in corpus program lists:\n{}",
        bad.join("\n")
    );
}

#[test]
fn the_admitted_programs_manifest_names_no_lab_host_home_path_or_job_id() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("programs.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let bad: Vec<String> = lab_tokens(&text)
        .into_iter()
        .map(|(line, token)| format!("programs.json:{line}: {token}"))
        .collect();
    assert!(
        bad.is_empty(),
        "lab provenance in the admitted programs manifest (capture and golden source name a commit, an arch and what was captured):\n{}",
        bad.join("\n")
    );
}
