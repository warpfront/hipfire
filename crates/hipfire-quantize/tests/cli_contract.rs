// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Black-box CLI contract of `hipfire-quantize` on tiny synthetic CPU
//! checkpoints: what gets written, and which invocations must fail.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use hipfire_runtime::hfq::HfqFile;
use safetensors::tensor::{Dtype, TensorView};

const MQ4G256: u8 = 13;
const MQ6G256: u8 = 15;
const Q8F16: u8 = 3;

fn bf16_bytes(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .flat_map(|i| {
            let v = (((i * 31 + seed * 17) % 97) as f32 - 48.0) * 0.01;
            ((v.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}

/// A checkpoint dir with `config.json` and one BF16 shard of `[rows, 256]`
/// (or `[256]` for names containing `norm`) tensors.
fn checkpoint(dir: &Path, config: serde_json::Value, names: &[&str]) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let data: Vec<(String, Vec<usize>, Vec<u8>)> = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let shape = if name.contains("norm") {
                vec![256]
            } else {
                vec![4, 256]
            };
            let n: usize = shape.iter().product();
            (name.to_string(), shape, bf16_bytes(n, i))
        })
        .collect();
    let views: HashMap<String, TensorView> = data
        .iter()
        .map(|(n, s, b)| {
            (
                n.clone(),
                TensorView::new(Dtype::BF16, s.clone(), b).unwrap(),
            )
        })
        .collect();
    safetensors::serialize_to_file(&views, None, &dir.join("model.safetensors")).unwrap();
    dir.to_path_buf()
}

fn llama(dir: &Path) -> PathBuf {
    checkpoint(
        dir,
        serde_json::json!({"model_type": "llama", "num_hidden_layers": 1}),
        &[
            "model.layers.0.self_attn.q_proj.weight",
            "model.norm.weight",
        ],
    )
}

fn quantize(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_hipfire-quantize"));
    cmd.args(args).env("HIPFIRE_QUANT_THREADS", "2");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn qt(hfq: &Path, name: &str) -> u8 {
    HfqFile::open(hfq)
        .unwrap()
        .find_tensor_info(name)
        .unwrap()
        .quant_type
}

fn cohere(dir: &Path) -> PathBuf {
    checkpoint(
        dir,
        serde_json::json!({"model_type": "cohere2_moe", "num_hidden_layers": 1}),
        &[
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.input_layernorm.weight",
        ],
    )
}

#[test]
fn cohere2_expert_tier_follows_format() {
    let tmp = tempfile::tempdir().unwrap();
    let input = cohere(&tmp.path().join("ck"));
    let expert = "model.layers.0.mlp.experts.0.gate_proj.weight";
    for (format, want) in [
        ("mq4", MQ4G256),
        ("mq4v2", MQ4G256),
        ("mq4v1", MQ4G256),
        ("mq6", MQ6G256),
        ("q8", Q8F16),
    ] {
        let out_path = tmp.path().join(format!("{format}.hfq"));
        let out = quantize(
            &[
                "--input",
                input.to_str().unwrap(),
                "--output",
                out_path.to_str().unwrap(),
                "--format",
                format,
            ],
            &[],
        );
        assert!(out.status.success(), "{format}: {}", stderr(&out));
        assert_eq!(
            qt(&out_path, expert),
            want,
            "--format {format} expert dtype"
        );
        assert_eq!(
            qt(&out_path, "model.layers.0.self_attn.q_proj.weight"),
            Q8F16
        );
    }
    // A format the cohere2 handler has no tier for is an error, not Q8.
    let out_path = tmp.path().join("hfq4.hfq");
    let out = quantize(
        &[
            "--input",
            input.to_str().unwrap(),
            "--output",
            out_path.to_str().unwrap(),
            "--format",
            "hfq4",
        ],
        &[],
    );
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(!out_path.exists());
}

#[test]
fn gemma4_unified_with_skipped_vision_does_not_claim_vision() {
    let tmp = tempfile::tempdir().unwrap();
    let input = checkpoint(
        &tmp.path().join("ck"),
        serde_json::json!({"model_type": "gemma4", "num_hidden_layers": 1}),
        &[
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.vision_tower.encoder.layers.0.mlp.fc1.weight",
        ],
    );
    let out_path = tmp.path().join("g.hfq");
    let out = quantize(
        &[
            "--input",
            input.to_str().unwrap(),
            "--output",
            out_path.to_str().unwrap(),
            "--format",
            "q8",
            "--include-vision",
        ],
        &[],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    let hfq = HfqFile::open(&out_path).unwrap();
    assert!(hfq
        .find_tensor_info("model.vision_tower.encoder.layers.0.mlp.fc1.weight")
        .is_none());
    let meta: serde_json::Value = serde_json::from_str(&hfq.metadata_json).unwrap();
    assert_ne!(meta.get("has_vision"), Some(&serde_json::json!(true)));
}

#[test]
fn unusable_spill_dir_fails_without_output() {
    let tmp = tempfile::tempdir().unwrap();
    let input = llama(&tmp.path().join("ck"));
    let out_path = tmp.path().join("o.hfq");
    let out = quantize(
        &[
            "--input",
            input.to_str().unwrap(),
            "--output",
            out_path.to_str().unwrap(),
            "--format",
            "q8",
        ],
        &[(
            "HIPFIRE_SPILL_DIR",
            tmp.path().join("missing/dir").to_str().unwrap(),
        )],
    );
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(stderr(&out).contains("error: cannot create tensor spill file"));
    assert!(!out_path.exists());
}

#[cfg(unix)]
#[test]
fn failed_write_leaves_existing_output_untouched() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let input = llama(&tmp.path().join("ck"));
    let out_dir = tmp.path().join("ro");
    std::fs::create_dir(&out_dir).unwrap();
    let out_path = out_dir.join("o.hfq");
    std::fs::write(&out_path, b"previous good artifact").unwrap();
    std::fs::set_permissions(&out_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    if std::fs::write(out_dir.join("probe"), b"").is_ok() {
        return; // running as root: permissions cannot inject the failure
    }
    let spill = tmp.path().join("spill");
    std::fs::create_dir(&spill).unwrap();
    let out = quantize(
        &[
            "--input",
            input.to_str().unwrap(),
            "--output",
            out_path.to_str().unwrap(),
            "--format",
            "q8",
        ],
        &[("HIPFIRE_SPILL_DIR", spill.to_str().unwrap())],
    );
    std::fs::set_permissions(&out_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert_eq!(std::fs::read(&out_path).unwrap(), b"previous good artifact");
    assert_eq!(
        std::fs::read_dir(&out_dir).unwrap().count(),
        1,
        "temp file left behind"
    );
}

#[test]
fn unknown_format_is_an_error() {
    let tmp = tempfile::tempdir().unwrap();
    let input = llama(&tmp.path().join("ck"));
    for format in ["mq4v3", "tq2"] {
        let out_path = tmp.path().join("o.hfq");
        let out = quantize(
            &[
                "--input",
                input.to_str().unwrap(),
                "--output",
                out_path.to_str().unwrap(),
                "--format",
                format,
            ],
            &[],
        );
        assert_eq!(out.status.code(), Some(2), "{format}: {}", stderr(&out));
        assert!(!out_path.exists());
    }
}

#[test]
fn documented_formats_are_accepted() {
    // docs/QUANTIZE.md format table plus scripted spellings.
    let tmp = tempfile::tempdir().unwrap();
    let input = llama(&tmp.path().join("ck"));
    for format in [
        "mq4", "mq4v2", "mq4v1", "mq4g256", "magnum", "mq6", "mq6v2", "mq5v2", "mq3v2", "hf4",
        "hfq4", "hfq4g256", "hf6", "hfq6", "hfq6g256", "q8", "q8f16", "mq3", "mfp4e8", "f16",
        "bf16", "oracle",
    ] {
        let out_path = tmp.path().join(format!("{format}.hfq"));
        let out = quantize(
            &[
                "--input",
                input.to_str().unwrap(),
                "--output",
                out_path.to_str().unwrap(),
                "--format",
                format,
            ],
            &[],
        );
        assert!(out.status.success(), "--format {format}: {}", stderr(&out));
    }
}

#[test]
fn removed_formats_are_refused_before_reading_input() {
    // The full table is unit-tested in `removed_formats.rs`; this pins the
    // binary wiring: exit 2, no output, the message names format and qt.
    let tmp = tempfile::tempdir().unwrap();
    let input = llama(&tmp.path().join("ck"));
    for (format, qt, nearest) in [
        ("mq4c", "45", "mq4"),
        ("q4f16", "0", "hfq4"),
        ("mfp2e8-gptq", "37", "mfp4e8-gptq"),
    ] {
        let out_path = tmp.path().join("o.hfq");
        let out = quantize(
            &[
                "--input",
                input.to_str().unwrap(),
                "--output",
                out_path.to_str().unwrap(),
                "--format",
                format,
            ],
            &[],
        );
        assert_eq!(out.status.code(), Some(2), "{format}: {}", stderr(&out));
        let err = stderr(&out);
        assert!(
            err.contains(&format!("--format {format} (qt {qt}) was removed in 0.5.0"))
                && err.contains(&format!("use --format {nearest}")),
            "{format}: {err}"
        );
        assert!(!out_path.exists());
    }
}

#[test]
fn provenance_flags_are_recorded() {
    let tmp = tempfile::tempdir().unwrap();
    let input = llama(&tmp.path().join("ck"));
    let out_path = tmp.path().join("o.hfq");
    let out = quantize(
        &[
            "--input",
            input.to_str().unwrap(),
            "--output",
            out_path.to_str().unwrap(),
            "--format",
            "q8",
            "--source-url",
            "https://huggingface.co/org/model",
            "--license",
            "Apache-2.0",
        ],
        &[],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    let meta: serde_json::Value =
        serde_json::from_str(&HfqFile::open(&out_path).unwrap().metadata_json).unwrap();
    let prov = &meta["hipfire_provenance"];
    assert_eq!(prov["source_url"], "https://huggingface.co/org/model");
    assert_eq!(prov["license"], "Apache-2.0");
}

#[test]
fn flags_a_route_never_reads_are_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let o = tmp.path().join("o.hfq");
    let o = o.to_str().unwrap();
    for argv in [
        &[
            "--qwen4-flash-next",
            "--input",
            "x",
            "--output",
            o,
            "--tier",
            "xt",
        ][..],
        &[
            "--format",
            "maple",
            "--input",
            "x",
            "--output",
            o,
            "--mq4v2-symmetric",
        ][..],
        &[
            "--flux-pipe",
            "p",
            "--output",
            o,
            "--fixed-tier",
            "lm_head:q8",
        ][..],
        &["--input", "x", "--output", o, "--head-only"][..],
        &[
            "--input",
            "x",
            "--output",
            o,
            "--format",
            "q8",
            "--trunk-quant",
            "bf16",
        ][..],
        &[
            "--input",
            "x",
            "--output",
            o,
            "--format",
            "maple",
            "--trunk-quant",
            "bf16",
        ][..],
        &[
            "--input",
            "x",
            "--output",
            o,
            "--format",
            "nemochonk",
            "--head-quant",
            "q8",
        ][..],
    ] {
        let out = quantize(argv, &[]);
        assert_eq!(out.status.code(), Some(2), "{argv:?}: {}", stderr(&out));
        assert!(
            stderr(&out).contains("has no effect with"),
            "{argv:?}: {}",
            stderr(&out)
        );
    }
    // Typos in --kmap-mode no longer fall back to `alternating`.
    let out = quantize(&["--input", "x", "--output", o, "--kmap-mode", "ful"], &[]);
    assert_eq!(out.status.code(), Some(2));
}

/// `[4, K]` llama projections with a ragged K (SmolLM2's hidden 960 and an
/// odd 1000). The floor-stride kernels (HFQ6G256, HFQ4G256, HFQ2G128,
/// HFQ3G128, Q4F16G64, Q8F16, Q4K) read `K / group` groups per row, so no
/// format may write them for such a K; any group codec must be row-sized.
#[test]
fn ragged_k_is_never_packed_across_rows() {
    let mut bad = Vec::new();
    for k in [960usize, 1000] {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("ck");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({"model_type": "llama", "num_hidden_layers": 1}).to_string(),
        )
        .unwrap();
        let names = [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
        ];
        let data: Vec<(String, Vec<u8>)> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.to_string(), bf16_bytes(4 * k, i)))
            .collect();
        let views: HashMap<String, TensorView> = data
            .iter()
            .map(|(n, b)| {
                (
                    n.clone(),
                    TensorView::new(Dtype::BF16, vec![4, k], b).unwrap(),
                )
            })
            .collect();
        safetensors::serialize_to_file(&views, None, &dir.join("model.safetensors")).unwrap();
        for format in ["hfq6", "mq3", "mq6", "q4k-q8embed"] {
            let out_path = tmp.path().join(format!("{format}.hfq"));
            let out = quantize(
                &[
                    "--input",
                    dir.to_str().unwrap(),
                    "--output",
                    out_path.to_str().unwrap(),
                    "--format",
                    format,
                ],
                &[],
            );
            assert!(out.status.success(), "--format {format}: {}", stderr(&out));
            let hfq = HfqFile::open(&out_path).unwrap();
            for info in hfq.tensor_infos().iter().filter(|i| i.shape.len() == 2) {
                let (rows, kk) = (info.shape[0] as usize, info.shape[1] as usize);
                // (group, bytes per group, kernel reads a ragged tail?)
                let (g, b, tail_ok) = match info.quant_type {
                    0 => (64, 36, false),
                    3 => (32, 34, false),
                    4 => (256, 144, false),
                    6 => (256, 136, false),
                    7 => (128, 72, true),
                    8 => (256, 200, false),
                    10 => (128, 40, false),
                    12 => (128, 56, false),
                    _ => continue,
                };
                if !(tail_ok || kk % g == 0) || info.data_size != rows * kk.div_ceil(g) * b {
                    bad.push(format!(
                        "K={k} --format {format}: {} qt{} size={} perrow={}",
                        info.name,
                        info.quant_type,
                        info.data_size,
                        rows * kk.div_ceil(g) * b
                    ));
                }
            }
        }
    }
    for line in &bad {
        eprintln!("RAGGED {line}");
    }
    assert!(bad.is_empty(), "{} ragged floor-stride tensors", bad.len());
}
