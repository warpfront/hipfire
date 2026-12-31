// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! Exact Tekken token-ID and byte-decoding checks through HFQ metadata.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use hipfire_runtime::tokenizer::Tokenizer;
use serde_json::Value;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("tekken_tokenizer")
}

fn load(dir: &Path) -> (Tokenizer, Duration) {
    let text = std::fs::read_to_string(dir.join("tekken.json")).expect("read tekken.json");
    let metadata = serde_json::json!({ "tekken": text }).to_string();
    let start = Instant::now();
    let tokenizer = Tokenizer::from_hfq_metadata(&metadata).expect("load Tekken metadata");
    (tokenizer, start.elapsed())
}

fn check_dir(
    dir: &Path,
    expected_cases: Option<usize>,
    expected_vocab_size: Option<usize>,
) -> (usize, Duration, Duration) {
    let (tokenizer, load_time) = load(dir);
    if let Some(expected) = expected_vocab_size {
        assert_eq!(tokenizer.vocab_size(), expected);
    }
    let cases = std::fs::read_to_string(dir.join("cases.jsonl")).expect("read cases.jsonl");
    let mut encode_time = Duration::ZERO;
    let mut count = 0usize;
    for (line_number, line) in cases.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let case: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("cases.jsonl line {}: {e}", line_number + 1));
        let text = case["text"].as_str().expect("case text is a string");
        let ids: Vec<u32> = case["ids"]
            .as_array()
            .expect("case ids are an array")
            .iter()
            .map(|id| id.as_u64().expect("id is an integer") as u32)
            .collect();
        let start = Instant::now();
        let got = tokenizer.encode(text);
        encode_time += start.elapsed();
        let mut expected = vec![tokenizer.bos_id];
        expected.extend(ids.iter().copied());
        assert_eq!(got, expected, "case {} text={text:?}", line_number + 1);
        assert_eq!(
            tokenizer.decode_bytes(&ids),
            text.as_bytes(),
            "case {} does not decode to its input text",
            line_number + 1
        );
        count += 1;
    }
    if let Some(expected) = expected_cases {
        assert_eq!(count, expected);
    }
    (count, load_time, encode_time)
}

#[test]
fn committed_fixture_matches_reference() {
    let (count, _, _) = check_dir(&fixture_dir(), Some(617), Some(2344));
    assert_eq!(count, 617);
}

#[test]
#[ignore]
fn environment_folder_matches_reference() {
    let dir = std::env::var_os("HIPFIRE_TEKKEN_DIR")
        .map(PathBuf::from)
        .expect("HIPFIRE_TEKKEN_DIR must name a fixture directory");
    let (count, load_time, encode_time) = check_dir(&dir, None, None);
    println!(
        "Tekken folder {}: {count} cases; load time {load_time:?}; encode time {encode_time:?}",
        dir.display()
    );
}
