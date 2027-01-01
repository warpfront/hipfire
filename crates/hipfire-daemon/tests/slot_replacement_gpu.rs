// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
#[ignore = "wave64 GPU with HIPFIRE_QWEN35_MQ4 and HIPFIRE_LFM3_MQ4P fixtures"]
fn rejected_replacements_preserve_ordinary_and_idle_slot_models() {
    let qwen = std::env::var("HIPFIRE_QWEN35_MQ4").unwrap();
    let lfm = std::env::var("HIPFIRE_LFM3_MQ4P").unwrap();
    let load = |model: &str, slots: bool| {
        json!({"type":"load", "model":model, "params":{
            "max_seq":1024, "kv_mode":"q8", "kv_backend":"legacy",
            "experimental_multi_slot":slots, "experimental_multi_slot_slots":2
        }})
    };
    let mut child = Command::new(env!("CARGO_BIN_EXE_daemon"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    for request in [
        load(&qwen, false),
        load(&lfm, true),
        load(&qwen, true),
        load(&lfm, true),
        load(&lfm, false),
        load(&qwen, false),
    ] {
        writeln!(input, "{request}\n{{\"type\":\"diag\"}}").unwrap();
    }
    drop(input);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let rows: Vec<Value> = serde_json::Deserializer::from_slice(&output.stdout)
        .into_iter::<Value>()
        .map(Result::unwrap)
        .filter(|r| matches!(r["type"].as_str(), Some("diag" | "loaded" | "error")))
        .collect();
    assert_eq!(rows.len(), 12, "{rows:?}");
    for i in [0, 4, 10] {
        assert_eq!(rows[i]["type"], "loaded", "{:?}", rows[i]);
    }
    for (i, reason) in [(2, "got 26"), (6, "got 26"), (8, "LFM3 on gfx")] {
        assert_eq!(rows[i]["type"], "error");
        assert!(rows[i].to_string().contains(reason), "{:?}", rows[i]);
        let diag = &rows[i + 1];
        assert_eq!(diag["model_loaded"], true);
        for field in ["model_arch", "kv_backend", "kv_mode"] {
            assert_eq!(diag[field], rows[i - 1][field], "{field}");
        }
    }
}

#[test]
#[ignore = "GPU with the HIPFIRE_QWEN35_MQ4 fixture"]
fn slot_unload_retires_slot_kv_diagnostics() {
    let qwen = std::env::var("HIPFIRE_QWEN35_MQ4").unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_daemon"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let load = json!({"type":"load", "model":qwen, "params":{
        "max_seq":1024, "kv_mode":"q8", "kv_backend":"legacy",
        "experimental_multi_slot":true, "experimental_multi_slot_slots":2
    }});
    writeln!(
        input,
        "{load}\n{{\"type\":\"diag\"}}\n{{\"type\":\"unload\"}}\n{{\"type\":\"diag\"}}"
    )
    .unwrap();
    drop(input);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let rows: Vec<Value> = serde_json::Deserializer::from_slice(&output.stdout)
        .into_iter::<Value>()
        .map(Result::unwrap)
        .filter(|r| {
            matches!(
                r["type"].as_str(),
                Some("diag" | "loaded" | "unloaded" | "error")
            )
        })
        .collect();
    let types: Vec<_> = rows.iter().map(|r| r["type"].as_str().unwrap()).collect();
    assert_eq!(types, ["loaded", "diag", "unloaded", "diag"], "{rows:?}");
    assert_eq!(rows[1]["kv_backend"], "legacy");
    assert_eq!(rows[3]["model_loaded"], false);
    for field in ["kv_backend", "kv_backend_request", "kv_mode"] {
        assert!(rows[3][field].is_null(), "{field}: {:?}", rows[3]);
    }
}
