// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-563: the engine batch driver fails closed when a cancel's rollback
//! is not attested (HIPF-533), and a core-queued abort stamps `loop legacy`
//! (HIPF-518). Ignored: real GPU + a Qwen4 fixture (`HIPFIRE_ENGINE_FIXTURE`).
//! Run with `--features serve-fault-inject -- --ignored`.
//!
//! The daemon binary is driven over its JSONL protocol; an `abort` carrying
//! `test_fault_engine_reset: true` makes the next engine rollback fail.
//! - x: abort a resident request at a token (tick settle site);
//! - xc: abort at `commit_ready` (`settle_terminals` site).
//! Both must give the cancelled request one fail-closed `error`
//! (`rolled_back: false`, no `done`), then `BatchDriveError::Poisoned`: the
//! next request is refused with "state poisoned".
//! - q: 5 requests on 4 lanes, the queued 5th aborted: `done` with `loop legacy`.
//!
//! An injected MTP drafter reset fault also tests requests on both sides of
//! scheduler teardown, with pongs as wire barriers.
#![cfg(feature = "serve-fault-inject")]

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::time::Duration;

const COUNT: &str = "List the numbers from 1 to 200, one per line, as digits.";
const YES: &str = "Reply with exactly the word: yes";

struct Daemon {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<Value>,
}

impl Daemon {
    fn load(model: &str, fail_parked_drafter_reset: bool) -> Self {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_daemon"));
        cmd.env("HIPFIRE_ENGINE_LOOP", "engine")
            .env("HIPFIRE_PLE_FORMAT", "q4")
            .env("HIPFIRE_EMIT_TOKEN_IDS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn daemon");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Ok(v) = serde_json::from_str::<Value>(&line) {
                    if tx.send(v).is_err() {
                        break;
                    }
                }
            }
        });
        let mut d = Self { child, stdin, rx };
        // The cancel cases use AR to exercise rollback, not MTP's keep-fed path.
        let mtp_mode = if fail_parked_drafter_reset {
            "on"
        } else {
            "off"
        };
        d.load_model(model, mtp_mode);
        if fail_parked_drafter_reset {
            return d;
        }
        // Confirm the AR fixture uses the engine loop before testing rollback.
        d.generate("W1", YES, 8);
        let w = d.run(&["W1"], None, None, None);
        let w = &w[0].1[0];
        assert!(
            w["type"] == "done" && w["loop"] == "engine",
            "fixture {model} does not serve on the engine loop (needs a Qwen4 \
             Flash-Next file + HIPFIRE_ENGINE_LOOP=engine): {w}"
        );
        d
    }

    fn load_model(&mut self, model: &str, mtp_mode: &str) {
        self.send(json!({"type": "load", "model": model, "params": {
            "max_seq": 4096, "mtp_mode": mtp_mode, "continuous_batch_size": 4,
            "serve_vmm_batch": {"sampled": true}}}));
        loop {
            let e = self.recv();
            match e["type"].as_str() {
                Some("loaded") => break,
                Some("error") => panic!("load failed: {e}"),
                _ => {}
            }
        }
    }

    /// Commit every `commit_ready` until each id in `ids` has its terminal.
    /// Returns each id's terminal and token text.
    fn texts(&mut self, ids: &[&str]) -> Vec<(Value, String)> {
        let mut out = vec![(Value::Null, String::new()); ids.len()];
        let mut pending = ids.len();
        while pending > 0 {
            let e = self.recv();
            let Some(i) = ids.iter().position(|id| e["id"] == *id) else {
                continue;
            };
            match e["type"].as_str().unwrap_or("") {
                "token" => out[i].1.push_str(e["text"].as_str().unwrap_or("")),
                "commit_ready" => {
                    self.send(json!({"type": "commit", "id": ids[i], "attempt_id": 1}))
                }
                "done" | "error" => {
                    assert!(out[i].0.is_null(), "second terminal: {e}");
                    out[i].0 = e;
                    pending -= 1;
                }
                _ => {}
            }
        }
        out
    }

    fn send(&mut self, msg: Value) {
        writeln!(self.stdin, "{msg}").unwrap();
        self.stdin.flush().unwrap();
    }

    fn recv(&self) -> Value {
        self.rx
            .recv_timeout(Duration::from_secs(600))
            .expect("daemon event (exited or stalled)")
    }

    fn terminals_through_pongs(&mut self, mut pongs: usize, terminals: &mut Vec<Value>) {
        while pongs > 0 {
            let event = self.recv();
            match event["type"].as_str() {
                Some("pong") => pongs -= 1,
                Some("error" | "done") => terminals.push(event),
                _ => {}
            }
        }
    }

    fn generate(&mut self, id: &str, prompt: &str, max_tokens: u32) {
        self.generate_attempt(id, 1, prompt, max_tokens);
    }

    fn generate_attempt(&mut self, id: &str, attempt_id: u64, prompt: &str, max_tokens: u32) {
        self.send(
            json!({"type": "generate", "id": id, "attempt_id": attempt_id,
            "messages": [{"role": "user", "content": prompt}], "temperature": 0.0,
            "max_tokens": max_tokens, "thinking_enabled": false, "serve_continuous_batch": true}),
        );
    }

    fn abort(&mut self, id: &str, fault: bool) {
        self.send(json!({"type": "abort", "id": id, "attempt_id": 1,
            "test_fault_engine_reset": fault}));
    }

    /// Run until every id in `ids` has its terminal; commit every
    /// `commit_ready` except `abort_commit`'s (aborted with the fault), abort
    /// `abort_tok.0` with the fault at its `abort_tok.1`-th token, and abort
    /// `abort_queued.1` (no fault) at `abort_queued.0`'s first token.
    /// Returns each id's terminal events (`done` / `error`).
    fn run(
        &mut self,
        ids: &[&str],
        abort_tok: Option<(&str, usize)>,
        abort_commit: Option<&str>,
        abort_queued: Option<(&str, &str)>,
    ) -> Vec<(String, Vec<Value>)> {
        let mut out: Vec<(String, Vec<Value>, usize)> =
            ids.iter().map(|id| (id.to_string(), vec![], 0)).collect();
        let mut pending = ids.len();
        while pending > 0 {
            let e = self.recv();
            let Some(i) = out.iter().position(|(id, ..)| e["id"] == id.as_str()) else {
                continue;
            };
            let id = out[i].0.clone();
            match e["type"].as_str().unwrap_or("") {
                "token" | "reasoning" => {
                    out[i].2 += 1;
                    let n = out[i].2;
                    if abort_tok == Some((id.as_str(), n)) {
                        self.abort(&id, true);
                    }
                    if let Some((first, queued)) = abort_queued {
                        if first == id && n == 1 {
                            self.abort(queued, false);
                        }
                    }
                }
                "commit_ready" => {
                    if abort_commit == Some(id.as_str()) {
                        self.abort(&id, true);
                    } else {
                        self.send(json!({"type": "commit", "id": id, "attempt_id": 1}));
                    }
                }
                "done" | "error" => {
                    out[i].1.push(e);
                    pending -= 1;
                }
                _ => {}
            }
        }
        // A late second terminal would show up here.
        std::thread::sleep(Duration::from_millis(500));
        while let Ok(e) = self.rx.try_recv() {
            if let Some(i) = out.iter().position(|(id, ..)| e["id"] == id.as_str()) {
                if matches!(e["type"].as_str(), Some("done" | "error")) {
                    out[i].1.push(e);
                }
            }
        }
        out.into_iter().map(|(id, t, _)| (id, t)).collect()
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// `HIPFIRE_ENGINE_FIXTURE`, else the `qwen3.8:flash-next` file in the model store.
fn fixture() -> String {
    std::env::var("HIPFIRE_ENGINE_FIXTURE").unwrap_or_else(|_| {
        let home = std::env::var("HOME").expect("HOME");
        format!("{home}/.hipfire/models/qwen3.8-flash-next-base.mq4-xts")
    })
}

fn assert_fault_error(terminals: &[Value], attempt_id: u64, fault: &str) {
    assert_eq!(terminals.len(), 1, "exactly one terminal: {terminals:?}");
    let t = &terminals[0];
    assert_eq!(t["type"], "error", "no done: {t}");
    assert_eq!(t["attempt_id"], attempt_id, "{t}");
    assert_eq!(t["rolled_back"], false, "{t}");
    let message = t["message"].as_str().unwrap_or("");
    assert!(message.contains(fault), "{t}");
}

fn assert_poison_error(terminals: &[Value], attempt_id: u64) {
    assert_eq!(terminals.len(), 1, "exactly one terminal: {terminals:?}");
    let p = &terminals[0];
    assert_eq!(p["attempt_id"], attempt_id, "{p}");
    assert_eq!(p["class"], "gpu", "{p}");
    assert_eq!(p["rolled_back"], false, "{p}");
    assert_eq!(p["type"], "error", "{p}");
    assert!(
        p["message"]
            .as_str()
            .is_some_and(|m| m.starts_with("continuous batch GPU state poisoned;")),
        "{p}"
    );
}

/// HIPF-867: the failed key is free when its error arrives. A same-key retry
/// gets the poisoned batch's error, not silence.
fn assert_retry_poisoned(d: &mut Daemon, id: &str, attempt_id: u64) {
    d.generate_attempt(id, attempt_id, YES, 8);
    d.send(json!({"type": "ping"}));
    let mut retry = Vec::new();
    d.terminals_through_pongs(1, &mut retry);
    assert_poison_error(&retry, attempt_id);
    assert_eq!(retry[0]["id"], id, "{retry:?}");
}

/// The request's one fail-closed terminal, then the poisoned batch.
fn assert_fail_closed_then_poisoned(d: &mut Daemon, terminals: &[Value], fault: &str) {
    assert_fault_error(terminals, 1, fault);
    d.generate("P1", YES, 16);
    d.send(json!({"type": "ping"}));
    let mut refusals = Vec::new();
    d.terminals_through_pongs(1, &mut refusals);
    assert_poison_error(&refusals, 1);
    assert_eq!(refusals[0]["id"], "P1");
}

#[test]
#[ignore = "real GPU + Qwen4 fixture"]
fn engine_cancel_with_failed_reset_poisons_the_batch() {
    let model = fixture();

    // x: tick site.
    let mut d = Daemon::load(&model, false);
    d.generate("X1", COUNT, 200);
    let r = d.run(&["X1"], Some(("X1", 20)), None, None);
    assert_fail_closed_then_poisoned(&mut d, &r[0].1, "injected engine reset fault");
    drop(d);

    // xc: settle_terminals site.
    let mut d = Daemon::load(&model, false);
    d.generate("XC1", YES, 48);
    let r = d.run(&["XC1"], None, Some("XC1"), None);
    assert_fail_closed_then_poisoned(&mut d, &r[0].1, "injected engine reset fault");
    drop(d);

    // q: a core-queued abort is never admitted: loop legacy.
    let mut d = Daemon::load(&model, false);
    let ids = ["Q1", "Q2", "Q3", "Q4", "Q5"];
    for id in ids {
        d.generate(id, COUNT, 64);
    }
    let r = d.run(&ids, None, None, Some(("Q1", "Q5")));
    for (id, t) in &r {
        assert_eq!(t.len(), 1, "{id}: {t:?}");
        assert_eq!(t[0]["type"], "done", "{id}: {}", t[0]);
    }
    let q5 = &r[4].1[0];
    assert_eq!(q5["finish_reason"], "aborted", "{q5}");
    assert_eq!(q5["loop"], "legacy", "{q5}");
    assert_eq!(r[0].1[0]["loop"], "engine", "{}", r[0].1[0]);
}

#[test]
#[ignore = "real GPU + Qwen4 fixture"]
fn reset_preserves_reader_admissions_after_barrier() {
    let mut d = Daemon::load(&fixture(), false);
    d.generate("A", COUNT, 8);
    loop {
        let event = d.recv();
        assert_eq!(event["id"], "A", "{event}");
        match event["type"].as_str() {
            Some("commit_ready") => break,
            Some("done" | "error") => panic!("terminal before commit: {event}"),
            _ => {}
        }
    }

    // The stdin reader must announce C and D before it can commit A and
    // let the main loop execute the queued reset.
    d.send(json!({"type": "reset", "attempt_id": 9}));
    d.generate_attempt("C", 101, YES, 8);
    d.generate_attempt("D", 102, COUNT, 8);
    d.send(json!({"type": "ping"}));
    d.send(json!({"type": "commit", "id": "A", "attempt_id": 1}));

    let mut reset = false;
    let mut terminals = Vec::new();
    loop {
        let event = d.recv();
        match event["type"].as_str() {
            Some("reset") => {
                assert_eq!(event["attempt_id"], 9, "{event}");
                assert_eq!(event["rolled_back"], true, "{event}");
                reset = true;
            }
            Some("commit_ready") => {
                assert!(reset, "post-reset request ran before reset: {event}");
                d.send(json!({"type": "commit", "id": event["id"],
                    "attempt_id": event["attempt_id"]}));
            }
            Some("done" | "error") => terminals.push(event),
            Some("pong") => break,
            _ => {}
        }
    }
    assert!(reset, "missing reset acknowledgment");
    terminals.sort_unstable_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    assert_eq!(terminals.len(), 3, "terminals through pong: {terminals:?}");
    for (event, (id, attempt)) in terminals.iter().zip([("A", 1), ("C", 101), ("D", 102)]) {
        assert_eq!(event["id"], id, "{event}");
        assert_eq!(event["attempt_id"], attempt, "{event}");
        assert_eq!(event["type"], "done", "{event}");
    }
    for event in &terminals[1..] {
        assert!(event["continuous_batch"]["lane"].is_u64(), "{event}");
    }
}

#[test]
#[ignore = "real GPU + Qwen4 native MTP fixture"]
fn engine_commit_with_failed_parked_drafter_reset_poisons_the_batch() {
    let mut d = Daemon::load(&fixture(), true);
    d.generate_attempt("MTP1", 101, COUNT, 32);
    loop {
        let event = d.recv();
        match event["type"].as_str() {
            Some("commit_ready") => {
                assert_eq!(event["id"], "MTP1", "{event}");
                assert_eq!(event["attempt_id"], 101, "{event}");
                break;
            }
            Some("done" | "error") => panic!("terminal before commit: {event}"),
            _ => {}
        }
    }
    // The first ping stops the batch inbox drain before Q1. The reader still
    // announces Q1 before it records the commit decision for MTP1.
    d.send(json!({"type": "ping"}));
    d.generate_attempt("Q1", 102, YES, 16);
    d.send(json!({"type": "commit", "id": "MTP1", "attempt_id": 101,
        "test_fault_engine": "parked_drafter_reset"}));
    d.send(json!({"type": "ping"}));
    let mut wire = Vec::new();
    d.terminals_through_pongs(2, &mut wire);
    assert_eq!(
        wire.len(),
        2,
        "commit and inbox terminals before the second pong: {wire:?}"
    );

    d.generate_attempt("P1", 103, YES, 16);
    d.send(json!({"type": "ping"}));
    d.terminals_through_pongs(1, &mut wire);
    assert_eq!(
        wire.len(),
        3,
        "exactly three terminals through the final pong: {wire:?}"
    );
    wire.sort_unstable_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    assert_eq!(wire[0]["id"], "MTP1", "{wire:?}");
    assert_eq!(wire[0]["class"], "gpu", "{wire:?}");
    assert!(
        wire[0]["message"]
            .as_str()
            .is_some_and(|m| m.starts_with("engine record park failed;")),
        "{wire:?}"
    );
    assert_eq!(wire[1]["id"], "P1", "{wire:?}");
    assert_eq!(wire[2]["id"], "Q1", "{wire:?}");
    assert_fault_error(&wire[..1], 101, "injected parked drafter reset fault");
    assert_poison_error(&wire[1..2], 103);
    assert_poison_error(&wire[2..], 102);
    assert_retry_poisoned(&mut d, "MTP1", 101);
}

#[test]
#[ignore = "real GPU + Qwen4 native MTP fixture"]
fn qwen4_transfer_faults_quarantine_the_load() {
    let model = fixture();
    for (fault, message) in [
        ("after_park", "injected failure after lane park swap"),
        ("after_unpark", "injected failure after lane unpark swap"),
    ] {
        let mut d = Daemon::load(&model, true);
        d.generate("first", YES, 8);
        let mut text = String::new();
        loop {
            let event = d.recv();
            assert_eq!(event["id"], "first", "{event}");
            match event["type"].as_str() {
                Some("token") => text.push_str(event["text"].as_str().unwrap()),
                Some("commit_ready") => {
                    assert_eq!(event["loop"], "engine", "{event}");
                    let mut commit = json!({"type": "commit", "id": "first", "attempt_id": 1});
                    if fault == "after_park" {
                        commit["test_fault_engine"] = json!(fault);
                    }
                    d.send(commit);
                    break;
                }
                Some("done" | "error") => panic!("terminal before commit: {event}"),
                _ => {}
            }
        }
        if fault == "after_unpark" {
            let first = d.recv();
            assert_eq!(first["type"], "done", "{first}");
            assert_eq!(first["id"], "first", "{first}");
            assert!(!text.is_empty());
            d.send(json!({
                "type": "generate", "id": "next", "attempt_id": 1,
                "messages": [
                    {"role": "user", "content": YES},
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "Now reply with no."}
                ],
                "temperature": 0.0, "max_tokens": 8, "thinking_enabled": false,
                "serve_continuous_batch": true, "test_fault_engine": fault
            }));
        }
        let affected = if fault == "after_park" {
            "first"
        } else {
            "next"
        };
        let mut terminals = Vec::new();
        d.send(json!({"type": "ping"}));
        d.terminals_through_pongs(1, &mut terminals);
        assert_fault_error(&terminals, 1, message);
        assert_eq!(terminals[0]["id"], affected);
        assert_fail_closed_then_poisoned(&mut d, &terminals, message);
        assert_retry_poisoned(&mut d, affected, 1);
    }
}

#[test]
#[ignore = "real GPU + Qwen4 fixture"]
fn late_abort_and_deadline_release_resident_state() {
    let mut d = Daemon::load(&fixture(), false);
    for fault in ["late_abort", "late_deadline"] {
        // The peer must already be admitted by this driver before the commit.
        // A fresh driver would hide a stranded resident slot.
        d.generate("cancel", COUNT, 8);
        let slot = loop {
            let event = d.recv();
            assert_eq!(event["id"], "cancel", "{event}");
            match event["type"].as_str() {
                Some("commit_ready") => break event["continuous_batch"]["lane"].clone(),
                Some("done" | "error") => panic!("terminal before commit: {event}"),
                _ => {}
            }
        };
        assert!(slot.is_u64(), "missing terminal lane: {slot}");
        d.generate("peer", YES, 8);
        let start = d.recv();
        assert_eq!(start["type"], "gen_start", "{start}");
        assert_eq!(start["id"], "peer", "{start}");
        d.send(json!({"type": "commit", "id": "cancel", "attempt_id": 1,
            "test_fault_engine": fault}));

        let terminal = d.recv();
        assert_eq!(terminal["type"], "aborted", "{terminal}");
        assert_eq!(terminal["id"], "cancel", "{terminal}");
        let cancelled = d.recv();
        assert_eq!(cancelled["id"], "cancel", "{cancelled}");
        assert_eq!(cancelled["type"], "done", "{cancelled}");
        assert_eq!(cancelled["finish_reason"], "aborted", "{cancelled}");
        assert_eq!(cancelled["loop"], "engine", "{cancelled}");

        let mut ids = Vec::new();
        loop {
            let event = d.recv();
            assert_eq!(event["id"], "peer", "{event}");
            match event["type"].as_str() {
                Some("committed") => ids.push(event["tok_id"].as_u64().unwrap()),
                Some("commit_ready") => d.send(json!({"type":"commit","id":"peer","attempt_id":1})),
                Some("done") => {
                    assert_eq!(event["loop"], "engine", "{event}");
                    assert_eq!(event["finish_reason"], "stop", "{event}");
                    break;
                }
                Some("error") => panic!("peer failed: {event}"),
                _ => {}
            }
        }
        assert_eq!(ids, [9405, 248046], "{fault}: stale resident state");
        d.generate("cancel", YES, 8);
        let retried = d.run(&["cancel"], None, None, None);
        let terminals = &retried[0].1;
        assert_eq!(terminals.len(), 1, "{terminals:?}");
        let done = &terminals[0];
        assert_eq!(done["type"], "done", "{done}");
        assert_eq!(done["finish_reason"], "stop", "{done}");
        assert_eq!(done["continuous_batch"]["lane"], slot, "{done}");
    }
}

/// HIPF-969: a failed singleton lane-record move quarantines the load. The
/// generate gate refuses every later request, also one the engine loop
/// declines (a penalized request on a speculative load runs the legacy loop
/// on that state). Unload and load clear the quarantine.
#[test]
#[ignore = "real GPU + Qwen4 native MTP fixture"]
fn singleton_transfer_quarantine_refuses_every_generate_until_reload() {
    let model = fixture();
    let mut d = Daemon::load(&model, true);
    let chat = |name: &str, user: &str| {
        vec![
            json!({"role": "system", "content": format!("Conversation {name}.")}),
            json!({"role": "user", "content": user}),
        ]
    };
    let request = |id: &str, messages: &[Value], batch: bool| {
        json!({"type": "generate", "id": id, "attempt_id": 1, "messages": messages,
            "temperature": 0.0, "max_tokens": 32, "thinking_enabled": false,
            "serve_continuous_batch": batch})
    };
    let one = |d: &mut Daemon, id: &str, msg: Value| {
        d.send(msg);
        d.texts(&[id]).pop().unwrap().0
    };
    // A0's conversation ends in a lane record, not on the resident state.
    let a = chat("A", "Name three primes.");
    d.send(request("A0", &a, true));
    d.send(request("B0", &chat("B", "Name three colours."), true));
    let r = d.texts(&["A0", "B0"]);
    assert_eq!(r[0].0["type"], "done", "{:?}", r[0]);
    assert_eq!(r[1].0["type"], "done", "{:?}", r[1]);
    let c0 = one(
        &mut d,
        "C0",
        request("C0", &chat("C", "Name three trees."), true),
    );
    assert_eq!(c0["type"], "done", "{c0}");

    // A1 on the singleton route moves A0's record; the unpark fails.
    let mut a1 = a.clone();
    a1.push(json!({"role": "assistant", "content": r[0].1}));
    a1.push(json!({"role": "user", "content": "Now add them up."}));
    let mut msg = request("A1", &a1, false);
    msg["test_fault_engine"] = json!("after_unpark");
    let quarantined = "engine mesh quarantined; unload/reload required: lane record \
                       transfer: injected failure after lane unpark swap";
    let e = one(&mut d, "A1", msg);
    assert_eq!(e["type"], "error", "{e}");
    assert_eq!(e["message"], quarantined, "{e}");

    // The engine declines a penalized request on this load; the gate refuses
    // it before the legacy loop runs.
    let mut msg = request("P", &chat("D", "Name three birds."), false);
    msg["repeat_penalty"] = json!(1.1);
    let p = one(&mut d, "P", msg);
    assert_eq!(p["type"], "error", "{p}");
    assert_eq!(p["class"], "gpu", "{p}");
    assert_eq!(p["message"], quarantined, "{p}");

    d.send(json!({"type": "unload"}));
    while d.recv()["type"] != "unloaded" {}
    d.load_model(&model, "on");
    let g = one(
        &mut d,
        "G",
        request("G", &chat("G", "Name three birds."), false),
    );
    assert_eq!(g["type"], "done", "{g}");
    assert_eq!(g["loop"], "engine", "{g}");
}
