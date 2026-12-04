// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

use crate::request_guards::emit_first_batch_cancel;
use crate::{BatchTerminalCleanup, TERMINAL_TEST_LOCK};
use hipfire_engine::terminal::{
    batch_announce_terminal, batch_apply_terminal_control, batch_check_abort,
    batch_clear_terminal_at_generation, batch_terminal_generation, batch_transition_to_queued,
    BatchGeneration,
};
use hipfire_generate::ar::GenerationRoute;
use std::io::{self, Write};

#[test]
fn first_batch_cancel_allows_retry_on_aborted_line() {
    struct RetryAtAborted<'a> {
        id: &'a str,
        attempt: u64,
        wire: Vec<u8>,
        retry: Option<BatchGeneration>,
    }

    impl Write for RetryAtAborted<'_> {
        // One byte per call, so a retirement one byte late is visible.
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let Some(&byte) = bytes.first() else {
                return Ok(0);
            };
            let lines = self.wire.iter().filter(|&&b| b == b'\n').count();
            if lines == 1 && self.wire.ends_with(b"\n") {
                assert_eq!(
                    batch_terminal_generation(self.id, self.attempt),
                    None,
                    "the old admission must retire before the first terminal byte"
                );
            }
            self.wire.push(byte);
            if self.retry.is_none() && lines == 1 && byte == b'\n' {
                self.retry = Some(
                    batch_announce_terminal(self.id, self.attempt)
                        .expect("the aborted line must permit an immediate same-key retry"),
                );
                // The retry's own abort must survive the old cleanup guard.
                batch_apply_terminal_control("abort", self.id, self.attempt);
            }
            Ok(1)
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.retry.is_none() {
                assert!(batch_announce_terminal(self.id, self.attempt).is_none());
            }
            Ok(())
        }
    }

    let _lock = TERMINAL_TEST_LOCK.lock().unwrap();
    for (id, route) in [
        ("hipf842-qwen4", GenerationRoute::Qwen4Ar),
        ("hipf842-gemma4", GenerationRoute::Gemma4Ar),
    ] {
        let attempt = 842;
        let admission = batch_announce_terminal(id, attempt).unwrap();
        batch_apply_terminal_control("abort", id, attempt);
        assert!(batch_transition_to_queued(id, attempt, admission));
        assert!(batch_check_abort(id, attempt, admission));
        let cleanup = BatchTerminalCleanup {
            id: id.into(),
            attempt_id: attempt,
            admission: Some(admission),
        };
        let mut out = RetryAtAborted {
            id,
            attempt,
            wire: Vec::new(),
            retry: None,
        };
        emit_first_batch_cancel(&mut out, route, id, attempt, admission);
        drop(cleanup);

        let wire: Vec<serde_json::Value> = serde_json::Deserializer::from_slice(&out.wire)
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(wire.len(), 3, "{wire:?}");
        for (event, kind) in wire.iter().zip(["gen_start", "aborted", "done"]) {
            assert_eq!(event["type"], kind);
            assert_eq!(event["id"], id);
            assert_eq!(event["attempt_id"], attempt);
        }
        assert_eq!(wire[1]["reason"], "client_cancelled");
        assert_eq!(wire[2]["finish_reason"], "aborted");
        assert_eq!(wire[2]["loop"], "legacy");
        assert_eq!(wire[2]["completion_tokens"], 0);
        assert!(wire[2].get("fallback").is_none());

        let retry = out.retry.expect("retry at the aborted line");
        assert_ne!(retry, admission);
        assert_eq!(batch_terminal_generation(id, attempt), Some(retry));
        assert!(batch_check_abort(id, attempt, retry));
        assert!(batch_clear_terminal_at_generation(id, attempt, retry));
    }
}
