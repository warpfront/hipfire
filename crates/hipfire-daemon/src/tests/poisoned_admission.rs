use super::{
    batch_announce_terminal, batch_clear_all_terminals, clear_terminal_control, TERMINAL_TEST_LOCK,
};
use crate::{emit_poisoned_admission_error, emit_retiring_gpu_refusal};

#[test]
fn poisoned_generate_refusals_retire_reader_and_singleton_owners() {
    use hipfire_engine::terminal::{
        adopt_singleton_transfer, batch_clear_terminal_at_generation,
        batch_handoff_to_singleton_and_clear, BatchGeneration,
    };

    struct RetryAtLine<'a> {
        id: &'a str,
        attempt: u64,
        wire: Vec<u8>,
        next: Option<BatchGeneration>,
    }

    impl std::io::Write for RetryAtLine<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.wire.extend_from_slice(bytes);
            if self.wire.ends_with(b"\n") {
                assert!(self.next.is_none(), "unexpected second terminal");
                self.next = Some(
                    batch_announce_terminal(self.id, self.attempt)
                        .expect("the complete error line must permit an immediate retry"),
                );
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let _lock = TERMINAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_terminal_control();
    batch_clear_all_terminals();
    for (id, attempt, singleton) in [("reader", 101, false), ("singleton", 102, true)] {
        let first_admission = batch_announce_terminal(id, attempt).expect("initial admission");
        let mut admission = first_admission;
        for retry in [false, true] {
            let mut transfer = singleton.then(|| {
                batch_handoff_to_singleton_and_clear(id, attempt, admission)
                    .expect("live admission transfers")
            });
            if retry {
                // A stale reader must not fall through to the retry's
                // singleton terminal after its batch entry has gone.
                if let Some(transfer) = transfer.take() {
                    assert!(adopt_singleton_transfer(id, attempt, transfer));
                }
                let mut stale = Vec::new();
                emit_poisoned_admission_error(
                    &mut stale,
                    id,
                    attempt,
                    first_admission,
                    None,
                    "stale refusal must not claim the retry",
                );
                assert!(stale.is_empty(), "stale generation emitted a terminal");
            }
            let mut out = RetryAtLine {
                id,
                attempt,
                wire: Vec::new(),
                next: None,
            };
            let message = "continuous batch GPU state poisoned; unload/reload required";
            if retry && singleton {
                emit_retiring_gpu_refusal(&mut out, id, attempt, None, message);
            } else {
                emit_poisoned_admission_error(&mut out, id, attempt, admission, transfer, message);
            }
            let event: serde_json::Value =
                serde_json::from_slice(&out.wire).expect("one error and no other events");
            assert_eq!(event["id"], id, "{event}");
            assert_eq!(event["attempt_id"], attempt, "{event}");
            assert_eq!(event["type"], "error", "{event}");
            assert_eq!(event["class"], "gpu", "{event}");
            assert_eq!(event["rolled_back"], false, "{event}");
            assert_eq!(event["retryable"], false, "{event}");
            assert!(event["message"].as_str().unwrap().contains("unload/reload"));
            admission = out
                .next
                .expect("the next request was announced on the wire");
        }
        assert!(batch_clear_terminal_at_generation(id, attempt, admission));
    }
}
