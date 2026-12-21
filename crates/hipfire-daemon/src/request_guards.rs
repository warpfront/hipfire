//! Daemon-loop helpers kept out of main.rs: guards that answer or end the
//! process before a request runs, and small load/generate message readers.

use hipfire_engine::scheduler::{BatchDriveError, ContinuousBatchScheduler};
use hipfire_engine::terminal::{
    batch_clear_terminal_at_generation, BatchAttemptScope, BatchGeneration,
};
use hipfire_engine::wire_seed::parse_wire_seed;
use hipfire_generate::ar::{emit_active_route_cancel, emit_generation_start, GenerationRoute};
use hipfire_generate::batch::{emit_batch_admission_error, publish_terminal};
use std::io::Write;
use std::path::PathBuf;

/// Qwen MTP head sidecar resolved by the CLI (models dir, then beside the path
/// as typed, then beside the canonical trunk). The load path is canonical, so
/// without this a sidecar beside a symlinked trunk is not found. Absent → the
/// loader looks for `<trunk>.mtp`. `mtp_mode=off` never carries one.
pub(crate) fn mtp_sidecar_path(msg: &serde_json::Value, mtp_mode: &str) -> Option<PathBuf> {
    msg.get("params")
        .and_then(|p| p.get("mtp"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && mtp_mode != "off")
        .map(PathBuf::from)
}

/// The client omitted `max_tokens`: routes fit the default to the context left
/// after the prompt instead of refusing it, for as long as the guard lives.
pub(crate) fn fit_max_tokens(
    msg: &serde_json::Value,
) -> hipfire_generate::common::FitMaxTokensGuard {
    let fit = msg.get("max_tokens_fit").and_then(|v| v.as_bool());
    hipfire_generate::common::FitMaxTokensGuard::set(fit == Some(true))
}

/// DFlash2 proposal width of a load (`params.dflash_block`,
/// `speculation.dflash_block`): one width per serving configuration, resolved
/// from the staged route (`vmm_batch`, `lanes` = `continuous_batch_size`) and
/// never from the live batch, so batched lanes stay byte-identical to the
/// singleton. Also whether the width was `auto` (a producer may keep its own
/// default then). An invalid value is answered as a validation error (`None`).
pub(crate) fn dflash_block(
    stdout: &mut impl Write,
    msg: &serde_json::Value,
    vmm_batch: bool,
    lanes: usize,
) -> Option<(usize, bool)> {
    match hipfire_runtime::dflash::DflashBlockPolicy::from_param(
        msg.get("params").and_then(|p| p.get("dflash_block")),
    ) {
        Ok(policy) => Some((
            policy.resolve(vmm_batch, lanes),
            policy == hipfire_runtime::dflash::DflashBlockPolicy::Auto,
        )),
        Err(e) => {
            hipfire_generate::batch::emit_uncorrelated_error(
                stdout,
                None,
                &e,
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            None
        }
    }
}

pub(crate) fn emit_first_batch_cancel(
    stdout: &mut dyn Write,
    route: GenerationRoute,
    id: &str,
    attempt_id: u64,
    admission: BatchGeneration,
) {
    let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
    emit_generation_start(route, stdout, id, false);
    publish_terminal(
        stdout,
        || batch_clear_terminal_at_generation(id, attempt_id, admission),
        |out| emit_active_route_cancel(out, id, 0),
    );
}

/// Parse the wire `seed` of a batch admission. Refuse a value that is not
/// valid through [`emit_batch_admission_error`], which retires the admission
/// before the first byte, so the reader accepts a same-key retry at once.
pub(crate) fn batch_seed_or_refuse(
    stdout: &mut impl Write,
    id: &str,
    attempt_id: u64,
    admission: BatchGeneration,
    seed: Option<&serde_json::Value>,
) -> Option<Option<u64>> {
    match parse_wire_seed(seed) {
        Ok(seed) => Some(seed),
        Err(reason) => {
            emit_batch_admission_error(
                stdout,
                id,
                attempt_id,
                admission,
                &reason,
                "validation",
                false,
                false,
            );
            None
        }
    }
}

/// A sticky GPU fault (HipError 700/719) leaves the HIP context dead; only a
/// new process gets a live one. The request that hit it has already been
/// answered, so exit 75 (EX_TEMPFAIL): `hipfire serve` respawns the daemon
/// and reloads the model instead of failing every later request.
pub(crate) fn exit_if_gpu_poisoned(stdout: &mut impl Write, gpu: &rdna_compute::Gpu) {
    if let Some(poison) = hipfire_runtime::reset_core::gpu_poison() {
        eprintln!(
            "[daemon] GPU context dead after sticky HipError({}) at {}; exiting (75) for a process restart",
            poison.code, poison.site,
        );
        let _ = stdout.flush();
        std::process::exit(75);
    }
    // A quarantined device refuses all work, frees included, until restart;
    // exit skips `Gpu::drop`, so nothing it guards is freed.
    if let Some(reason) = gpu.quarantined() {
        eprintln!("[daemon] {reason}; exiting (75) for a process restart");
        let _ = stdout.flush();
        std::process::exit(75);
    }
}

/// Why an EP request cannot be served: the EP load carries no vision tower,
/// and the EP archs without a penalty stage (`penalties_supported` false) samples without a
/// penalty stage, so an image or a non-neutral penalty is refused instead of
/// silently dropped.
fn ep_refusal(
    msg: &serde_json::Value,
    has_image: bool,
    penalties_supported: bool,
) -> Option<String> {
    if has_image {
        return Some(
            "images are not supported at tp>1 (the tensor-parallel load has no vision tower)"
                .to_owned(),
        );
    }
    if penalties_supported {
        return None;
    }
    [
        ("repeat_penalty", 1.0),
        ("repetition_penalty", 1.0),
        ("presence_penalty", 0.0),
        ("frequency_penalty", 0.0),
    ]
    .into_iter()
    .find(|(key, neutral)| {
        msg.get(*key)
            .and_then(|v| v.as_f64())
            .is_some_and(|value| value != *neutral)
    })
    .map(|(key, _)| {
        format!(
            "{key} is not supported at tp>1 for this architecture (its tp>1 decode has no penalty sampler); omit it or serve at tp=1"
        )
    })
}

/// At tp>1, answer a request [`ep_refusal`] rejects with an `unsupported`
/// error. Returns true when the request was refused and must be skipped.
/// `ep`: the load is expert/tensor parallel; `penalties_supported`: its serve
/// loop applies penalties ([`hipfire_loader::EpArch::applies_request_penalties`]).
pub(crate) fn refuse_ep_request(
    stdout: &mut impl Write,
    id: &str,
    msg: &serde_json::Value,
    ep: bool,
    penalties_supported: bool,
    has_image: bool,
) -> bool {
    let Some(message) = ep
        .then(|| ep_refusal(msg, has_image, penalties_supported))
        .flatten()
    else {
        return false;
    };
    hipfire_generate::dense::emit_active_attempt_error(
        stdout,
        Some(id),
        &message,
        "unsupported",
        false,
        false,
    );
    let _ = stdout.flush();
    true
}

/// Retire the poisoned scheduler until unload/reload. Its driver has already
/// retired the admissions it owned. Preserve the daemon inbox admissions so
/// the generate handler can claim each request's poison refusal.
/// An attested failure ends every request the scheduler still holds: a drive
/// setup error returns before its driver serves (or fails) the queue.
pub(crate) fn apply_batch_drive_result(
    res: Result<(), BatchDriveError>,
    tag: &str,
    route: GenerationRoute,
    stdout: &mut dyn Write,
    batch_scheduler: &mut Option<ContinuousBatchScheduler>,
    continuous_batch_size: &mut usize,
    batch_poisoned: &mut Option<String>,
) {
    match res {
        Ok(()) => {}
        Err(BatchDriveError::Gpu(e)) => {
            eprintln!("{tag} drive failed (attested): {e}");
            if let Some(sched) = batch_scheduler.as_mut() {
                let error = format!("batch GPU error: {e}");
                hipfire_generate::engine::serve::fail_terminals(
                    route,
                    sched,
                    stdout,
                    Vec::new(),
                    &error,
                );
            }
        }
        Err(BatchDriveError::Poisoned(e)) => {
            eprintln!(
                "{tag} drive poisoned (unattested): {e} — generation poisoned until unload/reload"
            );
            *batch_scheduler = None;
            *continuous_batch_size = 1;
            *batch_poisoned = Some(e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ep_refusal;
    use serde_json::json;

    #[test]
    fn a_penalty_is_refused_only_where_the_tp_loop_has_no_penalty_stage() {
        let msg = json!({ "presence_penalty": 1.5, "repeat_penalty": 1.05 });
        let refusal = ep_refusal(&msg, false, false).expect("ds4/minimax refuse a penalty");
        assert!(refusal.starts_with("repeat_penalty is not supported at tp>1"));
        assert_eq!(ep_refusal(&msg, false, true), None);
    }

    #[test]
    fn neutral_penalties_pass_everywhere() {
        let msg = json!({
            "repeat_penalty": 1.0,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        });
        assert_eq!(ep_refusal(&msg, false, false), None);
    }

    #[test]
    fn an_image_is_refused_at_tp_even_when_penalties_are_supported() {
        assert!(ep_refusal(&json!({}), true, true)
            .expect("image refused")
            .starts_with("images are not supported at tp>1"));
    }

    mod drive_result {
        use crate::TERMINAL_TEST_LOCK;
        use hipfire_engine::scheduler::{
            BatchDriveError, BatchPendingRequest, BatchSampling, ContinuousBatchScheduler,
        };
        use hipfire_engine::terminal::{
            batch_announce_terminal, batch_clear_all_terminals, clear_terminal_control,
            set_active_attempt_id, AttemptKey,
        };
        use serde_json::Value;

        /// Holds `TERMINAL_TEST_LOCK`, recovering it if an earlier test panicked
        /// while holding it, and clears terminal state on entry and on drop so
        /// a failed test leaks no admissions into the next one.
        struct TerminalState(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

        impl TerminalState {
            fn enter() -> Self {
                let guard = TERMINAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                reset();
                Self(guard)
            }
        }

        impl Drop for TerminalState {
            fn drop(&mut self) {
                reset();
            }
        }

        fn reset() {
            batch_clear_all_terminals();
            clear_terminal_control();
            set_active_attempt_id(0);
        }

        /// A scheduler with one admitted, queued request per id.
        fn queued(ids: &[&str]) -> (ContinuousBatchScheduler, Vec<AttemptKey>) {
            let mut sched = ContinuousBatchScheduler::new(1, 128);
            let keys: Vec<AttemptKey> = ids.iter().map(|id| AttemptKey::new(id, 1495)).collect();
            for key in &keys {
                let admission = batch_announce_terminal(&key.id, key.attempt_id).unwrap();
                assert!(sched.enqueue(BatchPendingRequest {
                    key: key.clone(),
                    admission,
                    original_msg: serde_json::json!({}),
                    prompt: String::new(),
                    prompt_tokens: vec![1],
                    started_in_think: false,
                    system: None,
                    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
                    max_think_tokens: 0,
                    max_tokens: 1,
                    client_seed: None,
                    sampling: BatchSampling {
                        temp: 0.0,
                        top_p: 1.0,
                        top_k: None,
                        min_p: None,
                        repeat_penalty: 1.0,
                        presence_penalty: 0.0,
                        frequency_penalty: 0.0,
                        repeat_window: 0,
                    },
                }));
            }
            (sched, keys)
        }

        /// Apply `res` and return the wire events it wrote.
        fn drive(
            res: Result<(), BatchDriveError>,
            batch_scheduler: &mut Option<ContinuousBatchScheduler>,
            continuous_batch_size: &mut usize,
            batch_poisoned: &mut Option<String>,
        ) -> Vec<Value> {
            let mut out = Vec::new();
            super::super::apply_batch_drive_result(
                res,
                "[test]",
                super::super::GenerationRoute::Qwen4Ar,
                &mut out,
                batch_scheduler,
                continuous_batch_size,
                batch_poisoned,
            );
            std::str::from_utf8(&out)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }

        /// HIPF-1495: a drive setup error (`BatchDriveError::Gpu` before the
        /// serve loop) must still give each queued request one terminal.
        #[test]
        fn attested_drive_failure_ends_every_queued_request() {
            let _state = TerminalState::enter();
            let (sched, keys) = queued(&["hipf1495-queued-a", "hipf1495-queued-b"]);
            let mut batch_scheduler = Some(sched);
            let mut continuous_batch_size = 4;
            let mut batch_poisoned = None;
            let gpu = || Err(BatchDriveError::Gpu("qwen4 lanes not staged".into()));
            let events = drive(
                gpu(),
                &mut batch_scheduler,
                &mut continuous_batch_size,
                &mut batch_poisoned,
            );
            assert_eq!(events.len(), keys.len(), "{events:?}");
            for key in &keys {
                let event = events
                    .iter()
                    .find(|e| e["id"] == key.id)
                    .unwrap_or_else(|| panic!("no terminal for {}: {events:?}", key.id));
                assert_eq!(event["type"], "error");
                assert_eq!(event["attempt_id"], key.attempt_id);
                assert_eq!(event["class"], "gpu");
                assert_eq!(event["retryable"], false);
                assert_eq!(event["rolled_back"], false);
                assert_eq!(event["message"], "batch GPU error: qwen4 lanes not staged");
            }
            let sched = batch_scheduler
                .as_ref()
                .expect("attested failure keeps the scheduler");
            assert!(sched.inbox.is_empty() && sched.pending.is_empty());
            let again = drive(
                gpu(),
                &mut batch_scheduler,
                &mut continuous_batch_size,
                &mut batch_poisoned,
            );
            assert!(
                again.is_empty(),
                "a second failure writes no second terminal: {again:?}"
            );
            assert_eq!((continuous_batch_size, batch_poisoned), (4, None));
            for key in &keys {
                assert!(
                    batch_announce_terminal(&key.id, key.attempt_id).is_some(),
                    "the terminal retires the admission, so a same-key retry is admitted"
                );
            }
        }

        /// A clean drive leaves the queue to the serve loop: no terminal, the
        /// requests stay queued and admitted.
        #[test]
        fn ok_drive_leaves_queued_requests_alone() {
            let _state = TerminalState::enter();
            let (sched, keys) = queued(&["hipf1565-ok-a", "hipf1565-ok-b"]);
            let mut batch_scheduler = Some(sched);
            let mut continuous_batch_size = 4;
            let mut batch_poisoned = None;
            let events = drive(
                Ok(()),
                &mut batch_scheduler,
                &mut continuous_batch_size,
                &mut batch_poisoned,
            );
            assert!(events.is_empty(), "{events:?}");
            let sched = batch_scheduler.as_ref().expect("ok keeps the scheduler");
            assert_eq!((continuous_batch_size, batch_poisoned), (4, None));
            for key in &keys {
                assert!(sched.pending.contains_key(key) && sched.inbox.contains(key));
                assert!(batch_announce_terminal(&key.id, key.attempt_id).is_none());
            }
        }

        /// An unattested failure retires the scheduler without writing a
        /// terminal: the queued admissions stay live so the generate handler
        /// can claim each poison refusal.
        #[test]
        fn poisoned_drive_retires_scheduler_and_keeps_admissions() {
            let _state = TerminalState::enter();
            let (sched, keys) = queued(&["hipf1565-poisoned-a", "hipf1565-poisoned-b"]);
            let mut batch_scheduler = Some(sched);
            let mut continuous_batch_size = 4;
            let mut batch_poisoned = None;
            let events = drive(
                Err(BatchDriveError::Poisoned("lane state unknown".into())),
                &mut batch_scheduler,
                &mut continuous_batch_size,
                &mut batch_poisoned,
            );
            assert!(events.is_empty(), "{events:?}");
            assert!(batch_scheduler.is_none());
            assert_eq!(continuous_batch_size, 1);
            assert_eq!(batch_poisoned.as_deref(), Some("lane state unknown"));
            for key in &keys {
                assert!(
                    batch_announce_terminal(&key.id, key.attempt_id).is_none(),
                    "the queued admission stays live"
                );
            }
        }
    }
}
