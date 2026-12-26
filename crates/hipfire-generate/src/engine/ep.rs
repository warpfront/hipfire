// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Singleton EP. The loader owns the ranks in EpState, not in the daemon GPU.
//! Qwen must write each KV row before the semantic producer can publish it.

use super::{drive_steps, Exit, Next, RequestRun, Verdict, Work};
use crate::ar::{GenerationRoute, QwenArSemanticProducer};
use crate::{common, qwen};
use hipfire_engine::terminal::check_abort;
use hipfire_loader::{EpArch, EpState, LoadedModel};
use hipfire_runtime::tokenizer::TokenTextStream;
use std::io::Stdout;
use std::time::Instant;

pub(crate) fn admits(m: &LoadedModel, route: GenerationRoute, spec: bool) -> bool {
    let target = qwen::ep_serve_target(m.ep.as_ref().map(|ep| &ep.inner), m.arch_id);
    supported(
        target,
        route,
        spec,
        hipfire_runtime::config::get().engine_loop,
    )
}

fn supported(
    target: qwen::EpServeTarget,
    route: GenerationRoute,
    spec: bool,
    configured: Option<bool>,
) -> bool {
    !spec
        && super::runs_on_engine_explicit_for(configured, route)
        && matches!(
            (target, route),
            (qwen::EpServeTarget::Qwen35Moe, GenerationRoute::QwenAr)
                | (qwen::EpServeTarget::Deepseek4, GenerationRoute::Deepseek4Ep)
                | (qwen::EpServeTarget::Minimax, GenerationRoute::MiniMaxEp)
        )
}

impl RequestRun {
    pub(crate) fn new_ep(
        prompt_len: usize,
        reused: usize,
        budget: usize,
        sampling: &qwen::EpSampling,
    ) -> Self {
        let mut run = Self::new(
            prompt_len,
            reused,
            budget,
            sampling.policy(),
            sampling.request_seed,
        )
        .with_generated_only_penalties(true);
        run.full_distribution = true;
        run
    }
}

fn minimax_row(ep: &mut EpState, token: u32, pos: usize) -> Result<(), String> {
    let EpArch::Minimax {
        config,
        weights,
        state,
        partials,
    } = &mut ep.inner
    else {
        return Err("expected MiniMax EP".into());
    };
    hipfire_arch_minimax::forward::forward_ep(
        &mut ep.gpus,
        weights,
        config,
        state,
        partials,
        token,
        pos as u32,
    )
    .map_err(|e| format!("MiniMax EP forward: {e}"))
}

fn logits(ep: &mut EpState) -> Result<Vec<f32>, String> {
    let row = match &ep.inner {
        EpArch::Minimax { state, .. } => &state[0].logits,
        EpArch::Qwen35 { scratches, .. } => &scratches[0].logits,
        _ => return Err("expected MiniMax or Qwen3.5 MoE EP".into()),
    };
    let gpu = &mut ep.gpus.devices[0];
    gpu.bind_thread()
        .map_err(|e| format!("EP rank 0 bind: {e:?}"))?;
    gpu.download_f32(row)
        .map_err(|e| format!("EP rank 0 logits: {e:?}"))
}

/// The caller checks capacity and resets all ranks or rewinds them to `reused`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    m: &mut LoadedModel,
    out: &mut Stdout,
    id: &str,
    prompt: &[u32],
    reused: usize,
    eos: u32,
    budget: usize,
    sampling: qwen::EpSampling,
    primed: bool,
    qwen_options: Option<(usize, &[String], bool)>,
) {
    let route = if qwen_options.is_some() {
        GenerationRoute::QwenAr
    } else {
        GenerationRoute::MiniMaxEp
    };
    let mut semantic = qwen_options.map(|(_, stop, tools)| {
        let mut producer = QwenArSemanticProducer::new_with_tool_protocol(id, primed, tools);
        producer.stop = hipfire_runtime::stop_sequence::StopMatcher::new(stop);
        producer
    });
    let mut text = TokenTextStream::new();
    let mut fed = 0;
    let mut thinking = 0;
    let mut request = RequestRun::new_ep(prompt.len(), reused, budget, &sampling);
    let start = Instant::now();
    let mut decode = start;
    let exit = drive_steps(
        &mut request,
        m,
        |_| check_abort(id),
        |run, m| match run.next_work() {
            Work::Prefill { rows } => {
                let end = if semantic.is_some() {
                    qwen::qwen35_moe_ep_prefill_window(m, prompt, rows.start)?
                } else {
                    minimax_row(m.ep.as_mut().unwrap(), prompt[rows.start], rows.start)?;
                    rows.start + 1
                };
                if semantic.is_some() {
                    common::emit_prefill_progress(
                        out,
                        id,
                        Some(hipfire_engine::terminal::active_attempt_id()),
                        end,
                        prompt.len(),
                    );
                }
                if end < prompt.len() {
                    return run.apply_prefill(end, None, &[]);
                }
                if semantic.is_some() {
                    qwen::seal_ep_dn_states(m, end)?;
                } else if primed {
                    qwen::ep_emit_token(out, id, "<think>\n");
                }
                m.conversation_tokens.extend_from_slice(&prompt[reused..]);
                m.seq_pos = end;
                let row = logits(m.ep.as_mut().unwrap())?;
                decode = Instant::now();
                run.apply_prefill(end, Some(row), &m.conversation_tokens)
            }
            Work::Decode { token: Some(token) } => {
                let verdict = if let Some(producer) = &mut semantic {
                    qwen::qwen35_moe_ep_decode_forward(m, token, m.seq_pos)?;
                    m.seq_pos += 1;
                    m.conversation_tokens.push(token);
                    let generated = &m.conversation_tokens[prompt.len()..];
                    let bytes = m.tokenizer.as_ref().unwrap().decode_bytes(generated);
                    let stop = producer
                        .commit_and_classify(
                            out,
                            token,
                            || (generated.len() - 1, &bytes[fed.min(bytes.len())..]),
                            |pos, out| {
                                common::emit_committed_event(
                                    out,
                                    id,
                                    token,
                                    pos,
                                    decode.elapsed().as_millis() as u64,
                                )
                            },
                        )
                        .map_err(|e| format!("Qwen EP semantic classify: {e}"))?;
                    fed = bytes.len();
                    thinking = if producer.think_router.in_think() {
                        thinking + 1
                    } else {
                        0
                    };
                    if qwen_options.is_some_and(|(limit, _, _)| limit > 0 && thinking >= limit) {
                        return Err("think token budget exceeded (validation)".into());
                    }
                    if stop || token == eos {
                        Verdict::Stop
                    } else {
                        Verdict::Continue
                    }
                } else if token == eos {
                    Verdict::Eos
                } else {
                    minimax_row(m.ep.as_mut().unwrap(), token, m.seq_pos)?;
                    m.seq_pos += 1;
                    m.conversation_tokens.push(token);
                    common::emit_committed_event(
                        out,
                        id,
                        token,
                        run.generated(),
                        decode.elapsed().as_millis() as u64,
                    );
                    qwen::ep_emit_token(out, id, &text.push(m.tokenizer.as_ref().unwrap(), token));
                    Verdict::Continue
                };
                let next = if verdict == Verdict::Continue && run.remaining() > 1 {
                    Next::Logits(logits(m.ep.as_mut().unwrap())?)
                } else {
                    Next::Device
                };
                run.apply_decode(next, verdict, &[], &m.conversation_tokens);
                Ok(())
            }
            _ => unreachable!("EP AR uses host tokens only"),
        },
    );
    let fail = |out: &mut Stdout, m: &mut LoadedModel, error: &str| {
        let rollback = common::reset_mesh_request_state(m, None);
        common::emit_fail_closed_error(out, Some(id), error, "validation", false, &rollback);
    };
    let finish = match exit {
        Exit::Aborted => return qwen::ep_emit_abort(route, out, id, m, request.generated()),
        Exit::Failed(error) => return fail(out, m, &error),
        Exit::Finished(finish) => finish,
    };
    let (reason, calls) = if let Some(producer) = semantic {
        match producer.finish(out, request.generated() >= budget) {
            Ok((result, _)) => (result.finish_reason, result.wire_tool_calls),
            Err(e) => return fail(out, m, &format!("Qwen EP semantic finish: {e}")),
        }
    } else {
        qwen::ep_emit_token(out, id, &text.flush());
        (finish.reason(), Vec::new())
    };
    qwen::ep_emit_done(
        route,
        out,
        id,
        m,
        request.generated(),
        prompt.len(),
        (decode - start).as_secs_f64() * 1000.0,
        decode.elapsed().as_secs_f64() * 1000.0,
        reason,
        &calls,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen::EpServeTarget::*;

    #[test]
    fn ep_penalties_exclude_the_reused_prefix_but_include_the_last_decode() {
        let sampling = qwen::EpSampling {
            request_seed: 5,
            temp: 0.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            repeat_penalty: 1.0,
            repeat_window: 128,
            presence_penalty: 2.0,
            frequency_penalty: 0.0,
        };
        let mut run = RequestRun::new_ep(3, 1, 2, &sampling);
        run.apply_prefill(2, None, &[]).unwrap();
        let row = || vec![1.0, 0.5, 0.0];
        run.apply_prefill(3, Some(row()), &[0, 2, 2]).unwrap();
        assert!(matches!(run.next_work(), Work::Decode { token: Some(0) }));
        run.apply_decode(Next::Logits(row()), Verdict::Continue, &[], &[0, 2, 2, 0]);
        assert!(matches!(run.next_work(), Work::Decode { token: Some(1) }));
    }

    #[test]
    fn dense_tp_and_moe_share_the_route_but_not_the_ep_driver() {
        use GenerationRoute::*;
        assert!(!supported(Qwen35DenseTp, QwenAr, false, Some(true)));
        assert!(supported(Deepseek4, Deepseek4Ep, false, Some(true)));
        assert!(!supported(Deepseek4, Deepseek4Ar, false, Some(true)));
        for (target, route) in [(Qwen35Moe, QwenAr), (Minimax, MiniMaxEp)] {
            assert!(supported(target, route, false, Some(true)));
            assert!(!supported(target, route, true, Some(true)));
            assert!(!supported(target, route, false, None));
            assert!(!supported(target, route, false, Some(false)));
        }
    }
}
