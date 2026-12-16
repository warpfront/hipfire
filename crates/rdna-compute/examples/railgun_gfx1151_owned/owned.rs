//! I2 / tickets D2a + D2b: the owned candidate arm.
//!
//! The candidate is C -> B only: `Gpu::prepare_halo_pm_window` (which calls
//! the Halo lowerer `lower_halo_pm`) and `PreparedHaloPmWindow::replay_joined`.
//! No `PreparedMq6Program` inside the candidate (it appears only as the
//! known-good control of verdict change 8), no HIP fallback, no retry.
//! A `Quarantined` outcome persists its record and exits the process with
//! code 86 without running any destructor.

use super::*;
use railgun::kernel::KernelProgram;
use rdna_compute::mq6_railgun::{Mq6Invocation, Mq6TensorPart, PreparedMq6Program};
use rdna_compute::railgun_window::{
    HaloPmConsumerError, HaloPmLease, HaloPmOutcome, HaloPmProducers, HaloPmReceipt, HaloPmRecipe,
    PreparedHaloPmWindow,
};
use std::time::Instant;

/// The one owner generation this example ever leases (no reallocation).
const GEN: u64 = 1;

pub type FxRef = &'static Fx;

pub struct Ctx<'a> {
    pub facts: &'a Mq6Facts,
    pub corpus: &'a JitCorpus,
    pub qpath: PathBuf,
    pub seed: u64,
}

pub struct Owned {
    win: Option<PreparedHaloPmWindow>,
    gens: Vec<u64>,
    order: Vec<usize>,
    n: usize,
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn author_nodes(
    gpu: &Gpu,
    facts: &Mq6Facts,
    fx: &Fx,
    n: usize,
    order: &[usize],
) -> Result<KernelProgram> {
    let (tv, yv) = (fx.t.view(), fx.y.view());
    let mut ops = Vec::new();
    for &node in order {
        let (w, x, y, m) = match node {
            0 => (0, &fx.x, &tv, MT),
            1 => (1, &tv, &yv, MY),
            2 => (2, &fx.u, &tv, MT),
            3 => (3, &fx.v, &tv, MT),
            _ => return Err(format!("no node {node}")),
        };
        ops.push(Mq6Op::Single {
            part: Mq6Part {
                weight: span(gpu, &fx.w[w])?,
                output: span(gpu, y)?,
                m: m as u32,
            },
            x: span(gpu, x)?,
            k: K as u32,
            batch: n as u32,
        });
    }
    mq6::author(facts, &ops)
}

/// Author, certify-by-construction and prepare one owned program (no doorbell).
/// Returns the owner and its cold prepare evidence.
pub fn prepare(
    gpu: &mut Gpu,
    facts: &Mq6Facts,
    fx: &Fx,
    n: usize,
    order: &[usize],
) -> Result<(Owned, Value)> {
    let program = author_nodes(gpu, facts, fx, n, order)?;
    let leases: Vec<HaloPmLease> = program
        .resources
        .iter()
        .map(|b| HaloPmLease {
            allocation: *b,
            generation: GEN,
        })
        .collect();
    let gens = vec![GEN; leases.len()];
    let started = Instant::now();
    // SAFETY: every leased allocation is an ordinary same-device hipMalloc
    // owned by the leaked fixture (`Fx` is `'static`), live and unmoved to
    // process exit; no other stream/thread touches it during a replay; on a
    // quarantine the whole fixture is retained and the process exits.
    let win = unsafe { gpu.prepare_halo_pm_window(HaloPmRecipe { program, leases }) }
        .map_err(|e| format!("prepare_halo_pm_window(order {order:?}, B={n}): {e}"))?;
    let cold = started.elapsed();
    let r = win.receipt();
    let k = order.len();
    let evidence = json!({"order":order,"batch":n,"cold_prepare_ms":ms(cold),
        "device_key":r.device_key,"pci":r.pci,"ib_sha256":r.ib_sha256,"ib_bytes":r.ib_bytes,
        "dispatches":r.dispatches,"partial_flushes":r.partial_flushes,
        "system_acquires":r.system_acquires,"boundaries":r.boundaries,"symbols":r.symbols,
        "artifact_sha256":r.artifact_sha256,"kernarg_device_local":r.kernarg_device_local,
        "lower_timing":format!("{:?}", r.lower_timing)});
    check(
        r.dispatches == k && r.partial_flushes == k && r.system_acquires == k + 1,
        format!(
            "owned census for a {k}-node dependent chain must be {k} dispatches/{k} partial \
             flushes/{} system acquires, got {}/{}/{}",
            k + 1,
            r.dispatches,
            r.partial_flushes,
            r.system_acquires
        ),
    )?;
    Ok((
        Owned {
            win: Some(win),
            gens,
            order: order.to_vec(),
            n,
        },
        evidence,
    ))
}

/// One blocking invocation of `o`; the GPU consumers (when asked) and a
/// stream+device sync run inside the transaction's consumer phase.
pub fn replay(
    gpu: &mut Gpu,
    o: &mut Owned,
    fx: FxRef,
    with_consumers: bool,
    qpath: &Path,
) -> Result<HaloPmReceipt> {
    let n = o.n;
    let mut win = o.win.take().ok_or("prepared window already consumed")?;
    let mut consumer = |g: &mut Gpu| -> std::result::Result<(), HaloPmConsumerError> {
        if with_consumers {
            consume(g, fx, n).map_err(HaloPmConsumerError::HipSync)?;
        }
        stream_sync(g).map_err(HaloPmConsumerError::HipSync)
    };
    // SAFETY: see `prepare`; every producer (staging, poison fills, previous
    // consumers) is on the current designated stream and was drained.
    let outcome = unsafe {
        win.replay_joined(
            gpu,
            &o.gens,
            HaloPmProducers::OnCurrentStream,
            &mut consumer,
        )
    };
    match outcome {
        HaloPmOutcome::Completed(r) => {
            o.win = Some(win);
            Ok(r)
        }
        HaloPmOutcome::Quarantined(rec) => {
            eprintln!(
                "railgun_gfx1151_owned: QUARANTINED order {:?}: {rec:?}; exiting {} without destructors",
                o.order,
                rdna_compute::railgun_window::HALO_PM_QUARANTINE_EXIT
            );
            let bag: Box<dyn std::any::Any> = Box::new(fx);
            win.exit_quarantined(qpath, bag)
        }
        HaloPmOutcome::DeclinedUntouched { phase, reason } => {
            o.win = Some(win);
            Err(format!(
                "owned replay DeclinedUntouched at {phase:?}: {reason}"
            ))
        }
        HaloPmOutcome::FailedRetired { phase, reason } => {
            o.win = Some(win);
            Err(format!("owned replay FailedRetired at {phase:?}: {reason}"))
        }
    }
}

fn run_owned(
    gpu: &mut Gpu,
    fx: FxRef,
    o: &mut Owned,
    set: usize,
    poison: &Poison,
    with_consumers: bool,
    qpath: &Path,
) -> Result<(State, HaloPmReceipt)> {
    stage(gpu, fx, set, poison)?;
    let r = replay(gpu, o, fx, with_consumers, qpath)?;
    let st = read_state(gpu, fx)?;
    Ok((st, r))
}

fn fail(log: &mut Evidence, ctx: &str, m: Mismatch) -> String {
    let _ = log.emit(json!({"kind":"mismatch","context":ctx,"first_mismatch":m.json()}));
    format!("{ctx}: {m}")
}

/// `PreparedMq6Program` on the same four-node program: the known-good Halo
/// control (not candidate evidence).
fn mq6_control(
    gpu: &mut Gpu,
    fx: FxRef,
    cx: &Ctx,
    n: usize,
    full_ref: &State,
    pc: &Poison,
    log: &mut Evidence,
) -> Result<()> {
    let ops: Vec<Operands> = (0..4).map(|i| operands(fx, i, false)).collect();
    let invs: Vec<Mq6Invocation> = ops
        .iter()
        .map(|o| Mq6Invocation::Single {
            part: Mq6TensorPart {
                weight: &fx.w[o.w],
                output: &o.y,
                m: o.m as u32,
            },
            x: &o.x,
            k: K as u32,
            batch: n as u32,
        })
        .collect();
    // SAFETY: same contract as the candidate (leaked fixture, ordinary
    // hipMalloc, no concurrent access); a failed replay forgets the program.
    let mut prog = unsafe { PreparedMq6Program::prepare(gpu, cx.corpus, &invs) }
        .map_err(|e| format!("KNOWN-GOOD CONTROL prepare failed: {e}"))?;
    stage(gpu, fx, 0, pc)?;
    // SAFETY: as above; producers drained by `stage`.
    if let Err(e) = unsafe { prog.replay(gpu) } {
        std::mem::forget(prog);
        return Err(format!(
            "KNOWN-GOOD CONTROL (PreparedMq6Program) replay failed: {e}"
        ));
    }
    consume(gpu, fx, n)?;
    let st = read_state(gpu, fx)?;
    let words = compare(
        fx,
        "full",
        &Exp {
            st: full_ref,
            order: FULL,
        },
        &st,
        pc,
        n,
        0,
        true,
    )
    .map_err(|m| {
        fail(
            log,
            "KNOWN-GOOD CONTROL (PreparedMq6Program) != HIP anchor",
            m,
        )
    })?;
    log.emit(json!({"kind":"known_good_control","control":"PreparedMq6Program_same_four_nodes",
        "batch":n,"words_compared":words,"bitwise_equal_to_hip_anchor":true,
        "role":"platform control, NOT candidate evidence","report":prog.report()["ib_sha256"].clone()}))?;
    Ok(())
}

/// D2a for one batch size. Stops (Err) at the first mismatch.
#[allow(clippy::too_many_arguments)]
pub fn ladder(
    gpu: &mut Gpu,
    fx: FxRef,
    cx: &Ctx,
    n: usize,
    log: &mut Evidence,
    tally: &mut Tally,
    controls: &mut Vec<Value>,
    distinct: &mut Vec<Value>,
) -> Result<()> {
    let seed = cx.seed;
    let qp = cx.qpath.as_path();
    let pr = Poison::new(seed ^ 0xa11c_e001 ^ n as u64);
    let pe = Poison::new(seed ^ 0xe1e1_0001 ^ n as u64);
    let po = [
        Poison::new(seed ^ 0xd2a0_0001 ^ n as u64),
        Poison::new(seed ^ 0xd2a0_0002 ^ n as u64),
    ];
    let pc = Poison::new(seed ^ 0xc0c0_0003 ^ n as u64);

    // ---- independent incumbent HIP anchor, restored snapshot per phase.
    let mut refs: Vec<State> = Vec::new();
    for (name, order) in PHASES {
        let st = run(
            gpu,
            fx,
            &RunSpec {
                arm: Arm::Hip,
                order,
                n,
                set: 0,
                poison: &pr,
                consume: name == "full",
                wrong_x: false,
            },
        )?;
        let w = compare(
            fx,
            &format!("reference:{name}"),
            &Exp { st: &st, order },
            &st,
            &pr,
            n,
            0,
            name == "full",
        )
        .map_err(|m| format!("HIP reference self-check failed: {m}"))?;
        tally.add(w);
        refs.push(st);
    }
    let refs: [State; 4] = refs.try_into().map_err(|_| "four phases")?;
    let detail = distinctness(gpu, fx, &refs, &pr, n)?;
    log.emit(json!({"kind":"distinctness","batch":n,"poison_role":"reference","passed":true,"detail":detail}))?;
    distinct.push(detail);

    // ---- known-good control first, so a candidate failure can be classified.
    mq6_control(gpu, fx, cx, n, &refs[3], &pc, log)?;

    // ---- eager same-object arm (the expectation of the owned-vs-eager compare).
    let mut eager: Vec<State> = Vec::new();
    for (idx, (name, order)) in PHASES.iter().enumerate() {
        let consume_after = *name == "full";
        let st = run(
            gpu,
            fx,
            &RunSpec {
                arm: Arm::Pm,
                order,
                n,
                set: 0,
                poison: &pe,
                consume: consume_after,
                wrong_x: false,
            },
        )?;
        let w = compare(
            fx,
            name,
            &Exp {
                st: &refs[idx],
                order,
            },
            &st,
            &pe,
            n,
            0,
            consume_after,
        )
        .map_err(|m| fail(log, &format!("EAGER PM != HIP ANCHOR (B={n})"), m))?;
        tally.add(w);
        eager.push(st);
    }

    // ---- separately prepared owned programs, one per prefix.
    let mut wins: Vec<Owned> = Vec::new();
    for (_, order) in PHASES {
        let (o, ev) = prepare(gpu, cx.facts, fx, n, order)?;
        log.emit(json!({"kind":"owned_prepare","prefix":order,"evidence":ev}))?;
        wins.push(o);
    }
    // Round 0 forward, round 1 reversed, different poison per round: the same
    // retained IB/binding is replayed twice with no re-lowering.
    for (round, poison) in po.iter().enumerate() {
        let idxs: Vec<usize> = if round == 0 {
            (0..4).collect()
        } else {
            (0..4).rev().collect()
        };
        for idx in idxs {
            let (name, order) = PHASES[idx];
            let consume_after = name == "full";
            let (st, receipt) = run_owned(gpu, fx, &mut wins[idx], 0, poison, consume_after, qp)?;
            let ctx_hip = format!("OWNED != HIP ANCHOR (B={n}, round {round})");
            let w1 = compare(
                fx,
                name,
                &Exp {
                    st: &refs[idx],
                    order,
                },
                &st,
                poison,
                n,
                0,
                consume_after,
            )
            .map_err(|m| fail(log, &ctx_hip, m))?;
            let ctx_eager = format!("OWNED != EAGER SAME-OBJECT (B={n}, round {round})");
            let w2 = compare(
                fx,
                name,
                &Exp {
                    st: &eager[idx],
                    order,
                },
                &st,
                poison,
                n,
                0,
                consume_after,
            )
            .map_err(|m| fail(log, &ctx_eager, m))?;
            let mut extra = 0;
            if consume_after {
                extra = consumers_host(&st, n, name)
                    .map_err(|m| fail(log, "owned consumer host check", m))?;
            }
            tally.add(w1);
            tally.add(w2);
            tally.add(extra);
            log.emit(
                json!({"kind":"owned_exact","batch":n,"round":round,"phase":name,
                "nodes":order,"poison_seed":poison.seed,"replay":receipt.replay,
                "owned_vs_hip_anchor_words":w1,"owned_vs_eager_same_object_words":w2,
                "consumer_host_words":extra,"bitwise_equal":true,
                "split_ms":{"stream_join":ms(receipt.timing.stream_join),
                    "device_sync":ms(receipt.timing.device_sync),
                    "publish_wait":ms(receipt.timing.publish_wait),
                    "consumer":ms(receipt.timing.consumer)},
                "t_sha256":sha(&words_bytes(&st.t)),"y_sha256":sha(&words_bytes(&st.y))}),
            )?;
        }
    }

    // ---- change 8: power controls THROUGH the candidate.
    let exp_full = Exp {
        st: &refs[3],
        order: FULL,
    };
    let mutants: [(&[usize], ControlSpec); 3] = [
        (
            &[0usize, 1, 3, 2][..],
            ControlSpec {
                name: "owned_swap_nodes_2_3",
                why: "separately prepared certified owned program with nodes 2/3 swapped (final T = W2.U)",
                want_buffer: "T",
                want_node: "node 3",
                want_phase: "full",
            },
        ),
        (
            &[0usize, 1, 2][..],
            ControlSpec {
                name: "owned_omit_node_3",
                why: "separately prepared certified owned program without node 3 (final T = W2.U)",
                want_buffer: "T",
                want_node: "node 3",
                want_phase: "full",
            },
        ),
        (
            &[0usize, 2, 1, 3][..],
            ControlSpec {
                name: "owned_swap_nodes_1_2",
                why: "separately prepared certified owned program with nodes 1/2 swapped (Y = W1.T2)",
                want_buffer: "Y",
                want_node: "node 1",
                want_phase: "full",
            },
        ),
    ];
    for (order, spec) in mutants {
        let (mut o, ev) = prepare(gpu, cx.facts, fx, n, order)?;
        log.emit(json!({"kind":"owned_prepare","prefix":order,"mutant":spec.name,"evidence":ev}))?;
        let (st, _) = run_owned(gpu, fx, &mut o, 0, &pc, false, qp)?;
        expect_trip(
            log,
            controls,
            &spec,
            n,
            compare(fx, "full", &exp_full, &st, &pc, n, 0, false),
        )?;
    }

    // One real device-side word flip after the owned handback.
    let (tcol, telem) = (n - 1, 5usize);
    let tword = GUARD + tcol * MT + telem;
    let yword = if n < MAX_B {
        GUARD + n * MY
    } else {
        GUARD + MAX_B * MY + 3
    };
    for (name, buf, word, buffer, node) in [
        (
            "owned_device_word_flip_T",
            &fx.t.owner,
            tword,
            "T",
            "node 3",
        ),
        (
            "owned_device_word_flip_Y_guard_tail",
            &fx.y.owner,
            yword,
            "Y",
            "none (untouched guard/tail/unwritten region)",
        ),
    ] {
        let (st, _) = run_owned(gpu, fx, &mut wins[3], 0, &pc, false, qp)?;
        compare(fx, "full", &exp_full, &st, &pc, n, 0, false)
            .map_err(|m| fail(log, "owned device-flip baseline not exact", m))?;
        let flipped = bytes_words(&read_bytes(gpu, buf)?)[word] ^ 0x0040_0000;
        gpu.hip
            .memcpy_htod_offset(&buf.buf, word * 4, &flipped.to_le_bytes())
            .map_err(err)?;
        let broken = read_state(gpu, fx)?;
        expect_trip(
            log,
            controls,
            &ControlSpec {
                name,
                why: "one real device word flipped after the exact owned handback",
                want_buffer: buffer,
                want_node: node,
                want_phase: "full",
            },
            n,
            compare(fx, "full", &exp_full, &broken, &pc, n, 0, false),
        )?;
    }
    Ok(())
}

// ------------------------------------------------------------------- D2b

pub struct TimeCfg {
    pub arm: String,
    pub iters: usize,
    pub rounds: usize,
    pub warm: usize,
}

const TB: usize = 1; // timing batch (decode-like)

fn pct(sorted: &[f64], p: f64) -> f64 {
    let i = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[i]
}

fn stats(samples: &[f64]) -> Value {
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = s.iter().sum::<f64>() / s.len() as f64;
    json!({"samples":s.len(),"median_us":pct(&s,0.5),"p90_us":pct(&s,0.9),"mean_us":mean,
        "min_us":s[0],"max_us":s[s.len()-1]})
}

/// D2b: one arm in this fresh process. `owned` measures the retained-IB path
/// for 1..4-node dependent chains; `eager` measures serial eager launches of
/// the identical PM object for 0 (floor) ..4 nodes. Per iteration: stage X on
/// the stream, run the region, the GPU consumers, and a stream+device sync.
pub fn time(
    gpu: &mut Gpu,
    fx: FxRef,
    cx: &Ctx,
    cfg: &TimeCfg,
    log: &mut Evidence,
    out: &Path,
) -> Result<()> {
    let owned_arm = match cfg.arm.as_str() {
        "owned" => true,
        "eager" => false,
        other => return Err(format!("--arm must be owned|eager, got {other}")),
    };
    let ks: Vec<usize> = if owned_arm {
        vec![1, 2, 3, 4]
    } else {
        vec![0, 1, 2, 3, 4]
    };
    let poison = Poison::new(cx.seed ^ 0x71be_0001);
    stage(gpu, fx, 0, &poison)?;
    let xb = words_bytes(&fx.sets[0].x);
    let qp = cx.qpath.as_path();

    let mut wins: Vec<Option<Owned>> = ks.iter().map(|_| None).collect();
    let mut prepares = Vec::new();
    if owned_arm {
        for (i, &k) in ks.iter().enumerate() {
            let (o, ev) = prepare(gpu, cx.facts, fx, TB, &FULL[..k])?;
            prepares.push(ev);
            wins[i] = Some(o);
        }
        log.emit(json!({"kind":"owned_prepare_time","prepares":prepares}))?;
    }

    let eager_chain = |gpu: &mut Gpu, k: usize| -> Result<()> {
        for node in 0..k {
            launch_node(gpu, fx, Arm::Pm, node, TB, false)?;
        }
        consume(gpu, fx, TB)?;
        stream_sync(gpu)
    };

    // Correctness gate before any timing: the arm's result for every chain
    // length equals the eager same-object result, bitwise (consumers included).
    for (i, &k) in ks.iter().enumerate() {
        if k == 0 {
            continue;
        }
        stage(gpu, fx, 0, &poison)?;
        eager_chain(gpu, k)?;
        let want = read_state(gpu, fx)?;
        stage(gpu, fx, 0, &poison)?;
        let got = if owned_arm {
            let o = wins[i].as_mut().expect("prepared");
            replay(gpu, o, fx, true, qp)?;
            read_state(gpu, fx)?
        } else {
            eager_chain(gpu, k)?;
            read_state(gpu, fx)?
        };
        compare(
            fx,
            "time-validate",
            &Exp {
                st: &want,
                order: &FULL[..k],
            },
            &got,
            &poison,
            TB,
            0,
            true,
        )
        .map_err(|m| {
            fail(
                log,
                &format!("{} arm k={k} != eager same-object", cfg.arm),
                m,
            )
        })?;
    }
    log.emit(
        json!({"kind":"time_validate","arm":cfg.arm,"chain_lengths":ks,"bitwise_equal":true}),
    )?;

    let mut samples: Vec<Vec<f64>> = ks.iter().map(|_| Vec::new()).collect();
    let mut round_medians: Vec<Vec<f64>> = ks.iter().map(|_| Vec::new()).collect();
    // [stream_join, device_sync, publish_wait, consumer] per sample, ms.
    let mut splits: Vec<Vec<[f64; 4]>> = ks.iter().map(|_| Vec::new()).collect();

    let mut one = |gpu: &mut Gpu, i: usize, k: usize| -> Result<(f64, Option<HaloPmReceipt>)> {
        let t0 = Instant::now();
        {
            let stream = gpu.active_stream.as_ref().ok_or("no designated stream")?;
            gpu.hip
                .memcpy_htod_async(&fx.x.buf, &xb, stream)
                .map_err(err)?;
        }
        let r = if owned_arm {
            let o = wins[i].as_mut().expect("prepared");
            Some(replay(gpu, o, fx, true, qp)?)
        } else {
            eager_chain(gpu, k)?;
            None
        };
        Ok((t0.elapsed().as_secs_f64() * 1e6, r))
    };

    for (i, &k) in ks.iter().enumerate() {
        for _ in 0..cfg.warm {
            one(gpu, i, k)?;
        }
    }
    for round in 0..cfg.rounds {
        for step in 0..ks.len() {
            let i = (step + round) % ks.len();
            let k = ks[i];
            let mut this = Vec::with_capacity(cfg.iters);
            for _ in 0..cfg.iters {
                let (us, r) = one(gpu, i, k)?;
                this.push(us);
                if let Some(r) = r {
                    splits[i].push([
                        ms(r.timing.stream_join),
                        ms(r.timing.device_sync),
                        ms(r.timing.publish_wait),
                        ms(r.timing.consumer),
                    ]);
                }
            }
            let mut s = this.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            round_medians[i].push(pct(&s, 0.5));
            samples[i].extend(this);
        }
    }

    let mut per_k = Vec::new();
    for (i, &k) in ks.iter().enumerate() {
        let mut row = stats(&samples[i]);
        row["k"] = json!(k);
        row["round_medians_us"] = json!(round_medians[i]);
        if owned_arm {
            let med = |c: usize| {
                let mut v: Vec<f64> = splits[i].iter().map(|s| s[c] * 1e3).collect();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                pct(&v, 0.5)
            };
            row["split_median_us"] = json!({"stream_join":med(0),"device_sync":med(1),
                "publish_wait":med(2),"consumer":med(3)});
        }
        per_k.push(row);
    }
    let summary = json!({"status":"PASS","mode":"time","arm":cfg.arm,"pid":std::process::id(),
        "seed":cx.seed,"batch":TB,"iters_per_round":cfg.iters,"rounds":cfg.rounds,"warm":cfg.warm,
        "per_k":per_k,"kernarg_pool_env":std::env::var("HIPFIRE_PM4_KERNARG_POOL").ok(),
        "owned_prepares":prepares,
        "scope":"unprofiled wall per iteration: stage X (H2D) -> region -> GPU consumers -> stream+device sync; owned adds the HIP join (stream sync + device sync), publish, IB completion inside the region"});
    fs::write(
        out.join("summary.json"),
        serde_json::to_vec_pretty(&summary).map_err(err)?,
    )
    .map_err(err)?;
    log.emit(json!({"kind":"summary","status":"PASS","mode":"time","arm":cfg.arm}))?;
    Ok(())
}
