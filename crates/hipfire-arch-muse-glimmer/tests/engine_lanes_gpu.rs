// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Glimmer engine lanes on the runtime lane store (HIPF-1395 review killers).
//!
//! Each prompt is a random sequence followed by a repeat of its start, so the
//! next token is fixed by the context (induction) with a wide margin: a row
//! that reads another lane's KV predicts another token.
//!
//! - `shared_tiles_read_their_own_lanes`: sparse, permuted and identity
//!   shared tiles (`serve.batch_exact = off`) give the singleton's argmax for
//!   each row, and two mapped placements of the same rows are bitwise equal.
//! - `exact_lane_transfers_match_singleton`: under `batch_exact = greedy` each
//!   row runs the singleton decode on its lane; park, step and unpark (both
//!   `keep` limits) are bitwise equal to the resident singleton.

use hipfire_arch_muse_glimmer::bundle::MuseGlimmerBundle;
use hipfire_arch_muse_glimmer::config::GlimmerConfig;
use hipfire_arch_muse_glimmer::forward::{
    decode_step_device, glimmer_batched_logits_available, prefill_with_capture,
};
use hipfire_arch_muse_glimmer::glimmer::{GlimmerState, GlimmerWeights};
use hipfire_config::LaneRowExact;
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::kv_backend::KvBackend;
use hipfire_runtime::lane_store::LaneStateFamily;
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, MeshLanes};
use hipfire_runtime::multi_gpu::Gpus;
use rdna_compute::Gpu;
use std::path::PathBuf;

const FIXTURE: &str = "muse-glimmer-30b.mq4";
const MAX_SEQ: usize = 128;
const LANES: usize = 4;

fn fixture() -> Option<PathBuf> {
    let dir = std::env::var_os("HIPFIRE_DENSE_FIXTURE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".hipfire/models")))?;
    let path = dir.join(FIXTURE);
    path.exists().then_some(path)
}

/// `seq_len` pseudo-random tokens, then the first `repeat` of them again.
fn induction_prompt(seed: u32, seq_len: usize, repeat: usize) -> (Vec<u32>, u32, u32) {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(12345);
    let seq: Vec<u32> = (0..seq_len)
        .map(|_| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            1000 + (x >> 8) % 40_000
        })
        .collect();
    let mut prompt = seq.clone();
    prompt.extend_from_slice(&seq[..repeat]);
    // Next input token and the token induction predicts after it.
    (prompt, seq[repeat], seq[repeat + 1])
}

struct Rig {
    b: MuseGlimmerBundle,
    gpus: Gpus,
    batched: bool,
}

impl Rig {
    fn load(exact: &str) -> Option<Self> {
        let Some(path) = fixture() else {
            eprintln!("skip: {FIXTURE} not found");
            return None;
        };
        // Read once per process at the stage (LazyLock): run each test alone.
        std::env::set_var("HIPFIRE_QWEN4_LANE_ROW_EXACT", exact);
        let mut gpu = Gpu::init().expect("gpu");
        let hfq = HfqFile::open(&path).expect("open");
        let cfg = GlimmerConfig::from_hfq(&hfq).expect("cfg");
        let weights = GlimmerWeights::load(&hfq, &cfg, &mut gpu).expect("weights");
        let state =
            GlimmerState::new_with_max_seq_backend(&mut gpu, &cfg, MAX_SEQ, KvBackend::Legacy)
                .expect("state");
        let batched = glimmer_batched_logits_available(&cfg, &weights);
        let n_layers = cfg.n_layers;
        let mut b = MuseGlimmerBundle::new(cfg, weights, state, 0, None);
        b.stage_engine_lanes(&mut gpu, LANES, false)
            .expect("stage lanes");
        eprintln!("batched_logits={batched} exact={exact}");
        Some(Self {
            b,
            gpus: Gpus::single(gpu, n_layers),
            batched,
        })
    }

    fn prefill(&mut self, prompt: &[u32]) {
        self.b.reset_session_state();
        let mut hidden = Vec::new();
        let Rig { b, gpus, .. } = self;
        prefill_with_capture(
            &b.config,
            &b.weights,
            &mut b.state,
            &mut gpus.devices[0],
            prompt,
            0,
            &[],
            &mut hidden,
        )
        .expect("prefill");
        assert_eq!(self.b.state.n_tokens, prompt.len());
    }

    /// The resident singleton decode of `token` at `position`.
    fn decode(&mut self, token: u32, position: usize) -> Vec<f32> {
        let Rig { b, gpus, .. } = self;
        b.state.n_tokens = position;
        let gpu = &mut gpus.devices[0];
        decode_step_device(
            &b.config,
            &b.weights,
            &mut b.state,
            gpu,
            token,
            position as u32,
        )
        .expect("decode");
        gpu.download_f32(&b.state.logits).expect("logits")
    }

    /// Singleton prefill, then park as `tag`; returns the lane it took.
    fn park(&mut self, tag: u64, prompt: &[u32]) -> usize {
        self.prefill(prompt);
        MeshLanes::park(&mut self.b, &mut self.gpus, tag, prompt, &[], 0, 8).expect("park");
        LaneStateFamily::lane_store(&self.b)
            .unwrap()
            .lane_of(tag)
            .unwrap()
    }

    fn step(&mut self, rows: &[(u64, u32, LanePick)]) -> Vec<DecodeOut> {
        MeshLanes::step_lanes(&mut self.b, &mut self.gpus, rows).expect("step lanes")
    }

    fn free(&mut self, tags: &[u64]) {
        for &t in tags {
            MeshLanes::free_lane(&mut self.b, t);
        }
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn top1(out: &DecodeOut) -> u32 {
    match out {
        DecodeOut::Top1(t) => *t,
        DecodeOut::Logits(l) => argmax(l),
        DecodeOut::Device => panic!("lane rows return host outputs"),
    }
}

fn logits(out: &DecodeOut) -> Option<&[f32]> {
    match out {
        DecodeOut::Logits(l) => Some(l),
        _ => None,
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
    }
    ab / (aa.sqrt() * bb.sqrt())
}

#[test]
#[ignore = "needs a HIP GPU and the muse-glimmer-30b.mq4 fixture"]
fn shared_tiles_read_their_own_lanes() {
    let Some(mut rig) = Rig::load("off") else {
        return;
    };
    assert_eq!(
        LaneStateFamily::lane_store(&rig.b).unwrap().exact(),
        LaneRowExact::Off
    );
    let pick = if rig.batched {
        LanePick::GreedyLogits
    } else {
        LanePick::Top1
    };
    let (pa, ..) = induction_prompt(1, 22, 8);
    let (pb, xb, eb) = induction_prompt(2, 24, 8);
    let (pc, xc, ec) = induction_prompt(3, 28, 9);
    let (pf, ..) = induction_prompt(4, 25, 8);
    let (a, b, c, f) = (1u64, 2u64, 3u64, 9u64);

    rig.prefill(&pb);
    let ref_b = rig.decode(xb, pb.len());
    rig.prefill(&pc);
    let ref_c = rig.decode(xc, pc.len());
    let (tb, tc) = (argmax(&ref_b), argmax(&ref_c));
    eprintln!("singleton argmax B {tb} (induction {eb}), C {tc} (induction {ec})");
    assert_ne!(tb, tc, "the two contexts must predict different tokens");

    let rows = [(c, xc, pick), (b, xb, pick)];
    let mut failures = Vec::new();
    let mut runs = Vec::new();
    // (name, park order, tags freed before the step, expected tile lanes [C, B])
    let layouts: [(&str, &[(u64, &[u32])], &[u64], [usize; 2]); 4] = [
        (
            "sparse-permuted",
            &[(a, &pa), (b, &pb), (c, &pc)],
            &[a],
            [2, 1],
        ),
        ("sparse-gap", &[(c, &pc), (f, &pf), (b, &pb)], &[f], [0, 2]),
        ("identity", &[(c, &pc), (b, &pb)], &[], [0, 1]),
        ("permuted", &[(b, &pb), (c, &pc)], &[], [1, 0]),
    ];
    for (name, parks, freed, lanes) in layouts {
        let mut got = std::collections::HashMap::new();
        for &(tag, prompt) in parks {
            got.insert(tag, rig.park(tag, prompt));
        }
        assert_eq!([got[&c], got[&b]], lanes, "{name}: lane layout");
        rig.free(freed);
        let outs = rig.step(&rows);
        for (row, (out, (want, refl))) in outs.iter().zip([(tc, &ref_c), (tb, &ref_b)]).enumerate()
        {
            let t = top1(out);
            let sim = logits(out).map(|l| cos(l, refl));
            eprintln!("{name} row {row}: top1 {t} want {want} cos {sim:?}");
            if t != want {
                failures.push(format!("{name} row {row}: top1 {t} != singleton {want}"));
            }
        }
        runs.push(outs);
        let live: Vec<u64> = parks
            .iter()
            .map(|&(t, _)| t)
            .filter(|t| !freed.contains(t))
            .collect();
        rig.free(&live);
    }
    // The two mapped placements of the same rows run the same kernels.
    for row in 0..2 {
        if let (Some(x), Some(y)) = (logits(&runs[0][row]), logits(&runs[1][row])) {
            if bits(x) != bits(y) {
                failures.push(format!("row {row}: sparse-permuted != sparse-gap bitwise"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
#[ignore = "needs a HIP GPU and the muse-glimmer-30b.mq4 fixture"]
fn exact_lane_transfers_match_singleton() {
    let Some(mut rig) = Rig::load("greedy") else {
        return;
    };
    assert_eq!(
        LaneStateFamily::lane_store(&rig.b).unwrap().exact(),
        LaneRowExact::Greedy
    );
    let g = LanePick::GreedyLogits;
    let (pa, ..) = induction_prompt(1, 22, 8);
    let (pb, xb, _) = induction_prompt(2, 24, 8);
    let (pc, xc, _) = induction_prompt(3, 28, 9);
    let (a, b, c) = (1u64, 2u64, 3u64);
    let (lb, lc) = (pb.len(), pc.len());
    let (xb2, xb3) = (xb + 7, xb + 11);

    rig.prefill(&pb);
    let rb1 = rig.decode(xb, lb);
    let rb2 = rig.decode(xb2, lb + 1);
    let rb3 = rig.decode(xb3, lb + 2);
    rig.prefill(&pc);
    let rc1 = rig.decode(xc, lc);
    // C continued from its first lc - 2 rows.
    let rc_cut = rig.decode(pc[lc - 2], lc - 2);

    assert_eq!(rig.park(a, &pa), 0);
    assert_eq!(rig.park(b, &pb), 1);
    assert_eq!(rig.park(c, &pc), 2);
    rig.free(&[a]);
    let outs = rig.step(&[(b, xb, g), (c, xc, g)]);
    let mut failures = Vec::new();
    let mut same = |what: &str, out: &[f32], want: &[f32]| {
        let ok = bits(out) == bits(want);
        eprintln!("{what}: bitwise {ok} cos {}", cos(out, want));
        if !ok {
            failures.push(what.to_string());
        }
    };
    same("step B@1", logits(&outs[0]).unwrap(), &rb1);
    same("step C@2", logits(&outs[1]).unwrap(), &rc1);
    let outs = rig.step(&[(b, xb2, g)]);
    same("step B@1 #2", logits(&outs[0]).unwrap(), &rb2);

    // B's lane holds lb + 2 rows; the record carries one token more.
    let mut tokens = pb.clone();
    tokens.extend_from_slice(&[xb, xb2, xb3]);
    MeshLanes::unpark(&mut rig.b, &mut rig.gpus, b, &tokens, None).expect("unpark B");
    assert_eq!(rig.b.state.n_tokens, lb + 2, "unpark keeps the lane's rows");
    let cont = rig.decode(xb3, lb + 2);
    same("resident after unpark B", &cont, &rb3);

    // A record shorter than C's lane keeps only its tokens.
    MeshLanes::unpark(&mut rig.b, &mut rig.gpus, c, &pc[..lc - 2], None).expect("unpark C");
    assert_eq!(
        rig.b.state.n_tokens,
        lc - 2,
        "unpark keeps the record's rows"
    );
    let cont = rig.decode(pc[lc - 2], lc - 2);
    same("resident after unpark C (cut)", &cont, &rc_cut);
    assert_eq!(MeshLanes::free_lanes(&rig.b), LANES);
    assert!(failures.is_empty(), "{failures:#?}");
}
