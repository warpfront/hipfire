// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Hardware oracle and window-cost bench of the Inkling DFlash 2 device
//! producer (spec2 slice S3b): `dflash2_body::InklingDflash2Producer` against
//! the independent CPU reference `s3a/ref/dflash2_ref.py`, on recorded
//! artifact-C taps.
//!
//! ```text
//! INKLING_DSPARK_TRUNK=.../inkling2-mini-xts-c.hfq S3B_DRAFT=.../inco-dflash2-f32.hfq \
//! S3B_MANIFEST=.../manifest.json S3B_TOLERANCES=.../TOLERANCES.registered.json \
//! S3B_FIXTURES=<dir from gen_oracle.py> S3B_TAPS=<tap dump dir> S3B_OUT=receipt.json \
//!   cargo test --release -p hipfire-arch-inkling2 --test dflash2_hw -- --ignored --nocapture dflash2_oracle
//! ```
//!
//! * `dflash2_oracle`: per case, Tier B (tower from taps + seed, every stage),
//!   Tier A (head + top-16 + selector from the reference's hidden rows), and
//!   the negative controls (padded vocabulary, double softcap, misaligned
//!   context, block off the committed position). Tolerances come from the
//!   registered JSON; the receipt JSON keeps every per-stage result and is
//!   written before any assertion.
//! * `dflash2_window_cost`: device milliseconds per window (committed ingest +
//!   noise block + tower + unary head + top-16 + selector) at fixed `P`.

use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::dflash2_body::{
    Control, Dflash2Options, Dflash2Phases, Dflash2Stages, Draw, InklingDflash2Manifest,
    InklingDflash2Producer, N_LAYER, TOP_K,
};
use hipfire_arch_inkling2::dspark_body::{BLOCK, HIDDEN, K_MAX, TAP_ROW};
use hipfire_arch_inkling2::dspark_weights::{InklingDsparkSource, InklingDsparkTargetIdentity};
use hipfire_arch_inkling2::gpu::{upload as upload_trunk, Inkling2GpuWeights, Inkling2KvCodec};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_runtime::dflash::ProposalBlock;
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::{Gpu, GpuTensor};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const KV: usize = 8 * 128;

fn env(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

fn env_or(name: &str, d: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| d.to_string())
}

fn env_usize(name: &str, d: usize) -> usize {
    std::env::var(name)
        .ok()
        .map(|v| v.parse().expect(name))
        .unwrap_or(d)
}

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_i32(p: &Path) -> Vec<i32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

/// Rows `[from, from + rows)` of a `[*, 4, 2304]` F32 tap dump.
fn read_tap_rows(path: &Path, from: usize, rows: usize) -> Vec<f32> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f =
        std::fs::File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    f.seek(SeekFrom::Start((from * TAP_ROW * 4) as u64))
        .expect("seek");
    let mut buf = vec![0u8; rows * TAP_ROW * 4];
    f.read_exact(&mut buf)
        .unwrap_or_else(|e| panic!("{}: rows {from}..{} : {e}", path.display(), from + rows));
    buf.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// The paired trunk on the device with its identity.
struct Trunk {
    gw: Inkling2GpuWeights,
    identity: InklingDsparkTargetIdentity,
    _weights: Inkling2Weights,
    path: PathBuf,
}

fn load_trunk(gpu: &mut Gpu, max_seq: usize, codec: Inkling2KvCodec) -> Trunk {
    let path = env("INKLING_DSPARK_TRUNK");
    let hfq = HfqFile::open(&path).expect("trunk");
    let identity = InklingDsparkTargetIdentity::from_trunk(&hfq, InklingDsparkSource::mini())
        .expect("trunk identity");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("trunk weights");
    let (gw, _gs) = upload_trunk(&weights, &cfg, gpu, max_seq, codec).expect("trunk upload");
    Trunk {
        gw,
        identity,
        _weights: weights,
        path,
    }
}

fn bind(
    gpu: &mut Gpu,
    trunk: &Trunk,
    manifest: &InklingDflash2Manifest,
    draft: &HfqFile,
    capacity: usize,
    window: Option<usize>,
) -> InklingDflash2Producer {
    // SAFETY: the producer is freed before `trunk` in every test below.
    unsafe {
        InklingDflash2Producer::bind(
            gpu,
            manifest,
            draft,
            &trunk.identity,
            &trunk.gw,
            Dflash2Options {
                position_capacity: capacity,
                window,
            },
        )
    }
    .expect("bind producer")
}

// ───────────────────────────── comparison helpers ─────────────────────────────

#[derive(Clone, Copy)]
struct Tol {
    rtol: f64,
    atol: f64,
}

#[derive(Debug, Clone, Default)]
struct Stat {
    n: usize,
    bad: usize,
    max_abs: f64,
    /// max over elements of |d - r| / (atol + rtol |r|); <= 1 passes.
    max_excess: f64,
}

impl Stat {
    fn pass(&self) -> bool {
        self.bad == 0 && self.n > 0
    }

    fn to_json(&self, tol: Option<Tol>) -> Value {
        json!({"pass": self.pass(), "n": self.n, "bad": self.bad, "max_abs": self.max_abs,
               "max_excess": self.max_excess,
               "rtol": tol.map(|t| t.rtol), "atol": tol.map(|t| t.atol)})
    }
}

fn close(dev: &[f32], refv: &[f32], t: Tol) -> Stat {
    let mut s = Stat::default();
    if dev.len() != refv.len() {
        s.n = dev.len().max(refv.len());
        s.bad = s.n;
        return s;
    }
    for (&d, &r) in dev.iter().zip(refv) {
        s.n += 1;
        let diff = (d as f64 - r as f64).abs();
        let lim = t.atol + t.rtol * (r as f64).abs();
        let ex = if diff.is_nan() {
            f64::INFINITY
        } else {
            diff / lim
        };
        if !(ex <= 1.0) {
            s.bad += 1;
        }
        if diff.is_finite() {
            s.max_abs = s.max_abs.max(diff);
        }
        if ex > s.max_excess || ex.is_infinite() {
            s.max_excess = ex;
        }
    }
    s
}

struct Tols {
    noise: Tol,
    ctx_kv: Tol,
    hidden: Tol,
    proj: Tol,
    unary: Tol,
    corrected: Tol,
    q: Tol,
    /// Adjacent top-16 entries may swap only when their reference unaries
    /// differ by less than this (`exact.top16_swap_unary_delta`; v1 files
    /// predate the key and registered 1e-4).
    swap_delta: f64,
}

fn tols(doc: &Value, kind: &str) -> Tols {
    let t = |k: &str| {
        let e = &doc["float"][kind][k];
        Tol {
            rtol: e["rtol"]
                .as_f64()
                .unwrap_or_else(|| panic!("tolerance {kind}.{k}.rtol")),
            atol: e["atol"]
                .as_f64()
                .unwrap_or_else(|| panic!("tolerance {kind}.{k}.atol")),
        }
    };
    Tols {
        noise: t("noise_embedding"),
        ctx_kv: t("ctx_kv"),
        hidden: t("hidden"),
        proj: t("projection"),
        unary: t("unary"),
        corrected: t("corrected"),
        q: t("q"),
        swap_delta: doc["exact"]["top16_swap_unary_delta"]
            .as_f64()
            .unwrap_or(1e-4),
    }
}

/// Everything the reference wrote for one case.
struct RefCase {
    info: Value,
    noise: Vec<f32>,
    ctx_k: Vec<Vec<f32>>,
    ctx_v: Vec<Vec<f32>>,
    hidden: Vec<f32>,
    proj: Vec<f32>,
    cand: Vec<i32>,
    unary: Vec<f32>,
    g_corr: Vec<f32>,
    g_path: Vec<i32>,
    s_corr: Vec<f32>,
    s_q: Vec<f32>,
    s_path: Vec<i32>,
    lo: usize,
    s: usize,
    window: usize,
    seed: u32,
    uniforms: Vec<f32>,
}

fn load_ref(dir: &Path, name: &str) -> RefCase {
    let d = dir.join(name);
    let info: Value =
        serde_json::from_str(&std::fs::read_to_string(d.join("case.json")).expect("case.json"))
            .expect("case.json");
    let s = info["ctx_rows"].as_u64().unwrap() as usize;
    let lo = info["live_rows"][0].as_u64().unwrap() as usize;
    RefCase {
        noise: read_f32(&d.join("noise_embedding.f32")),
        ctx_k: (0..N_LAYER)
            .map(|l| read_f32(&d.join(format!("ctx_k_l{l}.f32"))))
            .collect(),
        ctx_v: (0..N_LAYER)
            .map(|l| read_f32(&d.join(format!("ctx_v_l{l}.f32"))))
            .collect(),
        hidden: read_f32(&d.join("hidden.f32")),
        proj: read_f32(&d.join("proj.f32")),
        cand: read_i32(&d.join("cand_ids.i32")),
        unary: read_f32(&d.join("unary.f32")),
        g_corr: read_f32(&d.join("greedy_corrected.f32")),
        g_path: read_i32(&d.join("greedy_path.i32")),
        s_corr: read_f32(&d.join("sampled_corrected.f32")),
        s_q: read_f32(&d.join("sampled_q.f32")),
        s_path: read_i32(&d.join("sampled_path.i32")),
        window: info["window"].as_u64().unwrap() as usize,
        seed: info["seed"].as_u64().unwrap() as u32,
        uniforms: info["uniforms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect(),
        info,
        lo,
        s,
    }
}

/// Device top-16 against the reference's: id sets per row (the gate), the
/// order after the registered tie rule, and the unaries at the ids.
fn cand_checks(
    rc: &RefCase,
    dev_ids: &[u32],
    dev_un: &[f32],
    tol: Tol,
    swap_delta: f64,
) -> (Value, Stat, bool) {
    let mut sets_ok = true;
    let mut order_ok = true;
    let mut order_swaps = 0usize;
    let mut dev_at_ref = Vec::new();
    let mut ref_un = Vec::new();
    for r in 0..K_MAX {
        let rid: Vec<u32> = rc.cand[r * TOP_K..(r + 1) * TOP_K]
            .iter()
            .map(|&x| x as u32)
            .collect();
        let did = &dev_ids[r * TOP_K..(r + 1) * TOP_K];
        let mut a = rid.clone();
        let mut b = did.to_vec();
        a.sort_unstable();
        b.sort_unstable();
        if a != b {
            sets_ok = false;
        }
        for (i, &d) in did.iter().enumerate() {
            if d != rid[i] {
                // Allowed only between near-equal reference unaries.
                let ru = rc.unary[r * TOP_K + i] as f64;
                let other = rid.iter().position(|&x| x == d);
                match other {
                    Some(j) if (ru - rc.unary[r * TOP_K + j] as f64).abs() < swap_delta => {
                        order_swaps += 1
                    }
                    _ => order_ok = false,
                }
            }
        }
        for (j, &id) in rid.iter().enumerate() {
            if let Some(p) = did.iter().position(|&x| x == id) {
                dev_at_ref.push(dev_un[r * TOP_K + p]);
                ref_un.push(rc.unary[r * TOP_K + j]);
            }
        }
    }
    let st = close(&dev_at_ref, &ref_un, tol);
    (
        json!({"set_equal": sets_ok, "order_ok": order_ok, "tie_swaps": order_swaps}),
        st,
        sets_ok && order_ok,
    )
}

fn softmax(v: &[f32]) -> Vec<f32> {
    let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = v.iter().map(|&x| (x - m).exp()).collect();
    let z: f32 = e.iter().sum();
    e.into_iter().map(|x| x / z).collect()
}

/// Scores of the device walk reordered into the reference candidate order
/// (by id), so rows compare element for element.
fn scores_in_ref_order(rc: &RefCase, dev_ids: &[u32], scores: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    for r in 0..K_MAX {
        for j in 0..TOP_K {
            let id = rc.cand[r * TOP_K + j] as u32;
            out.push(
                dev_ids[r * TOP_K..(r + 1) * TOP_K]
                    .iter()
                    .position(|&x| x == id)
                    .map(|p| scores[r * TOP_K + p])
                    .unwrap_or(f32::NAN),
            );
        }
    }
    out
}

fn q_in_ref_order(rc: &RefCase, block: &ProposalBlock) -> Vec<f32> {
    let mut out = Vec::new();
    for r in 0..K_MAX {
        for j in 0..TOP_K {
            out.push(block.q[r].prob(rc.cand[r * TOP_K + j] as u32));
        }
    }
    out
}

fn tokens_i32(b: &ProposalBlock) -> Vec<i32> {
    b.tokens.iter().map(|&t| t as i32).collect()
}

/// Ring contents against the reference's live rows, every layer.
fn ctx_checks(rc: &RefCase, st: &Dflash2Stages, window: usize, t: Tol) -> Stat {
    let mut agg = Stat::default();
    for l in 0..N_LAYER {
        for (dev, rf) in [(&st.ctx_k[l], &rc.ctx_k[l]), (&st.ctx_v[l], &rc.ctx_v[l])] {
            let mut d = Vec::with_capacity(rf.len());
            for r in rc.lo..rc.s {
                let slot = r % window;
                d.extend_from_slice(&dev[slot * KV..(slot + 1) * KV]);
            }
            let s = close(&d, rf, t);
            agg.n += s.n;
            agg.bad += s.bad;
            agg.max_abs = agg.max_abs.max(s.max_abs);
            agg.max_excess = agg.max_excess.max(s.max_excess);
        }
    }
    agg
}

/// Upload `rows` F32 tap rows into one tensor.
fn upload_rows(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    gpu.upload_f32(v, &[v.len()]).expect("upload taps")
}

/// Ingest `rows` tap rows of `tensor` (row 0 = position `at0`) in `chunks`.
fn ingest_chunks(
    gpu: &mut Gpu,
    prod: &mut InklingDflash2Producer,
    tensor: &GpuTensor,
    chunks: &[usize],
) {
    let mut at = 0usize;
    for &c in chunks {
        let view = tensor.sub_offset(at * TAP_ROW, c * TAP_ROW);
        prod.ingest_committed(gpu, &view, at, c)
            .expect("ingest chunk");
        at += c;
    }
}

struct Gate {
    name: String,
    pass: bool,
}

#[derive(Default)]
struct Report {
    gates: Vec<Gate>,
    cases: Vec<Value>,
    controls: Vec<Value>,
}

impl Report {
    fn gate(&mut self, name: String, pass: bool) {
        self.gates.push(Gate { name, pass });
    }
}

/// All Tier-B checks of one traced greedy and one traced sampled window.
#[allow(clippy::too_many_arguments)]
fn tier_b(
    rep: &mut Report,
    case: &str,
    rc: &RefCase,
    tl: &Tols,
    g_stages: &Dflash2Stages,
    g_block: &ProposalBlock,
    s_stages: &Dflash2Stages,
    s_block: &ProposalBlock,
) -> Value {
    let noise = close(&g_stages.noise_embedding, &rc.noise, tl.noise);
    let bit_equal = g_stages
        .noise_embedding
        .iter()
        .zip(&rc.noise)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count() as f64
        / rc.noise.len() as f64;
    let ctx = ctx_checks(rc, g_stages, rc.window, tl.ctx_kv);
    let hidden = close(&g_stages.hidden, &rc.hidden, tl.hidden);
    let proj = close(&g_stages.selector.projection, &rc.proj, tl.proj);
    let (cand_json, unary, cand_ok) = cand_checks(
        rc,
        &g_stages.selector.ids,
        &g_stages.selector.unaries,
        tl.unary,
        tl.swap_delta,
    );
    let g_path_ok = tokens_i32(g_block) == rc.g_path;
    let s_path_ok = tokens_i32(s_block) == rc.s_path;
    // Scores/q only mean something element for element along the reference's chain.
    let g_corr = scores_in_ref_order(rc, &g_stages.selector.ids, &g_stages.selector.scores);
    let corrected = if g_path_ok {
        close(&g_corr, &rc.g_corr, tl.corrected)
    } else {
        Stat {
            n: 1,
            bad: 1,
            ..Default::default()
        }
    };
    let s_corr = scores_in_ref_order(rc, &s_stages.selector.ids, &s_stages.selector.scores);
    let s_corrected = if s_path_ok {
        close(&s_corr, &rc.s_corr, tl.corrected)
    } else {
        Stat {
            n: 1,
            bad: 1,
            ..Default::default()
        }
    };
    let q = if s_path_ok {
        close(&q_in_ref_order(rc, s_block), &rc.s_q, tl.q)
    } else {
        Stat {
            n: 1,
            bad: 1,
            ..Default::default()
        }
    };
    // q derived from the greedy walk's own capped scores (T = 1) vs the reference's greedy q.
    let g_q_dev: Vec<f32> = (0..K_MAX)
        .flat_map(|r| softmax(&g_corr[r * TOP_K..(r + 1) * TOP_K]))
        .collect();
    let g_q_ref = {
        // greedy_q is not loaded in RefCase; recompute from the reference's capped scores.
        (0..K_MAX)
            .flat_map(|r| softmax(&rc.g_corr[r * TOP_K..(r + 1) * TOP_K]))
            .collect::<Vec<f32>>()
    };
    let g_q = if g_path_ok {
        close(&g_q_dev, &g_q_ref, tl.q)
    } else {
        Stat {
            n: 1,
            bad: 1,
            ..Default::default()
        }
    };
    let ids_ok = g_block.tokens.iter().all(|&t| (t as usize) < 200_058);
    let checks: Vec<(&str, bool)> = vec![
        ("noise_embedding", noise.pass() && bit_equal >= 0.999),
        ("ctx_kv", ctx.pass()),
        ("hidden", hidden.pass()),
        ("projection", proj.pass()),
        ("unary", unary.pass()),
        ("top16_ids", cand_ok),
        ("greedy_path", g_path_ok),
        ("sampled_path", s_path_ok),
        ("corrected_greedy", corrected.pass()),
        ("corrected_sampled", s_corrected.pass()),
        ("q_sampled", q.pass()),
        ("q_greedy_derived", g_q.pass()),
        ("ids_in_valid_vocab", ids_ok),
    ];
    for (n, p) in &checks {
        rep.gate(format!("{case}/B/{n}"), *p);
    }
    json!({
        "noise_embedding": noise.to_json(Some(tl.noise)), "noise_bit_identical_fraction": bit_equal,
        "ctx_kv": ctx.to_json(Some(tl.ctx_kv)), "hidden": hidden.to_json(Some(tl.hidden)),
        "projection": proj.to_json(Some(tl.proj)), "unary": unary.to_json(Some(tl.unary)),
        "top16": cand_json, "greedy_path": {"pass": g_path_ok, "device": g_block.tokens, "ref": rc.g_path},
        "sampled_path": {"pass": s_path_ok, "device": s_block.tokens, "ref": rc.s_path},
        "corrected_greedy": corrected.to_json(Some(tl.corrected)),
        "corrected_sampled": s_corrected.to_json(Some(tl.corrected)),
        "q_sampled": q.to_json(Some(tl.q)), "q_greedy_derived": g_q.to_json(Some(tl.q)),
        "rank16_unary_margin": rc.info["rank16_unary_margin"], "greedy_top2_capped_gap": rc.info["greedy_top2_capped_gap"],
    })
}

/// Tier A: head + selector from the reference's hidden rows 1..7.
fn tier_a(
    rep: &mut Report,
    case: &str,
    gpu: &mut Gpu,
    prod: &mut InklingDflash2Producer,
    rc: &RefCase,
    tl: &Tols,
) -> Value {
    let hid = &rc.hidden[HIDDEN..];
    let mut gst = Dflash2Stages::default();
    let gb = prod
        .propose_from_hidden(gpu, rc.seed, hid, Draw::Greedy, Control::None, &mut gst)
        .expect("tier A greedy");
    let mut sst = Dflash2Stages::default();
    let sb = prod
        .propose_from_hidden(
            gpu,
            rc.seed,
            hid,
            Draw::Sampled {
                temperature: 1.0,
                uniforms: &rc.uniforms,
            },
            Control::None,
            &mut sst,
        )
        .expect("tier A sampled");
    let (cand_json, unary, cand_ok) = cand_checks(
        rc,
        &gst.selector.ids,
        &gst.selector.unaries,
        tl.unary,
        tl.swap_delta,
    );
    let proj = close(&gst.selector.projection, &rc.proj, tl.proj);
    let g_path_ok = tokens_i32(&gb) == rc.g_path;
    let s_path_ok = tokens_i32(&sb) == rc.s_path;
    let g_corr = scores_in_ref_order(rc, &gst.selector.ids, &gst.selector.scores);
    let corrected = close(&g_corr, &rc.g_corr, tl.corrected);
    let s_corr = scores_in_ref_order(rc, &sst.selector.ids, &sst.selector.scores);
    let s_corrected = close(&s_corr, &rc.s_corr, tl.corrected);
    let q = close(&q_in_ref_order(rc, &sb), &rc.s_q, tl.q);
    for (n, p) in [
        ("projection", proj.pass()),
        ("unary", unary.pass()),
        ("top16_ids", cand_ok),
        ("greedy_path", g_path_ok),
        ("sampled_path", s_path_ok),
        ("corrected_greedy", corrected.pass() || !g_path_ok),
        ("corrected_sampled", s_corrected.pass() || !s_path_ok),
        ("q_sampled", q.pass() || !s_path_ok),
    ] {
        rep.gate(format!("{case}/A/{n}"), p);
    }
    json!({
        "projection": proj.to_json(Some(tl.proj)), "unary": unary.to_json(Some(tl.unary)), "top16": cand_json,
        "greedy_path": {"pass": g_path_ok, "device": gb.tokens, "ref": rc.g_path},
        "sampled_path": {"pass": s_path_ok, "device": sb.tokens, "ref": rc.s_path},
        "corrected_greedy": corrected.to_json(Some(tl.corrected)),
        "corrected_sampled": s_corrected.to_json(Some(tl.corrected)),
        "q_sampled": q.to_json(Some(tl.q)),
    })
}

/// A control "fails the oracle" when at least one of the named stages miscompares.
fn control_json(
    name: &str,
    case: &str,
    rc: &RefCase,
    tl: &Tols,
    st: &Dflash2Stages,
    block: &ProposalBlock,
    window: usize,
    rep: &mut Report,
    expect: &[&str],
) -> Value {
    let hidden = close(&st.hidden, &rc.hidden, tl.hidden);
    let ctx = if st.ctx_k.is_empty() {
        Stat {
            n: 1,
            bad: 0,
            ..Default::default()
        }
    } else {
        ctx_checks(rc, st, window, tl.ctx_kv)
    };
    let (cand_json, _unary, cand_ok) = cand_checks(
        rc,
        &st.selector.ids,
        &st.selector.unaries,
        tl.unary,
        tl.swap_delta,
    );
    let path_ok = tokens_i32(block) == rc.g_path;
    let corr = {
        let c = scores_in_ref_order(rc, &st.selector.ids, &st.selector.scores);
        if path_ok {
            close(&c, &rc.g_corr, tl.corrected)
        } else {
            Stat {
                n: 1,
                bad: 1,
                ..Default::default()
            }
        }
    };
    let g_q_dev: Vec<f32> = (0..K_MAX)
        .flat_map(|r| softmax(&st.selector.scores[r * TOP_K..(r + 1) * TOP_K]))
        .collect();
    let q = close(
        &scores_in_ref_order(rc, &st.selector.ids, &g_q_dev),
        &(0..K_MAX)
            .flat_map(|r| softmax(&rc.g_corr[r * TOP_K..(r + 1) * TOP_K]))
            .collect::<Vec<f32>>(),
        tl.q,
    );
    let stage_pass = |n: &str| match n {
        "ctx_kv" => ctx.pass(),
        "hidden" => hidden.pass(),
        "top16_ids" => cand_ok,
        "greedy_path" => path_ok,
        "corrected" => corr.pass(),
        "q" => q.pass(),
        other => panic!("unknown stage {other}"),
    };
    let failed: Vec<&str> = expect.iter().copied().filter(|n| !stage_pass(n)).collect();
    let fails = !failed.is_empty();
    rep.gate(format!("{case}/control/{name}/fails_oracle"), fails);
    json!({
        "control": name, "case": case, "fails_oracle": fails, "expected_to_fail": expect, "failed_stages": failed,
        "stages": {"ctx_kv": ctx.pass(), "hidden": hidden.pass(), "top16_ids": cand_ok, "greedy_path": path_ok,
                   "corrected": corr.pass(), "q": q.pass()},
        "top16": cand_json, "device_path": block.tokens, "ref_path": rc.g_path,
        "max_excess": {"ctx_kv": ctx.max_excess, "hidden": hidden.max_excess, "corrected": corr.max_excess, "q": q.max_excess},
    })
}

fn sel(case: &str) -> bool {
    match std::env::var("S3B_CASES") {
        Ok(v) if !v.is_empty() => v.split(',').any(|c| c == case),
        _ => true,
    }
}

#[test]
#[ignore = "needs the artifact-C trunk, the converted draft HFQ, the S3b fixtures, the tap dump and a GPU"]
fn dflash2_oracle() {
    let manifest_path = std::env::var("S3B_MANIFEST")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/dflash2_identity_manifest.json")
        });
    let manifest = InklingDflash2Manifest::load(&manifest_path).expect("manifest");
    let tol_doc: Value =
        serde_json::from_str(&std::fs::read_to_string(env("S3B_TOLERANCES")).expect("tolerances"))
            .expect("tolerances");
    let draft_kind = env_or("S3B_DRAFT_KIND", "f16"); // f32 | f16
    let tl = tols(&tol_doc, &format!("{draft_kind}_draft_weights"));
    let fixtures = env("S3B_FIXTURES");
    let taps_dir = env("S3B_TAPS");
    let out = env("S3B_OUT");
    let draft = HfqFile::open(&env("S3B_DRAFT")).expect("draft hfq");
    let cases: Vec<String> = tol_doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .filter(|c| sel(c))
        .collect();
    let control_cases: Vec<String> = env_or(
        "S3B_CONTROL_CASES",
        "first_seed_prefill,swa_wrap_first_block",
    )
    .split(',')
    .map(str::to_string)
    .collect();

    let mut gpu = Gpu::init().expect("gpu init");
    let gpu = &mut gpu;
    let arch = gpu.arch.clone();
    let capacity = env_usize("S3B_MAX_SEQ", 4096);
    let trunk = load_trunk(gpu, capacity, Inkling2KvCodec::F16);
    let mut rep = Report::default();

    for case in &cases {
        let rc = load_ref(&fixtures, case);
        let chunks: Vec<usize> = rc.info["chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let window = if rc.window == 2048 {
            None
        } else {
            Some(rc.window)
        };
        let taps_path = taps_dir.join(rc.info["taps_file"].as_str().unwrap());
        let host = read_tap_rows(&taps_path, 0, rc.s + 1);
        let taps = upload_rows(gpu, &host[..rc.s * TAP_ROW]);
        let mut prod = bind(gpu, &trunk, &manifest, &draft, capacity, window);
        assert_eq!(prod.window(), rc.window);
        ingest_chunks(gpu, &mut prod, &taps, &chunks);
        assert_eq!(prod.committed_len(), rc.s);

        // Tier B.
        let mut g_st = Dflash2Stages::default();
        let g_block = prod
            .propose_traced(gpu, rc.seed, rc.s, Draw::Greedy, Control::None, &mut g_st)
            .expect("tier B greedy");
        let mut s_st = Dflash2Stages::default();
        let s_block = prod
            .propose_traced(
                gpu,
                rc.seed,
                rc.s,
                Draw::Sampled {
                    temperature: 1.0,
                    uniforms: &rc.uniforms,
                },
                Control::None,
                &mut s_st,
            )
            .expect("tier B sampled");
        let b = tier_b(&mut rep, case, &rc, &tl, &g_st, &g_block, &s_st, &s_block);
        let a = tier_a(&mut rep, case, gpu, &mut prod, &rc, &tl);

        // Guard: a block off the committed position is refused.
        let off = prod.propose(gpu, rc.seed, rc.s + 1, Draw::Greedy);
        rep.gate(
            format!("{case}/guard/block_off_committed_refused"),
            off.is_err(),
        );
        let off_msg = off.err().unwrap_or_default();

        // Controls on the registered cases.
        let mut ctl = Vec::new();
        if control_cases.contains(case) {
            let mut st = Dflash2Stages::default();
            let blk = prod
                .propose_traced(
                    gpu,
                    rc.seed,
                    rc.s,
                    Draw::Greedy,
                    Control::PaddedVocab,
                    &mut st,
                )
                .expect("padded control");
            ctl.push(control_json(
                "padded_vocab",
                case,
                &rc,
                &tl,
                &st,
                &blk,
                rc.window,
                &mut rep,
                &["top16_ids", "greedy_path"],
            ));
            let mut st = Dflash2Stages::default();
            let blk = prod
                .propose_traced(
                    gpu,
                    rc.seed,
                    rc.s,
                    Draw::Greedy,
                    Control::DoubleSoftcap,
                    &mut st,
                )
                .expect("double softcap control");
            ctl.push(control_json(
                "double_softcap",
                case,
                &rc,
                &tl,
                &st,
                &blk,
                rc.window,
                &mut rep,
                &["corrected", "q"],
            ));
            // Misaligned context: the same taps one row late (row r's features at position r + 1).
            prod.reset();
            let shifted = upload_rows(gpu, &host[TAP_ROW..(rc.s + 1) * TAP_ROW]);
            ingest_chunks(gpu, &mut prod, &shifted, &chunks);
            let mut st = Dflash2Stages::default();
            let blk = prod
                .propose_traced(gpu, rc.seed, rc.s, Draw::Greedy, Control::None, &mut st)
                .expect("misaligned control");
            ctl.push(control_json(
                "misaligned_context",
                case,
                &rc,
                &tl,
                &st,
                &blk,
                rc.window,
                &mut rep,
                &["ctx_kv", "hidden"],
            ));
            let _ = gpu.free_tensor(shifted);
        }
        rep.controls.extend(ctl.clone());
        rep.cases.push(json!({"case": case, "stream": rc.info["stream"], "ctx_rows": rc.s, "seed": rc.seed,
            "window": rc.window, "chunks": chunks, "tier_b": b, "tier_a": a, "guard_message": off_msg, "controls": ctl}));
        prod.free(gpu);
        let _ = gpu.free_tensor(taps);
        eprintln!("case {case}: done");
    }

    let all_pass = rep.gates.iter().all(|g| g.pass);
    let receipt = json!({
        "arch": arch, "draft_kind": draft_kind, "draft": env("S3B_DRAFT"), "trunk": trunk.path,
        "manifest": manifest_path, "tolerances_sha256_hint": tol_doc["registered_utc"],
        "all_gates_pass": all_pass,
        "gates": rep.gates.iter().map(|g| json!({"gate": g.name, "pass": g.pass})).collect::<Vec<_>>(),
        "cases": rep.cases,
    });
    std::fs::write(&out, serde_json::to_string_pretty(&receipt).unwrap()).expect("write receipt");
    trunk.gw.free_gpu(gpu);
    let failed: Vec<&str> = rep
        .gates
        .iter()
        .filter(|g| !g.pass)
        .map(|g| g.name.as_str())
        .collect();
    assert!(failed.is_empty(), "oracle gates failed: {failed:?}");
}

// ───────────────────────────────── window cost ─────────────────────────────────

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn sync(gpu: &Gpu) {
    gpu.hip.device_synchronize().expect("device sync");
}

#[test]
#[ignore = "needs the artifact-C trunk, the converted draft HFQ, a tap dump and a GPU"]
fn dflash2_window_cost() {
    let manifest_path = std::env::var("S3B_MANIFEST")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/dflash2_identity_manifest.json")
        });
    let manifest = InklingDflash2Manifest::load(&manifest_path).expect("manifest");
    let codec = match env_or("S3B_KV", "f16").as_str() {
        "f16" => Inkling2KvCodec::F16,
        "q8" => Inkling2KvCodec::Q8,
        other => panic!("S3B_KV={other}: f16 | q8"),
    };
    let taps_file = env("S3B_TAPS_FILE"); // a [rows, 4, 2304] dump with >= max(P) + 8 rows
    let out = env("S3B_OUT");
    let draft = HfqFile::open(&env("S3B_DRAFT")).expect("draft hfq");
    let ps: Vec<usize> = env_or("S3B_P", "128,2048")
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let ingests: Vec<usize> = env_or("S3B_INGEST", "1,4,8")
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let blocks = env_usize("S3B_BLOCKS", 5);
    let reps = env_usize("S3B_REPS", 21);
    let seeds: Vec<u32> =
        serde_json::from_str::<Value>(&std::fs::read_to_string(env("S3B_SEEDS")).expect("seeds"))
            .expect("seeds json")
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();

    let mut gpu = Gpu::init().expect("gpu init");
    let gpu = &mut gpu;
    let arch = gpu.arch.clone();
    let max_p = *ps.iter().max().unwrap();
    let capacity = env_usize("S3B_MAX_SEQ", 4096).max(max_p + 16);
    let trunk = load_trunk(gpu, capacity, codec);
    let mut prod = bind(gpu, &trunk, &manifest, &draft, capacity, None);
    let host = read_tap_rows(&taps_file, 0, max_p + 16);
    let taps = upload_rows(gpu, &host);

    let mut cells = Vec::new();
    let mut k = 0usize;
    for &p in &ps {
        for &n in &ingests {
            prod.reset();
            // Cold: ingest all P prompt rows, first window projects them.
            let t = std::time::Instant::now();
            let mut at = 0usize;
            while at < p {
                let c = 512.min(p - at);
                let view = taps.sub_offset(at * TAP_ROW, c * TAP_ROW);
                prod.ingest_committed(gpu, &view, at, c)
                    .expect("cold ingest");
                at += c;
            }
            sync(gpu);
            let cold_ingest_ms = t.elapsed().as_secs_f64() * 1e3;
            let t = std::time::Instant::now();
            prod.propose(gpu, seeds[0], p, Draw::Greedy)
                .expect("cold window");
            sync(gpu);
            let cold_window_ms = t.elapsed().as_secs_f64() * 1e3;

            // Steady window at fixed P: rewind, ingest n rows, propose at P + n.
            let one =
                |gpu: &mut Gpu, prod: &mut InklingDflash2Producer, k: &mut usize, sampled: bool| {
                    prod.rewind_for_timing(p);
                    let view = taps.sub_offset(p * TAP_ROW, n * TAP_ROW);
                    prod.ingest_committed(gpu, &view, p, n).expect("ingest");
                    *k += 1;
                    let seed = seeds[*k % seeds.len()];
                    let uniforms = [0.37f32, 0.81, 0.05, 0.62, 0.93, 0.21, 0.5];
                    let draw = if sampled {
                        Draw::Sampled {
                            temperature: 1.0,
                            uniforms: &uniforms,
                        }
                    } else {
                        Draw::Greedy
                    };
                    prod.propose(gpu, seed, p + n, draw).expect("window");
                };
            for _ in 0..5 {
                one(gpu, &mut prod, &mut k, false);
            }
            let mut block_meds = Vec::new();
            let mut all = Vec::new();
            for _ in 0..blocks {
                let mut ms = Vec::with_capacity(reps);
                for _ in 0..reps {
                    sync(gpu);
                    let t = std::time::Instant::now();
                    one(gpu, &mut prod, &mut k, false);
                    sync(gpu);
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
                all.extend_from_slice(&ms);
                block_meds.push(median(&mut ms));
            }
            let lo = block_meds.iter().cloned().fold(f64::MAX, f64::min);
            let hi = block_meds.iter().cloned().fold(0.0, f64::max);
            let min = all.iter().cloned().fold(f64::MAX, f64::min);
            let mut bm = block_meds.clone();
            let med = median(&mut bm);

            // Sampled window (host draw), same shape.
            let mut sm = Vec::new();
            for _ in 0..reps {
                sync(gpu);
                let t = std::time::Instant::now();
                one(gpu, &mut prod, &mut k, true);
                sync(gpu);
                sm.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let sampled_med = median(&mut sm);

            // Ingest-only (the D2D copies into the feature ring).
            let mut im = Vec::new();
            for _ in 0..reps {
                prod.rewind_for_timing(p);
                let view = taps.sub_offset(p * TAP_ROW, n * TAP_ROW);
                sync(gpu);
                let t = std::time::Instant::now();
                prod.ingest_committed(gpu, &view, p, n).expect("ingest");
                sync(gpu);
                im.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let ingest_med = median(&mut im);

            // Phase breakdown (device sync between phases: slightly above the unsynced window).
            let mut ph: Vec<Dflash2Phases> = Vec::new();
            for _ in 0..reps {
                prod.rewind_for_timing(p);
                let view = taps.sub_offset(p * TAP_ROW, n * TAP_ROW);
                prod.ingest_committed(gpu, &view, p, n).expect("ingest");
                k += 1;
                let mut ps_ = Dflash2Phases::default();
                prod.propose_phased(gpu, seeds[k % seeds.len()], p + n, Draw::Greedy, &mut ps_)
                    .expect("phased");
                ph.push(ps_);
            }
            let pm = |f: fn(&Dflash2Phases) -> f64| {
                let mut v: Vec<f64> = ph.iter().map(f).collect();
                median(&mut v) / 1e3
            };
            eprintln!(
                "P{p} ingest{n} {}: D_F {:.3} ms (blocks {:.3}..{:.3}, min {:.3}); sampled {:.3}; ingest {:.3}; cold ingest {:.1} + window {:.1}",
                codec.name(), med, lo, hi, min, sampled_med, ingest_med, cold_ingest_ms, cold_window_ms
            );
            cells.push(json!({
                "P": p, "ingest_rows": n,
                "window_ms": {"median": med, "block_min": lo, "block_max": hi, "min": min, "blocks": blocks, "reps": reps},
                "sampled_window_ms": sampled_med, "ingest_only_ms": ingest_med,
                "cold_ingest_ms": cold_ingest_ms, "cold_first_window_ms": cold_window_ms,
                "phases_ms": {"embed": pm(|p| p.embed_us), "tower_incl_ctx_projection": pm(|p| p.forward_us),
                              "unary_head": pm(|p| p.head_us), "top16_selector": pm(|p| p.selector_us)},
            }));
        }
    }
    let receipt = json!({"arch": arch, "kv": codec.name(), "draft": env("S3B_DRAFT"), "trunk": trunk.path,
        "taps_file": taps_file, "block": BLOCK, "cells": cells});
    std::fs::write(&out, serde_json::to_string_pretty(&receipt).unwrap()).expect("write receipt");
    prod.free(gpu);
    let _ = gpu.free_tensor(taps);
    trunk.gw.free_gpu(gpu);
}
