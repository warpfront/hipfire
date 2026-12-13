// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Developer-only operator-level per-route quality harness for the Inkling-2-Mini
//! (arch 24) `mq4-xts` artifact (typed layout `qt44-padded-awq-v1`) and the shipped
//! incumbent A. Not product code, no product dispatch is changed.
//!
//! Question answered: for one artifact, how far is each activation route's OUTPUT from
//! the exact F32 source teacher, per matrix / per expert block, on held-out check rows
//! of the real teacher forward (`inkling_kld calib --role check`)?
//!
//! Two modes (both developer tools):
//!
//! `teacher` (CPU, F64, no GPU): reads the check capture index + rows and the srcdump
//! F32 source weights, normalizes the routed-expert rows to slot-major arrays
//! (`slot = token * 8 + rank`) and writes the F64 teacher outputs of every operator
//! to `--out/L{LL}/`: per-matrix `y = W x` for wq / wk / wv / wr / gate_attn / wo and
//! the router, per slot `gate_up = Wgu x`, per slot `down(captured act)`, and the
//! routed block `y = sum_r w_r * Down(SiTU(Wgu x))` in rank order. `unembed` does the
//! same for a strided row subset of the BF16 source unembed.
//! With `--weights artifact:PATH` the same code runs on the artifact's own dequantized
//! (effective, AWQ-divided) weights: the exact-arithmetic quantization floor.
//!
//! `run` (GPU, gfx1201, real kernels): uploads the artifact's layers, runs every
//! route the artifact admits on the same rows and scores each against the teacher:
//!   experts: scalar decode chain (XTS: rotate_x_mq_awq_topk -> qt44 expanded GEMV
//!            gate_up -> SiTU+FfnAwq::PerExpert -> rotate 1280 -> expanded down ->
//!            Rank combine; A: the incumbent chain), grouped weight-only, grouped W4A8,
//!            grouped W4A4 (and W4FP8) with the per-slot AWQ producer;
//!   dense:   native weight_gemv, A4 IU4 prefill (`HIPFIRE_IU4_PREFILL`), A8 prefill
//!            (`HIPFIRE_A8_PREFILL`), and the `HIPFIRE_IU4_PREFILL=0` FP8 / F16 WMMA route.
//! One JSONL record per (artifact, layer, site, route).
//!
//! Usage:
//!   inkling_xts_routes teacher --layers 5,6,20 --check-dir D --src-dir D --out D [--model A.hfq]
//!                              [--weights artifact:PATH --a-down-rt DIR]
//!   inkling_xts_routes unembed --src-st F.safetensors --check-dir D --out D [--rows 8192]
//!                              [--weights artifact:PATH]
//!   inkling_xts_routes run --label B --artifact F.hfq --layers 5,6,20 --teacher-dir D
//!                          --check-dir D --out FILE.jsonl [--a-down-rt DIR] [--unembed-dir D]

use half::f16;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::weights::awq_sidecar_name;
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::llama::{weight_gemv, weight_gemv_prerotated, WeightTensor};
use hipfire_runtime::weight_backend::dequantize_weight_to_f32;
use rayon::prelude::*;
use rdna_compute::ffn_activation::{
    CombineOrder, FfnActivation, FfnActivationGrouped, FfnActivationGroupedI8, FfnActivationRows,
    FfnAwq, MoeCombine,
};
use rdna_compute::moe_grouped_qt44_iu4 as g;
use rdna_compute::{DType, Gpu, GpuTensor};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};

const E: usize = 128;
const H: usize = 2304;
const INTER: usize = 1152;
const DK: usize = 1280;
const TOPK: usize = 8;
const EATTN: usize = 3072;
const SCHEMA: &str = "hipfire.inkling2.xts_route_ops.v1";

// ───────────────────────── small utilities ─────────────────────────

fn arg(a: &[String], k: &str, d: &str) -> String {
    a.iter()
        .position(|x| x == k)
        .map(|i| a[i + 1].clone())
        .unwrap_or_else(|| d.to_string())
}

fn has(a: &[String], k: &str) -> bool {
    a.iter().any(|x| x == k)
}

fn die<T>(m: impl AsRef<str>) -> T {
    eprintln!("inkling_xts_routes: {}", m.as_ref());
    std::process::exit(2)
}

fn ok<T, Er: std::fmt::Debug>(r: Result<T, Er>, what: &str) -> T {
    match r {
        Ok(v) => v,
        Err(e) => die(format!("{what}: {e:?}")),
    }
}

fn read_f32_file(p: &Path) -> Vec<f32> {
    use std::io::Read;
    let mut f = ok(std::fs::File::open(p), &p.display().to_string());
    let len = ok(f.metadata(), "stat").len() as usize;
    assert!(len % 4 == 0, "{}: not f32", p.display());
    let mut v = vec![0f32; len / 4];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len) };
    ok(f.read_exact(bytes), &p.display().to_string());
    v
}

fn write_f32_file(p: &Path, v: &[f32]) {
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    ok(std::fs::write(p, bytes), &p.display().to_string());
}

fn write_i32_file(p: &Path, v: &[i32]) {
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    ok(std::fs::write(p, bytes), &p.display().to_string());
}

fn read_i32_file(p: &Path) -> Vec<i32> {
    read_f32_file(p)
        .iter()
        .map(|v| v.to_bits() as i32)
        .collect()
}

fn read_json(p: &Path) -> Value {
    let b = ok(std::fs::read(p), &p.display().to_string());
    ok(serde_json::from_slice(&b), &p.display().to_string())
}

fn cmd_out(cmd: &str, args: &[&str]) -> String {
    let o = std::process::Command::new(cmd).args(args).output();
    match o {
        Ok(o) => String::from_utf8_lossy(&o.stdout)
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_string(),
        Err(_) => String::new(),
    }
}

fn exe_md5() -> String {
    let p = std::env::current_exe().unwrap();
    cmd_out("md5sum", &[p.to_str().unwrap()])
}

fn layer_dir(base: &Path, layer: usize) -> PathBuf {
    base.join(format!("L{layer:02}"))
}

fn f32_bits_of_i32(v: &[i32]) -> Vec<f32> {
    v.iter().map(|&x| f32::from_bits(x as u32)).collect()
}

fn parse_layers(s: &str) -> Vec<usize> {
    s.split(',').map(|x| x.parse().unwrap()).collect()
}

// ───────────────────────── check capture normalization ─────────────────────────

/// Routed-expert capture of one layer in slot-major form.
struct ExpertCapture {
    /// tokens = distinct (pass, span id, position) of the check rows
    t: usize,
    /// `[T, H]` normalized FFN row of each token (the gate_up input, shared by its 8 experts)
    x_tok: Vec<f32>,
    /// `[T * 8]` expert id per slot (`slot = token * 8 + rank`)
    ids: Vec<i32>,
    /// `[T * 8]` route weight per slot
    w: Vec<f32>,
    /// `[T * 8, INTER]` teacher post-SiTU row per slot (the captured `down` site)
    act_slot: Vec<f32>,
    /// gate_up rows of one token that differed bitwise from the first copy (must be 0)
    x_mismatch_rows: usize,
}

struct RowMeta {
    expert: usize,
    pass: u64,
    span: Vec<String>,
    pos: Vec<u64>,
    rank: Vec<u64>,
    weight: Vec<f64>,
    row0: usize,
    rows: usize,
}

fn site_segments(site: &Value) -> Vec<RowMeta> {
    site["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| RowMeta {
            expert: s["expert"].as_u64().unwrap_or(u64::MAX) as usize,
            pass: s["pass"].as_u64().unwrap_or(0),
            span: s["span"]
                .as_array()
                .map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect())
                .unwrap_or_default(),
            pos: s["pos"]
                .as_array()
                .map(|a| a.iter().map(|v| v.as_u64().unwrap()).collect())
                .unwrap_or_default(),
            rank: s["rank"]
                .as_array()
                .map(|a| a.iter().map(|v| v.as_u64().unwrap()).collect())
                .unwrap_or_default(),
            weight: s["weight"]
                .as_array()
                .map(|a| a.iter().map(|v| v.as_f64().unwrap()).collect())
                .unwrap_or_default(),
            row0: s["row0"].as_u64().unwrap() as usize,
            rows: s["rows"].as_u64().unwrap() as usize,
        })
        .collect()
}

fn normalize_capture(check_dir: &Path, layer: usize, idx: &Value) -> ExpertCapture {
    let gu_site = &idx["sites"]["gate_up"];
    let dn_site = &idx["sites"]["down"];
    assert_eq!(gu_site["K"].as_u64().unwrap() as usize, H);
    assert_eq!(dn_site["K"].as_u64().unwrap() as usize, INTER);
    let gu_rows = read_f32_file(&check_dir.join(gu_site["file"].as_str().unwrap()));
    let dn_rows = read_f32_file(&check_dir.join(dn_site["file"].as_str().unwrap()));
    let gu_segs = site_segments(gu_site);
    let dn_segs = site_segments(dn_site);
    let mut keys: BTreeSet<(u64, String, u64)> = BTreeSet::new();
    for s in &gu_segs {
        assert_eq!(s.span.len(), s.rows);
        for i in 0..s.rows {
            keys.insert((s.pass, s.span[i].clone(), s.pos[i]));
        }
    }
    let tok_of: BTreeMap<(u64, String, u64), usize> = keys
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, k)| (k, i))
        .collect();
    let t = tok_of.len();
    let mut cap = ExpertCapture {
        t,
        x_tok: vec![0.0; t * H],
        ids: vec![-1; t * TOPK],
        w: vec![0.0; t * TOPK],
        act_slot: vec![0.0; t * TOPK * INTER],
        x_mismatch_rows: 0,
    };
    let mut x_set = vec![false; t];
    for s in &gu_segs {
        for i in 0..s.rows {
            let tok = tok_of[&(s.pass, s.span[i].clone(), s.pos[i])];
            let r = s.rank[i] as usize;
            assert!(r < TOPK, "rank {r}");
            let slot = tok * TOPK + r;
            assert!(
                cap.ids[slot] < 0,
                "L{layer}: duplicate (token, rank) {tok},{r}"
            );
            cap.ids[slot] = s.expert as i32;
            cap.w[slot] = s.weight[i] as f32;
            let row = &gu_rows[(s.row0 + i) * H..(s.row0 + i + 1) * H];
            if !x_set[tok] {
                cap.x_tok[tok * H..(tok + 1) * H].copy_from_slice(row);
                x_set[tok] = true;
            } else if cap.x_tok[tok * H..(tok + 1) * H]
                .iter()
                .zip(row)
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                cap.x_mismatch_rows += 1;
            }
        }
    }
    assert!(
        cap.ids.iter().all(|&e| e >= 0),
        "L{layer}: some token has fewer than 8 captured experts"
    );
    for s in &dn_segs {
        for i in 0..s.rows {
            let tok = *tok_of
                .get(&(s.pass, s.span[i].clone(), s.pos[i]))
                .expect("down row of an unknown token");
            let slot = tok * TOPK + s.rank[i] as usize;
            assert_eq!(
                cap.ids[slot] as usize, s.expert,
                "down/gate_up expert mismatch"
            );
            cap.act_slot[slot * INTER..(slot + 1) * INTER]
                .copy_from_slice(&dn_rows[(s.row0 + i) * INTER..(s.row0 + i + 1) * INTER]);
        }
    }
    cap
}

// ───────────────────────── CPU teacher (F64) ─────────────────────────

/// Weight provider of the teacher / floor passes.
trait WeightSrc {
    /// Named weight as `[m, k]` row-major F32 (the logical, un-rotated, AWQ-divided matrix).
    fn get(&self, name: &str) -> (Cow<'_, [f32]>, usize, usize);
}

/// srcdump F32 file + index (`L{LL}.f32` / `L{LL}.json`).
struct SrcDump {
    map: memmap2::Mmap,
    index: HashMap<String, (usize, usize, usize)>,
    meta: Value,
}

impl SrcDump {
    fn open(dir: &Path, layer: usize) -> Self {
        let meta = read_json(&dir.join(format!("L{layer:02}.json")));
        let f = ok(
            std::fs::File::open(dir.join(format!("L{layer:02}.f32"))),
            "src f32",
        );
        let map = unsafe { ok(memmap2::Mmap::map(&f), "mmap src") };
        let mut index = HashMap::new();
        for t in meta["tensors"].as_array().unwrap() {
            let sh = t["shape"].as_array().unwrap();
            let (m, k) = if sh.len() == 2 {
                (
                    sh[0].as_u64().unwrap() as usize,
                    sh[1].as_u64().unwrap() as usize,
                )
            } else {
                (1, sh[0].as_u64().unwrap() as usize)
            };
            index.insert(
                t["name"].as_str().unwrap().to_string(),
                (t["offset_bytes"].as_u64().unwrap() as usize, m, k),
            );
        }
        Self { map, index, meta }
    }
}

impl WeightSrc for SrcDump {
    fn get(&self, name: &str) -> (Cow<'_, [f32]>, usize, usize) {
        let &(off, m, k) = self
            .index
            .get(name)
            .unwrap_or_else(|| die(format!("src tensor {name}")));
        assert!(off % 4 == 0);
        let p = unsafe { (self.map.as_ptr() as *const u8).add(off) as *const f32 };
        (
            Cow::Borrowed(unsafe { std::slice::from_raw_parts(p, m * k) }),
            m,
            k,
        )
    }
}

/// Artifact-effective weights: decode + (AWQ divide per column) + crop the down pad. The
/// quantization floor of an exact-arithmetic route (no activation quantization).
struct ArtifactWeights {
    hfq: HfqFile,
    xts: bool,
    a_down_rt: Option<PathBuf>,
    layer: usize,
}

impl ArtifactWeights {
    fn decode(&self, name: &str, m: usize, k: usize) -> Vec<f32> {
        let (info, data) = self
            .hfq
            .tensor_data(name)
            .unwrap_or_else(|| die(format!("artifact tensor {name}")));
        match info.quant_type {
            44 | 13 => dequantize_weight_to_f32(info.quant_type, data, m * k),
            1 => data
                .chunks_exact(2)
                .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect(),
            q => die(format!("{name}: unsupported qt {q}")),
        }
    }

    fn sidecar(&self, name: &str, k: usize) -> Option<Vec<f32>> {
        let sn = awq_sidecar_name(name);
        let (_, d) = self.hfq.tensor_data(&sn)?;
        assert_eq!(d.len(), 2 * k, "{sn}");
        Some(
            d.chunks_exact(2)
                .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect(),
        )
    }
}

impl WeightSrc for ArtifactWeights {
    fn get(&self, name: &str) -> (Cow<'_, [f32]>, usize, usize) {
        // Logical shapes by name.
        let (m, k_log) =
            if name.ends_with("attn.wq_du.weight") || name.ends_with("attn.gate_attn.weight") {
                (EATTN, H)
            } else if name.ends_with("attn.wk_dv.weight") || name.ends_with("attn.wv_dv.weight") {
                (1024, H)
            } else if name.ends_with("attn.wr_du.weight") {
                (384, H)
            } else if name.ends_with("attn.wo_ud.weight") {
                (H, EATTN)
            } else if name.ends_with("mlp.gate.weight") {
                (E, H)
            } else if name.ends_with("gate_up_proj.weight") {
                (2 * INTER, H)
            } else if name.ends_with("down_proj.weight") {
                (H, INTER)
            } else {
                die(format!("artifact floor: unknown tensor {name}"))
            };
        let is_down = name.ends_with("down_proj.weight");
        if is_down && !self.xts {
            // A: the GPU multiplies the runtime-repacked (pad 1280, per-128 asymmetric) down.
            let dir = self
                .a_down_rt
                .as_ref()
                .unwrap_or_else(|| die("A down floor needs --a-down-rt"));
            let e: usize = name.split('.').nth(6).unwrap().parse().unwrap();
            let per = H * DK / 256 * 136;
            let blob = ok(
                std::fs::read(dir.join(format!("L{}.a-down-rt.bin", self.layer))),
                "a-down-rt",
            );
            let full = dequantize_weight_to_f32(44, &blob[e * per..(e + 1) * per], H * DK);
            let mut out = Vec::with_capacity(H * INTER);
            for r in 0..H {
                out.extend_from_slice(&full[r * DK..r * DK + INTER]);
            }
            return (Cow::Owned(out), m, k_log);
        }
        let k_phys = if is_down { DK } else { k_log };
        let full = self.decode(name, m, k_phys);
        let s = if self.xts {
            self.sidecar(name, k_phys)
        } else {
            None
        };
        let mut out = Vec::with_capacity(m * k_log);
        for r in 0..m {
            let row = &full[r * k_phys..r * k_phys + k_log];
            match &s {
                Some(s) => out.extend(row.iter().zip(&s[..k_log]).map(|(w, s)| w / s)),
                None => out.extend_from_slice(row),
            }
        }
        (Cow::Owned(out), m, k_log)
    }
}

/// `out[n, m] = x[n, k] . w[m, k]^T` in F64 (weights widened on the fly).
fn matmul_nt(x: &[f64], n: usize, k: usize, w: &[f32], m: usize) -> Vec<f64> {
    assert_eq!(x.len(), n * k);
    assert_eq!(w.len(), m * k);
    let mut out_t = vec![0f64; m * n];
    out_t
        .par_chunks_mut(n * 4)
        .enumerate()
        .for_each(|(blk, chunk)| {
            let j0 = blk * 4;
            let nr = chunk.len() / n;
            let mut wr = vec![0f64; 4 * k];
            for r in 0..nr {
                for (d, s) in wr[r * k..(r + 1) * k]
                    .iter_mut()
                    .zip(&w[(j0 + r) * k..(j0 + r + 1) * k])
                {
                    *d = *s as f64;
                }
            }
            for i in 0..n {
                let xr = &x[i * k..(i + 1) * k];
                let mut acc = [[0f64; 2]; 4];
                let mut t = 0;
                while t + 1 < k {
                    let (x0, x1) = (xr[t], xr[t + 1]);
                    for r in 0..4 {
                        acc[r][0] += x0 * wr[r * k + t];
                        acc[r][1] += x1 * wr[r * k + t + 1];
                    }
                    t += 2;
                }
                if t < k {
                    for r in 0..4 {
                        acc[r][0] += xr[t] * wr[r * k + t];
                    }
                }
                for r in 0..nr {
                    chunk[r * n + i] = acc[r][0] + acc[r][1];
                }
            }
        });
    let mut out = vec![0f64; n * m];
    for j in 0..m {
        for i in 0..n {
            out[i * m + j] = out_t[j * n + i];
        }
    }
    out
}

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

fn situ64(g: f64, u: f64, gb: f64, vb: f64) -> f64 {
    let sig = 1.0 / (1.0 + (-g).exp());
    (gb * (g / gb).tanh() * sig) * (if vb > 0.0 { vb * (u / vb).tanh() } else { u })
}

fn teacher_layer(a: &[String], layer: usize, weights: &dyn WeightSrc, src_meta: &Value) {
    let t0 = std::time::Instant::now();
    let check_dir = PathBuf::from(arg(a, "--check-dir", ""));
    let out_base = PathBuf::from(arg(a, "--out", ""));
    let out = layer_dir(&out_base, layer);
    ok(std::fs::create_dir_all(&out), "mkdir out");
    let model = arg(
        a,
        "--model",
        "/home/kaden/.hipfire/models/inkling2/inkling2-mini-mq4.hfq",
    );
    let hfq = ok(HfqFile::open(Path::new(&model)), "open model for config");
    let cfg = ok(
        Inkling2Config::from_metadata_json(&hfq.metadata_json),
        "config",
    );
    let (gb, vb) = (cfg.situ_beta as f64, cfg.situ_linear_beta as f64);
    let idx = read_json(&check_dir.join(format!("L{layer:02}.index.json")));
    let p = format!("model.llm.layers.{layer}.");

    // Dense linears: (tag, tensor, input site).
    let mut dense_meta = serde_json::Map::new();
    for (tag, wname, site) in [
        ("q", "attn.wq_du.weight", "q"),
        ("k", "attn.wk_dv.weight", "k"),
        ("v", "attn.wv_dv.weight", "v"),
        ("wr", "attn.wr_du.weight", "q"),
        ("gate", "attn.gate_attn.weight", "q"),
        ("o", "attn.wo_ud.weight", "attn_out"),
    ] {
        let s = &idx["sites"][site];
        let (rows, kk) = (
            s["rows"].as_u64().unwrap() as usize,
            s["K"].as_u64().unwrap() as usize,
        );
        let x = to_f64(&read_f32_file(&check_dir.join(s["file"].as_str().unwrap())));
        let (w, m, k) = weights.get(&format!("{p}{wname}"));
        assert_eq!(k, kk, "{wname} K");
        let y = matmul_nt(&x, rows, k, &w, m);
        write_f32_file(&out.join(format!("y_{tag}.f32")), &to_f32(&y));
        dense_meta.insert(
            tag.into(),
            json!({"rows": rows, "m": m, "k": k, "site": site}),
        );
        eprintln!(
            "L{layer} dense {tag}: rows {rows} m {m} k {k} ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
    }

    // Routed experts.
    let cap = normalize_capture(&check_dir, layer, &idx);
    let slots = cap.t * TOPK;
    write_f32_file(&out.join("x_tok.f32"), &cap.x_tok);
    write_i32_file(&out.join("ids.i32"), &cap.ids);
    write_f32_file(&out.join("w.f32"), &cap.w);
    write_f32_file(&out.join("act_slot.f32"), &cap.act_slot);

    // Router logits (linear part only): x_tok through mlp.gate.weight.
    {
        let (w, m, k) = weights.get(&format!("{p}mlp.gate.weight"));
        let y = matmul_nt(&to_f64(&cap.x_tok), cap.t, k, &w, m);
        write_f32_file(&out.join("y_router.f32"), &to_f32(&y));
    }

    let mut by_expert: Vec<Vec<usize>> = vec![Vec::new(); E];
    for (s, &e) in cap.ids.iter().enumerate() {
        by_expert[e as usize].push(s);
    }
    let mut y_gu = vec![0f32; slots * 2 * INTER];
    let mut y_dn = vec![0f32; slots * H];
    let mut d_chain = vec![0f64; slots * H];
    let (mut div_num, mut div_den) = (0f64, 0f64);
    for e in 0..E {
        let sl = &by_expert[e];
        if sl.is_empty() {
            continue;
        }
        let n = sl.len();
        let (wgu, m1, k1) = weights.get(&format!("{p}mlp.experts.{e}.gate_up_proj.weight"));
        assert_eq!((m1, k1), (2 * INTER, H));
        let (wdn, m2, k2) = weights.get(&format!("{p}mlp.experts.{e}.down_proj.weight"));
        assert_eq!((m2, k2), (H, INTER));
        let mut xe = Vec::with_capacity(n * H);
        let mut af = Vec::with_capacity(n * INTER);
        for &s in sl {
            xe.extend(
                cap.x_tok[(s / TOPK) * H..(s / TOPK + 1) * H]
                    .iter()
                    .map(|&v| v as f64),
            );
            af.extend(
                cap.act_slot[s * INTER..(s + 1) * INTER]
                    .iter()
                    .map(|&v| v as f64),
            );
        }
        let gu = matmul_nt(&xe, n, H, &wgu, 2 * INTER);
        let mut act = vec![0f64; n * INTER];
        for i in 0..n {
            for c in 0..INTER {
                act[i * INTER + c] =
                    situ64(gu[i * 2 * INTER + c], gu[i * 2 * INTER + INTER + c], gb, vb);
            }
        }
        for (i, &s) in sl.iter().enumerate() {
            for c in 0..2 * INTER {
                y_gu[s * 2 * INTER + c] = gu[i * 2 * INTER + c] as f32;
            }
        }
        let dc = matmul_nt(&act, n, INTER, &wdn, H);
        let df = matmul_nt(&af, n, INTER, &wdn, H);
        for (i, &s) in sl.iter().enumerate() {
            d_chain[s * H..(s + 1) * H].copy_from_slice(&dc[i * H..(i + 1) * H]);
            for c in 0..H {
                y_dn[s * H + c] = df[i * H + c] as f32;
            }
        }
        for i in 0..n * INTER {
            div_num += (act[i] - af[i]).powi(2);
            div_den += act[i] * act[i];
        }
        if e % 16 == 0 {
            eprintln!(
                "L{layer} expert {e}/{E}: slots {n} ({:.1}s)",
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let mut blk = vec![0f32; cap.t * H];
    for t in 0..cap.t {
        let mut acc = vec![0f64; H];
        for r in 0..TOPK {
            let s = t * TOPK + r;
            let w = cap.w[s] as f64;
            for c in 0..H {
                acc[c] += w * d_chain[s * H + c];
            }
        }
        for c in 0..H {
            blk[t * H + c] = acc[c] as f32;
        }
    }
    write_f32_file(&out.join("y_gu.f32"), &y_gu);
    write_f32_file(&out.join("y_dn.f32"), &y_dn);
    write_f32_file(&out.join("y_blk.f32"), &blk);
    let meta = json!({
        "schema": "hipfire.inkling2.xts_route_teacher.v1",
        "layer": layer,
        "weights": arg(a, "--weights", "src"),
        "formats": src_meta["formats"],
        "src_sha256": src_meta["sha256"],
        "check_index_sha256": cmd_out("sha256sum", &[check_dir.join(format!("L{layer:02}.index.json")).to_str().unwrap()]),
        "tokens": cap.t, "slots": slots,
        "x_mismatch_rows": cap.x_mismatch_rows,
        "chain_act_vs_captured_act_rel_rms": (div_num / div_den).sqrt(),
        "situ": {"gate_beta": gb, "value_beta": vb},
        "dense": dense_meta,
        "seconds": t0.elapsed().as_secs_f64(),
        "binary_md5": exe_md5(),
    });
    ok(
        std::fs::write(
            out.join("meta.json"),
            serde_json::to_vec_pretty(&meta).unwrap(),
        ),
        "meta",
    );
    eprintln!(
        "L{layer} teacher done in {:.1}s; chain/captured act rel {:.3e}",
        t0.elapsed().as_secs_f64(),
        (div_num / div_den).sqrt()
    );
}

/// Strided row subset of the unembed (rows `i * V / n`).
fn unembed_rows(v: usize, n: usize) -> Vec<usize> {
    (0..n).map(|i| i * v / n).collect()
}

fn teacher_unembed(a: &[String]) {
    let st = arg(
        a,
        "--src-st",
        "/home/kaden/qcal/release-0.5.0/inkling/teacher/source/model-00001-of-00001.safetensors",
    );
    let check_dir = PathBuf::from(arg(a, "--check-dir", ""));
    let out = PathBuf::from(arg(a, "--out", "")).join("unembed");
    ok(std::fs::create_dir_all(&out), "mkdir");
    let nrows: usize = arg(a, "--rows", "8192").parse().unwrap();
    let nin: usize = arg(a, "--inputs", "1024").parse().unwrap();
    let rows = unembed_rows(201024, nrows);
    let idx = read_json(&check_dir.join("L20.index.json"));
    let q = &idx["sites"]["q"];
    let x_all = read_f32_file(&check_dir.join(q["file"].as_str().unwrap()));
    let x = to_f64(&x_all[..nin * H]);
    // Weights: the BF16 source (exact), or the artifact's decoded rows.
    let wsel = arg(a, "--weights", "src");
    let mut w = vec![0f32; nrows * H];
    if let Some(path) = wsel.strip_prefix("artifact:") {
        let hfq = ok(HfqFile::open(Path::new(path)), "open artifact");
        let (info, data) = hfq.tensor_data("model.llm.unembed.weight").unwrap();
        assert_eq!(info.quant_type, 44);
        let stride = H / 256 * 136;
        for (i, &r) in rows.iter().enumerate() {
            let dq = dequantize_weight_to_f32(44, &data[r * stride..(r + 1) * stride], H);
            w[i * H..(i + 1) * H].copy_from_slice(&dq);
        }
    } else {
        let f = ok(std::fs::File::open(&st), "open safetensors");
        let map = unsafe { ok(memmap2::Mmap::map(&f), "mmap st") };
        let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        let hdr: Value = ok(serde_json::from_slice(&map[8..8 + n]), "st header");
        let t = &hdr["model.llm.unembed.weight"];
        assert_eq!(t["dtype"].as_str().unwrap(), "BF16");
        let off = t["data_offsets"][0].as_u64().unwrap() as usize + 8 + n;
        for (i, &r) in rows.iter().enumerate() {
            for c in 0..H {
                let p = off + (r * H + c) * 2;
                let b = u16::from_le_bytes([map[p], map[p + 1]]);
                w[i * H + c] = f32::from_bits((b as u32) << 16);
            }
        }
    }
    let y = matmul_nt(&x, nin, H, &w, nrows);
    write_f32_file(&out.join("y.f32"), &to_f32(&y));
    let meta = json!({
        "schema": "hipfire.inkling2.xts_route_teacher_unembed.v1",
        "weights": wsel, "rows": nrows, "inputs": nin,
        "row_indices_rule": "i * 201024 / rows",
        "input_proxy": "L20 check q-site rows (post-norm hidden-class rows; the real final-norm hidden is not captured)",
        "binary_md5": exe_md5(),
    });
    ok(
        std::fs::write(
            out.join("meta.json"),
            serde_json::to_vec_pretty(&meta).unwrap(),
        ),
        "meta",
    );
}

fn teacher_main(a: &[String]) {
    let layers = parse_layers(&arg(a, "--layers", "5,6,20"));
    let src_dir = PathBuf::from(arg(a, "--src-dir", ""));
    let wsel = arg(a, "--weights", "src");
    for layer in layers {
        let src = SrcDump::open(&src_dir, layer);
        if let Some(path) = wsel.strip_prefix("artifact:") {
            let hfq = ok(HfqFile::open(Path::new(path)), "open artifact");
            let xts = ok(
                Inkling2Config::from_metadata_json(&hfq.metadata_json),
                "cfg",
            )
            .mq4_layout
            .is_xts();
            let aw = ArtifactWeights {
                hfq,
                xts,
                a_down_rt: has(a, "--a-down-rt").then(|| PathBuf::from(arg(a, "--a-down-rt", ""))),
                layer,
            };
            teacher_layer(a, layer, &aw, &src.meta);
        } else {
            teacher_layer(a, layer, &src, &src.meta);
        }
    }
}

// ───────────────────────── metrics ─────────────────────────

#[derive(Clone)]
struct Metric {
    rows: usize,
    cols: usize,
    sum_err2: f64,
    sum_ref2: f64,
    rel_rms: f64,
    row_rel_p50: f64,
    row_rel_p99: f64,
    row_rel_max: f64,
    cos_min: f64,
    nonfinite: usize,
}

fn pct(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

fn metric(y: &[f32], t: &[f32], rows: usize, cols: usize) -> Metric {
    assert_eq!(y.len(), rows * cols, "route output size");
    assert_eq!(t.len(), rows * cols, "teacher size");
    struct R {
        e2: f64,
        r2: f64,
        yy: f64,
        yt: f64,
        bad: usize,
    }
    let per: Vec<R> = (0..rows)
        .into_par_iter()
        .map(|i| {
            let (mut e2, mut r2, mut yy, mut yt, mut bad) = (0f64, 0f64, 0f64, 0f64, 0usize);
            for c in 0..cols {
                let (a, b) = (y[i * cols + c] as f64, t[i * cols + c] as f64);
                if !a.is_finite() {
                    bad += 1;
                    continue;
                }
                e2 += (a - b) * (a - b);
                r2 += b * b;
                yy += a * a;
                yt += a * b;
            }
            R {
                e2,
                r2,
                yy,
                yt,
                bad,
            }
        })
        .collect();
    let (mut se, mut sr, mut bad) = (0f64, 0f64, 0usize);
    let mut rel = Vec::with_capacity(rows);
    let mut cos_min = f64::INFINITY;
    for r in &per {
        se += r.e2;
        sr += r.r2;
        bad += r.bad;
        if r.r2 > 0.0 {
            rel.push((r.e2 / r.r2).sqrt());
            if r.yy > 0.0 {
                cos_min = cos_min.min(r.yt / (r.yy.sqrt() * r.r2.sqrt()));
            } else {
                cos_min = cos_min.min(0.0);
            }
        }
    }
    rel.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Metric {
        rows,
        cols,
        sum_err2: se,
        sum_ref2: sr,
        rel_rms: if bad > 0 { f64::NAN } else { (se / sr).sqrt() },
        row_rel_p50: pct(&rel, 0.5),
        row_rel_p99: pct(&rel, 0.99),
        row_rel_max: rel.last().copied().unwrap_or(f64::NAN),
        cos_min,
        nonfinite: bad,
    }
}

/// rel RMS per expert over slot rows.
fn per_expert_rel(y: &[f32], t: &[f32], cols: usize, ids: &[i32]) -> Vec<Value> {
    let mut e2 = vec![0f64; E];
    let mut r2 = vec![0f64; E];
    for (s, &e) in ids.iter().enumerate() {
        for c in 0..cols {
            let (a, b) = (y[s * cols + c] as f64, t[s * cols + c] as f64);
            e2[e as usize] += (a - b) * (a - b);
            r2[e as usize] += b * b;
        }
    }
    (0..E)
        .map(|e| {
            if r2[e] > 0.0 {
                json!((e2[e] / r2[e]).sqrt())
            } else {
                Value::Null
            }
        })
        .collect()
}

fn metric_json(m: &Metric) -> Value {
    json!({
        "rows": m.rows, "cols": m.cols,
        "rel_rms": m.rel_rms, "row_rel_p50": m.row_rel_p50, "row_rel_p99": m.row_rel_p99,
        "row_rel_max": m.row_rel_max, "cos_min": m.cos_min,
        "sum_err2": m.sum_err2, "sum_ref2": m.sum_ref2, "nonfinite": m.nonfinite,
    })
}

// ───────────────────────── GPU harness ─────────────────────────

struct Ctx {
    gpu: Gpu,
    label: String,
    artifact_path: String,
    artifact_sha256: String,
    binary_md5: String,
    out: std::fs::File,
    xts: bool,
    sym_verdict: Option<bool>,
    cfg: Inkling2Config,
    default_iu4: Option<bool>,
    default_a8: bool,
    default_gfx11_a8: bool,
    default_fp8_resid: bool,
    job: String,
    /// Negative control: replace every AWQ sidecar by ones (the producers still run).
    ablate_awq: bool,
    /// Row-dependence probe: use only the first N tokens / rows (usize::MAX = all).
    tok_limit: usize,
    /// Gate verdict counters (`gates` mode and the tier checks of `run`).
    passes: usize,
    fails: usize,
}

impl Ctx {
    fn rec(&mut self, layer: Option<usize>, fmt: &str, site: &str, route: &str, mut body: Value) {
        let o = body.as_object_mut().unwrap();
        o.insert("schema".into(), json!(SCHEMA));
        o.insert("artifact".into(), json!(self.label));
        o.insert("artifact_path".into(), json!(self.artifact_path));
        o.insert("artifact_sha256".into(), json!(self.artifact_sha256));
        o.insert("layer".into(), json!(layer));
        o.insert("source_format".into(), json!(fmt));
        o.insert("site".into(), json!(site));
        o.insert("route".into(), json!(route));
        o.insert("binary_md5".into(), json!(self.binary_md5));
        o.insert("fabric_job".into(), json!(self.job));
        o.insert("arch".into(), json!(self.gpu.arch));
        o.insert(
            "mq4v2_symmetric_flag".into(),
            json!(self.gpu.mq4v2_symmetric),
        );
        writeln!(self.out, "{}", body).unwrap();
        self.out.flush().unwrap();
        let summ = body["rel_rms"]
            .as_f64()
            .map(|v| format!("rel_rms {v:.5}"))
            .unwrap_or_else(|| body["status"].to_string());
        eprintln!("  L{:?} {site:<18} {route:<16} {summ}", layer);
    }

    fn scored(
        &mut self,
        layer: usize,
        fmt: &str,
        site: &str,
        route: &str,
        y: &[f32],
        t: &[f32],
        rows: usize,
        cols: usize,
        extra: Value,
        ids: Option<&[i32]>,
        ms: f64,
    ) {
        let m = metric(y, t, rows, cols);
        let mut body = metric_json(&m);
        let o = body.as_object_mut().unwrap();
        o.insert("status".into(), json!("measured"));
        o.insert("ms_wall".into(), json!(ms));
        if let Some(ids) = ids {
            o.insert(
                "per_expert_rel_rms".into(),
                json!(per_expert_rel(y, t, cols, ids)),
            );
        }
        o.insert("detail".into(), extra);
        self.rec(Some(layer), fmt, site, route, body);
    }

    fn unscored(
        &mut self,
        layer: Option<usize>,
        fmt: &str,
        site: &str,
        route: &str,
        status: &str,
        why: &str,
    ) {
        self.rec(
            layer,
            fmt,
            site,
            route,
            json!({"status": status, "why": why}),
        );
    }

    fn set_flags(&mut self, iu4: Option<bool>, a8: bool, gfx11_a8: bool, fp8_resid: bool) {
        let f = std::sync::Arc::make_mut(&mut self.gpu.flags);
        f.iu4_prefill = iu4;
        f.a8_prefill = a8;
        f.gfx11_a8_prefill = gfx11_a8;
        f.gfx12_mq4v2_fp8_resid = fp8_resid;
    }

    /// The flag combination that realizes dense tier `t` on this card ([`DTier`]).
    fn set_tier(&mut self, t: DTier) {
        let gfx11 = self.gpu.arch != "gfx1201";
        match (gfx11, t) {
            (_, DTier::A4) => self.set_flags(Some(true), false, false, false),
            (false, DTier::A8) => self.set_flags(Some(true), true, false, false),
            (true, DTier::A8) => self.set_flags(Some(true), false, true, false),
            (false, DTier::Fp8) => self.set_flags(Some(false), false, false, true),
            (true, DTier::Fp8) => die("fp8 dense tier has no gfx11 route"),
            (_, DTier::F16) => self.set_flags(Some(false), false, false, false),
        }
    }

    fn restore_flags(&mut self) {
        let (a, b, d, c) = (
            self.default_iu4,
            self.default_a8,
            self.default_gfx11_a8,
            self.default_fp8_resid,
        );
        self.set_flags(a, b, d, c);
    }

    fn sync(&mut self) {
        ok(self.gpu.hip.device_synchronize(), "sync");
    }

    fn up_f32(&mut self, v: &[f32], shape: &[usize]) -> GpuTensor {
        ok(self.gpu.upload_f32(v, shape), "upload_f32")
    }

    fn up_i32(&mut self, v: &[i32], shape: &[usize]) -> GpuTensor {
        let b = f32_bits_of_i32(v);
        ok(self.gpu.upload_f32(&b, shape), "upload_i32")
    }

    fn zeros(&mut self, shape: &[usize]) -> GpuTensor {
        ok(self.gpu.zeros(shape, DType::F32), "zeros")
    }

    fn dl(&mut self, t: &GpuTensor) -> Vec<f32> {
        self.sync();
        ok(self.gpu.download_f32(t), "download")
    }

    fn free(&mut self, t: GpuTensor) {
        ok(self.gpu.free_tensor(t), "free");
    }
}

/// Whether every group header of a qt44 tensor is symmetric (`d >= +0`, `z == f16(-8 d)`).
fn qt44_symmetric(data: &[u8]) -> bool {
    data.chunks_exact(136).all(|g| {
        (0..2).all(|h| {
            let d = u16::from_le_bytes([g[4 * h], g[4 * h + 1]]);
            let z = u16::from_le_bytes([g[4 * h + 2], g[4 * h + 3]]);
            let df = f16::from_bits(d).to_f32();
            let zero_ok = if df == 0.0 {
                z == 0x8000 || z == 0x0000
            } else {
                z == f16::from_f32(-8.0 * df).to_bits()
            };
            d & 0x8000 == 0 && zero_ok
        })
    })
}

fn tensor_bytes<'a>(
    hfq: &'a HfqFile,
    name: &str,
) -> (&'a hipfire_runtime::hfq::HfqTensorInfo, &'a [u8]) {
    hfq.tensor_data(name)
        .unwrap_or_else(|| die(format!("artifact has no tensor {name}")))
}

/// Dense linear of the artifact on the device.
struct DenseW {
    w: WeightTensor,
    sym: bool,
    qt: u8,
    awq: bool,
}

fn upload_dense(
    ctx: &mut Ctx,
    hfq: &HfqFile,
    name: &str,
    m: usize,
    k: usize,
    sym_all: &mut bool,
) -> DenseW {
    let (info, data) = tensor_bytes(hfq, name);
    let qt = info.quant_type;
    let shape: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
    assert_eq!(shape, [m, k], "{name} shape");
    let (dtype, stride) = match qt {
        44 => (DType::MQ4G256V2, k / 256 * 136),
        1 => (DType::F16, 2 * k),
        q => die(format!("{name}: dense qt {q} not handled")),
    };
    assert_eq!(data.len(), stride * m, "{name} bytes");
    let sym = qt == 44 && qt44_symmetric(data);
    if qt == 44 {
        *sym_all &= sym;
    }
    let buf = ok(ctx.gpu.upload_raw(data, &[data.len()]), "upload weight");
    let mut awq = None;
    if ctx.xts && qt == 44 {
        let sn = awq_sidecar_name(name);
        let (si, sd) = tensor_bytes(hfq, &sn);
        assert_eq!(si.quant_type, 1);
        assert_eq!(sd.len(), 2 * k, "{sn}");
        let mut s: Vec<f32> = sd
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        if ctx.ablate_awq {
            s.iter_mut().for_each(|v| *v = 1.0);
        }
        awq = Some(ctx.up_f32(&s, &[k]));
    }
    let has_awq = awq.is_some();
    DenseW {
        w: WeightTensor {
            buf,
            gpu_dtype: dtype,
            m,
            k,
            row_stride: stride,
            awq_scale: awq,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        },
        sym,
        qt,
        awq: has_awq,
    }
}

fn free_dense(ctx: &mut Ctx, d: DenseW) {
    ctx.free(d.w.buf);
    if let Some(t) = d.w.awq_scale {
        ctx.free(t);
    }
}

/// Activation tier of a dense qt44 projection route.
#[derive(Clone, Copy, PartialEq, Debug)]
enum DTier {
    /// W4A4 (IU4 sidecar).
    A4,
    /// W4A8 (`block_i8_128` sidecar).
    A8,
    /// W4 x FP8 activation (gfx1201 only).
    Fp8,
    /// Weight-only F16 WMMA consumer (no activation quantization).
    F16,
}

impl DTier {
    fn name(self) -> &'static str {
        match self {
            DTier::A4 => "a4",
            DTier::A8 => "a8",
            DTier::Fp8 => "fp8",
            DTier::F16 => "f16",
        }
    }
}

/// Dense tiers the exact card has a consumer for. gfx11 has no FP8 activation consumer, so the
/// tier is not run there (not recorded, not passed).
fn dense_tiers(arch: &str) -> &'static [DTier] {
    match arch {
        "gfx1201" => &[DTier::A4, DTier::A8, DTier::Fp8, DTier::F16],
        "gfx1100" | "gfx1151" => &[DTier::A4, DTier::A8, DTier::F16],
        other => die(format!("no dense tier table for {other}")),
    }
}

/// Expert tiers of the grouped routed GEMM on the exact card. Grouped W4A4 / W4FP8 are gfx1201
/// only (`a4_fp8_supported`); gfx11 runs weight-only and W4A8.
fn expert_tiers(arch: &str) -> &'static [Grp] {
    match arch {
        "gfx1201" => &[Grp::Wonly, Grp::A8, Grp::A4, Grp::Fp8],
        "gfx1100" | "gfx1151" => &[Grp::Wonly, Grp::A8],
        other => die(format!("no expert tier table for {other}")),
    }
}

/// Whether the launch trace of a dense GEMM reached the consumer of `tier` on `arch` (the
/// claimed tier must be the one that ran: a generic fall-through is a FAIL, not a pass).
fn consumer_reached(arch: &str, tier: DTier, syms: &[String]) -> bool {
    let has = |s: &str| syms.iter().any(|k| k.contains(s));
    match tier {
        DTier::A8 => has("mmq_i8"),
        // every IU4 consumer (the tuned `_pm_`, `_v2b_`, x5 and MMQ entries all carry `iu4`)
        DTier::A4 => has("iu4") && !has("fp8"),
        DTier::Fp8 => has("fp8"),
        DTier::F16 => has("residual_wmma") && !has("iu4") && !has("mmq") && !has("fp8"),
    }
}

/// One dense GEMM `y [n, m] = x_rot [n, k] . W^T` at `tier`: the product entry
/// (`gemm_mq4g256v2_batched_lmhead`, which `weight_gemm` and `linear_rot` reach) under the flag
/// combination of the tier, or, for the gfx11 weight-only tier, the explicit F16 WMMA consumer
/// (the batched entry never reaches it at n >= 64 inside the ordinary-prefill intent).
fn tier_gemm(
    ctx: &mut Ctx,
    tier: DTier,
    w: &GpuTensor,
    x_rot: &GpuTensor,
    y: &GpuTensor,
    m: usize,
    k: usize,
    n: usize,
) {
    ctx.gpu.scratch.invalidate_x_caches_for(x_rot.buf.as_ptr());
    if ctx.gpu.arch != "gfx1201" && tier == DTier::F16 {
        ok(
            ctx.gpu
                .gemm_mq4g256v2_residual_wmma_base(w, x_rot, y, m, k, n),
            "gemm_mq4g256v2_residual_wmma_base",
        );
    } else {
        ok(
            ctx.gpu.gemm_mq4g256v2_batched_lmhead(w, x_rot, y, m, k, n),
            "gemm_mq4g256v2_batched_lmhead",
        );
    }
}

/// Run every dense route of one linear on rows `x` `[n, k]` and score against `teacher`.
fn dense_routes(
    ctx: &mut Ctx,
    layer: usize,
    fmt: &str,
    site: &str,
    d: &DenseW,
    x: &[f32],
    n: usize,
    teacher: &[f32],
) {
    let (m, k) = (d.w.m, d.w.k);
    let xd = ctx.up_f32(x, &[n, k]);
    let xrot = ctx.zeros(&[n, k]);
    // native: decode GEMV per row (production `weight_gemv`, AWQ via the attached sidecar).
    {
        let y = ctx.zeros(&[n, m]);
        ctx.restore_flags();
        let t0 = std::time::Instant::now();
        for r in 0..n {
            ok(
                weight_gemv(
                    &mut ctx.gpu,
                    &d.w,
                    &xd.sub_offset(r * k, k),
                    &y.sub_offset(r * m, m),
                ),
                "weight_gemv",
            );
        }
        ctx.sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let yh = ctx.dl(&y);
        ctx.scored(
            layer,
            fmt,
            site,
            "native_gemv",
            &yh,
            teacher,
            n,
            m,
            json!({"launcher": "hipfire_runtime::llama::weight_gemv per row", "awq": d.awq, "weight_headers_symmetric": d.sym}),
            None,
            ms,
        );
        ctx.free(y);
    }
    if d.qt != 44 {
        ctx.free(xd);
        ctx.free(xrot);
        return;
    }
    let arch = ctx.gpu.arch.clone();
    for &tier in dense_tiers(&arch) {
        // The legacy asymmetric qt44 artifact never sets the device symmetric flag, so it has no
        // A8 consumer by construction; every other tier is attempted and must be reached.
        if tier == DTier::A8 && !ctx.gpu.mq4v2_symmetric {
            continue;
        }
        let route = format!("{}_prefill", tier.name());
        ctx.set_tier(tier);
        // Producer: AWQ divide + FWHT (rotate_x_mq_awq_batched) or plain rotate for A.
        match &d.w.awq_scale {
            Some(s) => ok(
                ctx.gpu.rotate_x_mq_awq_batched(&xd, s, &xrot, k, n),
                "rotate_x_mq_awq_batched",
            ),
            None => ok(
                ctx.gpu.rotate_x_mq_batched(&xd, &xrot, k, n),
                "rotate_x_mq_batched",
            ),
        }
        let y = ctx.zeros(&[n, m]);
        let prev = ctx.gpu.ordinary_prefill_enter();
        let t0 = std::time::Instant::now();
        let ((), syms) = gates::traced(ctx, |c| tier_gemm(c, tier, &d.w.buf, &xrot, &y, m, k, n));
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        ctx.gpu.ordinary_prefill_exit(prev);
        let reached = consumer_reached(&arch, tier, &syms);
        let yh = ctx.dl(&y);
        if !reached {
            gates::verdict(
                ctx,
                site,
                &route,
                false,
                json!({"why": "the tier's consumer was not launched (generic fall-through)", "symbols": syms, "arch": arch}),
            );
        } else {
            let flags = ctx.gpu.flags.clone();
            ctx.scored(
                layer,
                fmt,
                site,
                &route,
                &yh,
                teacher,
                n,
                m,
                json!({
                    "launcher": if arch != "gfx1201" && tier == DTier::F16 { "Gpu::gemm_mq4g256v2_residual_wmma_base" } else { "Gpu::gemm_mq4g256v2_batched_lmhead" },
                    "flags": {"iu4_prefill": flags.iu4_prefill, "a8_prefill": flags.a8_prefill, "gfx11_a8_prefill": flags.gfx11_a8_prefill, "gfx12_mq4v2_fp8_resid": flags.gfx12_mq4v2_fp8_resid},
                    "symbols": syms, "consumer_reached": true, "out_sha": gates::sha_f32(&yh),
                }),
                None,
                ms,
            );
            ctx.passes += 1;
        }
        ctx.free(y);
        ctx.restore_flags();
    }
    ctx.free(xd);
    ctx.free(xrot);
}

// ── experts ──

struct ExpertW {
    gu_ptrs: GpuTensor,
    dn_ptrs: GpuTensor,
    gu_awq_ptrs: Option<GpuTensor>,
    dn_awq_ptrs: Option<GpuTensor>,
    bufs: Vec<GpuTensor>,
    sym: bool,
}

fn upload_ptr_table(ctx: &mut Ctx, bufs: &[&GpuTensor]) -> GpuTensor {
    let mut p = Vec::new();
    for b in bufs {
        p.extend_from_slice(&(b.buf.as_ptr() as u64).to_ne_bytes());
    }
    ok(ctx.gpu.upload_raw(&p, &[p.len()]), "ptr table")
}

fn upload_experts(ctx: &mut Ctx, hfq: &HfqFile, layer: usize, a_down_rt: &Path) -> ExpertW {
    let p = format!("model.llm.layers.{layer}.");
    let mut bufs: Vec<GpuTensor> = Vec::new();
    let mut gu_idx = Vec::new();
    let mut dn_idx = Vec::new();
    let mut sym = true;
    let mut gu_awq: Vec<f32> = Vec::new();
    let mut dn_awq: Vec<f32> = Vec::new();
    let a_blob = if ctx.xts {
        Vec::new()
    } else {
        ok(
            std::fs::read(a_down_rt.join(format!("L{layer}.a-down-rt.bin"))),
            "a-down-rt blob",
        )
    };
    let per_dn = H * DK / 256 * 136;
    if !ctx.xts {
        assert_eq!(a_blob.len(), per_dn * E, "a-down-rt size");
    }
    for e in 0..E {
        let gname = format!("{p}mlp.experts.{e}.gate_up_proj.weight");
        let dname = format!("{p}mlp.experts.{e}.down_proj.weight");
        let (gi, gd) = tensor_bytes(hfq, &gname);
        let want_qt = if ctx.xts { 44 } else { 13 };
        assert_eq!(gi.quant_type, want_qt, "{gname} qt");
        assert_eq!(gd.len(), H * H / 256 * 136, "{gname} bytes");
        if ctx.xts {
            sym &= qt44_symmetric(gd);
        }
        bufs.push(ok(ctx.gpu.upload_raw(gd, &[gd.len()]), "gu"));
        gu_idx.push(bufs.len() - 1);
        if ctx.xts {
            let (di, dd) = tensor_bytes(hfq, &dname);
            assert_eq!(di.quant_type, 44);
            assert_eq!(dd.len(), per_dn, "{dname} bytes");
            sym &= qt44_symmetric(dd);
            bufs.push(ok(ctx.gpu.upload_raw(dd, &[dd.len()]), "dn"));
            for (nm, k, dst) in [(&gname, H, &mut gu_awq), (&dname, DK, &mut dn_awq)] {
                let (si, sd) = tensor_bytes(hfq, &awq_sidecar_name(nm));
                assert_eq!(si.quant_type, 1);
                assert_eq!(sd.len(), 2 * k);
                dst.extend(
                    sd.chunks_exact(2)
                        .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()),
                );
            }
        } else {
            let blob = &a_blob[e * per_dn..(e + 1) * per_dn];
            bufs.push(ok(ctx.gpu.upload_raw(blob, &[blob.len()]), "dn"));
        }
        dn_idx.push(bufs.len() - 1);
    }
    if ctx.ablate_awq {
        gu_awq.iter_mut().for_each(|v| *v = 1.0);
        dn_awq.iter_mut().for_each(|v| *v = 1.0);
    }
    let gu_refs: Vec<&GpuTensor> = gu_idx.iter().map(|&i| &bufs[i]).collect();
    let dn_refs: Vec<&GpuTensor> = dn_idx.iter().map(|&i| &bufs[i]).collect();
    let gu_ptrs = upload_ptr_table(ctx, &gu_refs);
    let dn_ptrs = upload_ptr_table(ctx, &dn_refs);
    let (gu_awq_ptrs, dn_awq_ptrs) = if ctx.xts {
        let gt = ctx.up_f32(&gu_awq, &[E, H]);
        let dt = ctx.up_f32(&dn_awq, &[E, DK]);
        let gp: Vec<u8> = (0..E)
            .flat_map(|e| (gt.buf.as_ptr() as u64 + (e * H * 4) as u64).to_ne_bytes())
            .collect();
        let dp: Vec<u8> = (0..E)
            .flat_map(|e| (dt.buf.as_ptr() as u64 + (e * DK * 4) as u64).to_ne_bytes())
            .collect();
        let gpt = ok(ctx.gpu.upload_raw(&gp, &[gp.len()]), "awq ptrs");
        let dpt = ok(ctx.gpu.upload_raw(&dp, &[dp.len()]), "awq ptrs");
        bufs.push(gt);
        bufs.push(dt);
        (Some(gpt), Some(dpt))
    } else {
        (None, None)
    };
    ExpertW {
        gu_ptrs,
        dn_ptrs,
        gu_awq_ptrs,
        dn_awq_ptrs,
        bufs,
        sym,
    }
}

fn free_experts(ctx: &mut Ctx, ew: ExpertW) {
    for b in ew.bufs {
        ctx.free(b);
    }
    ctx.free(ew.gu_ptrs);
    ctx.free(ew.dn_ptrs);
    if let Some(t) = ew.gu_awq_ptrs {
        ctx.free(t);
    }
    if let Some(t) = ew.dn_awq_ptrs {
        ctx.free(t);
    }
}

/// Device copies of one layer's routing inputs and the scatter products.
struct Dev {
    t: usize,
    slots: usize,
    bound: usize,
    x: GpuTensor,
    ids: GpuTensor,
    w: GpuTensor,
    offsets: GpuTensor,
    sorted: GpuTensor,
    tiles: GpuTensor,
    inv: GpuTensor,
    inv_h: Vec<i32>,
}

fn make_dev(ctx: &mut Ctx, x_tok: &[f32], ids: &[i32], w: &[f32]) -> Dev {
    let t = x_tok.len() / H;
    let slots = t * TOPK;
    let live = slots.min(E);
    let bound = (slots + live * 15).div_ceil(16) * 16;
    let x = ctx.up_f32(x_tok, &[t, H]);
    let idt = ctx.up_i32(ids, &[slots]);
    let wt = ctx.up_f32(w, &[slots]);
    let counts = ctx.zeros(&[E]);
    let offsets = ctx.zeros(&[E + 1]);
    let sorted = ctx.zeros(&[bound]);
    let tiles = ctx.zeros(&[bound / 16]);
    let inv = ctx.zeros(&[slots]);
    ok(
        ctx.gpu.moe_scatter_fused_k8(
            &idt, &counts, &offsets, &sorted, &tiles, &inv, slots, E, bound, 16,
        ),
        "scatter",
    );
    ctx.sync();
    let inv_h: Vec<i32> = ctx.dl(&inv).iter().map(|v| v.to_bits() as i32).collect();
    ctx.free(counts);
    Dev {
        t,
        slots,
        bound,
        x,
        ids: idt,
        w: wt,
        offsets,
        sorted,
        tiles,
        inv,
        inv_h,
    }
}

fn free_dev(ctx: &mut Ctx, d: Dev) {
    for t in [d.x, d.ids, d.w, d.offsets, d.sorted, d.tiles, d.inv] {
        ctx.free(t);
    }
}

fn unscatter(y_grouped: &[f32], inv: &[i32], cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; inv.len() * cols];
    for (s, &g) in inv.iter().enumerate() {
        assert!(g >= 0, "slot {s} unrouted");
        out[s * cols..(s + 1) * cols]
            .copy_from_slice(&y_grouped[g as usize * cols..(g as usize + 1) * cols]);
    }
    out
}

fn situ_cfg(cfg: &Inkling2Config) -> FfnActivation {
    FfnActivation::Situ {
        gate_beta: cfg.situ_beta,
        value_beta: cfg.situ_linear_beta,
    }
}

fn combine(
    ctx: &mut Ctx,
    down_rows: &GpuTensor,
    row_of_slot: Option<&GpuTensor>,
    dev: &Dev,
) -> GpuTensor {
    let out = ctx.zeros(&[dev.t, H]);
    ok(
        ctx.gpu.ffn_moe_combine_f32(&MoeCombine {
            order: CombineOrder::Rank,
            round_expert_outputs: false,
            round_routed_sum: false,
            round_final: false,
            down_rows,
            row_of_slot,
            topk_indices: &dev.ids,
            topk_weights: &dev.w,
            shared: None,
            routed_out: None,
            out: &out,
            rows: dev.t,
            hidden: H,
            top_k: TOPK,
            n_experts: E,
        }),
        "combine",
    );
    out
}

/// Per-slot gate_up input rows `FWHT(x_token / S_gu[e])`, `[slots, H]`.
fn gu_rows_xts(ctx: &mut Ctx, ew: &ExpertW, x: &GpuTensor, ids: &GpuTensor, t: usize) -> GpuTensor {
    let rows = ctx.zeros(&[t * TOPK, H]);
    let tbl = ew.gu_awq_ptrs.as_ref().unwrap();
    for i in 0..t {
        ok(
            ctx.gpu.rotate_x_mq_awq_topk(
                &x.sub_offset(i * H, H),
                tbl,
                &ids.sub_offset(i * TOPK, TOPK),
                &rows.sub_offset(i * TOPK * H, TOPK * H),
                H,
                TOPK,
                E,
            ),
            "rotate_x_mq_awq_topk",
        );
    }
    rows
}

/// Per-slot down input `FWHT(act_row / S_dn[e])` for host-provided activations `[slots, DK]`.
fn dn_rows_xts(
    ctx: &mut Ctx,
    ew: &ExpertW,
    act: &GpuTensor,
    ids: &GpuTensor,
    slots: usize,
) -> GpuTensor {
    let rows = ctx.zeros(&[slots, DK]);
    let tbl = ew.dn_awq_ptrs.as_ref().unwrap();
    for s in 0..slots {
        ok(
            ctx.gpu.rotate_x_mq_awq_topk(
                &act.sub_offset(s * DK, DK),
                tbl,
                &ids.sub_offset(s, 1),
                &rows.sub_offset(s * DK, DK),
                DK,
                1,
                E,
            ),
            "rotate_x_mq_awq_topk(down)",
        );
    }
    rows
}

/// XTS scalar decode chain over `t` tokens (per-row kernels; the token axis is only batched).
fn chain_scalar_xts(
    ctx: &mut Ctx,
    ew: &ExpertW,
    x: &GpuTensor,
    ids: &GpuTensor,
    w: &GpuTensor,
    t: usize,
) -> (GpuTensor, GpuTensor) {
    let slots = t * TOPK;
    let rows = gu_rows_xts(ctx, ew, x, ids, t);
    let gu = ctx.zeros(&[slots, 2 * INTER]);
    ok(
        ctx.gpu.gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded(
            &ew.gu_ptrs,
            ids,
            &rows,
            &gu,
            2 * INTER,
            H,
            TOPK,
            t,
        ),
        "xts gate_up gemv",
    );
    let act = ctx.zeros(&[slots, DK]);
    ok(
        ctx.gpu.ffn_activation_rows_f32(&FfnActivationRows {
            activation: situ_cfg(&ctx.cfg),
            gate: &gu,
            gate_offset: 0,
            gate_ld: 2 * INTER,
            up: &gu,
            up_offset: INTER,
            up_ld: 2 * INTER,
            out: &act,
            rows: slots,
            logical_n: INTER,
            phys_n: DK,
            round_inputs: false,
            round_output: false,
            awq: FfnAwq::PerExpert {
                table: ew.dn_awq_ptrs.as_ref().unwrap(),
                row_expert: ids,
                n_experts: E,
            },
        }),
        "situ rows",
    );
    let rot = ctx.zeros(&[slots, DK]);
    ok(
        ctx.gpu.rotate_x_mq_batched(&act, &rot, DK, slots),
        "rotate 1280",
    );
    let dexp = ctx.zeros(&[slots, H]);
    ok(
        ctx.gpu.gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded(
            &ew.dn_ptrs,
            ids,
            &rot,
            &dexp,
            H,
            DK,
            TOPK,
            t,
        ),
        "xts down gemv",
    );
    let out = ctx.zeros(&[t, H]);
    ok(
        ctx.gpu.ffn_moe_combine_f32(&MoeCombine {
            order: CombineOrder::Rank,
            round_expert_outputs: false,
            round_routed_sum: false,
            round_final: false,
            down_rows: &dexp,
            row_of_slot: None,
            topk_indices: ids,
            topk_weights: w,
            shared: None,
            routed_out: None,
            out: &out,
            rows: t,
            hidden: H,
            top_k: TOPK,
            n_experts: E,
        }),
        "combine",
    );
    for tt in [rows, act, rot, dexp] {
        ctx.free(tt);
    }
    (gu, out)
}

#[derive(Clone, Copy, PartialEq)]
enum Grp {
    Wonly,
    A8,
    A4,
    Fp8,
}

impl Grp {
    fn name(self) -> &'static str {
        match self {
            Grp::Wonly => "grouped_wonly",
            Grp::A8 => "grouped_a8",
            Grp::A4 => "grouped_a4",
            Grp::Fp8 => "grouped_fp8",
        }
    }
}

/// The grouped W4A8 `(nt, rf)` entry the product selector picks on `arch` (gfx11 has its own
/// K16 module and table; the gfx12 selector would name an entry the gfx11 module does not build).
fn a8_entry(arch: &str, bound: usize, m: usize) -> (usize, usize) {
    if arch == "gfx1201" {
        g::select_entry_a8(bound, m)
    } else {
        g::select_entry_a8_gfx11(arch, bound, m)
    }
}

/// Cards on which `ffn_activation_grouped_rotate_i8_f32` (the fused grouped-down A8 producer) is
/// admitted by its launcher. Every other card must refuse it by name.
fn fused_down_producer_admitted(arch: &str) -> bool {
    matches!(arch, "gfx1201" | "gfx1100" | "gfx1151")
}

/// One grouped expert GEMM `[bound, m]` over per-slot F32 rows `x_rows [slots, k]` (x_row_div = 1).
fn grouped_gemm(
    ctx: &mut Ctx,
    arm: Grp,
    ptrs: &GpuTensor,
    dev: &Dev,
    x_rows: &GpuTensor,
    y: &GpuTensor,
    m: usize,
    k: usize,
) -> Value {
    let (nt, rf);
    match arm {
        Grp::Wonly => {
            ok(
                ctx.gpu.gemm_mq4g256v2_moe_grouped_wmma_k2(
                    ptrs,
                    &dev.tiles,
                    &dev.sorted,
                    x_rows,
                    y,
                    m,
                    k,
                    1,
                    dev.bound,
                    dev.slots,
                ),
                "grouped wmma_k2",
            );
            return json!({"launcher": "gemm_mq4g256v2_moe_grouped_wmma_k2", "x_row_div": 1});
        }
        Grp::A8 => {
            let xq = ok(
                ctx.gpu.ensure_int8_mmq_x(x_rows, dev.slots, k),
                "ensure_int8_mmq_x",
            );
            (nt, rf) = a8_entry(&ctx.gpu.arch, dev.bound, m);
            ok(
                ctx.gpu.gemm_mq4g256v2_moe_grouped_a8_sym(
                    ptrs,
                    &dev.tiles,
                    &dev.offsets,
                    &dev.sorted,
                    xq,
                    y,
                    m,
                    k,
                    1,
                    dev.bound,
                    dev.slots,
                    nt,
                    rf,
                ),
                "grouped a8",
            );
        }
        Grp::A4 => {
            let xq = ok(
                ctx.gpu.ensure_int4_mmq_x(x_rows, dev.slots, k),
                "ensure_int4_mmq_x",
            );
            (nt, rf) = g::select_entry(dev.bound, m);
            ok(
                ctx.gpu.gemm_mq4g256v2_moe_grouped_iu4_sym(
                    ptrs,
                    &dev.tiles,
                    &dev.offsets,
                    &dev.sorted,
                    xq,
                    y,
                    m,
                    k,
                    1,
                    dev.bound,
                    dev.slots,
                    nt,
                    rf,
                ),
                "grouped a4",
            );
        }
        Grp::Fp8 => {
            let xq = ok(
                ctx.gpu.ensure_fp8_mmq_x(x_rows, dev.slots, k),
                "ensure_fp8_mmq_x",
            );
            (nt, rf) = g::select_entry_fp8(dev.bound, m);
            ok(
                ctx.gpu.gemm_mq4g256v2_moe_grouped_fp8_sym(
                    ptrs,
                    &dev.tiles,
                    &dev.offsets,
                    &dev.sorted,
                    xq,
                    y,
                    m,
                    k,
                    1,
                    dev.bound,
                    dev.slots,
                    nt,
                    rf,
                ),
                "grouped fp8",
            );
        }
    }
    json!({"nt": nt, "rf": rf, "x_row_div": 1, "m_total": dev.bound})
}

/// Whole grouped chain; returns (gate_up per slot, block output).
fn chain_grouped(
    ctx: &mut Ctx,
    arm: Grp,
    ew: &ExpertW,
    dev: &Dev,
    rows_gu: &GpuTensor,
) -> (Vec<f32>, Vec<f32>, Value) {
    let y_gu = ctx.zeros(&[dev.bound, H]);
    let d_gu = grouped_gemm(ctx, arm, &ew.gu_ptrs, dev, rows_gu, &y_gu, H, H);
    let act = ctx.zeros(&[dev.slots, DK]);
    ok(
        ctx.gpu.ffn_activation_grouped_f32(&FfnActivationGrouped {
            activation: situ_cfg(&ctx.cfg),
            y_grouped: &y_gu,
            sorted_slot_index: &dev.sorted,
            expert_tile_ids: &dev.tiles,
            out: &act,
            m_total: dev.bound,
            block_m: 16,
            logical_n: INTER,
            phys_n: DK,
            round_inputs: false,
            round_output: false,
            awq_table: ew.dn_awq_ptrs.as_ref(),
            n_experts: E,
        }),
        "situ grouped",
    );
    let rot = ctx.zeros(&[dev.slots, DK]);
    ok(
        ctx.gpu.rotate_x_mq_batched(&act, &rot, DK, dev.slots),
        "rotate 1280",
    );
    let y_dn = ctx.zeros(&[dev.bound, H]);
    let d_dn = grouped_gemm(ctx, arm, &ew.dn_ptrs, dev, &rot, &y_dn, H, DK);
    let out = combine(ctx, &y_dn, Some(&dev.inv), dev);
    let gu_h = ctx.dl(&y_gu);
    let blk = ctx.dl(&out);
    for t in [y_gu, act, rot, y_dn, out] {
        ctx.free(t);
    }
    (
        unscatter(&gu_h, &dev.inv_h, H),
        blk,
        json!({"gate_up": d_gu, "down": d_dn}),
    )
}

/// W4A8 grouped chain whose down input comes from the fused gfx1201 producer
/// (`ffn_activation_grouped_rotate_i8_f32`: SiTU + per-expert AWQ + FWHT + `block_i8_128` in one launch).
/// Returns the block output; it must equal [`chain_grouped`]'s `Grp::A8` block bit for bit.
fn chain_grouped_a8_fused(
    ctx: &mut Ctx,
    ew: &ExpertW,
    dev: &Dev,
    rows_gu: &GpuTensor,
) -> Result<Vec<f32>, String> {
    let y_gu = ctx.zeros(&[dev.bound, H]);
    grouped_gemm(ctx, Grp::A8, &ew.gu_ptrs, dev, rows_gu, &y_gu, H, H);
    let res = ok(ctx.gpu.reserve_int8_mmq(DK, dev.slots), "reserve_int8_mmq");
    let act = situ_cfg(&ctx.cfg);
    let prep = ctx
        .gpu
        .ffn_activation_grouped_rotate_i8_f32(
            &FfnActivationGroupedI8 {
                activation: act,
                y_grouped: &y_gu,
                sorted_slot_index: &dev.sorted,
                expert_tile_ids: &dev.tiles,
                x_out: None,
                m_total: dev.bound,
                block_m: 16,
                logical_n: INTER,
                phys_n: DK,
                total_slots: dev.slots,
                round_inputs: false,
                round_output: false,
                awq_table: ew.dn_awq_ptrs.as_ref(),
                n_experts: E,
            },
            res,
        )
        .map_err(|e| format!("{e:?}"));
    let prep = match prep {
        Ok(p) => p,
        Err(e) => {
            ctx.free(y_gu);
            return Err(e);
        }
    };
    let xq = ok(
        ctx.gpu.int8_mmq_prepared_ptr(&prep, DK, dev.slots),
        "int8_mmq_prepared_ptr",
    );
    let (nt, rf) = a8_entry(&ctx.gpu.arch, dev.bound, H);
    let y_dn = ctx.zeros(&[dev.bound, H]);
    ok(
        ctx.gpu.gemm_mq4g256v2_moe_grouped_a8_sym(
            &ew.dn_ptrs,
            &dev.tiles,
            &dev.offsets,
            &dev.sorted,
            xq,
            &y_dn,
            H,
            DK,
            1,
            dev.bound,
            dev.slots,
            nt,
            rf,
        ),
        "fused a8 down",
    );
    let out = combine(ctx, &y_dn, Some(&dev.inv), dev);
    let blk = ctx.dl(&out);
    for t in [y_gu, y_dn, out] {
        ctx.free(t);
    }
    Ok(blk)
}

/// Teacher-fed down: captured act rows (pad 1280) through the route's down consumer.
fn fed_down_grouped(
    ctx: &mut Ctx,
    arm: Grp,
    ew: &ExpertW,
    dev: &Dev,
    rot_fed: &GpuTensor,
) -> Vec<f32> {
    let y = ctx.zeros(&[dev.bound, H]);
    grouped_gemm(ctx, arm, &ew.dn_ptrs, dev, rot_fed, &y, H, DK);
    let h = ctx.dl(&y);
    ctx.free(y);
    unscatter(&h, &dev.inv_h, H)
}

fn pad_act(act_slot: &[f32]) -> Vec<f32> {
    let slots = act_slot.len() / INTER;
    let mut out = vec![0f32; slots * DK];
    for s in 0..slots {
        out[s * DK..s * DK + INTER].copy_from_slice(&act_slot[s * INTER..(s + 1) * INTER]);
    }
    out
}

fn expert_routes_xts(
    ctx: &mut Ctx,
    layer: usize,
    fmt: &str,
    ew: &ExpertW,
    dev: &Dev,
    td: &Path,
    act_slot: &[f32],
    ids_h: &[i32],
) {
    let t = dev.t;
    let slots = dev.slots;
    let mut y_gu_t = read_f32_file(&td.join("y_gu.f32"));
    let mut y_dn_t = read_f32_file(&td.join("y_dn.f32"));
    let mut y_blk_t = read_f32_file(&td.join("y_blk.f32"));
    y_gu_t.truncate(slots * 2 * INTER);
    y_dn_t.truncate(slots * H);
    y_blk_t.truncate(t * H);

    // (a) scalar decode chain over all tokens.
    let t0 = std::time::Instant::now();
    let (gu, blk) = chain_scalar_xts(ctx, ew, &dev.x, &dev.ids, &dev.w, t);
    ctx.sync();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let gu_h = ctx.dl(&gu);
    let blk_h = ctx.dl(&blk);
    // Bitwise batch-1 identity of the token-batched chain (decode arithmetic is per row).
    let mut ident = true;
    for &tok in &[0usize, 1, t / 2, t - 1] {
        let (g1, b1) = chain_scalar_xts(
            ctx,
            ew,
            &dev.x.sub_offset(tok * H, H),
            &dev.ids.sub_offset(tok * TOPK, TOPK),
            &dev.w.sub_offset(tok * TOPK, TOPK),
            1,
        );
        let bh = ctx.dl(&b1);
        let gh = ctx.dl(&g1);
        ident &= bh
            .iter()
            .zip(&blk_h[tok * H..(tok + 1) * H])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        ident &= gh
            .iter()
            .zip(&gu_h[tok * TOPK * 2 * INTER..(tok + 1) * TOPK * 2 * INTER])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        ctx.free(g1);
        ctx.free(b1);
    }
    let det = json!({"chain": "rotate_x_mq_awq_topk -> gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded(gate_up) -> ffn_activation_rows_f32(FfnAwq::PerExpert) -> rotate_x_mq_batched(1280) -> expanded down -> ffn_moe_combine_f32(Rank)", "batch1_bitwise_identical_tokens_0_1_mid_last": ident});
    ctx.scored(
        layer,
        fmt,
        "expert.gate_up",
        "scalar_decode",
        &gu_h,
        &y_gu_t,
        slots,
        2 * INTER,
        det.clone(),
        Some(ids_h),
        ms,
    );
    ctx.scored(
        layer,
        fmt,
        "expert.block",
        "scalar_decode",
        &blk_h,
        &y_blk_t,
        t,
        H,
        det,
        None,
        ms,
    );
    ctx.free(gu);
    ctx.free(blk);

    // Teacher-fed down: pad 1152 -> 1280 (exact zeros), per-slot AWQ + FWHT, expanded down GEMV.
    let act_pad = ctx.up_f32(&pad_act(act_slot), &[slots, DK]);
    let rot_fed = dn_rows_xts(ctx, ew, &act_pad, &dev.ids, slots);
    {
        let dexp = ctx.zeros(&[slots, H]);
        let t0 = std::time::Instant::now();
        ok(
            ctx.gpu.gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded(
                &ew.dn_ptrs,
                &dev.ids,
                &rot_fed,
                &dexp,
                H,
                DK,
                TOPK,
                t,
            ),
            "fed down gemv",
        );
        ctx.sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let h = ctx.dl(&dexp);
        ctx.scored(layer, fmt, "expert.down_fed", "scalar_decode", &h, &y_dn_t, slots, H, json!({"input": "captured teacher post-SiTU rows, padded, per-slot AWQ + FWHT (rotate_x_mq_awq_topk top_k=1)"}), Some(ids_h), ms);
        ctx.free(dexp);
    }

    // Grouped arms with the per-slot AWQ producer.
    let rows_gu = gu_rows_xts(ctx, ew, &dev.x, &dev.ids, t);
    let arch = ctx.gpu.arch.clone();
    for &arm in expert_tiers(&arch) {
        let t0 = std::time::Instant::now();
        let (gu_s, blk_s, det) = chain_grouped(ctx, arm, ew, dev, &rows_gu);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        ctx.scored(
            layer,
            fmt,
            "expert.gate_up",
            arm.name(),
            &gu_s,
            &y_gu_t,
            slots,
            2 * INTER,
            det.clone(),
            Some(ids_h),
            ms,
        );
        ctx.scored(
            layer,
            fmt,
            "expert.block",
            arm.name(),
            &blk_s,
            &y_blk_t,
            t,
            H,
            det,
            None,
            ms,
        );
        let t0 = std::time::Instant::now();
        let dn = fed_down_grouped(ctx, arm, ew, dev, &rot_fed);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        ctx.scored(
            layer,
            fmt,
            "expert.down_fed",
            arm.name(),
            &dn,
            &y_dn_t,
            slots,
            H,
            json!({"input": "captured teacher post-SiTU rows, per-slot AWQ + FWHT, x_row_div=1"}),
            Some(ids_h),
            ms,
        );
        if arm == Grp::A8 {
            let t0 = std::time::Instant::now();
            let fused = chain_grouped_a8_fused(ctx, ew, dev, &rows_gu);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let launcher_admits = fused_down_producer_admitted(&arch);
            match (fused, launcher_admits) {
                (Ok(fused), true) => {
                    let same = fused
                        .iter()
                        .zip(&blk_s)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    ctx.scored(layer, fmt, "expert.block", "grouped_a8_fused", &fused, &y_blk_t, t, H, json!({"producer": "ffn_activation_grouped_rotate_i8_f32 (SiTU + awq_table + FWHT + block_i8_128)", "bitwise_equal_to_grouped_a8_block": same}), None, ms);
                    if same {
                        ctx.passes += 1;
                    } else {
                        ctx.fails += 1;
                        ctx.unscored(
                            Some(layer),
                            fmt,
                            "expert.block",
                            "grouped_a8_fused",
                            "FAIL",
                            "fused producer block differs from the split chain",
                        );
                    }
                }
                (Err(e), false) => {
                    // The launcher refuses this card by name; that refusal is the contract.
                    let named =
                        e.contains("ffn_activation_grouped_rotate_i8_f32") && e.contains(" only");
                    gates::verdict(
                        ctx,
                        "expert.block",
                        "grouped_a8_fused",
                        named,
                        json!({"expected": "named refusal", "error": e, "arch": arch}),
                    );
                }
                (Ok(_), false) => gates::verdict(
                    ctx,
                    "expert.block",
                    "grouped_a8_fused",
                    false,
                    json!({"why": "launcher ran on a card it is not admitted on", "arch": arch}),
                ),
                (Err(e), true) => gates::verdict(
                    ctx,
                    "expert.block",
                    "grouped_a8_fused",
                    false,
                    json!({"why": "admitted launcher failed", "error": e, "arch": arch}),
                ),
            }
        }
    }
    ctx.free(rows_gu);
    ctx.free(rot_fed);
    ctx.free(act_pad);
}

fn expert_routes_a(
    ctx: &mut Ctx,
    layer: usize,
    fmt: &str,
    ew: &ExpertW,
    dev: &Dev,
    td: &Path,
    act_slot: &[f32],
    ids_h: &[i32],
) {
    let t = dev.t;
    let slots = dev.slots;
    let mut y_gu_t = read_f32_file(&td.join("y_gu.f32"));
    let mut y_dn_t = read_f32_file(&td.join("y_dn.f32"));
    let mut y_blk_t = read_f32_file(&td.join("y_blk.f32"));
    y_gu_t.truncate(slots * 2 * INTER);
    y_dn_t.truncate(slots * H);
    y_blk_t.truncate(t * H);
    let xrot = ctx.zeros(&[t, H]);
    ok(ctx.gpu.rotate_x_mq_batched(&dev.x, &xrot, H, t), "rotate");
    for arm in ["inc_batch", "inc_scalar"] {
        let gate = ctx.zeros(&[slots, INTER]);
        let up = ctx.zeros(&[slots, INTER]);
        let act = ctx.zeros(&[slots, DK]);
        let rot = ctx.zeros(&[slots, DK]);
        let dexp = ctx.zeros(&[slots, H]);
        let out = ctx.zeros(&[t, H]);
        let t0 = std::time::Instant::now();
        let act_cfg = situ_cfg(&ctx.cfg);
        if arm == "inc_batch" {
            ok(
                ctx.gpu.gemv_hfq4g256_moe_gate_up_k8_indexed_batched(
                    &ew.gu_ptrs,
                    &dev.ids,
                    &xrot,
                    &gate,
                    &up,
                    2 * INTER,
                    H,
                    TOPK,
                    t,
                ),
                "inc gate_up",
            );
            ok(
                ctx.gpu.ffn_activation_rows_f32(&FfnActivationRows {
                    activation: act_cfg,
                    gate: &gate,
                    gate_offset: 0,
                    gate_ld: INTER,
                    up: &up,
                    up_offset: 0,
                    up_ld: INTER,
                    out: &act,
                    rows: slots,
                    logical_n: INTER,
                    phys_n: DK,
                    round_inputs: false,
                    round_output: false,
                    awq: FfnAwq::None,
                }),
                "inc situ",
            );
            ok(
                ctx.gpu.rotate_x_mq_batched(&act, &rot, DK, slots),
                "rotate 1280",
            );
            ok(
                ctx.gpu.gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded(
                    &ew.dn_ptrs,
                    &dev.ids,
                    &rot,
                    &dexp,
                    H,
                    DK,
                    TOPK,
                    t,
                ),
                "inc down",
            );
            ok(
                ctx.gpu.ffn_moe_combine_f32(&MoeCombine {
                    order: CombineOrder::Rank,
                    round_expert_outputs: false,
                    round_routed_sum: false,
                    round_final: false,
                    down_rows: &dexp,
                    row_of_slot: None,
                    topk_indices: &dev.ids,
                    topk_weights: &dev.w,
                    shared: None,
                    routed_out: None,
                    out: &out,
                    rows: t,
                    hidden: H,
                    top_k: TOPK,
                    n_experts: E,
                }),
                "combine",
            );
        } else {
            for i in 0..t {
                let xr = xrot.sub_offset(i * H, H);
                let iv = dev.ids.sub_offset(i * TOPK, TOPK);
                let gv = gate.sub_offset(i * TOPK * INTER, TOPK * INTER);
                let uv = up.sub_offset(i * TOPK * INTER, TOPK * INTER);
                let av = act.sub_offset(i * TOPK * DK, TOPK * DK);
                let rv = rot.sub_offset(i * TOPK * DK, TOPK * DK);
                let dv = dexp.sub_offset(i * TOPK * H, TOPK * H);
                ok(
                    ctx.gpu.gemv_hfq4g256_moe_gate_up_k8_indexed_batched(
                        &ew.gu_ptrs,
                        &iv,
                        &xr,
                        &gv,
                        &uv,
                        2 * INTER,
                        H,
                        TOPK,
                        1,
                    ),
                    "inc gate_up",
                );
                ok(
                    ctx.gpu.ffn_activation_rows_f32(&FfnActivationRows {
                        activation: act_cfg,
                        gate: &gv,
                        gate_offset: 0,
                        gate_ld: INTER,
                        up: &uv,
                        up_offset: 0,
                        up_ld: INTER,
                        out: &av,
                        rows: TOPK,
                        logical_n: INTER,
                        phys_n: DK,
                        round_inputs: false,
                        round_output: false,
                        awq: FfnAwq::None,
                    }),
                    "inc situ",
                );
                ok(
                    ctx.gpu.rotate_x_mq_batched(&av, &rv, DK, TOPK),
                    "rotate 1280",
                );
                ok(
                    ctx.gpu.gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded(
                        &ew.dn_ptrs,
                        &iv,
                        &rv,
                        &dv,
                        H,
                        DK,
                        TOPK,
                        1,
                    ),
                    "inc down",
                );
                let wv = dev.w.sub_offset(i * TOPK, TOPK);
                let ov = out.sub_offset(i * H, H);
                ok(
                    ctx.gpu.ffn_moe_combine_f32(&MoeCombine {
                        order: CombineOrder::Rank,
                        round_expert_outputs: false,
                        round_routed_sum: false,
                        round_final: false,
                        down_rows: &dv,
                        row_of_slot: None,
                        topk_indices: &iv,
                        topk_weights: &wv,
                        shared: None,
                        routed_out: None,
                        out: &ov,
                        rows: 1,
                        hidden: H,
                        top_k: TOPK,
                        n_experts: E,
                    }),
                    "combine",
                );
            }
        }
        ctx.sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let gh = ctx.dl(&gate);
        let uh = ctx.dl(&up);
        let mut gu = vec![0f32; slots * 2 * INTER];
        for s in 0..slots {
            gu[s * 2 * INTER..s * 2 * INTER + INTER]
                .copy_from_slice(&gh[s * INTER..(s + 1) * INTER]);
            gu[s * 2 * INTER + INTER..(s + 1) * 2 * INTER]
                .copy_from_slice(&uh[s * INTER..(s + 1) * INTER]);
        }
        let blk = ctx.dl(&out);
        let det = json!({"chain": "incumbent: rotate_x_mq_batched -> gemv_hfq4g256_moe_gate_up_k8_indexed_batched (qt13) -> ffn_activation_rows_f32 -> rotate_x_mq_batched(1280) -> gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded (runtime-repacked qt44 down, pilot a-down-rt) -> Rank combine", "batch": if arm == "inc_batch" { "token-batched" } else { "one token per launch (scalar decode)" }});
        ctx.scored(
            layer,
            fmt,
            "expert.gate_up",
            arm,
            &gu,
            &y_gu_t,
            slots,
            2 * INTER,
            det.clone(),
            Some(ids_h),
            ms,
        );
        ctx.scored(
            layer,
            fmt,
            "expert.block",
            arm,
            &blk,
            &y_blk_t,
            t,
            H,
            det,
            None,
            ms,
        );
        for tt in [gate, up, act, rot, dexp, out] {
            ctx.free(tt);
        }
    }
    // Teacher-fed down through the incumbent repacked down (no AWQ).
    let act_pad = ctx.up_f32(&pad_act(act_slot), &[slots, DK]);
    let rot_fed = ctx.zeros(&[slots, DK]);
    ok(
        ctx.gpu.rotate_x_mq_batched(&act_pad, &rot_fed, DK, slots),
        "rotate fed",
    );
    let dexp = ctx.zeros(&[slots, H]);
    ok(
        ctx.gpu.gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded(
            &ew.dn_ptrs,
            &dev.ids,
            &rot_fed,
            &dexp,
            H,
            DK,
            TOPK,
            t,
        ),
        "fed down",
    );
    let h = ctx.dl(&dexp);
    ctx.scored(
        layer,
        fmt,
        "expert.down_fed",
        "inc_batch",
        &h,
        &y_dn_t,
        slots,
        H,
        json!({"input": "captured teacher post-SiTU rows, padded, plain FWHT"}),
        Some(ids_h),
        0.0,
    );
    for tt in [act_pad, rot_fed, dexp, xrot] {
        ctx.free(tt);
    }
    for arm in ["grouped_wonly", "grouped_a8", "grouped_a4", "grouped_fp8"] {
        ctx.unscored(
            Some(layer), fmt, "expert.*", arm, "not_applicable",
            "incumbent A experts are asymmetric qt13 gate_up (no AWQ sidecars, mq4v2.symmetric absent): grouped sym A8/A4/FP8 launchers require symmetric qt44 and wmma_k2 needs the qt44 v2 layout",
        );
    }
}

fn layer_run(
    ctx: &mut Ctx,
    hfq: &HfqFile,
    layer: usize,
    teacher_dir: &Path,
    check_dir: &Path,
    a_down_rt: &Path,
    only: &[String],
) {
    let td = layer_dir(teacher_dir, layer);
    let tmeta = read_json(&td.join("meta.json"));
    let fmt = tmeta["formats"]["w13"].as_str().unwrap_or("?").to_string();
    eprintln!("== layer {layer} source {fmt} ==");
    let want = |s: &str| only.is_empty() || only.iter().any(|o| o == s);
    let idx = read_json(&check_dir.join(format!("L{layer:02}.index.json")));
    let p = format!("model.llm.layers.{layer}.");
    let mut sym_all = true;

    // Dense.
    if want("dense") {
        let lim = ctx.tok_limit;
        for (tag, wname, m, k, site) in [
            ("q", "attn.wq_du.weight", EATTN, H, "q"),
            ("k", "attn.wk_dv.weight", 1024, H, "k"),
            ("v", "attn.wv_dv.weight", 1024, H, "v"),
            ("wr", "attn.wr_du.weight", 384, H, "q"),
            ("gate", "attn.gate_attn.weight", EATTN, H, "q"),
            ("o", "attn.wo_ud.weight", H, EATTN, "attn_out"),
        ] {
            let d = upload_dense(ctx, hfq, &format!("{p}{wname}"), m, k, &mut sym_all);
            let s = &idx["sites"][site];
            let n = (s["rows"].as_u64().unwrap() as usize).min(lim);
            let mut x = read_f32_file(&check_dir.join(s["file"].as_str().unwrap()));
            x.truncate(n * k);
            let mut teacher = read_f32_file(&td.join(format!("y_{tag}.f32")));
            teacher.truncate(n * m);
            let name = match tag {
                "q" => "dense.wq",
                "k" => "dense.wk",
                "v" => "dense.wv",
                "wr" => "dense.wr(rel)",
                "gate" => "dense.gate_attn",
                _ => "dense.wo",
            };
            dense_routes(ctx, layer, &fmt, name, &d, &x, n, &teacher);
            free_dense(ctx, d);
        }
        // Router: A is qt44, XTS keeps F16 from source.
        let rn = format!("{p}mlp.gate.weight");
        let (ri, _) = tensor_bytes(hfq, &rn);
        let d = upload_dense(ctx, hfq, &rn, E, H, &mut sym_all);
        let mut xt = read_f32_file(&td.join("x_tok.f32"));
        xt.truncate(ctx.tok_limit.min(xt.len() / H) * H);
        let n = xt.len() / H;
        let mut teacher = read_f32_file(&td.join("y_router.f32"));
        teacher.truncate(n * E);
        let site = if ri.quant_type == 1 {
            "router.f16"
        } else {
            "router.qt44"
        };
        dense_routes(ctx, layer, &fmt, site, &d, &xt, n, &teacher);
        free_dense(ctx, d);
    }

    // Experts.
    if want("experts") {
        let mut x_tok = read_f32_file(&td.join("x_tok.f32"));
        let mut ids = read_i32_file(&td.join("ids.i32"));
        let mut w = read_f32_file(&td.join("w.f32"));
        let mut act_slot = read_f32_file(&td.join("act_slot.f32"));
        let nt = ctx.tok_limit.min(x_tok.len() / H);
        x_tok.truncate(nt * H);
        ids.truncate(nt * TOPK);
        w.truncate(nt * TOPK);
        act_slot.truncate(nt * TOPK * INTER);
        let ew = upload_experts(ctx, hfq, layer, a_down_rt);
        if ctx.xts {
            ctx.sym_verdict = Some(ctx.sym_verdict.unwrap_or(true) && ew.sym);
            assert!(ew.sym, "L{layer}: XTS expert headers not all symmetric");
        }
        let dev = make_dev(ctx, &x_tok, &ids, &w);
        eprintln!(
            "  experts uploaded: tokens {} slots {} bound {}",
            dev.t, dev.slots, dev.bound
        );
        if ctx.xts {
            expert_routes_xts(ctx, layer, &fmt, &ew, &dev, &td, &act_slot, &ids);
        } else {
            expert_routes_a(ctx, layer, &fmt, &ew, &dev, &td, &act_slot, &ids);
        }
        free_dev(ctx, dev);
        free_experts(ctx, ew);
    }
}

fn unembed_run(ctx: &mut Ctx, hfq: &HfqFile, ue_dir: &Path, check_dir: &Path) {
    let meta = read_json(&ue_dir.join("meta.json"));
    let nrows = meta["rows"].as_u64().unwrap() as usize;
    let nin_all = meta["inputs"].as_u64().unwrap() as usize;
    let nin = nin_all.min(ctx.tok_limit);
    let rows = unembed_rows(201024, nrows);
    let (info, data) = tensor_bytes(hfq, "model.llm.unembed.weight");
    assert_eq!(info.quant_type, 44);
    let stride = H / 256 * 136;
    let mut sub = Vec::with_capacity(nrows * stride);
    for &r in &rows {
        sub.extend_from_slice(&data[r * stride..(r + 1) * stride]);
    }
    let sym = qt44_symmetric(&sub);
    let buf = ok(ctx.gpu.upload_raw(&sub, &[sub.len()]), "unembed subset");
    let d = DenseW {
        w: WeightTensor {
            buf,
            gpu_dtype: DType::MQ4G256V2,
            m: nrows,
            k: H,
            row_stride: stride,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        },
        sym,
        qt: 44,
        awq: false,
    };
    let idx = read_json(&check_dir.join("L20.index.json"));
    let q = &idx["sites"]["q"];
    let x_all = read_f32_file(&check_dir.join(q["file"].as_str().unwrap()));
    let mut teacher = read_f32_file(&ue_dir.join("y.f32"));
    teacher.truncate(nin * nrows);
    eprintln!("== unembed subset ({nrows} rows, symmetric headers: {sym}) ==");
    dense_routes(
        ctx,
        20,
        "bf16",
        "dense.unembed_subset",
        &d,
        &x_all[..nin * H],
        nin,
        &teacher,
    );
    free_dense(ctx, d);
}

/// Exact cards this harness exercises. Every tier table below is keyed by the exact arch string;
/// any other card is refused, never mapped onto a neighbour's tiers.
const CARDS: [&str; 3] = ["gfx1100", "gfx1151", "gfx1201"];

fn open_ctx(a: &[String]) -> (Ctx, HfqFile, Vec<usize>) {
    let label = arg(a, "--label", "");
    let path = arg(a, "--artifact", "");
    let out_path = arg(a, "--out", "");
    let layers = parse_layers(&arg(a, "--layers", "5,6,20"));
    let hfq = ok(HfqFile::open(Path::new(&path)), "open artifact");
    let cfg = ok(
        Inkling2Config::from_metadata_json(&hfq.metadata_json),
        "config",
    );
    let xts = cfg.mq4_layout.is_xts();
    assert_eq!(
        (cfg.n_embd, cfg.inter, cfg.n_experts, cfg.n_expert_used),
        (H, INTER, E, TOPK)
    );
    let gpu = ok(Gpu::init_with_device(0), "Gpu::init_with_device");
    if !CARDS.contains(&gpu.arch.as_str()) {
        die::<()>(format!(
            "needs one of {CARDS:?} (exact arch), got {}",
            gpu.arch
        ));
    }
    if gpu.arch != "gfx1201" && !xts {
        die::<()>(format!(
            "{}: only the typed-XTS artifact is supported off gfx1201",
            gpu.arch
        ));
    }
    let sha_file = format!("{path}.sha256");
    let artifact_sha256 = std::fs::read_to_string(&sha_file)
        .ok()
        .and_then(|s| s.split_whitespace().next().map(String::from))
        .unwrap_or_else(|| "unrecorded".into());
    let default_iu4 = gpu.flags.iu4_prefill;
    let default_a8 = gpu.flags.a8_prefill;
    let default_fp8 = gpu.flags.gfx12_mq4v2_fp8_resid;
    let ctx_default_gfx11_a8 = gpu.flags.gfx11_a8_prefill;
    // The XTS loader sets the device flag for a certified typed layout; mirror it. Legacy A leaves it as loaded.
    let sym_flag_default = gpu.mq4v2_symmetric;
    let out = ok(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&out_path),
        "open out",
    );
    let mut ctx = Ctx {
        gpu,
        label,
        artifact_path: path.clone(),
        artifact_sha256,
        binary_md5: exe_md5(),
        out,
        xts,
        sym_verdict: None,
        cfg,
        default_iu4,
        default_a8,
        default_gfx11_a8: ctx_default_gfx11_a8,
        default_fp8_resid: default_fp8,
        job: std::env::var("FABRIC_JOB_ID")
            .or_else(|_| std::env::var("FABRIC_JOB"))
            .unwrap_or_else(|_| arg(a, "--job", "unknown")),
        ablate_awq: has(a, "--ablate-awq"),
        tok_limit: arg(a, "--tokens", "0")
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .unwrap_or(usize::MAX),
        passes: 0,
        fails: 0,
    };
    ctx.gpu.mq4v2_symmetric = xts;
    eprintln!(
        "artifact {} ({}): arch {} xts={xts}, device flag mq4v2_symmetric {} -> {}; defaults iu4_prefill={:?} a8_prefill={} gfx11_a8_prefill={} fp8_resid={}",
        ctx.label, path, ctx.gpu.arch, sym_flag_default, ctx.gpu.mq4v2_symmetric, default_iu4, default_a8, ctx.gpu.flags.gfx11_a8_prefill, default_fp8
    );
    ctx.rec(None, "-", "run", "header", json!({"status": "info", "xts": xts, "hfq_mq4v2_symmetric": hfq.mq4v2_symmetric(),
        "gpu_mq4v2_symmetric_set_to": xts, "default_flags": {"iu4_prefill": default_iu4, "a8_prefill": default_a8, "gfx11_a8_prefill": ctx.gpu.flags.gfx11_a8_prefill, "gfx12_mq4v2_fp8_resid": default_fp8},
        "situ": {"gate_beta": ctx.cfg.situ_beta, "value_beta": ctx.cfg.situ_linear_beta}, "layers": layers,
        "dense_tiers": dense_tiers(&ctx.gpu.arch).iter().map(|t| t.name()).collect::<Vec<_>>(),
        "expert_tiers": expert_tiers(&ctx.gpu.arch).iter().map(|t| t.name()).collect::<Vec<_>>(),
        "capability_eval": {
            "iu4_prefill_enabled": ctx.gpu.flags.iu4_prefill_enabled(),
            "a8_prefill_enabled_default": ctx.gpu.flags.a8_prefill_enabled(),
            "moe_sym_iu4_requested": ctx.gpu.moe_sym_iu4_requested(),
            "moe_sym_iu4_disabled": ctx.gpu.moe_sym_iu4_disabled(),
            "qwen4_moe_sym_iu4_requested": ctx.gpu.qwen4_moe_sym_iu4_requested(),
            "qwen4_moe_down_a8_requested": ctx.gpu.qwen4_moe_down_a8_requested(),
            "hipcc_extra_flags": ctx.gpu.flags.hipcc_extra_flags.clone(),
        },
        "ablate_awq": ctx.ablate_awq, "tokens_limit": if ctx.tok_limit == usize::MAX { Value::Null } else { json!(ctx.tok_limit) }, "argv": a}));
    (ctx, hfq, layers)
}

/// Process exit after a run: non-zero when any recorded gate FAILed.
fn finish(ctx: &mut Ctx, what: &str) {
    let (p, f) = (ctx.passes, ctx.fails);
    ctx.rec(
        None,
        "-",
        what,
        "summary",
        json!({"status": if f == 0 { "pass" } else { "FAIL" }, "passes": p, "fails": f}),
    );
    eprintln!("{what}: {p} pass, {f} FAIL");
    if f > 0 {
        std::process::exit(1);
    }
}

fn run_main(a: &[String]) {
    let teacher_dir = PathBuf::from(arg(a, "--teacher-dir", ""));
    let check_dir = PathBuf::from(arg(a, "--check-dir", ""));
    let a_down_rt = PathBuf::from(arg(
        a,
        "--a-down-rt",
        "/home/kaden/qcal/release-0.5.0/inkling/speed/sym-expert/weights",
    ));
    let only: Vec<String> = arg(a, "--only", "")
        .split(',')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    let (mut ctx, hfq, layers) = open_ctx(a);
    for &layer in &layers {
        layer_run(
            &mut ctx,
            &hfq,
            layer,
            &teacher_dir,
            &check_dir,
            &a_down_rt,
            &only,
        );
    }
    let ue = arg(a, "--unembed-dir", "");
    if !ue.is_empty() && (only.is_empty() || only.iter().any(|o| o == "unembed")) {
        unembed_run(&mut ctx, &hfq, Path::new(&ue), &check_dir);
    }
    finish(&mut ctx, "run");
}

fn gates_main(a: &[String]) {
    let only: Vec<String> = arg(a, "--only", "")
        .split(',')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    let (mut ctx, hfq, layers) = open_ctx(a);
    gates::run(&mut ctx, &hfq, layers[0], &only, a);
    finish(&mut ctx, "gates");
}

// ───────────────────────── gates: byte / tier micro-gates (slice 2C) ─────────────────────────
//
// `gates` runs on the exact card it is started on (gfx1100, gfx1151, gfx1201) with the real
// artifact's weights, AWQ sidecars and deterministic activations. Every gate is a hard pass/fail
// (the process exits non-zero when any FAIL was recorded); a tier the card does not support is
// not run and not recorded, never reported as a pass. Where a kernel is `P` (portable HIP source),
// the bitwise control is the pre-fusion chain (`CTRL_SRC`, the `ink_pf_*` kernels of
// 70a12c5e71^) or the in-tree scalar / standalone-quantizer path, on the same card.
#[allow(unused_imports)]
mod gates {
    use super::*;
    use hip_bridge::KernargBlob;
    use hipfire_dispatch::pipeline::{
        grouped_qt44_gemm_prepared, grouped_qt44_gemm_tier, GroupedQt44Tables, PrefillActTier,
    };
    use rdna_compute::inkling2_fuse::{FzRow, FzTarget, Inkling2FzMixNormRot};
    use rdna_compute::inkling2_fuse_post::{FzKv16, Inkling2DecodeAddr, Inkling2FzAttnPost};
    use rdna_compute::inkling2_fuse_q8::fz_q8_bytes;
    use sha2::{Digest, Sha256};
    use std::ffi::c_void;

    pub const GATES_SCHEMA: &str = "hipfire.inkling2.xts_route_gates.v1";

    // ── deterministic data ──

    pub struct Rng(pub u64);

    impl Rng {
        pub fn u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        pub fn unit(&mut self) -> f32 {
            (self.u32() as f64 / 4294967296.0) as f32
        }
        pub fn gauss(&mut self) -> f32 {
            let u1 = self.unit().max(1e-7);
            let u2 = self.unit();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    /// `n x k` activations: unit gaussians, every 37th channel an outlier (x16), like the
    /// post-norm hidden rows the projections see.
    pub fn acts(n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng(seed);
        (0..n * k)
            .map(|i| {
                let g = r.gauss();
                if (i % k) % 37 == 5 {
                    16.0 * g
                } else {
                    g
                }
            })
            .collect()
    }

    /// Positive per-channel scales near 1 (gammas, AWQ stand-ins where the real sidecar is not used).
    pub fn scales(n: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng(seed);
        (0..n).map(|_| 0.5 + 1.5 * r.unit()).collect()
    }

    pub fn sha_f32(v: &[f32]) -> String {
        let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        sha_bytes(b)
    }

    pub fn sha_bytes(b: &[u8]) -> String {
        let d = Sha256::digest(b);
        d.iter().take(8).map(|x| format!("{x:02x}")).collect()
    }

    /// `(mismatching words, first mismatch index)` of two F32 buffers by bit pattern.
    pub fn bit_diff(a: &[f32], b: &[f32]) -> (usize, Option<usize>) {
        if a.len() != b.len() {
            return (usize::MAX, Some(0));
        }
        let mut n = 0;
        let mut first = None;
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            if x.to_bits() != y.to_bits() {
                n += 1;
                first.get_or_insert(i);
            }
        }
        (n, first)
    }

    pub fn byte_diff(a: &[u8], b: &[u8]) -> (usize, Option<usize>) {
        if a.len() != b.len() {
            return (usize::MAX, Some(0));
        }
        let mut n = 0;
        let mut first = None;
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            if x != y {
                n += 1;
                first.get_or_insert(i);
            }
        }
        (n, first)
    }

    pub fn verdict(ctx: &mut Ctx, site: &str, route: &str, pass: bool, mut body: Value) {
        let o = body.as_object_mut().unwrap();
        o.insert("status".into(), json!(if pass { "pass" } else { "FAIL" }));
        if pass {
            ctx.passes += 1;
        } else {
            ctx.fails += 1;
        }
        ctx.rec(None, "gates", site, route, body);
    }

    /// Bitwise verdict of an F32 buffer pair.
    pub fn bits_verdict(
        ctx: &mut Ctx,
        site: &str,
        route: &str,
        got: &[f32],
        want: &[f32],
        mut extra: Value,
    ) {
        let (bad, first) = bit_diff(got, want);
        let o = extra.as_object_mut().unwrap();
        o.insert("kind".into(), json!("bitwise_f32"));
        o.insert("words".into(), json!(want.len()));
        o.insert("mismatching_words".into(), json!(bad));
        o.insert("first_mismatch".into(), json!(first));
        o.insert("sha_got".into(), json!(sha_f32(got)));
        verdict(ctx, site, route, bad == 0 && !want.is_empty(), extra);
    }

    pub fn bytes_verdict(
        ctx: &mut Ctx,
        site: &str,
        route: &str,
        got: &[u8],
        want: &[u8],
        mut extra: Value,
    ) {
        let (bad, first) = byte_diff(got, want);
        let o = extra.as_object_mut().unwrap();
        o.insert("kind".into(), json!("bitwise_bytes"));
        o.insert("bytes".into(), json!(want.len()));
        o.insert("mismatching_bytes".into(), json!(bad));
        o.insert("first_mismatch".into(), json!(first));
        o.insert("sha_got".into(), json!(sha_bytes(got)));
        verdict(ctx, site, route, bad == 0 && !want.is_empty(), extra);
    }

    /// Run `f` collecting the symbols of every funnel launch it makes (consecutive repeats
    /// collapsed, with counts).
    pub fn traced<T>(ctx: &mut Ctx, f: impl FnOnce(&mut Ctx) -> T) -> (T, Vec<String>) {
        rdna_compute::profile::start_launches();
        let r = f(ctx);
        ctx.sync();
        let ents = rdna_compute::profile::stop_launches().unwrap_or_default();
        let mut out: Vec<(String, usize)> = Vec::new();
        for e in ents {
            match out.last_mut() {
                Some((k, n)) if *k == e.kernel => *n += 1,
                _ => out.push((e.kernel, 1)),
            }
        }
        (
            r,
            out.into_iter()
                .map(|(k, n)| if n > 1 { format!("{k} x{n}") } else { k })
                .collect(),
        )
    }

    pub fn dl_bytes_at(ctx: &mut Ctx, ptr: *mut c_void, bytes: usize) -> Vec<u8> {
        let t = ok(ctx.gpu.zeros(&[bytes], DType::Raw), "sidecar copy alloc");
        ctx.sync();
        // SAFETY: `ptr` is a live device allocation of at least `bytes` bytes owned by the
        // scratch of `ctx.gpu`; `t` is a disjoint tensor of `bytes` bytes.
        unsafe {
            ok(
                ctx.gpu
                    .hip
                    .memcpy_dtod_raw(t.buf.as_ptr(), ptr as *const c_void, bytes),
                "sidecar dtod",
            );
        }
        ctx.sync();
        let v = ok(ctx.gpu.download_raw_bytes(&t), "sidecar download");
        ctx.free(t);
        v
    }

    /// Fill `bytes` device bytes at `ptr` with `val` (poison before a producer writes them).
    pub fn poison_at(ctx: &mut Ctx, ptr: *mut c_void, bytes: usize, val: u8) {
        let src = up_raw(ctx, &vec![val; bytes]);
        ctx.sync();
        // SAFETY: as in `dl_bytes_at`, reversed.
        unsafe {
            ok(
                ctx.gpu
                    .hip
                    .memcpy_dtod_raw(ptr, src.buf.as_ptr() as *const c_void, bytes),
                "poison dtod",
            );
        }
        ctx.sync();
        ctx.free(src);
    }

    pub fn up_raw(ctx: &mut Ctx, b: &[u8]) -> GpuTensor {
        ok(ctx.gpu.upload_raw(b, &[b.len()]), "upload_raw")
    }

    pub fn mq_signs(ctx: &mut Ctx) -> (*const c_void, *const c_void) {
        ok(ctx.gpu.ensure_mq_signs(), "mq signs");
        let s = &ctx.gpu.scratch;
        (
            s.mq_signs1.as_ref().unwrap().buf.as_ptr() as *const c_void,
            s.mq_signs2.as_ref().unwrap().buf.as_ptr() as *const c_void,
        )
    }

    pub fn p(t: &GpuTensor) -> *const c_void {
        t.buf.as_ptr() as *const c_void
    }

    // ── the pre-fusion (unfused) control kernels: `ink_pf_*` of 70a12c5e71^ ──

    const CTRL_MODULE: &str = "inkling2_gates_ctrl";
    const CTRL_SRC: &str = r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

extern "C" __global__ void ink_pf_conv_rows_f32(
    const float* __restrict__ cur, int cur_ld,
    const float* __restrict__ sw,
    const float* __restrict__ dyn_w, int dyn_ld,
    const float* __restrict__ state,
    float* __restrict__ out, int out_ld,
    int state_stride, int col_off, int channels,
    int dyn_heads, int head_dim, float inv_scale, int rows)
{
    const int ch = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int r = (int)blockIdx.y;
    if (ch >= channels || r >= rows) return;
    const float x0 = r >= 3 ? cur[(size_t)(r - 3) * cur_ld + ch]
                            : state[(size_t)r * state_stride + col_off + ch];
    const float x1 = r >= 2 ? cur[(size_t)(r - 2) * cur_ld + ch]
                            : state[(size_t)(r + 1) * state_stride + col_off + ch];
    const float x2 = r >= 1 ? cur[(size_t)(r - 1) * cur_ld + ch]
                            : state[(size_t)(r + 2) * state_stride + col_off + ch];
    const float xc = cur[(size_t)r * cur_ld + ch];
    float acc;
    if (dyn_heads == 0) {
        acc = x0 * sw[ch] + x1 * sw[channels + ch]
            + x2 * sw[channels * 2 + ch] + xc * sw[channels * 3 + ch];
    } else {
        const int h = ch / head_dim;
        const float* drow = dyn_w + (size_t)r * dyn_ld + (size_t)h * 4;
        acc = x0 * sw[ch] + x1 * sw[channels + ch]
            + x2 * sw[channels * 2 + ch] + xc * sw[channels * 3 + ch]
            + xc * drow[0] + x2 * drow[1] + x1 * drow[2] + x0 * drow[3];
    }
    out[(size_t)r * out_ld + ch] = (acc + xc) * inv_scale;
}

extern "C" __global__ void ink_pf_conv_state_f32(
    const float* __restrict__ cur, int cur_ld,
    float* __restrict__ state,
    int state_stride, int col_off, int channels, int rows)
{
    const int ch = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= channels) return;
    float seq[3];
    for (int i = 0; i < 3; ++i) {
        const int j = rows + i;
        seq[i] = j >= 3 ? cur[(size_t)(j - 3) * cur_ld + ch]
                        : state[(size_t)j * state_stride + col_off + ch];
    }
    state[col_off + ch] = seq[0];
    state[state_stride + col_off + ch] = seq[1];
    state[state_stride * 2 + col_off + ch] = seq[2];
}

struct Ptr6 { const float* p[6]; };
extern "C" __global__ void ink_pf_mix_rows_f32(
    Ptr6 st, int n_states,
    const float* __restrict__ query,
    float* __restrict__ out,
    int rows, int n_embd, float inv_sqrt_embd, float eps)
{
    const int b = (int)blockIdx.x;
    const int q = (int)blockIdx.y;
    const int t = threadIdx.x;
    if (b >= rows) return;
    __shared__ float sh[256];
    __shared__ float w[6];
    float inv[6];
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        inv[s] = 0.0f;
        if (s < n_states) {
            const float* xr = st.p[s] + (size_t)b * n_embd;
            float acc = 0.0f;
            for (int i = t; i < n_embd; i += blockDim.x) {
                const float v = xr[i];
                acc += v * v;
            }
            sh[t] = acc;
            __syncthreads();
            for (int s2 = blockDim.x >> 1; s2 > 0; s2 >>= 1) {
                if (t < s2) sh[t] += sh[t + s2];
                __syncthreads();
            }
            inv[s] = 1.0f / sqrtf(sh[0] / (float)n_embd + eps);
            __syncthreads();
        }
    }
    const float* qq = query + (size_t)q * n_embd;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < n_states) {
            const float* xr = st.p[s] + (size_t)b * n_embd;
            float acc = 0.0f;
            for (int i = t; i < n_embd; i += blockDim.x) {
                const float ns = xr[i] * inv[s];
                acc += ns * qq[i];
            }
            sh[t] = acc;
            __syncthreads();
            for (int s2 = blockDim.x >> 1; s2 > 0; s2 >>= 1) {
                if (t < s2) sh[t] += sh[t + s2];
                __syncthreads();
            }
            if (t == 0) w[s] = sh[0] * inv_sqrt_embd;
            __syncthreads();
        }
    }
    if (t == 0) {
        float mx = w[0];
        for (int s = 1; s < n_states; ++s) {
            if (w[s] > mx) mx = w[s];
        }
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            w[s] = expf(w[s] - mx);
            sum += w[s];
        }
        for (int s = 0; s < n_states; ++s) w[s] /= sum;
    }
    __syncthreads();
    float* oq = out + ((size_t)q * rows + b) * n_embd;
    for (int i = t; i < n_embd; i += blockDim.x) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 6; ++s) {
            if (s < n_states) {
                const float ns = st.p[s][(size_t)b * n_embd + i] * inv[s];
                acc += w[s] * ns;
            }
        }
        oq[i] = acc;
    }
}

extern "C" __global__ void ink_pf_l2_clip_rows_f32(
    float* __restrict__ rows_buf,
    const float* __restrict__ scale,
    int n_rows, int dim, int scale_rows,
    float threshold, int has_scale)
{
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int t = threadIdx.x;
    extern __shared__ float sh[];
    float v = rows_buf[r * dim + t];
    if (has_scale) v *= scale[(r % scale_rows) * dim + t];
    sh[t] = v * v;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        __syncthreads();
    }
    const float norm = sqrtf(sh[0]) + 1e-6f;
    float factor = threshold / norm;
    if (factor > 1.0f) factor = 1.0f;
    rows_buf[r * dim + t] = v * factor;
}

extern "C" __global__ void ink_pf_kv_stage_f16(
    const float* __restrict__ k, const float* __restrict__ v,
    _Float16* __restrict__ ks, _Float16* __restrict__ vs, int rows)
{
    const int idx = (int)(blockIdx.x * 256 + threadIdx.x);
    if (idx >= rows * 1024) return;
    const int r = idx >> 10;
    const int h = (idx >> 7) & 7;
    const int d = idx & 127;
    const size_t o = ((size_t)h * rows + r) * 128 + d;
    ks[o] = (_Float16)k[idx];
    vs[o] = (_Float16)v[idx];
}
"#;

    const CTRL_SYMBOLS: [&str; 5] = [
        "ink_pf_conv_rows_f32",
        "ink_pf_conv_state_f32",
        "ink_pf_mix_rows_f32",
        "ink_pf_l2_clip_rows_f32",
        "ink_pf_kv_stage_f16",
    ];

    pub fn ctrl_ensure(ctx: &mut Ctx) {
        for s in CTRL_SYMBOLS {
            ok(ctx.gpu.ensure_kernel_public(CTRL_MODULE, CTRL_SRC, s), s);
        }
    }

    pub fn launch(
        ctx: &mut Ctx,
        sym: &str,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        mut b: KernargBlob,
    ) {
        b.pad_to(16);
        ok(
            ctx.gpu
                .launch_kernel_blob(sym, grid, block, shared, b.as_mut_slice()),
            sym,
        );
    }

    /// Control `conv_rows`: conv of `cur [rows, channels]` plus (`advance`) the history advance of
    /// the same stream (as the pre-fusion launcher did), `dyn_w = Some((t, ld))` with `dyn_heads` heads.
    #[allow(clippy::too_many_arguments)]
    pub fn ctrl_conv_rows(
        ctx: &mut Ctx,
        cur: &GpuTensor,
        sw: &GpuTensor,
        dyn_w: Option<(&GpuTensor, usize)>,
        state: &GpuTensor,
        state_stride: usize,
        out: &GpuTensor,
        col_off: usize,
        channels: usize,
        dyn_heads: usize,
        inv_scale: f32,
        rows: usize,
        advance: bool,
    ) {
        let mut b = KernargBlob::new();
        b.push_ptr(p(cur));
        b.push_i32(channels as i32);
        b.push_ptr(p(sw));
        match dyn_w {
            Some((t, ld)) => {
                b.push_ptr(p(t));
                b.push_i32(ld as i32);
            }
            None => {
                b.push_ptr(std::ptr::null());
                b.push_i32(0);
            }
        }
        b.push_ptr(p(state));
        b.push_ptr(p(out));
        b.push_i32(channels as i32);
        b.push_i32(state_stride as i32);
        b.push_i32(col_off as i32);
        b.push_i32(channels as i32);
        b.push_i32(dyn_heads as i32);
        b.push_i32(128);
        b.push_f32(inv_scale);
        b.push_i32(rows as i32);
        let gx = channels.div_ceil(256) as u32;
        launch(
            ctx,
            "ink_pf_conv_rows_f32",
            [gx, rows as u32, 1],
            [256, 1, 1],
            0,
            b,
        );
        if advance {
            ctrl_conv_state(
                ctx,
                cur,
                channels,
                state,
                state_stride,
                col_off,
                channels,
                rows,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ctrl_conv_state(
        ctx: &mut Ctx,
        cur: &GpuTensor,
        cur_ld: usize,
        state: &GpuTensor,
        state_stride: usize,
        col_off: usize,
        channels: usize,
        rows: usize,
    ) {
        let mut s = KernargBlob::new();
        s.push_ptr(p(cur));
        s.push_i32(cur_ld as i32);
        s.push_ptr(p(state));
        s.push_i32(state_stride as i32);
        s.push_i32(col_off as i32);
        s.push_i32(channels as i32);
        s.push_i32(rows as i32);
        let gx = channels.div_ceil(256) as u32;
        launch(ctx, "ink_pf_conv_state_f32", [gx, 1, 1], [256, 1, 1], 0, s);
    }

    pub fn ctrl_clip(
        ctx: &mut Ctx,
        rows_buf: &GpuTensor,
        scale: Option<&GpuTensor>,
        n_rows: usize,
        dim: usize,
        scale_rows: usize,
        threshold: f32,
    ) {
        let mut b = KernargBlob::new();
        b.push_ptr(p(rows_buf));
        b.push_ptr(scale.map_or(std::ptr::null(), p));
        b.push_i32(n_rows as i32);
        b.push_i32(dim as i32);
        b.push_i32(scale_rows.max(1) as i32);
        b.push_f32(threshold);
        b.push_i32(scale.is_some() as i32);
        launch(
            ctx,
            "ink_pf_l2_clip_rows_f32",
            [n_rows as u32, 1, 1],
            [dim as u32, 1, 1],
            (dim * 4) as u32,
            b,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ctrl_mix_rows(
        ctx: &mut Ctx,
        states: &[&GpuTensor],
        query: &GpuTensor,
        out: &GpuTensor,
        rows: usize,
        e: usize,
        qr: usize,
        eps: f32,
    ) {
        let mut b = KernargBlob::new();
        for i in 0..6 {
            b.push_ptr(states.get(i).map_or(std::ptr::null(), |t| p(t)));
        }
        b.push_i32(states.len() as i32);
        b.push_ptr(p(query));
        b.push_ptr(p(out));
        b.push_i32(rows as i32);
        b.push_i32(e as i32);
        b.push_f32(1.0 / (e as f32).sqrt());
        b.push_f32(eps);
        launch(
            ctx,
            "ink_pf_mix_rows_f32",
            [rows as u32, qr as u32, 1],
            [256, 1, 1],
            0,
            b,
        );
    }

    // ── the production prefill kernels (`ink_pf_*` of gpu_prefill.rs, extracted verbatim) ──

    const PF_FILE: &str = include_str!("../src/gpu_prefill.rs");
    const PF_MODULE: &str = "inkling2_gates_pf";
    const PF_SYMBOLS: [&str; 5] = [
        "ink_pf_gemv_f32_rows",
        "ink_pf_gemv_h16w_rows",
        "ink_pf_kv_commit_f16",
        "ink_pf_rotate_awq_slots",
        "ink_pf_rotate_awq_slots_i8",
    ];

    pub fn pf_src() -> &'static str {
        let open = "const INKLING2_PF_HIP_SRC: &str = r#\"";
        let i = PF_FILE
            .find(open)
            .unwrap_or_else(|| die("gpu_prefill.rs: INKLING2_PF_HIP_SRC not found"))
            + open.len();
        let j = PF_FILE[i..]
            .find("\"#;")
            .unwrap_or_else(|| die("gpu_prefill.rs: INKLING2_PF_HIP_SRC unterminated"))
            + i;
        &PF_FILE[i..j]
    }

    pub fn pf_ensure(ctx: &mut Ctx) {
        for s in PF_SYMBOLS {
            ok(ctx.gpu.ensure_kernel_public(PF_MODULE, pf_src(), s), s);
        }
    }

    /// Per-expert AWQ tables of one layer on the device (`[n_experts]` u64 pointer tables).
    pub struct AwqTabs {
        pub gu_ptrs: GpuTensor,
        pub dn_ptrs: GpuTensor,
        pub bufs: Vec<GpuTensor>,
    }

    pub fn awq_tabs(ctx: &mut Ctx, hfq: &HfqFile, layer: usize, ones: bool) -> AwqTabs {
        let pfx = format!("model.llm.layers.{layer}.");
        let mut gu: Vec<f32> = Vec::new();
        let mut dn: Vec<f32> = Vec::new();
        for e in 0..E {
            for (nm, k, dst) in [
                (
                    format!("{pfx}mlp.experts.{e}.gate_up_proj.weight"),
                    H,
                    &mut gu,
                ),
                (
                    format!("{pfx}mlp.experts.{e}.down_proj.weight"),
                    DK,
                    &mut dn,
                ),
            ] {
                let (si, sd) = tensor_bytes(hfq, &awq_sidecar_name(&nm));
                assert_eq!(si.quant_type, 1);
                assert_eq!(sd.len(), 2 * k);
                dst.extend(
                    sd.chunks_exact(2)
                        .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()),
                );
            }
        }
        if ones {
            gu.iter_mut().for_each(|v| *v = 1.0);
            dn.iter_mut().for_each(|v| *v = 1.0);
        }
        let gt = ctx.up_f32(&gu, &[E, H]);
        let dt = ctx.up_f32(&dn, &[E, DK]);
        let ptrs = |t: &GpuTensor, k: usize| -> Vec<u8> {
            (0..E)
                .flat_map(|e| (t.buf.as_ptr() as u64 + (e * k * 4) as u64).to_ne_bytes())
                .collect()
        };
        let gp = ptrs(&gt, H);
        let dp = ptrs(&dt, DK);
        let gu_ptrs = up_raw(ctx, &gp);
        let dn_ptrs = up_raw(ctx, &dp);
        AwqTabs {
            gu_ptrs,
            dn_ptrs,
            bufs: vec![gt, dt],
        }
    }

    pub fn free_awq(ctx: &mut Ctx, t: AwqTabs) {
        ctx.free(t.gu_ptrs);
        ctx.free(t.dn_ptrs);
        for b in t.bufs {
            ctx.free(b);
        }
    }

    /// Slot expert ids: random in `[0, E)`, with every 13th slot (from 7) invalid (-1 / E / huge /
    /// min), so the producers' zero-row contract is exercised; `clean` keeps all ids valid.
    pub fn slot_ids(slots: usize, seed: u64, clean: bool) -> Vec<i32> {
        let mut r = Rng(seed);
        (0..slots)
            .map(|s| {
                let id = (r.u32() % E as u32) as i32;
                if clean || s % 13 != 7 {
                    id
                } else {
                    [-1, E as i32, 1 << 30, i32::MIN][(s / 13) % 4]
                }
            })
            .collect()
    }

    // ── gate PF: rotate_awq_slots(_i8), kv_commit_f16, gemv_f32_rows ──

    /// `ink_pf_rotate_awq_slots` against `rotate_x_mq_awq_topk` (the E producer), and
    /// `ink_pf_rotate_awq_slots_i8` against rotate + the standalone `ensure_int8_mmq_x` quantizer
    /// (sidecar bytes), at the gate/up (K=2304, top_k=8) and down (K=1280, top_k=1) shapes, with
    /// invalid expert ids, odd slot counts and repeated experts.
    pub fn gate_pf_rotate(ctx: &mut Ctx, tabs: &AwqTabs) {
        pf_ensure(ctx);
        let (s1, s2) = mq_signs(ctx);
        for (tag, k, top_k, tbl) in [
            ("gate_up", H, TOPK, &tabs.gu_ptrs),
            ("down", DK, 1, &tabs.dn_ptrs),
        ] {
            for toks in [1usize, 5, 64, 513] {
                let slots = toks * top_k;
                let x_h = acts(toks, k, 0x5eed ^ (k as u64 * 31 + toks as u64));
                let ids_h = slot_ids(slots, 0xabc0 + toks as u64, false);
                let x = ctx.up_f32(&x_h, &[toks, k]);
                let ids = ctx.up_i32(&ids_h, &[slots]);
                // reference rows: per token rotate_x_mq_awq_topk
                let want = ctx.zeros(&[slots, k]);
                for t in 0..toks {
                    ok(
                        ctx.gpu.rotate_x_mq_awq_topk(
                            &x.sub_offset(t * k, k),
                            tbl,
                            &ids.sub_offset(t * top_k, top_k),
                            &want.sub_offset(t * top_k * k, top_k * k),
                            k,
                            top_k,
                            E,
                        ),
                        "rotate_x_mq_awq_topk",
                    );
                }
                let want_h = ctx.dl(&want);
                // pf rotate rows
                let got = ctx.zeros(&[slots, k]);
                let mut b = KernargBlob::new();
                b.push_ptr(p(&x));
                b.push_ptr(p(&got));
                b.push_ptr(p(tbl));
                b.push_ptr(p(&ids));
                b.push_ptr(s1);
                b.push_ptr(s2);
                b.push_i32(k as i32);
                b.push_i32(E as i32);
                b.push_i32(top_k as i32);
                let (_, syms) = traced(ctx, |c| {
                    launch(
                        c,
                        "ink_pf_rotate_awq_slots",
                        [((k / 256) * slots) as u32, 1, 1],
                        [32, 1, 1],
                        0,
                        b,
                    )
                });
                let got_h = ctx.dl(&got);
                bits_verdict(
                    ctx,
                    &format!("pf.rotate_awq_slots.{tag}"),
                    &format!("tokens={toks}"),
                    &got_h,
                    &want_h,
                    json!({"k": k, "top_k": top_k, "slots": slots, "invalid_slots": ids_h.iter().filter(|&&i| i < 0 || i >= E as i32).count(), "symbols": syms}),
                );
                // i8 sidecar: standalone quantizer over the reference rows
                let xq_ptr = ok(
                    ctx.gpu.ensure_int8_mmq_x(&want, slots, k),
                    "ensure_int8_mmq_x",
                );
                let bytes = fz_q8_bytes(slots, k);
                let want_q = dl_bytes_at(ctx, xq_ptr, bytes);
                let res = ok(ctx.gpu.reserve_int8_mmq(k, slots), "reserve_int8_mmq");
                let ptr = res.ptr();
                // poison the destination so a skipped record cannot pass by accident
                poison_at(ctx, ptr, bytes, 0x5a);
                let mut b = KernargBlob::new();
                b.push_ptr(p(&x));
                b.push_ptr(ptr as *const c_void);
                b.push_ptr(p(tbl));
                b.push_ptr(p(&ids));
                b.push_ptr(s1);
                b.push_ptr(s2);
                b.push_i32(k as i32);
                b.push_i32(E as i32);
                b.push_i32(top_k as i32);
                b.push_i32(slots as i32);
                let (_, syms) = traced(ctx, |c| {
                    launch(
                        c,
                        "ink_pf_rotate_awq_slots_i8",
                        [((k / 256) * slots) as u32, 1, 1],
                        [32, 1, 1],
                        0,
                        b,
                    )
                });
                let got_q = dl_bytes_at(ctx, ptr, bytes);
                bytes_verdict(
                    ctx,
                    &format!("pf.rotate_awq_slots_i8.{tag}"),
                    &format!("tokens={toks}"),
                    &got_q,
                    &want_q,
                    json!({"k": k, "top_k": top_k, "slots": slots, "record_bytes": 136, "symbols": syms, "control": "rotate_x_mq_awq_topk + ensure_int8_mmq_x"}),
                );
                for t in [x, ids, want, got] {
                    ctx.free(t);
                }
            }
        }
    }

    /// `ink_pf_kv_commit_f16` against a host emulation: staged rows `[first_row, rows)` land at
    /// slot `(pos0 + r) % ring`, K and V, all 8 head planes, every other element untouched.
    pub fn gate_pf_kv_commit(ctx: &mut Ctx) {
        pf_ensure(ctx);
        for (rows, first, pos0, ring) in [
            (1usize, 0usize, 0usize, 1024usize),
            (37, 0, 1000, 1024),
            (37, 5, 1000, 1024),
            (200, 0, 3, 64),
            (200, 136, 3, 64),
            (2048, 0, 5, 2048),
            (2048, 1024, 1019, 1024),
        ] {
            let mut r = Rng(0x1234 + rows as u64);
            let ks_h: Vec<u16> = (0..8 * rows * 128).map(|_| r.u32() as u16).collect();
            let vs_h: Vec<u16> = (0..8 * rows * 128).map(|_| r.u32() as u16).collect();
            let ks = ok(ctx.gpu.upload_f16_bits(&ks_h, &[8 * rows * 128]), "ks");
            let vs = ok(ctx.gpu.upload_f16_bits(&vs_h, &[8 * rows * 128]), "vs");
            let init: Vec<u16> = (0..ring * 128).map(|i| 0x7000 ^ i as u16).collect();
            let kc: Vec<GpuTensor> = (0..8)
                .map(|_| ok(ctx.gpu.upload_f16_bits(&init, &[ring * 128]), "kc"))
                .collect();
            let vc: Vec<GpuTensor> = (0..8)
                .map(|_| ok(ctx.gpu.upload_f16_bits(&init, &[ring * 128]), "vc"))
                .collect();
            let mut b = KernargBlob::new();
            b.push_ptr(p(&ks));
            b.push_ptr(p(&vs));
            for t in &kc {
                b.push_ptr(p(t));
            }
            for t in &vc {
                b.push_ptr(p(t));
            }
            b.push_i32(rows as i32);
            b.push_i32(first as i32);
            b.push_i32(pos0 as i32);
            b.push_i32(ring as i32);
            let (_, syms) = traced(ctx, |c| {
                launch(
                    c,
                    "ink_pf_kv_commit_f16",
                    [(((rows - first) * 1024).div_ceil(256)) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    b,
                )
            });
            ctx.sync();
            let mut bad = 0usize;
            for h in 0..8 {
                let mut wk = init.clone();
                let mut wv = init.clone();
                for rr in first..rows {
                    let slot = (pos0 + rr) % ring;
                    for d in 0..128 {
                        wk[slot * 128 + d] = ks_h[(h * rows + rr) * 128 + d];
                        wv[slot * 128 + d] = vs_h[(h * rows + rr) * 128 + d];
                    }
                }
                let gk = ok(ctx.gpu.download_f16_bits(&kc[h]), "dl kc");
                let gv = ok(ctx.gpu.download_f16_bits(&vc[h]), "dl vc");
                bad += gk.iter().zip(&wk).filter(|(a, b)| a != b).count();
                bad += gv.iter().zip(&wv).filter(|(a, b)| a != b).count();
            }
            verdict(
                ctx,
                "pf.kv_commit_f16",
                &format!("rows={rows} first={first} pos0={pos0} ring={ring}"),
                bad == 0,
                json!({"kind": "bitwise_f16_ring", "mismatching_halves": bad, "symbols": syms}),
            );
            for t in kc.into_iter().chain(vc).chain([ks, vs]) {
                ctx.free(t);
            }
        }
    }

    /// `ink_pf_gemv_f32_rows` against the singleton `gemv_f32` per row (claimed bitwise), at the
    /// sink / dynamic-tap / controller shapes and row counts around the 8-row groups.
    pub fn gate_pf_gemv(ctx: &mut Ctx, rank: usize) {
        pf_ensure(ctx);
        for (site, m, k) in [
            ("sink", 24usize, H),
            ("dyn_kv", 32, H),
            ("ctrl_down", rank, 2 * H),
            ("ctrl_gain", H, rank),
        ] {
            let a_h: Vec<f32> = acts(m, k, 0x77 + m as u64)
                .into_iter()
                .map(|v| v / (k as f32).sqrt())
                .collect();
            let a = ctx.up_f32(&a_h, &[m, k]);
            for rows in [1usize, 7, 8, 9, 64, 200, 513] {
                let x_h = acts(rows, k, 0x99 + rows as u64);
                let x = ctx.up_f32(&x_h, &[rows, k]);
                let want = ctx.zeros(&[rows, m]);
                for r in 0..rows {
                    ok(
                        ctx.gpu
                            .gemv_f32(&a, &x.sub_offset(r * k, k), &want.sub_offset(r * m, m)),
                        "gemv_f32",
                    );
                }
                let want_h = ctx.dl(&want);
                let got = ctx.zeros(&[rows, m]);
                let bs = 256usize.min(k);
                let mut b = KernargBlob::new();
                b.push_ptr(p(&a));
                b.push_ptr(p(&x));
                b.push_i32(k as i32);
                b.push_ptr(p(&got));
                b.push_i32(m as i32);
                b.push_i32(m as i32);
                b.push_i32(k as i32);
                b.push_i32(rows as i32);
                let (_, syms) = traced(ctx, |c| {
                    launch(
                        c,
                        "ink_pf_gemv_f32_rows",
                        [m as u32, rows.div_ceil(8) as u32, 1],
                        [bs as u32, 1, 1],
                        (8 * bs * 4) as u32,
                        b,
                    )
                });
                let got_h = ctx.dl(&got);
                bits_verdict(
                    ctx,
                    &format!("pf.gemv_f32_rows.{site}"),
                    &format!("m={m} k={k} rows={rows}"),
                    &got_h,
                    &want_h,
                    json!({"symbols": syms, "control": "gemv_f32 per row"}),
                );
                for t in [x, want, got] {
                    ctx.free(t);
                }
            }
            ctx.free(a);
            // The controller shapes are the compact F16 backing in the product: the same weights rounded
            // to F16, the F16-weight kernels (rows primitive and singleton GEMV) against `gemv_f32` per
            // row over the widened weights (claimed bitwise).
            if site.starts_with("ctrl") {
                let a_bits: Vec<u16> = a_h
                    .iter()
                    .map(|&v| half::f16::from_f32(v).to_bits())
                    .collect();
                let a_wide: Vec<f32> = a_bits
                    .iter()
                    .map(|&b| half::f16::from_bits(b).to_f32())
                    .collect();
                let a16 = ok(ctx.gpu.upload_f16_bits(&a_bits, &[m, k]), "upload_f16");
                let aw = ctx.up_f32(&a_wide, &[m, k]);
                for rows in [1usize, 7, 8, 9, 64, 200, 513] {
                    let x_h = acts(rows, k, 0x99 + rows as u64);
                    let x = ctx.up_f32(&x_h, &[rows, k]);
                    let want = ctx.zeros(&[rows, m]);
                    let single = ctx.zeros(&[rows, m]);
                    for r in 0..rows {
                        ok(
                            ctx.gpu.gemv_f32(
                                &aw,
                                &x.sub_offset(r * k, k),
                                &want.sub_offset(r * m, m),
                            ),
                            "gemv_f32",
                        );
                        ok(
                            ctx.gpu.inkling2_gemv_h16w_f32(
                                &a16,
                                &x.sub_offset(r * k, k),
                                &single.sub_offset(r * m, m),
                            ),
                            "gemv_h16w",
                        );
                    }
                    let want_h = ctx.dl(&want);
                    let single_h = ctx.dl(&single);
                    let got = ctx.zeros(&[rows, m]);
                    let bs = 256usize.min(k);
                    let mut b = KernargBlob::new();
                    b.push_ptr(p(&a16));
                    b.push_ptr(p(&x));
                    b.push_i32(k as i32);
                    b.push_ptr(p(&got));
                    b.push_i32(m as i32);
                    b.push_i32(m as i32);
                    b.push_i32(k as i32);
                    b.push_i32(rows as i32);
                    let (_, syms) = traced(ctx, |c| {
                        launch(
                            c,
                            "ink_pf_gemv_h16w_rows",
                            [m as u32, rows.div_ceil(8) as u32, 1],
                            [bs as u32, 1, 1],
                            (8 * bs * 4) as u32,
                            b,
                        )
                    });
                    let got_h = ctx.dl(&got);
                    bits_verdict(
                        ctx,
                        &format!("pf.gemv_h16w_rows.{site}"),
                        &format!("m={m} k={k} rows={rows}"),
                        &got_h,
                        &want_h,
                        json!({"symbols": syms, "control": "gemv_f32 per row over the widened F16 weights"}),
                    );
                    bits_verdict(
                        ctx,
                        &format!("gemv_h16w.{site}"),
                        &format!("m={m} k={k} rows={rows}"),
                        &single_h,
                        &want_h,
                        json!({"control": "gemv_f32 per row over the widened F16 weights"}),
                    );
                    for t in [x, want, single, got] {
                        ctx.free(t);
                    }
                }
                ctx.free(a16);
                ctx.free(aw);
            }
        }
    }

    // ── gate FZ: fused glue (P) against the pre-fusion chain, same card ──

    pub fn cmp(bad: &mut Vec<(String, usize)>, name: &str, got: &[f32], want: &[f32]) {
        let (n, _) = bit_diff(got, want);
        if n != 0 || want.is_empty() {
            bad.push((name.to_string(), n));
        }
    }

    pub fn cmp_bytes(bad: &mut Vec<(String, usize)>, name: &str, got: &[u8], want: &[u8]) {
        let (n, _) = byte_diff(got, want);
        if n != 0 || want.is_empty() {
            bad.push((name.to_string(), n));
        }
    }

    pub fn bad_verdict(
        ctx: &mut Ctx,
        site: &str,
        route: &str,
        bad: Vec<(String, usize)>,
        extra: Value,
    ) {
        let mut body = extra;
        let o = body.as_object_mut().unwrap();
        o.insert("kind".into(), json!("bitwise_vs_unfused_chain"));
        o.insert("mismatching_outputs".into(), json!(bad));
        verdict(ctx, site, route, bad.is_empty(), body);
    }

    /// The sidecar of the standalone quantizer over F32 `x_rot [rows, k]` (E control for the
    /// `block_i8_128` records), as bytes.
    pub fn quantize_ctrl(ctx: &mut Ctx, x_rot: &GpuTensor, rows: usize, k: usize) -> Vec<u8> {
        let ptr = ok(
            ctx.gpu.ensure_int8_mmq_x(x_rot, rows, k),
            "ensure_int8_mmq_x",
        );
        dl_bytes_at(ctx, ptr, fz_q8_bytes(rows, k))
    }

    pub fn poisoned_sidecar(ctx: &mut Ctx, rows: usize, k: usize) -> GpuTensor {
        up_raw(ctx, &vec![0x5au8; fz_q8_bytes(rows, k)])
    }

    /// `inkling2_fz_mix_norm_rot` (and, `q8`, its sidecar twin) against `ink_pf_mix_rows_f32` +
    /// `rmsnorm_batched` / `inkling2_rmsnorm_nogamma_f32` + `rotate_x_mq_awq_batched` (+
    /// `ensure_int8_mmq_x`), over mixes and plain rows, one row (the split twin) and blocks.
    pub fn gate_fz_mix(ctx: &mut Ctx, q8: bool) {
        ctrl_ensure(ctx);
        let n = H;
        let eps = ctx.cfg.rms_norm_eps;
        let g = [
            ctx.up_f32(&scales(n, 1), &[n]),
            ctx.up_f32(&scales(n, 2), &[n]),
        ];
        let a = [
            ctx.up_f32(&scales(n, 11), &[n]),
            ctx.up_f32(&scales(n, 12), &[n]),
            ctx.up_f32(&scales(n, 13), &[n]),
        ];
        let site = if q8 {
            "fz.mix_norm_rot_q8"
        } else {
            "fz.mix_norm_rot"
        };
        for (ns, qr, rows, plain) in [
            (1usize, 1usize, 1usize, false),
            (2, 3, 1, false),
            (6, 3, 1, false),
            (3, 3, 5, false),
            (6, 4, 200, false),
            (2, 3, 2048, false),
            (1, 1, 17, true),
            (3, 3, 200, true),
            (4, 4, 1, true),
        ] {
            let ns = if plain { qr } else { ns };
            let st_h: Vec<Vec<f32>> = (0..ns).map(|i| acts(rows, n, 100 + i as u64)).collect();
            let states: Vec<GpuTensor> = st_h.iter().map(|h| ctx.up_f32(h, &[rows, n])).collect();
            let st_refs: Vec<&GpuTensor> = states.iter().collect();
            let query = (!plain).then(|| ctx.up_f32(&acts(qr, n, 77), &[qr, n]));
            // per query row: kind 0 = gamma+out+2 rots and a gamma-less half-width out; 1 = gamma+out+1 rot;
            // 2 = gamma without out + 1 rot
            struct Io {
                raw: GpuTensor,
                out: Option<GpuTensor>,
                gate: Option<GpuTensor>,
                rots: Vec<GpuTensor>,
            }
            let mut ios: Vec<Io> = Vec::new();
            for qi in 0..qr {
                let kind = qi % 3;
                let nrot = if kind == 0 { 2 } else { 1 };
                ios.push(Io {
                    raw: ctx.zeros(&[rows, n]),
                    out: (kind != 2).then(|| ctx.zeros(&[rows, n])),
                    gate: (kind == 0).then(|| ctx.zeros(&[rows, 2 * n])),
                    rots: (0..nrot)
                        .map(|_| {
                            if q8 {
                                poisoned_sidecar(ctx, rows, n)
                            } else {
                                ctx.zeros(&[rows, n])
                            }
                        })
                        .collect(),
                });
            }
            let kinds = |qi: usize| qi % 3;
            let rows_spec: Vec<FzRow<'_>> = ios
                .iter()
                .enumerate()
                .map(|(qi, io)| {
                    let kind = kinds(qi);
                    let mut targets: Vec<FzTarget<'_>> = Vec::new();
                    let gi = if kind == 1 { 1 } else { 0 };
                    let ai: &[usize] = if kind == 0 {
                        &[0, 1]
                    } else if kind == 1 {
                        &[2]
                    } else {
                        &[0]
                    };
                    targets.push(FzTarget {
                        gamma: Some(&g[gi]),
                        eps,
                        out: io.out.as_ref().map(|t| (t, n)),
                        rots: ai.iter().zip(&io.rots).map(|(&i, r)| (&a[i], r)).collect(),
                    });
                    if let Some(gt) = &io.gate {
                        targets.push(FzTarget {
                            gamma: None,
                            eps,
                            out: Some((gt, 2 * n)),
                            rots: Vec::new(),
                        });
                    }
                    FzRow {
                        raw: Some((&io.raw, n)),
                        targets,
                    }
                })
                .collect();
            let spec = Inkling2FzMixNormRot {
                states: &st_refs,
                query: query.as_ref(),
                out: &rows_spec,
                rows,
                n,
                mix_eps: eps,
            };
            let (r, syms) = traced(ctx, |c| {
                if q8 {
                    c.gpu.inkling2_fz_mix_norm_rot_q8(&spec)
                } else {
                    c.gpu.inkling2_fz_mix_norm_rot(&spec)
                }
            });
            ok(r, "fz mix_norm_rot");
            drop(rows_spec);
            // control chain
            let mixc = query.as_ref().map(|q| {
                let o = ctx.zeros(&[qr, rows, n]);
                ctrl_mix_rows(ctx, &st_refs, q, &o, rows, n, qr, eps);
                o
            });
            let mut bad: Vec<(String, usize)> = Vec::new();
            for (qi, io) in ios.iter().enumerate() {
                let kind = kinds(qi);
                let src_t = match &mixc {
                    Some(m) => m.sub_offset(qi * rows * n, rows * n),
                    None => states[qi].sub_offset(0, rows * n),
                };
                let want_raw = ctx.dl(&src_t);
                let got_raw = ctx.dl(&io.raw);
                cmp(&mut bad, &format!("raw[{qi}]"), &got_raw, &want_raw);
                let normed = ctx.zeros(&[rows, n]);
                let gi = if kind == 1 { 1 } else { 0 };
                ok(
                    ctx.gpu
                        .rmsnorm_batched(&src_t, &g[gi], &normed, rows, n, eps),
                    "rmsnorm_batched",
                );
                if let Some(o) = &io.out {
                    let (w, gt) = (ctx.dl(&normed), ctx.dl(o));
                    cmp(&mut bad, &format!("out[{qi}]"), &gt, &w);
                }
                let ai: &[usize] = if kind == 0 {
                    &[0, 1]
                } else if kind == 1 {
                    &[2]
                } else {
                    &[0]
                };
                for (ri, (&aidx, rot)) in ai.iter().zip(&io.rots).enumerate() {
                    let xr = ctx.zeros(&[rows, n]);
                    ok(
                        ctx.gpu
                            .rotate_x_mq_awq_batched(&normed, &a[aidx], &xr, n, rows),
                        "rotate_x_mq_awq_batched",
                    );
                    if q8 {
                        let want = quantize_ctrl(ctx, &xr, rows, n);
                        let got = ok(ctx.gpu.download_raw_bytes(rot), "dl sidecar");
                        cmp_bytes(&mut bad, &format!("rot_q8[{qi}.{ri}]"), &got, &want);
                    } else {
                        let (w, gt) = (ctx.dl(&xr), ctx.dl(rot));
                        cmp(&mut bad, &format!("rot[{qi}.{ri}]"), &gt, &w);
                    }
                    ctx.free(xr);
                }
                if let Some(gt) = &io.gate {
                    let ng = ctx.zeros(&[rows, n]);
                    ok(
                        ctx.gpu
                            .inkling2_rmsnorm_nogamma_f32(&src_t, &ng, rows, n, eps),
                        "nogamma",
                    );
                    let w = ctx.dl(&ng);
                    let got = ctx.dl(gt);
                    let mut gl = Vec::with_capacity(rows * n);
                    let mut untouched = true;
                    for r in 0..rows {
                        gl.extend_from_slice(&got[r * 2 * n..r * 2 * n + n]);
                        untouched &= got[r * 2 * n + n..(r + 1) * 2 * n]
                            .iter()
                            .all(|v| v.to_bits() == 0);
                    }
                    cmp(&mut bad, &format!("gate_half[{qi}]"), &gl, &w);
                    if !untouched {
                        bad.push((format!("gate_other_half_stomped[{qi}]"), 1));
                    }
                    ctx.free(ng);
                }
                ctx.free(normed);
            }
            bad_verdict(
                ctx,
                site,
                &format!("states={ns} qr={qr} rows={rows} plain={plain}"),
                bad,
                json!({"symbols": syms, "rows_per_launch": rows, "split_twin_expected": rows == 1}),
            );
            if let Some(m) = mixc {
                ctx.free(m);
            }
            for io in ios {
                ctx.free(io.raw);
                for t in io.out.into_iter().chain(io.gate).chain(io.rots) {
                    ctx.free(t);
                }
            }
            if let Some(q) = query {
                ctx.free(q);
            }
            for t in states {
                ctx.free(t);
            }
        }
        for t in g.into_iter().chain(a) {
            ctx.free(t);
        }
    }

    /// `inkling2_fz_gate_rot` (and the sidecar twin) against `sigmoid_f32` + `mul_f32` +
    /// `rotate_x_mq_awq_batched` (+ `ensure_int8_mmq_x`) at the `wo` producer width.
    pub fn gate_fz_gate_rot(ctx: &mut Ctx, q8: bool) {
        let k = EATTN;
        let awq = ctx.up_f32(&scales(k, 31), &[k]);
        let site = if q8 { "fz.gate_rot_q8" } else { "fz.gate_rot" };
        for rows in [1usize, 5, 200, 2048] {
            let attn_h = acts(rows, k, 41);
            let gate_h = acts(rows, k, 42);
            let attn = ctx.up_f32(&attn_h, &[rows, k]);
            let gate = ctx.up_f32(&gate_h, &[rows, k]);
            let (out_f, out_q) = if q8 {
                (None, Some(poisoned_sidecar(ctx, rows, k)))
            } else {
                (Some(ctx.zeros(&[rows, k])), None)
            };
            let (r, syms) = traced(ctx, |c| {
                if q8 {
                    c.gpu.inkling2_fz_gate_rot_q8(
                        &attn,
                        &gate,
                        &awq,
                        out_q.as_ref().unwrap(),
                        k,
                        rows,
                    )
                } else {
                    c.gpu
                        .inkling2_fz_gate_rot(&attn, &gate, &awq, out_f.as_ref().unwrap(), k, rows)
                }
            });
            ok(r, "fz gate_rot");
            // control
            let gate_c = ctx.up_f32(&gate_h, &[rows, k]);
            ok(ctx.gpu.sigmoid_f32(&gate_c), "sigmoid");
            let prod = ctx.zeros(&[rows, k]);
            ok(ctx.gpu.mul_f32(&attn, &gate_c, &prod), "mul");
            let xr = ctx.zeros(&[rows, k]);
            ok(
                ctx.gpu.rotate_x_mq_awq_batched(&prod, &awq, &xr, k, rows),
                "rotate awq",
            );
            let mut bad = Vec::new();
            if q8 {
                let want = quantize_ctrl(ctx, &xr, rows, k);
                let got = ok(ctx.gpu.download_raw_bytes(out_q.as_ref().unwrap()), "dl");
                cmp_bytes(&mut bad, "x_q8", &got, &want);
            } else {
                let (w, g) = (ctx.dl(&xr), ctx.dl(out_f.as_ref().unwrap()));
                cmp(&mut bad, "x_rot", &g, &w);
            }
            bad_verdict(
                ctx,
                site,
                &format!("k={k} rows={rows}"),
                bad,
                json!({"symbols": syms}),
            );
            for t in [attn, gate, gate_c, prod, xr]
                .into_iter()
                .chain(out_f)
                .chain(out_q)
            {
                ctx.free(t);
            }
        }
        ctx.free(awq);
    }

    /// `inkling2_fz_conv_res` against `ink_pf_conv_rows_f32` (+ `add_f32`), history bytes included
    /// (one row advances it in the launch; blocks leave it for `conv_state4`).
    pub fn gate_fz_conv_res(ctx: &mut Ctx) {
        ctrl_ensure(ctx);
        let ch = H;
        let stride = 6656usize;
        let inv = 1.0 / 5.0f32.sqrt();
        let sw = ctx.up_f32(&scales(4 * ch, 51), &[4, ch]);
        for col_off in [2048usize, 4352] {
            for with_res in [false, true] {
                for rows in [1usize, 2, 5, 200] {
                    let cur_h = acts(rows, ch, 61 + rows as u64);
                    let res_h = acts(rows, ch, 62);
                    let st_h = acts(3, stride, 63);
                    let cur = ctx.up_f32(&cur_h, &[rows, ch]);
                    let res = ctx.up_f32(&res_h, &[rows, ch]);
                    let st_f = ctx.up_f32(&st_h, &[3, stride]);
                    let st_c = ctx.up_f32(&st_h, &[3, stride]);
                    let out_f = ctx.zeros(&[rows, ch]);
                    let adv = rows == 1;
                    let (r, syms) = traced(ctx, |c| {
                        c.gpu.inkling2_fz_conv_res(
                            &cur,
                            &sw,
                            &st_f,
                            stride,
                            col_off,
                            ch,
                            inv,
                            with_res.then_some(&res),
                            &out_f,
                            rows,
                            adv,
                        )
                    });
                    ok(r, "fz conv_res");
                    let conv = ctx.zeros(&[rows, ch]);
                    ctrl_conv_rows(
                        ctx, &cur, &sw, None, &st_c, stride, &conv, col_off, ch, 0, inv, rows, adv,
                    );
                    let want_out = if with_res {
                        let o = ctx.zeros(&[rows, ch]);
                        ok(ctx.gpu.add_f32(&res, &conv, &o), "add");
                        let v = ctx.dl(&o);
                        ctx.free(o);
                        v
                    } else {
                        ctx.dl(&conv)
                    };
                    let mut bad = Vec::new();
                    let got_out = ctx.dl(&out_f);
                    cmp(&mut bad, "out", &got_out, &want_out);
                    let (gs, ws) = (ctx.dl(&st_f), ctx.dl(&st_c));
                    cmp(&mut bad, "state", &gs, &ws);
                    if !adv {
                        cmp(&mut bad, "state_unchanged", &gs, &st_h);
                    }
                    bad_verdict(
                        ctx,
                        "fz.conv_res",
                        &format!("col_off={col_off} res={with_res} rows={rows}"),
                        bad,
                        json!({"symbols": syms, "state_update": adv}),
                    );
                    for t in [cur, res, st_f, st_c, out_f, conv] {
                        ctx.free(t);
                    }
                }
            }
        }
        ctx.free(sw);
    }

    /// `inkling2_fz_conv_state` (four streams of one visit's history) against
    /// `ink_pf_conv_state_f32` per stream, the whole `[3, stride]` history compared.
    pub fn gate_fz_conv_state(ctx: &mut Ctx) {
        ctrl_ensure(ctx);
        let stride = 6656usize;
        // (col_off, channels): K, V, post-attention, post-MoE streams of the conv history row
        let streams = [(0usize, 1024usize), (1024, 1024), (2048, H), (4352, H)];
        for rows in [1usize, 2, 3, 4, 5, 200, 2048] {
            let st_h = acts(3, stride, 71);
            let curs: Vec<GpuTensor> = streams
                .iter()
                .enumerate()
                .map(|(i, &(_, ch))| ctx.up_f32(&acts(rows, ch, 72 + i as u64), &[rows, ch]))
                .collect();
            let st_f = ctx.up_f32(&st_h, &[3, stride]);
            let st_c = ctx.up_f32(&st_h, &[3, stride]);
            let spec: Vec<(&GpuTensor, usize, usize)> = curs
                .iter()
                .zip(&streams)
                .map(|(c, &(off, ch))| (c, off, ch))
                .collect();
            let (r, syms) = traced(ctx, |c| {
                c.gpu.inkling2_fz_conv_state(&spec, &st_f, stride, rows)
            });
            ok(r, "fz conv_state");
            for (c, &(off, ch)) in curs.iter().zip(&streams) {
                ctrl_conv_state(ctx, c, ch, &st_c, stride, off, ch, rows);
            }
            let mut bad = Vec::new();
            let (g, w) = (ctx.dl(&st_f), ctx.dl(&st_c));
            cmp(&mut bad, "state", &g, &w);
            bad_verdict(
                ctx,
                "fz.conv_state4",
                &format!("rows={rows}"),
                bad,
                json!({"symbols": syms}),
            );
            for t in curs.into_iter().chain([st_f, st_c]) {
                ctx.free(t);
            }
        }
    }

    /// `inkling2_fz_attn_post` (and the decode twin) against the pre-fusion conv / clip / V norm /
    /// F16 stage chain: Q and Rel clipped in place, K/V as F16 staging planes, F32 rows, or the
    /// ring slot of a one-row block, and the K/V history bytes, on SWA (static taps) and full
    /// (dynamic taps) layers.
    pub fn gate_fz_attn_post(ctx: &mut Ctx) {
        ctrl_ensure(ctx);
        let (nh, nkv, hd) = (24usize, 8usize, 128usize);
        let ekv = nkv * hd;
        let stride = 6656usize;
        let (qk_clip, rel_clip, eps) = (ctx.cfg.qk_clip, ctx.cfg.rel_clip, ctx.cfg.rms_norm_eps);
        let q_scale = ctx.up_f32(&scales(nh * hd, 81), &[nh, hd]);
        let rel_scale = ctx.up_f32(&scales(nh * 16, 82), &[nh, 16]);
        let k_sw = ctx.up_f32(&scales(4 * ekv, 83), &[4, ekv]);
        let v_sw = ctx.up_f32(&scales(4 * ekv, 84), &[4, ekv]);
        let ring = 1024usize;
        // modes: 0 staging planes, 1 F32 rows, 2 ring slot (one row), 3 decode slot from the device position
        for full in [false, true] {
            for rows in [1usize, 2, 5, 200, 2048] {
                for mode in 0..4u8 {
                    if mode >= 2 && rows != 1 {
                        continue;
                    }
                    let q_h = acts(rows, nh * hd, 91);
                    let rel_h = acts(rows, nh * 16, 92);
                    let kr_h = acts(rows, ekv, 93);
                    let vr_h = acts(rows, ekv, 94);
                    let dk_h = acts(rows, nkv * 4, 95);
                    let dv_h = acts(rows, nkv * 4, 96);
                    let st_h = acts(3, stride, 97);
                    let up = |c: &mut Ctx, h: &[f32], shape: &[usize]| c.up_f32(h, shape);
                    let (q, rel) = (
                        up(ctx, &q_h, &[rows, nh * hd]),
                        up(ctx, &rel_h, &[rows, nh * 16]),
                    );
                    let (kr, vr) = (up(ctx, &kr_h, &[rows, ekv]), up(ctx, &vr_h, &[rows, ekv]));
                    let (dk, dv) = (
                        up(ctx, &dk_h, &[rows, nkv * 4]),
                        up(ctx, &dv_h, &[rows, nkv * 4]),
                    );
                    let st_f = up(ctx, &st_h, &[3, stride]);
                    let conv_scale = if full { 1.0 / 3.0 } else { 1.0 / 5.0f32.sqrt() };
                    let adv = rows == 1;
                    let mk16 = |c: &mut Ctx, n: usize| -> GpuTensor {
                        ok(
                            c.gpu.upload_f16_bits(&vec![0x7000u16; n], &[n]),
                            "f16 plane",
                        )
                    };
                    let (kst, vst) = (mk16(ctx, nkv * rows * hd), mk16(ctx, nkv * rows * hd));
                    let kf = (mode == 1).then(|| ctx.zeros(&[rows, ekv]));
                    let vf = (mode == 1).then(|| ctx.zeros(&[rows, ekv]));
                    let init: Vec<u16> =
                        (0..ring * hd).map(|i| 0x7000 ^ (i as u16 & 0xff)).collect();
                    let kring: Vec<GpuTensor> = (0..nkv)
                        .map(|_| ok(ctx.gpu.upload_f16_bits(&init, &[ring * hd]), "kring"))
                        .collect();
                    let vring: Vec<GpuTensor> = (0..nkv)
                        .map(|_| ok(ctx.gpu.upload_f16_bits(&init, &[ring * hd]), "vring"))
                        .collect();
                    let pos_v: u32 = 1500;
                    let pos_t = ok(ctx.gpu.upload_raw(&pos_v.to_le_bytes(), &[4]), "pos");
                    let slot = match mode {
                        2 => 37usize,
                        3 => (pos_v as usize) % ring,
                        _ => 0,
                    };
                    let at = |t: &GpuTensor, base_slot: usize| {
                        t.buf.as_ptr().wrapping_byte_add(base_slot * hd * 2) as *const c_void
                    };
                    let kv16 = match mode {
                        0 => Some(FzKv16 {
                            k: std::array::from_fn(|h| {
                                at(&kst, 0).wrapping_byte_add(h * rows * hd * 2)
                            }),
                            v: std::array::from_fn(|h| {
                                at(&vst, 0).wrapping_byte_add(h * rows * hd * 2)
                            }),
                            row_ld: hd,
                        }),
                        2 => Some(FzKv16 {
                            k: std::array::from_fn(|h| at(&kring[h], slot)),
                            v: std::array::from_fn(|h| at(&vring[h], slot)),
                            row_ld: 0,
                        }),
                        3 => Some(FzKv16 {
                            k: std::array::from_fn(|h| at(&kring[h], 0)),
                            v: std::array::from_fn(|h| at(&vring[h], 0)),
                            row_ld: 0,
                        }),
                        _ => None,
                    };
                    let post = Inkling2FzAttnPost {
                        q: &q,
                        q_scale: &q_scale,
                        qk_clip,
                        rel: &rel,
                        rel_scale: &rel_scale,
                        rel_clip,
                        k_raw: &kr,
                        v_raw: &vr,
                        k_sw: &k_sw,
                        v_sw: &v_sw,
                        dyn_kv: full.then_some((&dk, &dv, nkv * 4)),
                        conv_scale,
                        state: &st_f,
                        state_stride: stride,
                        k_off: 0,
                        v_off: ekv,
                        state_update: adv,
                        v_eps: eps,
                        k_f32: kf.as_ref(),
                        v_f32: vf.as_ref(),
                        kv16,
                        rows,
                        nh,
                        nkv,
                        tau: None,
                        pos0: 0,
                    };
                    let (r, syms) = traced(ctx, |c| {
                        if mode == 3 {
                            c.gpu.inkling2_fz_attn_post_decode(
                                &post,
                                Inkling2DecodeAddr {
                                    pos: &pos_t,
                                    ring_rows: ring as u32,
                                },
                            )
                        } else {
                            c.gpu.inkling2_fz_attn_post(&post)
                        }
                    });
                    ok(r, "fz attn_post");
                    drop(post);
                    // control chain
                    let (q_c, rel_c) = (
                        up(ctx, &q_h, &[rows, nh * hd]),
                        up(ctx, &rel_h, &[rows, nh * 16]),
                    );
                    let st_c = up(ctx, &st_h, &[3, stride]);
                    let k_conv = ctx.zeros(&[rows, ekv]);
                    let v_conv = ctx.zeros(&[rows, ekv]);
                    let dyn_heads = if full { nkv } else { 0 };
                    ctrl_conv_rows(
                        ctx,
                        &kr,
                        &k_sw,
                        full.then_some((&dk, nkv * 4)),
                        &st_c,
                        stride,
                        &k_conv,
                        0,
                        ekv,
                        dyn_heads,
                        conv_scale,
                        rows,
                        adv,
                    );
                    ctrl_conv_rows(
                        ctx,
                        &vr,
                        &v_sw,
                        full.then_some((&dv, nkv * 4)),
                        &st_c,
                        stride,
                        &v_conv,
                        ekv,
                        ekv,
                        dyn_heads,
                        conv_scale,
                        rows,
                        adv,
                    );
                    ctrl_clip(ctx, &q_c, Some(&q_scale), rows * nh, hd, nh, qk_clip);
                    ctrl_clip(ctx, &k_conv, None, rows * nkv, hd, 1, qk_clip);
                    ctrl_clip(ctx, &rel_c, Some(&rel_scale), rows * nh, 16, nh, rel_clip);
                    let vc = ctx.zeros(&[rows, ekv]);
                    ok(
                        ctx.gpu
                            .inkling2_rmsnorm_nogamma_f32(&v_conv, &vc, rows * nkv, hd, eps),
                        "v norm",
                    );
                    let (kst_c, vst_c) = (mk16(ctx, nkv * rows * hd), mk16(ctx, nkv * rows * hd));
                    let mut b = KernargBlob::new();
                    b.push_ptr(p(&k_conv));
                    b.push_ptr(p(&vc));
                    b.push_ptr(p(&kst_c));
                    b.push_ptr(p(&vst_c));
                    b.push_i32(rows as i32);
                    launch(
                        ctx,
                        "ink_pf_kv_stage_f16",
                        [(nkv * rows * hd).div_ceil(256) as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        b,
                    );
                    let mut bad = Vec::new();
                    let (g, w) = (ctx.dl(&q), ctx.dl(&q_c));
                    cmp(&mut bad, "q_clipped", &g, &w);
                    let (g, w) = (ctx.dl(&rel), ctx.dl(&rel_c));
                    cmp(&mut bad, "rel_clipped", &g, &w);
                    let (g, w) = (ctx.dl(&st_f), ctx.dl(&st_c));
                    cmp(&mut bad, "state", &g, &w);
                    let (wk16, wv16) = (
                        ok(ctx.gpu.download_f16_bits(&kst_c), "dl"),
                        ok(ctx.gpu.download_f16_bits(&vst_c), "dl"),
                    );
                    match mode {
                        0 => {
                            let gk = ok(ctx.gpu.download_f16_bits(&kst), "dl");
                            let gv = ok(ctx.gpu.download_f16_bits(&vst), "dl");
                            if gk != wk16 {
                                bad.push((
                                    "k_planes".into(),
                                    gk.iter().zip(&wk16).filter(|(a, b)| a != b).count(),
                                ));
                            }
                            if gv != wv16 {
                                bad.push((
                                    "v_planes".into(),
                                    gv.iter().zip(&wv16).filter(|(a, b)| a != b).count(),
                                ));
                            }
                        }
                        1 => {
                            let (g, w) = (ctx.dl(kf.as_ref().unwrap()), ctx.dl(&k_conv));
                            cmp(&mut bad, "k_f32", &g, &w);
                            let (g, w) = (ctx.dl(vf.as_ref().unwrap()), ctx.dl(&vc));
                            cmp(&mut bad, "v_f32", &g, &w);
                        }
                        _ => {
                            let (mut nk, mut nv) = (0usize, 0usize);
                            for h in 0..nkv {
                                let gk = ok(ctx.gpu.download_f16_bits(&kring[h]), "dl");
                                let gv = ok(ctx.gpu.download_f16_bits(&vring[h]), "dl");
                                let mut wk = init.clone();
                                let mut wv = init.clone();
                                wk[slot * hd..(slot + 1) * hd]
                                    .copy_from_slice(&wk16[h * hd..(h + 1) * hd]);
                                wv[slot * hd..(slot + 1) * hd]
                                    .copy_from_slice(&wv16[h * hd..(h + 1) * hd]);
                                nk += gk.iter().zip(&wk).filter(|(a, b)| a != b).count();
                                nv += gv.iter().zip(&wv).filter(|(a, b)| a != b).count();
                            }
                            if nk != 0 {
                                bad.push(("k_ring".into(), nk));
                            }
                            if nv != 0 {
                                bad.push(("v_ring".into(), nv));
                            }
                        }
                    }
                    let mode_name =
                        ["staging", "f32_rows", "ring_slot", "decode_pos"][mode as usize];
                    bad_verdict(
                        ctx,
                        "fz.attn_post",
                        &format!(
                            "layer={} rows={rows} mode={mode_name}",
                            if full { "full" } else { "swa" }
                        ),
                        bad,
                        json!({"symbols": syms, "slot": slot}),
                    );
                    for t in [
                        q, rel, kr, vr, dk, dv, st_f, kst, vst, pos_t, q_c, rel_c, st_c, k_conv,
                        v_conv, vc, kst_c, vst_c,
                    ]
                    .into_iter()
                    .chain(kf)
                    .chain(vf)
                    .chain(kring)
                    .chain(vring)
                    {
                        ctx.free(t);
                    }
                }
            }
        }
        for t in [q_scale, rel_scale, k_sw, v_sw] {
            ctx.free(t);
        }
    }

    // ── gate DENSE / UNEMBED: every supported tier at the plan's M/K/n grid vs an F64 reference ──

    /// Evenly spread row sample incl. the first and last tiles (and the padded tail of the unembed).
    pub fn sample_rows(m: usize, cnt: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..cnt.min(m))
            .map(|i| i * (m - 1) / (cnt.max(2) - 1))
            .collect();
        v.extend(0..16.min(m));
        v.extend(m.saturating_sub(16)..m);
        v.sort_unstable();
        v.dedup();
        v
    }

    /// F32 effective rows `deq(W)[r, :] / S` of a qt44 weight (AWQ-divided, rotation undone): the
    /// matrix the activation multiplies.
    pub fn eff_rows(hfq: &HfqFile, name: &str, k: usize, rows: &[usize], awq: bool) -> Vec<f32> {
        let (info, data) = tensor_bytes(hfq, name);
        assert_eq!(info.quant_type, 44);
        let stride = k / 256 * 136;
        let s: Option<Vec<f32>> = awq.then(|| {
            let (_, sd) = tensor_bytes(hfq, &awq_sidecar_name(name));
            sd.chunks_exact(2)
                .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect()
        });
        let mut out = Vec::with_capacity(rows.len() * k);
        for &r in rows {
            let row = dequantize_weight_to_f32(44, &data[r * stride..(r + 1) * stride], k);
            match &s {
                Some(s) => out.extend(row.iter().zip(s).map(|(w, s)| w / s)),
                None => out.extend(row),
            }
        }
        out
    }

    /// `(rel_rms, max_abs / rms_ref)` of `y [n, m]` at the sampled columns against `refd [n, ms]`.
    pub fn err_metrics(y: &[f32], refd: &[f64], n: usize, m: usize, rows: &[usize]) -> (f64, f64) {
        let ms = rows.len();
        let (mut e2, mut r2, mut emax) = (0f64, 0f64, 0f64);
        for i in 0..n {
            for (j, &c) in rows.iter().enumerate() {
                let r = refd[i * ms + j];
                let d = y[i * m + c] as f64 - r;
                e2 += d * d;
                r2 += r * r;
                emax = emax.max(d.abs());
            }
        }
        let rms = (r2 / (n * ms) as f64).sqrt();
        ((e2 / r2.max(1e-300)).sqrt(), emax / rms.max(1e-300))
    }

    /// Frozen pass bound on the relative RMS error of a dense tier against the F64 effective-weight
    /// reference (gfx1201 calibration run, before any gfx11 run; see MATRIX.md).
    pub fn dense_tol(tier: DTier) -> f64 {
        match tier {
            DTier::F16 => 5e-4,
            DTier::A8 => 9e-3,
            DTier::Fp8 => 4.5e-2,
            DTier::A4 => 1.5e-1,
        }
    }

    pub struct DenseCase<'a> {
        pub site: &'a str,
        pub name: String,
        pub m: usize,
        pub k: usize,
        pub ns: &'a [usize],
        pub awq: bool,
        pub rows_cnt: usize,
    }

    /// The dense tier grid of one qt44 weight (`awq` = the typed-XTS sidecar is attached).
    pub fn dense_grid(ctx: &mut Ctx, hfq: &HfqFile, c: &DenseCase<'_>) {
        let mut sym = true;
        let d = if c.awq {
            upload_dense(ctx, hfq, &c.name, c.m, c.k, &mut sym)
        } else {
            // sidecar-less qt44 (the standalone unembed): the whole table as it is stored
            let (info, data) = tensor_bytes(hfq, &c.name);
            assert_eq!(info.quant_type, 44);
            let stride = c.k / 256 * 136;
            assert_eq!(data.len(), stride * c.m, "{} bytes", c.name);
            let sym_ok = qt44_symmetric(data);
            let buf = ok(ctx.gpu.upload_raw(data, &[data.len()]), "upload unembed");
            DenseW {
                w: WeightTensor {
                    buf,
                    gpu_dtype: DType::MQ4G256V2,
                    m: c.m,
                    k: c.k,
                    row_stride: stride,
                    awq_scale: None,
                    lloyd_lut_e4m3: None,
                    lloyd_lut_f16: None,
                    lloyd_lut_c16: None,
                },
                sym: sym_ok,
                qt: 44,
                awq: false,
            }
        };
        let (m, k) = (c.m, c.k);
        let rows = sample_rows(m, c.rows_cnt);
        let w_eff = eff_rows(hfq, &c.name, k, &rows, c.awq);
        let n_max = *c.ns.iter().max().unwrap();
        let x_h = acts(n_max, k, 0xd00d ^ (m as u64 * 131 + k as u64));
        let t0 = std::time::Instant::now();
        let ref_full = matmul_nt(&to_f64(&x_h), n_max, k, &w_eff, rows.len());
        eprintln!(
            "  [{}] F64 reference {}x{}x{} in {:.1}s",
            c.site,
            n_max,
            rows.len(),
            k,
            t0.elapsed().as_secs_f64()
        );
        let arch = ctx.gpu.arch.clone();
        for &n in c.ns {
            let xd = ctx.up_f32(&x_h[..n * k], &[n, k]);
            let refd = &ref_full[..n * rows.len()];
            // native: the decode GEMV per row (singleton dense), n <= 64
            if n <= 64 {
                let y = ctx.zeros(&[n, m]);
                ctx.restore_flags();
                let (r, syms) = traced(ctx, |cx| {
                    for r in 0..n {
                        ok(
                            weight_gemv(
                                &mut cx.gpu,
                                &d.w,
                                &xd.sub_offset(r * k, k),
                                &y.sub_offset(r * m, m),
                            ),
                            "weight_gemv",
                        );
                    }
                });
                let () = r;
                let yh = ctx.dl(&y);
                let (rel, mx) = err_metrics(&yh, refd, n, m, &rows);
                verdict(
                    ctx,
                    &format!("dense.{}", c.site),
                    &format!("native_gemv m={m} k={k} n={n}"),
                    rel < 1e-4,
                    json!({"rel_rms": rel, "max_abs_over_rms": mx, "tol": 1e-4, "symbols": syms, "out_sha": sha_f32(&yh), "ref_rows": rows.len()}),
                );
                ctx.free(y);
            }
            if n < 2 {
                ctx.free(xd);
                continue;
            }
            let xrot = ctx.zeros(&[n, k]);
            for &tier in dense_tiers(&arch) {
                ctx.set_tier(tier);
                match &d.w.awq_scale {
                    Some(s) => ok(
                        ctx.gpu.rotate_x_mq_awq_batched(&xd, s, &xrot, k, n),
                        "rotate awq",
                    ),
                    None => ok(ctx.gpu.rotate_x_mq_batched(&xd, &xrot, k, n), "rotate"),
                }
                let y = ctx.zeros(&[n, m]);
                let prev = ctx.gpu.ordinary_prefill_enter();
                let ((), syms) =
                    traced(ctx, |cx| tier_gemm(cx, tier, &d.w.buf, &xrot, &y, m, k, n));
                ctx.gpu.ordinary_prefill_exit(prev);
                let yh = ctx.dl(&y);
                let reached = consumer_reached(&arch, tier, &syms);
                let (rel, mx) = err_metrics(&yh, refd, n, m, &rows);
                let tol = dense_tol(tier);
                let finite = yh.iter().all(|v| v.is_finite());
                verdict(
                    ctx,
                    &format!("dense.{}", c.site),
                    &format!("{} m={m} k={k} n={n}", tier.name()),
                    reached && finite && rel <= tol,
                    json!({"tier": tier.name(), "consumer_reached": reached, "finite": finite, "rel_rms": rel, "max_abs_over_rms": mx, "tol": tol, "symbols": syms, "out_sha": sha_f32(&yh), "ref_rows": rows.len()}),
                );
                ctx.free(y);
                ctx.restore_flags();
            }
            // AWQ=ones negative control: the same A8 route with the sidecar replaced by ones must be
            // far from the reference (the producer really consumes the sidecar)
            if c.awq && n == 64.min(n_max) && dense_tiers(&arch).contains(&DTier::A8) {
                let ones = ctx.up_f32(&vec![1.0f32; k], &[k]);
                ctx.set_tier(DTier::A8);
                ok(
                    ctx.gpu.rotate_x_mq_awq_batched(&xd, &ones, &xrot, k, n),
                    "rotate ones",
                );
                let y = ctx.zeros(&[n, m]);
                let prev = ctx.gpu.ordinary_prefill_enter();
                tier_gemm(ctx, DTier::A8, &d.w.buf, &xrot, &y, m, k, n);
                ctx.gpu.ordinary_prefill_exit(prev);
                let yh = ctx.dl(&y);
                let (rel, _) = err_metrics(&yh, refd, n, m, &rows);
                ctx.restore_flags();
                verdict(
                    ctx,
                    &format!("dense.{}", c.site),
                    &format!("a8_awq_ones_negctl m={m} k={k} n={n}"),
                    rel > 5.0 * dense_tol(DTier::A8),
                    json!({"rel_rms": rel, "must_exceed": 5.0 * dense_tol(DTier::A8), "kind": "negative_control"}),
                );
                ctx.free(y);
                ctx.free(ones);
            }
            ctx.free(xrot);
            ctx.free(xd);
        }
        free_dense(ctx, d);
    }

    /// The plan grid: every dense width of the Mini visit (Rel 384, K/V 1024, Q/gate 3072 at K=2304,
    /// O 2304 at K=3072) at n = 2 / 63 / 64 / 512 / 1024 / 2048, and the full padded unembed.
    pub fn gate_dense(ctx: &mut Ctx, hfq: &HfqFile, layer: usize, ns: &[usize]) {
        let p = format!("model.llm.layers.{layer}.");
        for (site, wname, m, k) in [
            ("wr", "attn.wr_du.weight", 384usize, H),
            ("wk", "attn.wk_dv.weight", 1024, H),
            ("wq", "attn.wq_du.weight", EATTN, H),
            ("wgate", "attn.gate_attn.weight", EATTN, H),
            ("wo", "attn.wo_ud.weight", H, EATTN),
        ] {
            dense_grid(
                ctx,
                hfq,
                &DenseCase {
                    site,
                    name: format!("{p}{wname}"),
                    m,
                    k,
                    ns,
                    awq: true,
                    rows_cnt: 96,
                },
            );
        }
    }

    /// Full padded unembed (`vocab_size` rows incl. the pad tail, no AWQ sidecar): the head's
    /// 64-row chunks, the 2-row and singleton calls, every supported tier.
    pub fn gate_unembed(ctx: &mut Ctx, hfq: &HfqFile) {
        let vocab = ctx.cfg.vocab_size;
        dense_grid(
            ctx,
            hfq,
            &DenseCase {
                site: "unembed",
                name: "model.llm.unembed.weight".into(),
                m: vocab,
                k: H,
                ns: &[1, 2, 63, 64],
                awq: false,
                rows_cnt: 160,
            },
        );
    }
    // ── gate ROUTER: F16 projection, sigmoid+bias top-8 (ties), K8 scatter invariants ──

    pub fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
        let (mut e2, mut r2) = (0f64, 0f64);
        for (g, w) in got.iter().zip(want) {
            let d = *g as f64 - *w as f64;
            e2 += d * d;
            r2 += (*w as f64) * (*w as f64);
        }
        (e2 / r2.max(1e-300)).sqrt()
    }

    pub fn rel_rms64(got: &[f32], want: &[f64]) -> f64 {
        let (mut e2, mut r2) = (0f64, 0f64);
        for (g, w) in got.iter().zip(want) {
            let d = *g as f64 - *w;
            e2 += d * d;
            r2 += *w * *w;
        }
        (e2 / r2.max(1e-300)).sqrt()
    }

    fn f16_to_f32(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()
    }

    /// Host `SigmoidBiasRenorm` top-k of one logits row (f32 arithmetic, `expf` of the host libm):
    /// biased score `s + bias`, descending, ties to the LOWER expert id; weight `s / (sum + eps) * scale`,
    /// the sum sequential from +0 in rank order.
    pub fn host_topk(
        logits: &[f32],
        bias: Option<&[f32]>,
        k: usize,
        eps: f32,
        scale: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        let s: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
        let mut idx: Vec<usize> = (0..s.len()).collect();
        let key = |e: usize| s[e] + bias.map_or(0.0, |b| b[e]);
        idx.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap().then(a.cmp(&b)));
        let pick: Vec<usize> = idx.into_iter().take(k).collect();
        let mut sum = 0f32;
        for &e in &pick {
            sum += s[e];
        }
        (
            pick.iter().map(|&e| e as i32).collect(),
            pick.iter().map(|&e| s[e] / (sum + eps) * scale).collect(),
        )
    }

    pub fn dl_i32(c: &mut Ctx, t: &GpuTensor) -> Vec<i32> {
        c.dl(t).iter().map(|v| v.to_bits() as i32).collect()
    }

    /// Invariants of one `moe_scatter_fused_k8` product (not the physical within-expert order):
    /// 16-aligned padded offsets, every slot exactly once under its own expert, pad rows -1, the
    /// inverse permutation, live tile ids.
    pub fn scatter_check(ctx: &mut Ctx, tag: &str, ids_h: &[i32]) {
        let slots = ids_h.len();
        let live = slots.min(E);
        let bound = hipfire_dispatch::families::moe::grouped_moe_m_total_bound(slots, E);
        let ids = ctx.up_i32(ids_h, &[slots]);
        let counts = ctx.zeros(&[E]);
        let offsets = ctx.zeros(&[E + 1]);
        let sorted = ctx.up_i32(&vec![-7; bound], &[bound]);
        let tiles = ctx.up_i32(&vec![-7; bound / 16], &[bound / 16]);
        let inv = ctx.up_i32(&vec![-7; slots], &[slots]);
        let (r, syms) = traced(ctx, |c| {
            c.gpu.moe_scatter_fused_k8(
                &ids, &counts, &offsets, &sorted, &tiles, &inv, slots, E, bound, 16,
            )
        });
        ok(r, "scatter");
        let off_h = dl_i32(ctx, &offsets);
        let sorted_h = dl_i32(ctx, &sorted);
        let tiles_h = dl_i32(ctx, &tiles);
        let inv_h = dl_i32(ctx, &inv);
        let mut cnt = vec![0usize; E];
        for &i in ids_h {
            cnt[i as usize] += 1;
        }
        let mut bad: Vec<String> = Vec::new();
        if bound < slots + live * 15 {
            bad.push("bound".into());
        }
        let mut seen = vec![false; slots];
        for e in 0..E {
            let (lo, hi) = (off_h[e] as usize, off_h[e + 1] as usize);
            if lo % 16 != 0 || hi % 16 != 0 || hi < lo || hi > bound {
                bad.push(format!("offsets[{e}]={lo}..{hi}"));
                continue;
            }
            if hi - lo != cnt[e].div_ceil(16) * 16 {
                bad.push(format!(
                    "expert {e}: padded extent {} != ceil16({})",
                    hi - lo,
                    cnt[e]
                ));
            }
            let mut live_n = 0;
            for g in lo..hi {
                let s = sorted_h[g];
                if s < 0 {
                    continue;
                }
                let s = s as usize;
                if s >= slots || ids_h[s] != e as i32 || seen[s] {
                    bad.push(format!("sorted[{g}]={s} not a fresh slot of expert {e}"));
                } else {
                    seen[s] = true;
                    live_n += 1;
                    if inv_h[s] != g as i32 {
                        bad.push(format!("inv[{s}]={} != {g}", inv_h[s]));
                    }
                }
            }
            if live_n != cnt[e] {
                bad.push(format!("expert {e}: {live_n} live rows != {}", cnt[e]));
            }
            for t in lo / 16..hi / 16 {
                if tiles_h[t] != e as i32 {
                    bad.push(format!("tiles[{t}]={} != {e}", tiles_h[t]));
                }
            }
        }
        if seen.iter().any(|s| !s) {
            bad.push("a slot is missing from sorted".into());
        }
        let tail_tiles: std::collections::BTreeSet<i32> =
            tiles_h[off_h[E] as usize / 16..].iter().copied().collect();
        bad.truncate(8);
        verdict(
            ctx,
            "router.scatter_k8",
            tag,
            bad.is_empty(),
            json!({"slots": slots, "bound": bound, "violations": bad, "symbols": syms, "tail_tile_values": tail_tiles, "m_total_used": off_h[E]}),
        );
        for t in [ids, counts, offsets, sorted, tiles, inv] {
            ctx.free(t);
        }
    }

    pub fn gate_router(ctx: &mut Ctx, hfq: &HfqFile, layer: usize) {
        use rdna_compute::ffn_activation::{MoeRouterTopK, RouterKind};
        let p = format!("model.llm.layers.{layer}.");
        let (ri, rb) = tensor_bytes(hfq, &format!("{p}mlp.gate.weight"));
        assert_eq!(ri.quant_type, 1, "typed-XTS router is F16");
        let w_h = f16_to_f32(rb);
        let w = up_raw(ctx, rb);
        let bias_h: Option<Vec<f32>> =
            hfq.tensor_data(&format!("{p}mlp.gate.bias")).map(|(_, b)| {
                if b.len() == E * 4 {
                    b.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                } else {
                    f16_to_f32(b)
                }
            });
        let bias_t = bias_h.as_ref().map(|b| ctx.up_f32(b, &[E]));
        let (eps, scale) = (1e-20f32, ctx.cfg.route_scale);
        for n in [1usize, 2, 7, 63, 64, 512, 2048] {
            let x_h: Vec<f32> = acts(n, H, 0x7007 + n as u64)
                .iter()
                .map(|v| v * 0.25)
                .collect();
            let x = ctx.up_f32(&x_h, &[n, H]);
            let y = ctx.up_f32(&vec![f32::NAN; n * E], &[n, E]);
            ctx.gpu.scratch.invalidate_x_caches_for(x.buf.as_ptr());
            let (r, syms) = traced(ctx, |c| c.gpu.gemm_f16_batched_lmhead(&w, &x, &y, E, H, n));
            ok(r, "gemm_f16_batched_lmhead");
            let yh = ctx.dl(&y);
            // F64 reference: F16-rounded activations x F16 weights
            let xr: Vec<f64> = x_h
                .iter()
                .map(|&v| f16::from_f32(v).to_f32() as f64)
                .collect();
            let refd = matmul_nt(&xr, n, H, &w_h, E);
            let rel = rel_rms64(&yh, &refd);
            let finite = yh.iter().all(|v| v.is_finite());
            verdict(
                ctx,
                "router.f16_logits",
                &format!("n={n} m={E} k={H}"),
                finite && rel < 2e-5,
                json!({"rel_rms": rel, "tol": 2e-5, "finite": finite, "symbols": syms, "out_sha": sha_f32(&yh), "layout": "Y[n, m]"}),
            );
            // top-8 over the DEVICE logits, with and without the correction bias
            for with_bias in [false, true] {
                if with_bias && bias_t.is_none() {
                    continue;
                }
                let mut lg = yh.clone();
                if n >= 4 {
                    // exact ties: experts 3 / 5 / 9 (and 3 / 5 / 6 on the next row) share one logit
                    for (r, e3) in [(0usize, [3usize, 5, 9]), (1, [3, 5, 6])] {
                        for e in e3 {
                            lg[r * E + e] = 6.0;
                        }
                    }
                }
                let lt = ctx.up_f32(&lg, &[n, E]);
                let idt = ctx.up_i32(&vec![-1; n * TOPK], &[n, TOPK]);
                let wt = ctx.up_f32(&vec![f32::NAN; n * TOPK], &[n, TOPK]);
                let bias_ref = if with_bias { bias_t.as_ref() } else { None };
                let (r, syms) = traced(ctx, |c| {
                    c.gpu.ffn_moe_router_topk_f32(&MoeRouterTopK {
                        kind: RouterKind::SigmoidBiasRenorm { eps, scale },
                        logits: &lt,
                        correction_bias: bias_ref,
                        topk_indices: &idt,
                        topk_weights: &wt,
                        rows: n,
                        n_experts: E,
                        top_k: TOPK,
                    })
                });
                ok(r, "router topk");
                let ids_g = dl_i32(ctx, &idt);
                let w_g = ctx.dl(&wt);
                let (mut id_bad, mut w_bad, mut w_max) = (0usize, 0usize, 0f64);
                let hb = if with_bias { bias_h.as_deref() } else { None };
                for r in 0..n {
                    let (hi, hw) = host_topk(&lg[r * E..(r + 1) * E], hb, TOPK, eps, scale);
                    if ids_g[r * TOPK..(r + 1) * TOPK] != hi[..] {
                        id_bad += 1;
                    }
                    for j in 0..TOPK {
                        let d = ((w_g[r * TOPK + j] - hw[j]) / hw[j].max(1e-30)).abs() as f64;
                        w_max = w_max.max(d);
                        if d > 4e-6 {
                            w_bad += 1;
                        }
                    }
                }
                let ties = if n >= 4 && !with_bias {
                    // rows 0 and 1: the tied experts come out in ascending id order
                    let asc = |r: usize, a: usize, b: usize, c: usize| {
                        let row = &ids_g[r * TOPK..(r + 1) * TOPK];
                        let pa = row.iter().position(|&v| v == a as i32);
                        let pb = row.iter().position(|&v| v == b as i32);
                        let pc = row.iter().position(|&v| v == c as i32);
                        matches!((pa, pb, pc), (Some(x), Some(y), Some(z)) if x < y && y < z)
                    };
                    asc(0, 3, 5, 9) && asc(1, 3, 5, 6)
                } else {
                    true
                };
                verdict(
                    ctx,
                    "router.topk_sigmoid_bias",
                    &format!("n={n} bias={with_bias}"),
                    id_bad == 0 && w_bad == 0 && ties,
                    json!({"rows_with_wrong_ids": id_bad, "weights_over_4e-6_rel": w_bad, "max_weight_rel": w_max, "tie_order_lower_id_first": ties, "symbols": syms, "ids_sha": sha_bytes(&ids_g.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())}),
                );
                if with_bias {
                    scatter_check(ctx, &format!("router_ids n={n}"), &ids_g);
                }
                for t in [lt, idt, wt] {
                    ctx.free(t);
                }
            }
            for t in [x, y] {
                ctx.free(t);
            }
        }
        // adversarial routing: one expert owns every slot; one slot per expert; a single token
        scatter_check(ctx, "all_slots_one_expert", &vec![5i32; 64 * TOPK]);
        scatter_check(
            ctx,
            "one_slot_per_expert",
            &(0..E as i32).collect::<Vec<_>>(),
        );
        scatter_check(ctx, "single_token", &[7, 1, 99, 3, 127, 0, 64, 31]);
        scatter_check(
            ctx,
            "skewed_2048",
            &(0..2048 * TOPK)
                .map(|i| ((i * i) % 5 + (i % 3) * 40) as i32)
                .collect::<Vec<_>>(),
        );
        ctx.free(w);
        if let Some(b) = bias_t {
            ctx.free(b);
        }
    }

    // ── gate EXPERTS: grouped tiers vs the scalar decode chain and an F64 block, per arch ──

    /// Per token 8 distinct experts, optionally skewed toward low ids (a few hot experts), and
    /// positive rank weights summing to the route scale.
    pub fn route_synth(t: usize, seed: u64, skew: bool, scale: f32) -> (Vec<i32>, Vec<f32>) {
        let mut r = Rng(seed);
        let mut ids = Vec::with_capacity(t * TOPK);
        let mut w = Vec::with_capacity(t * TOPK);
        for _ in 0..t {
            let mut ch: Vec<i32> = Vec::new();
            while ch.len() < TOPK {
                let u = r.unit();
                let u = if skew { u * u } else { u };
                let e = ((u * E as f32) as usize).min(E - 1) as i32;
                if !ch.contains(&e) {
                    ch.push(e);
                }
            }
            let raw: Vec<f32> = (0..TOPK).map(|_| 0.1 + r.unit()).collect();
            let s: f32 = raw.iter().sum();
            ids.extend(ch);
            w.extend(raw.iter().map(|v| v / s * scale));
        }
        (ids, w)
    }

    /// F64 routed-expert block of `t` tokens from the artifact's effective (AWQ-divided,
    /// dequantized) weights: `sum_r w_r * Down(SiTU(Wgu x))` in rank order.
    pub fn block_f64(
        hfq: &HfqFile,
        layer: usize,
        cfg: &Inkling2Config,
        x: &[f32],
        ids: &[i32],
        w: &[f32],
        t: usize,
    ) -> Vec<f64> {
        let pfx = format!("model.llm.layers.{layer}.");
        let mut cache: HashMap<usize, (Vec<f32>, Vec<f32>)> = HashMap::new();
        let all_gu: Vec<usize> = (0..2 * INTER).collect();
        let all_dn: Vec<usize> = (0..H).collect();
        let mut blk = vec![0f64; t * H];
        for i in 0..t {
            let xi: Vec<f64> = x[i * H..(i + 1) * H].iter().map(|&v| v as f64).collect();
            for r in 0..TOPK {
                let e = ids[i * TOPK + r] as usize;
                let (gu, dn) = cache.entry(e).or_insert_with(|| {
                    (
                        eff_rows(
                            hfq,
                            &format!("{pfx}mlp.experts.{e}.gate_up_proj.weight"),
                            H,
                            &all_gu,
                            true,
                        ),
                        eff_rows(
                            hfq,
                            &format!("{pfx}mlp.experts.{e}.down_proj.weight"),
                            DK,
                            &all_dn,
                            true,
                        ),
                    )
                });
                let y = matmul_nt(&xi, 1, H, gu, 2 * INTER);
                let act: Vec<f64> = (0..INTER)
                    .map(|j| {
                        situ64(
                            y[j],
                            y[INTER + j],
                            cfg.situ_beta as f64,
                            cfg.situ_linear_beta as f64,
                        )
                    })
                    .collect();
                for h in 0..H {
                    let mut acc = 0f64;
                    for j in 0..INTER {
                        acc += dn[h * DK + j] as f64 * act[j];
                    }
                    blk[i * H + h] += w[i * TOPK + r] as f64 * acc;
                }
            }
        }
        blk
    }

    /// Frozen pass bound of an expert tier's block output against the scalar decode chain (same
    /// weights, F32 activations); gfx1201 calibration run before any gfx11 run.
    pub fn expert_tol(arm: Grp) -> f64 {
        match arm {
            Grp::Wonly => 7e-4,
            Grp::A8 => 1.4e-2,
            Grp::Fp8 => 6.3e-2,
            Grp::A4 => 2.2e-1,
        }
    }

    /// W4A8 gate/up through one explicit `(nt, rf)` entry.
    pub fn a8_gu_entry(
        ctx: &mut Ctx,
        ew: &ExpertW,
        dev: &Dev,
        rows_gu: &GpuTensor,
        nt: usize,
        rf: usize,
    ) -> Vec<f32> {
        let xq = ok(
            ctx.gpu.ensure_int8_mmq_x(rows_gu, dev.slots, H),
            "ensure_int8_mmq_x",
        );
        let y = ctx.zeros(&[dev.bound, H]);
        ok(
            ctx.gpu.gemm_mq4g256v2_moe_grouped_a8_sym(
                &ew.gu_ptrs,
                &dev.tiles,
                &dev.offsets,
                &dev.sorted,
                xq,
                &y,
                H,
                H,
                1,
                dev.bound,
                dev.slots,
                nt,
                rf,
            ),
            "grouped a8 entry",
        );
        let h = ctx.dl(&y);
        ctx.free(y);
        h
    }

    /// The grouped-down A8 producer: split chain (`ffn_activation_grouped_f32` + FWHT +
    /// `ensure_int8_mmq_x`, what gfx1151 runs) against the one-launch fused producer, sidecar
    /// bytes; a card the launcher does not admit must refuse it by name.
    pub fn gate_down_producer(ctx: &mut Ctx, ew: &ExpertW, dev: &Dev, y_gu: &GpuTensor, tag: &str) {
        let situ = situ_cfg(&ctx.cfg);
        let act = ctx.zeros(&[dev.slots, DK]);
        let rot = ctx.zeros(&[dev.slots, DK]);
        let (r, syms_split) = traced(ctx, |c| {
            ok(
                c.gpu.ffn_activation_grouped_f32(&FfnActivationGrouped {
                    activation: situ,
                    y_grouped: y_gu,
                    sorted_slot_index: &dev.sorted,
                    expert_tile_ids: &dev.tiles,
                    out: &act,
                    m_total: dev.bound,
                    block_m: 16,
                    logical_n: INTER,
                    phys_n: DK,
                    round_inputs: false,
                    round_output: false,
                    awq_table: ew.dn_awq_ptrs.as_ref(),
                    n_experts: E,
                }),
                "grouped situ",
            );
            ok(
                c.gpu.rotate_x_mq_batched(&act, &rot, DK, dev.slots),
                "rotate",
            );
        });
        let () = r;
        let want = quantize_ctrl(ctx, &rot, dev.slots, DK);
        let arch = ctx.gpu.arch.clone();
        let res = ok(ctx.gpu.reserve_int8_mmq(DK, dev.slots), "reserve");
        let ptr = res.ptr();
        poison_at(ctx, ptr, fz_q8_bytes(dev.slots, DK), 0x5a);
        let fused = ctx.gpu.ffn_activation_grouped_rotate_i8_f32(
            &FfnActivationGroupedI8 {
                activation: situ,
                y_grouped: y_gu,
                sorted_slot_index: &dev.sorted,
                expert_tile_ids: &dev.tiles,
                x_out: None,
                m_total: dev.bound,
                block_m: 16,
                logical_n: INTER,
                phys_n: DK,
                total_slots: dev.slots,
                round_inputs: false,
                round_output: false,
                awq_table: ew.dn_awq_ptrs.as_ref(),
                n_experts: E,
            },
            res,
        );
        match (fused, fused_down_producer_admitted(&arch)) {
            (Ok(_), true) => {
                let got = dl_bytes_at(ctx, ptr, fz_q8_bytes(dev.slots, DK));
                bytes_verdict(
                    ctx,
                    "experts.down_producer_fused",
                    tag,
                    &got,
                    &want,
                    json!({"control": "ffn_activation_grouped_f32 + rotate_x_mq_batched + ensure_int8_mmq_x", "split_symbols": syms_split, "fused_symbol": "ffn_grouped_activation_rotate_i8 (grouped_rotate_i8_entry)"}),
                );
            }
            (Err(e), false) => {
                let e = format!("{e:?}");
                verdict(
                    ctx,
                    "experts.down_producer_fused",
                    tag,
                    e.contains("ffn_activation_grouped_rotate_i8_f32") && e.contains(" only"),
                    json!({"expected": "named refusal on this card (split chain is the route)", "error": e, "split_symbols": syms_split}),
                );
            }
            (Ok(_), false) => verdict(
                ctx,
                "experts.down_producer_fused",
                tag,
                false,
                json!({"why": "ran on a card the launcher is not admitted on"}),
            ),
            (Err(e), true) => verdict(
                ctx,
                "experts.down_producer_fused",
                tag,
                false,
                json!({"why": "admitted launcher failed", "error": format!("{e:?}")}),
            ),
        }
        ctx.free(act);
        ctx.free(rot);
    }

    pub fn gate_experts(ctx: &mut Ctx, hfq: &HfqFile, layer: usize, ts: &[usize]) {
        let arch = ctx.gpu.arch.clone();
        let ew = upload_experts(ctx, hfq, layer, Path::new(""));
        ctx.sym_verdict = Some(ew.sym);
        verdict(
            ctx,
            "experts.headers",
            "all 128 gate_up + down headers symmetric (zp == -8 sc)",
            ew.sym,
            json!({}),
        );
        let scale = ctx.cfg.route_scale;
        for &t in ts {
            let (ids_h, w_h) = route_synth(t, 0xe0e0 + t as u64, t >= 16, scale);
            let x_h = acts(t, H, 0xe1 + t as u64);
            let dev = make_dev(ctx, &x_h, &ids_h, &w_h);
            // scalar decode chain: the E reference (decode arithmetic, F32 activations)
            let (gu_t, blk_t) = chain_scalar_xts(ctx, &ew, &dev.x, &dev.ids, &dev.w, t);
            let gu_s = ctx.dl(&gu_t);
            let blk_s = ctx.dl(&blk_t);
            ctx.free(gu_t);
            ctx.free(blk_t);
            let ref64 =
                (t <= 2).then(|| block_f64(hfq, layer, &ctx.cfg.clone(), &x_h, &ids_h, &w_h, t));
            if let Some(r) = &ref64 {
                let rel = rel_rms64(&blk_s, r);
                verdict(
                    ctx,
                    "experts.scalar_chain",
                    &format!("tokens={t} vs F64"),
                    rel < 5e-4,
                    json!({"rel_rms": rel, "tol": 5e-4, "out_sha": sha_f32(&blk_s)}),
                );
            }
            let rows_gu = gu_rows_xts(ctx, &ew, &dev.x, &dev.ids, t);
            let mut a8_block: Option<Vec<f32>> = None;
            for &arm in expert_tiers(&arch) {
                let ((gu_g, blk_g, det), syms) =
                    traced(ctx, |c| chain_grouped(c, arm, &ew, &dev, &rows_gu));
                let finite = blk_g.iter().all(|v| v.is_finite());
                let rel_blk = rel_rms(&blk_g, &blk_s);
                let rel_gu = rel_rms(&gu_g, &gu_s);
                let rel64 = ref64.as_ref().map(|r| rel_rms64(&blk_g, r));
                let tol = expert_tol(arm);
                let mut det = det;
                det.as_object_mut().map(|o| {
                    o.insert("symbols".into(), json!(syms));
                    o.insert("rel_rms_block_vs_scalar".into(), json!(rel_blk));
                    o.insert("rel_rms_gate_up_vs_scalar".into(), json!(rel_gu));
                    o.insert("rel_rms_block_vs_f64".into(), json!(rel64));
                    o.insert("tol_vs_scalar".into(), json!(tol));
                    o.insert("slots".into(), json!(dev.slots));
                    o.insert("m_total".into(), json!(dev.bound));
                    o.insert("out_sha".into(), json!(sha_f32(&blk_g)));
                });
                verdict(
                    ctx,
                    &format!("experts.{}", arm.name()),
                    &format!("tokens={t}"),
                    finite && rel_blk <= tol && rel_gu <= tol,
                    det,
                );
                if arm == Grp::A8 {
                    a8_block = Some(blk_g);
                }
            }
            // W4A8 specifics (every card has the arm)
            if expert_tiers(&arch).contains(&Grp::A8) {
                let sel = a8_entry(&arch, dev.bound, H);
                let base = a8_gu_entry(ctx, &ew, &dev, &rows_gu, sel.0, sel.1);
                for &(nt, rf) in g::a8_entries(&arch) {
                    if rf == 2 && H % 128 != 0 {
                        continue;
                    }
                    let h = a8_gu_entry(ctx, &ew, &dev, &rows_gu, nt, rf);
                    bits_verdict(
                        ctx,
                        "experts.grouped_a8_entries",
                        &format!("tokens={t} nt{nt}r{rf} vs selected nt{}r{}", sel.0, sel.1),
                        &h,
                        &base,
                        json!({"symbol": g::symbol_a8_gfx11(nt, rf).filter(|_| arch != "gfx1201").or_else(|| g::symbol_a8(nt, rf)), "m_total": dev.bound}),
                    );
                }
                // the product dispatch (`grouped_qt44_gemm_tier`) is the selected entry
                let y = ctx.zeros(&[dev.bound, H]);
                let tables = GroupedQt44Tables {
                    expert_weight_ptrs: &ew.gu_ptrs,
                    weight_dtype: DType::MQ4G256V2,
                    expert_tile_ids: &dev.tiles,
                    expert_offsets: &dev.offsets,
                    sorted_slot_index: &dev.sorted,
                };
                let (r, syms) = traced(ctx, |c| {
                    grouped_qt44_gemm_tier(
                        &mut c.gpu,
                        PrefillActTier::A8,
                        &tables,
                        &rows_gu,
                        &y,
                        H,
                        H,
                        1,
                        dev.bound,
                        dev.slots,
                    )
                });
                ok(r.map_err(|e| format!("{e}")), "grouped_qt44_gemm_tier");
                let got = ctx.dl(&y);
                bits_verdict(
                    ctx,
                    "experts.grouped_a8_dispatch",
                    &format!("tokens={t}"),
                    &got,
                    &base,
                    json!({"symbols": syms, "entry": [sel.0, sel.1]}),
                );
                // down producer split vs fused, on the A8 gate/up output
                gate_down_producer(ctx, &ew, &dev, &y, &format!("tokens={t}"));
                ctx.free(y);
            }
            // negative controls: grouped A4 / FP8 must be refused by name where the card has no module
            if arch != "gfx1201" {
                for tier in [PrefillActTier::A4, PrefillActTier::Fp8] {
                    let y = ctx.zeros(&[dev.bound, H]);
                    let tables = GroupedQt44Tables {
                        expert_weight_ptrs: &ew.gu_ptrs,
                        weight_dtype: DType::MQ4G256V2,
                        expert_tile_ids: &dev.tiles,
                        expert_offsets: &dev.offsets,
                        sorted_slot_index: &dev.sorted,
                    };
                    let r = grouped_qt44_gemm_tier(
                        &mut ctx.gpu,
                        tier,
                        &tables,
                        &rows_gu,
                        &y,
                        H,
                        H,
                        1,
                        dev.bound,
                        dev.slots,
                    );
                    let msg = r.as_ref().err().map(|e| format!("{e}"));
                    verdict(
                        ctx,
                        "experts.grouped_refusal",
                        &format!("tokens={t} tier={tier:?}"),
                        r.is_err(),
                        json!({"expected": "refusal: no gfx11 grouped A4/FP8 module", "error": msg}),
                    );
                    ctx.free(y);
                }
            }
            // AWQ = ones negative control (producers still run): the A8 block must move away
            if t == ts[0] || t == *ts.last().unwrap() {
                if let Some(good) = &a8_block {
                    let ones = awq_tabs(ctx, hfq, layer, true);
                    let rows_ones = {
                        let r = ctx.zeros(&[dev.slots, H]);
                        for i in 0..t {
                            ok(
                                ctx.gpu.rotate_x_mq_awq_topk(
                                    &dev.x.sub_offset(i * H, H),
                                    &ones.gu_ptrs,
                                    &dev.ids.sub_offset(i * TOPK, TOPK),
                                    &r.sub_offset(i * TOPK * H, TOPK * H),
                                    H,
                                    TOPK,
                                    E,
                                ),
                                "rotate ones",
                            );
                        }
                        r
                    };
                    let (_, blk_ones, _) = chain_grouped_ones(ctx, &ew, &ones, &dev, &rows_ones);
                    let moved = rel_rms(&blk_ones, good);
                    let err_ones = rel_rms(&blk_ones, &blk_s);
                    let err_good = rel_rms(good, &blk_s);
                    verdict(
                        ctx,
                        "experts.awq_ones_negctl",
                        &format!("tokens={t}"),
                        moved > 0.05 && err_ones > 5.0 * err_good,
                        json!({"kind": "negative_control", "rel_moved": moved, "rel_vs_scalar_with_ones": err_ones, "rel_vs_scalar_real_awq": err_good}),
                    );
                    ctx.free(rows_ones);
                    free_awq(ctx, ones);
                }
            }
            ctx.free(rows_gu);
            free_dev(ctx, dev);
        }
        free_experts(ctx, ew);
    }

    /// The W4A8 grouped chain with the per-expert AWQ tables of `ones` substituted in the SiTU
    /// activation stage (the gate/up rows `rows_gu` come from the same tables).
    pub fn chain_grouped_ones(
        ctx: &mut Ctx,
        ew: &ExpertW,
        ones: &AwqTabs,
        dev: &Dev,
        rows_gu: &GpuTensor,
    ) -> (Vec<f32>, Vec<f32>, Value) {
        let y_gu = ctx.zeros(&[dev.bound, H]);
        grouped_gemm(ctx, Grp::A8, &ew.gu_ptrs, dev, rows_gu, &y_gu, H, H);
        let act = ctx.zeros(&[dev.slots, DK]);
        ok(
            ctx.gpu.ffn_activation_grouped_f32(&FfnActivationGrouped {
                activation: situ_cfg(&ctx.cfg),
                y_grouped: &y_gu,
                sorted_slot_index: &dev.sorted,
                expert_tile_ids: &dev.tiles,
                out: &act,
                m_total: dev.bound,
                block_m: 16,
                logical_n: INTER,
                phys_n: DK,
                round_inputs: false,
                round_output: false,
                awq_table: Some(&ones.dn_ptrs),
                n_experts: E,
            }),
            "situ grouped ones",
        );
        let rot = ctx.zeros(&[dev.slots, DK]);
        ok(
            ctx.gpu.rotate_x_mq_batched(&act, &rot, DK, dev.slots),
            "rotate",
        );
        let y_dn = ctx.zeros(&[dev.bound, H]);
        grouped_gemm(ctx, Grp::A8, &ew.dn_ptrs, dev, &rot, &y_dn, H, DK);
        let out = combine(ctx, &y_dn, Some(&dev.inv), dev);
        let gu_h = ctx.dl(&y_gu);
        let blk = ctx.dl(&out);
        for t in [y_gu, act, rot, y_dn, out] {
            ctx.free(t);
        }
        (unscatter(&gu_h, &dev.inv_h, H), blk, json!({}))
    }

    // ── gate CAPS / Q8 consumer / negative controls / timing ──

    /// Capability facts of the exact card as the product predicates report them (info records).
    pub fn gate_caps(ctx: &mut Ctx) {
        let arch = ctx.gpu.arch.clone();
        let mut rows: Vec<Value> = Vec::new();
        for tier in dense_tiers(&arch) {
            ctx.set_tier(*tier);
            let prev = ctx.gpu.ordinary_prefill_enter();
            rows.push(json!({
                "dense_tier": tier.name(),
                "a8_prefill_active(2304@64)": ctx.gpu.a8_prefill_active(64, H),
                "inkling2_dense_a8_prequant_active(64,2304)": ctx.gpu.inkling2_dense_a8_prequant_active(64, H),
                "mq4g256v2_shared_iu4_supported(2304,64)": ctx.gpu.mq4g256v2_shared_iu4_supported(H, 64),
                "iu4_producer_sidecar_active(64,2304)": ctx.gpu.iu4_producer_sidecar_active(64, H),
            }));
            ctx.gpu.ordinary_prefill_exit(prev);
            ctx.restore_flags();
        }
        let f = ctx.gpu.flags.clone();
        ctx.rec(
            None,
            "gates",
            "caps",
            "predicates",
            json!({
                "status": "info",
                "arch": arch,
                "per_tier": rows,
                "iu4_prefill_enabled": f.iu4_prefill_enabled(),
                "a8_prefill_enabled_default": f.a8_prefill_enabled(),
                "gfx12_producer_quant_fused_enabled": f.gfx12_producer_quant_fused_enabled(),
                "moe_sym_iu4_requested": ctx.gpu.moe_sym_iu4_requested(),
                "moe_sym_iu4_disabled": ctx.gpu.moe_sym_iu4_disabled(),
                "grouped_a8_supported": g::a8_supported(&arch),
                "grouped_a4_fp8_supported": g::a4_fp8_supported(&arch),
                "fused_down_producer_launcher_admitted": fused_down_producer_admitted(&arch),
            }),
        );
    }

    /// The A8 `set` epilogue consumer against memset + `add` (bitwise), on the real dense weights
    /// and widths, over a sidecar the standalone quantizer made.
    pub fn gate_q8_consumer(ctx: &mut Ctx, hfq: &HfqFile, layer: usize) {
        let p = format!("model.llm.layers.{layer}.");
        for (site, wname, m, k) in [
            ("wr", "attn.wr_du.weight", 384usize, H),
            ("wk", "attn.wk_dv.weight", 1024, H),
            ("wq", "attn.wq_du.weight", EATTN, H),
            ("wo", "attn.wo_ud.weight", H, EATTN),
        ] {
            let mut sym = true;
            let d = upload_dense(ctx, hfq, &format!("{p}{wname}"), m, k, &mut sym);
            for n in [2usize, 63, 64, 512, 2048] {
                let xd = ctx.up_f32(&acts(n, k, 0x5e7 + n as u64), &[n, k]);
                let xrot = ctx.zeros(&[n, k]);
                ok(
                    ctx.gpu.rotate_x_mq_awq_batched(
                        &xd,
                        d.w.awq_scale.as_ref().unwrap(),
                        &xrot,
                        k,
                        n,
                    ),
                    "rotate",
                );
                let xq = ok(ctx.gpu.ensure_int8_mmq_x(&xrot, n, k), "quantize");
                let y_add = ctx.zeros(&[n, m]);
                let (r, s_add) = traced(ctx, |c| {
                    c.gpu
                        .gemm_mq4g256v2_mmq_add_prequant_i8(&d.w.buf, xq, &y_add, m, k, n)
                });
                ok(r, "add prequant i8");
                let y_set = ctx.up_f32(&vec![f32::NAN; n * m], &[n, m]);
                let (r, s_set) = traced(ctx, |c| {
                    c.gpu
                        .gemm_mq4g256v2_mmq_set_prequant_i8(&d.w.buf, xq, &y_set, m, k, n)
                });
                ok(r, "set prequant i8");
                let (a, b) = (ctx.dl(&y_add), ctx.dl(&y_set));
                bits_verdict(
                    ctx,
                    &format!("q8.set_vs_add.{site}"),
                    &format!("m={m} k={k} n={n}"),
                    &b,
                    &a,
                    json!({"add_symbols": s_add, "set_symbols": s_set, "y_poisoned_with_nan_before_set": true}),
                );
                for t in [xd, xrot, y_add, y_set] {
                    ctx.free(t);
                }
            }
            free_dense(ctx, d);
        }
    }

    /// The producers must actually consume their AWQ table: output with a ones table differs from
    /// the real-table output in the vast majority of elements.
    pub fn gate_negctl_producers(ctx: &mut Ctx, hfq: &HfqFile, layer: usize) {
        pf_ensure(ctx);
        let (s1, s2) = mq_signs(ctx);
        let real = awq_tabs(ctx, hfq, layer, false);
        let ones = awq_tabs(ctx, hfq, layer, true);
        let toks = 16usize;
        let slots = toks * TOPK;
        let x = ctx.up_f32(&acts(toks, H, 0x9e9), &[toks, H]);
        let ids = ctx.up_i32(&slot_ids(slots, 0x77, true), &[slots]);
        let mut outs: Vec<Vec<f32>> = Vec::new();
        for tbl in [&real.gu_ptrs, &ones.gu_ptrs] {
            let got = ctx.zeros(&[slots, H]);
            let mut b = KernargBlob::new();
            b.push_ptr(p(&x));
            b.push_ptr(p(&got));
            b.push_ptr(p(tbl));
            b.push_ptr(p(&ids));
            b.push_ptr(s1);
            b.push_ptr(s2);
            b.push_i32(H as i32);
            b.push_i32(E as i32);
            b.push_i32(TOPK as i32);
            launch(
                ctx,
                "ink_pf_rotate_awq_slots",
                [((H / 256) * slots) as u32, 1, 1],
                [32, 1, 1],
                0,
                b,
            );
            outs.push(ctx.dl(&got));
            ctx.free(got);
        }
        let differ = outs[0]
            .iter()
            .zip(&outs[1])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let frac = differ as f64 / outs[0].len() as f64;
        verdict(
            ctx,
            "negctl.pf_rotate_awq_slots",
            "real sidecar vs ones sidecar",
            frac > 0.9,
            json!({"kind": "negative_control", "fraction_of_elements_that_differ": frac}),
        );
        ctx.free(x);
        ctx.free(ids);
        free_awq(ctx, real);
        free_awq(ctx, ones);
    }

    pub fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    /// Wall time of `f` over `reps` synchronized repetitions: (median, (max - min) / median), ms.
    pub fn time_reps(ctx: &mut Ctx, reps: usize, mut f: impl FnMut(&mut Ctx)) -> (f64, f64) {
        f(ctx); // warm (JIT, caches)
        ctx.sync();
        let mut v = Vec::new();
        for _ in 0..reps {
            ctx.sync();
            let t0 = std::time::Instant::now();
            f(ctx);
            ctx.sync();
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mn = v.iter().cloned().fold(f64::MAX, f64::min);
        let mx = v.iter().cloned().fold(0.0, f64::max);
        let med = median(&mut v);
        (med, (mx - mn) / med)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rec_timing(
        ctx: &mut Ctx,
        name: &str,
        rows: usize,
        reps: usize,
        split: (f64, f64),
        fused: Option<(f64, f64)>,
    ) {
        let arch = ctx.gpu.arch.clone();
        let body = match fused {
            Some(f) => {
                let gain = (split.0 - f.0) / split.0;
                let floor = 0.03f64.max(split.1).max(f.1);
                json!({"status": "info", "split_ms_median": split.0, "split_spread": split.1, "fused_ms_median": f.0, "fused_spread": f.1,
                       "fused_gain": gain, "noise_floor": floor, "fused_wins": gain > floor, "rows": rows, "reps": reps})
            }
            None => {
                json!({"status": "info", "split_ms_median": split.0, "split_spread": split.1, "fused": "not admitted on this card", "rows": rows, "reps": reps})
            }
        };
        ctx.rec(None, "gates", &format!("timing.{name}"), &arch, body);
    }

    /// One plain-row producer launch row: gamma norm of the input row feeding one AWQ producer.
    pub fn mk_row<'a>(
        gam: &'a GpuTensor,
        eps: f32,
        awq: &'a GpuTensor,
        rot: &'a GpuTensor,
    ) -> FzRow<'a> {
        FzRow {
            raw: None,
            targets: vec![FzTarget {
                gamma: Some(gam),
                eps,
                out: None,
                rots: vec![(awq, rot)],
            }],
        }
    }

    /// Whole-chain A/B of the optional A8 fusions at the 2048-row block (timing class only): the dense
    /// attention-input chain (mix/norm/producers + Q/R/gate/K/V GEMMs) and the output chain (gate-rot +
    /// O GEMM), F32 producer + batched entry vs sidecar producer + `set` consumer.
    pub fn gate_timing_dense(ctx: &mut Ctx, hfq: &HfqFile, layer: usize) {
        let n = 2048usize;
        let e = H;
        let eps = ctx.cfg.rms_norm_eps;
        let p = format!("model.llm.layers.{layer}.");
        let mut sym = true;
        let wq = upload_dense(
            ctx,
            hfq,
            &format!("{p}attn.wq_du.weight"),
            EATTN,
            e,
            &mut sym,
        );
        let wr = upload_dense(ctx, hfq, &format!("{p}attn.wr_du.weight"), 384, e, &mut sym);
        let wg = upload_dense(
            ctx,
            hfq,
            &format!("{p}attn.gate_attn.weight"),
            EATTN,
            e,
            &mut sym,
        );
        let wk = upload_dense(
            ctx,
            hfq,
            &format!("{p}attn.wk_dv.weight"),
            1024,
            e,
            &mut sym,
        );
        let wv = upload_dense(
            ctx,
            hfq,
            &format!("{p}attn.wv_dv.weight"),
            1024,
            e,
            &mut sym,
        );
        let wo = upload_dense(
            ctx,
            hfq,
            &format!("{p}attn.wo_ud.weight"),
            e,
            EATTN,
            &mut sym,
        );
        let gam = ctx.up_f32(&scales(e, 1), &[e]);
        let x_in: Vec<GpuTensor> = (0..3)
            .map(|i| ctx.up_f32(&acts(n, e, 500 + i), &[n, e]))
            .collect();
        let (rq, rk, rv) = (ctx.zeros(&[n, e]), ctx.zeros(&[n, e]), ctx.zeros(&[n, e]));
        let (sq, sk, sv) = (
            poisoned_sidecar(ctx, n, e),
            poisoned_sidecar(ctx, n, e),
            poisoned_sidecar(ctx, n, e),
        );
        let y: Vec<GpuTensor> = [EATTN, 384, EATTN, 1024, 1024]
            .iter()
            .map(|&m| ctx.zeros(&[n, m]))
            .collect();
        let (aq, ak, av) = (
            wq.w.awq_scale.as_ref().unwrap(),
            wk.w.awq_scale.as_ref().unwrap(),
            wv.w.awq_scale.as_ref().unwrap(),
        );
        let reps = 20;
        ctx.set_tier(DTier::A8);
        let gemms: [(&DenseW, usize); 5] = [(&wq, 0), (&wr, 0), (&wg, 0), (&wk, 1), (&wv, 2)];
        let split = |c: &mut Ctx| {
            let prev = c.gpu.ordinary_prefill_enter();
            let mk = |a, r| mk_row(&gam, eps, a, r);
            let spec = vec![mk(aq, &rq), mk(ak, &rk), mk(av, &rv)];
            let refs: Vec<&GpuTensor> = x_in.iter().collect();
            ok(
                c.gpu.inkling2_fz_mix_norm_rot(&Inkling2FzMixNormRot {
                    states: &refs,
                    query: None,
                    out: &spec,
                    rows: n,
                    n: e,
                    mix_eps: eps,
                }),
                "fz",
            );
            for (i, (w, which)) in gemms.iter().enumerate() {
                let x = [&rq, &rk, &rv][*which];
                ok(
                    c.gpu
                        .gemm_mq4g256v2_batched_lmhead(&w.w.buf, x, &y[i], w.w.m, w.w.k, n),
                    "gemm",
                );
            }
            c.gpu.ordinary_prefill_exit(prev);
        };
        let fused = |c: &mut Ctx| {
            let mk = |a, r| mk_row(&gam, eps, a, r);
            let spec = vec![mk(aq, &sq), mk(ak, &sk), mk(av, &sv)];
            let refs: Vec<&GpuTensor> = x_in.iter().collect();
            ok(
                c.gpu.inkling2_fz_mix_norm_rot_q8(&Inkling2FzMixNormRot {
                    states: &refs,
                    query: None,
                    out: &spec,
                    rows: n,
                    n: e,
                    mix_eps: eps,
                }),
                "fz q8",
            );
            for (i, (w, which)) in gemms.iter().enumerate() {
                let xq = [&sq, &sk, &sv][*which];
                ok(
                    c.gpu
                        .inkling2_dense_a8_set(&w.w.buf, xq, &y[i], w.w.m, w.w.k, n),
                    "set gemm",
                );
            }
        };
        let a = time_reps(ctx, reps, split);
        let b = time_reps(ctx, reps, fused);
        rec_timing(ctx, "dense_attn_input_chain", n, reps, a, Some(b));
        // output chain: gate-rot + O
        let attn = ctx.up_f32(&acts(n, EATTN, 700), &[n, EATTN]);
        let gate = ctx.up_f32(&acts(n, EATTN, 701), &[n, EATTN]);
        let xo = ctx.zeros(&[n, EATTN]);
        let so = poisoned_sidecar(ctx, n, EATTN);
        let yo = ctx.zeros(&[n, e]);
        let ao = wo.w.awq_scale.as_ref().unwrap();
        let split_o = |c: &mut Ctx| {
            let prev = c.gpu.ordinary_prefill_enter();
            ok(
                c.gpu.inkling2_fz_gate_rot(&attn, &gate, ao, &xo, EATTN, n),
                "gate rot",
            );
            ok(
                c.gpu
                    .gemm_mq4g256v2_batched_lmhead(&wo.w.buf, &xo, &yo, e, EATTN, n),
                "wo gemm",
            );
            c.gpu.ordinary_prefill_exit(prev);
        };
        let fused_o = |c: &mut Ctx| {
            ok(
                c.gpu
                    .inkling2_fz_gate_rot_q8(&attn, &gate, ao, &so, EATTN, n),
                "gate rot q8",
            );
            ok(
                c.gpu
                    .inkling2_dense_a8_set(&wo.w.buf, &so, &yo, e, EATTN, n),
                "wo set",
            );
        };
        let a = time_reps(ctx, reps, split_o);
        let b = time_reps(ctx, reps, fused_o);
        rec_timing(ctx, "dense_output_chain", n, reps, a, Some(b));
        ctx.restore_flags();
        for t in [wq, wr, wg, wk, wv, wo] {
            free_dense(ctx, t);
        }
        for t in x_in
            .into_iter()
            .chain([rq, rk, rv, sq, sk, sv, gam, attn, gate, xo, so, yo])
            .chain(y)
        {
            ctx.free(t);
        }
    }

    /// Grouped-down producer A/B (timing class only) at 2048 tokens: the split chain every card has
    /// (`ffn_activation_grouped_f32` + FWHT + `ensure_int8_mmq_x`) against the fused producer where
    /// the launcher admits the card.
    pub fn gate_timing_experts(ctx: &mut Ctx, hfq: &HfqFile, layer: usize) {
        let arch = ctx.gpu.arch.clone();
        let t = 2048usize;
        let ew = upload_experts(ctx, hfq, layer, Path::new(""));
        let (ids_h, w_h) = route_synth(t, 0xe0e0 + t as u64, true, ctx.cfg.route_scale);
        let x_h = acts(t, H, 0xe1 + t as u64);
        let dev = make_dev(ctx, &x_h, &ids_h, &w_h);
        let rows_gu = gu_rows_xts(ctx, &ew, &dev.x, &dev.ids, t);
        let y_gu = ctx.zeros(&[dev.bound, H]);
        grouped_gemm(ctx, Grp::A8, &ew.gu_ptrs, &dev, &rows_gu, &y_gu, H, H);
        let situ = situ_cfg(&ctx.cfg);
        let act = ctx.zeros(&[dev.slots, DK]);
        let rot = ctx.zeros(&[dev.slots, DK]);
        let reps = 20;
        let split = |c: &mut Ctx| {
            ok(
                c.gpu.ffn_activation_grouped_f32(&FfnActivationGrouped {
                    activation: situ,
                    y_grouped: &y_gu,
                    sorted_slot_index: &dev.sorted,
                    expert_tile_ids: &dev.tiles,
                    out: &act,
                    m_total: dev.bound,
                    block_m: 16,
                    logical_n: INTER,
                    phys_n: DK,
                    round_inputs: false,
                    round_output: false,
                    awq_table: ew.dn_awq_ptrs.as_ref(),
                    n_experts: E,
                }),
                "situ",
            );
            ok(
                c.gpu.rotate_x_mq_batched(&act, &rot, DK, dev.slots),
                "rotate",
            );
            ok(c.gpu.ensure_int8_mmq_x(&rot, dev.slots, DK), "quantize");
        };
        let a = time_reps(ctx, reps, split);
        let b = if fused_down_producer_admitted(&arch) {
            let fused = |c: &mut Ctx| {
                let res = ok(c.gpu.reserve_int8_mmq(DK, dev.slots), "reserve");
                ok(
                    c.gpu
                        .ffn_activation_grouped_rotate_i8_f32(
                            &FfnActivationGroupedI8 {
                                activation: situ,
                                y_grouped: &y_gu,
                                sorted_slot_index: &dev.sorted,
                                expert_tile_ids: &dev.tiles,
                                x_out: None,
                                m_total: dev.bound,
                                block_m: 16,
                                logical_n: INTER,
                                phys_n: DK,
                                total_slots: dev.slots,
                                round_inputs: false,
                                round_output: false,
                                awq_table: ew.dn_awq_ptrs.as_ref(),
                                n_experts: E,
                            },
                            res,
                        )
                        .map_err(|e| format!("{e:?}")),
                    "fused producer",
                );
            };
            Some(time_reps(ctx, reps, fused))
        } else {
            None
        };
        rec_timing(ctx, "grouped_down_producer", dev.slots, reps, a, b);
        for tt in [y_gu, act, rot, rows_gu] {
            ctx.free(tt);
        }
        free_dev(ctx, dev);
        free_experts(ctx, ew);
    }

    // ── gate ROW: one-row fusions (P source, K recipe today): qualification probes ──
    //
    // `inkling2_fz_gemv_segs` / `inkling2_fz_gemv_conv_res` / `inkling2_fz_route_row` are gfx1201 recipes
    // (the r2 lanes GEMV arithmetic). On gfx11 they are admitted only if they compile for the exact
    // target AND are bitwise the ACTUAL gfx11 leaves (`weight_gemv_prerotated`, the split routing chain),
    // not the gfx1201 r2 arithmetic. A probe records `probe_qualifies` / `probe_disqualified`; it never
    // counts as a pass, and a disqualification is not a harness failure (the fusion stays K).

    pub fn probe(ctx: &mut Ctx, site: &str, route: &str, qualifies: bool, mut body: Value) {
        let o = body.as_object_mut().unwrap();
        o.insert(
            "status".into(),
            json!(if qualifies {
                "probe_qualifies"
            } else {
                "probe_disqualified"
            }),
        );
        ctx.rec(None, "gates", site, route, body);
    }

    pub fn gate_row_gemv(ctx: &mut Ctx, hfq: &HfqFile, layer: usize) {
        let p = format!("model.llm.layers.{layer}.");
        let mut sym = true;
        let ws: Vec<(&str, DenseW)> = [
            ("wq", "attn.wq_du.weight", EATTN),
            ("wk", "attn.wk_dv.weight", 1024),
            ("wv", "attn.wv_dv.weight", 1024),
            ("wr", "attn.wr_du.weight", 384),
            ("wgate", "attn.gate_attn.weight", EATTN),
        ]
        .iter()
        .map(|&(n, w, m)| {
            (
                n,
                upload_dense(ctx, hfq, &format!("{p}{w}"), m, H, &mut sym),
            )
        })
        .collect();
        for seed in 0..4u64 {
            let xr: Vec<GpuTensor> = ws
                .iter()
                .map(|(_, d)| {
                    let x = ctx.up_f32(&acts(1, H, 0x6e7 + seed), &[H]);
                    let r = ctx.zeros(&[H]);
                    ok(
                        ctx.gpu.rotate_x_mq_awq_batched(
                            &x,
                            d.w.awq_scale.as_ref().unwrap(),
                            &r,
                            H,
                            1,
                        ),
                        "rotate",
                    );
                    ctx.free(x);
                    r
                })
                .collect();
            let want: Vec<Vec<f32>> = ws
                .iter()
                .zip(&xr)
                .map(|((_, d), x)| {
                    let y = ctx.zeros(&[d.w.m]);
                    ok(
                        weight_gemv_prerotated(&mut ctx.gpu, &d.w, x, Some(x), &y),
                        "weight_gemv_prerotated",
                    );
                    let h = ctx.dl(&y);
                    ctx.free(y);
                    h
                })
                .collect();
            let ys: Vec<GpuTensor> = ws
                .iter()
                .map(|(_, d)| ctx.up_f32(&vec![f32::NAN; d.w.m], &[d.w.m]))
                .collect();
            let segs: Vec<rdna_compute::inkling2_fuse_row::FzGemvSeg<'_>> = ws
                .iter()
                .zip(&xr)
                .zip(&ys)
                .map(
                    |(((_, d), x), y)| rdna_compute::inkling2_fuse_row::FzGemvSeg {
                        w: &d.w.buf,
                        x_rot: x,
                        y,
                        m: d.w.m,
                    },
                )
                .collect();
            let (r, syms) = traced(ctx, |c| c.gpu.inkling2_fz_gemv_segs(&segs, H));
            drop(segs);
            match r {
                Ok(()) => {
                    let mut bad = Vec::new();
                    for (((n, _), y), w) in ws.iter().zip(&ys).zip(&want) {
                        let g = ctx.dl(y);
                        let (nb, _) = bit_diff(&g, w);
                        if nb != 0 {
                            bad.push((n.to_string(), nb));
                        }
                    }
                    probe(
                        ctx,
                        "row.fz_gemv_segs",
                        &format!("5 projections k={H} seed={seed}"),
                        bad.is_empty(),
                        json!({"control": "weight_gemv_prerotated (the actual leaf on this card)", "mismatching_outputs": bad, "symbols": syms}),
                    );
                }
                Err(e) => probe(
                    ctx,
                    "row.fz_gemv_segs",
                    &format!("5 projections k={H} seed={seed}"),
                    false,
                    json!({"error": format!("{e:?}").chars().take(400).collect::<String>()}),
                ),
            }
            for t in xr.into_iter().chain(ys) {
                ctx.free(t);
            }
        }
        // output projection + post conv + residual in one launch
        let wo = upload_dense(
            ctx,
            hfq,
            &format!("{p}attn.wo_ud.weight"),
            H,
            EATTN,
            &mut sym,
        );
        let stride = 6656usize;
        let inv = 1.0 / 5.0f32.sqrt();
        let sw = ctx.up_f32(&scales(4 * H, 5), &[4, H]);
        for with_res in [false, true] {
            let x = ctx.up_f32(&acts(1, EATTN, 0x6e9), &[EATTN]);
            let xr = ctx.zeros(&[EATTN]);
            ok(
                ctx.gpu.rotate_x_mq_awq_batched(
                    &x,
                    wo.w.awq_scale.as_ref().unwrap(),
                    &xr,
                    EATTN,
                    1,
                ),
                "rotate",
            );
            let res = ctx.up_f32(&acts(1, H, 0x6ea), &[H]);
            let st_h = acts(3, stride, 0x6eb);
            let (st_c, st_f) = (
                ctx.up_f32(&st_h, &[3, stride]),
                ctx.up_f32(&st_h, &[3, stride]),
            );
            let (y_c, out_c) = (ctx.zeros(&[H]), ctx.zeros(&[H]));
            ok(
                weight_gemv_prerotated(&mut ctx.gpu, &wo.w, &xr, Some(&xr), &y_c),
                "weight_gemv_prerotated",
            );
            ok(
                ctx.gpu.inkling2_fz_conv_res(
                    &y_c,
                    &sw,
                    &st_c,
                    stride,
                    2048,
                    H,
                    inv,
                    with_res.then_some(&res),
                    &out_c,
                    1,
                    true,
                ),
                "conv_res control",
            );
            let (y_f, out_f) = (
                ctx.up_f32(&vec![f32::NAN; H], &[H]),
                ctx.up_f32(&vec![f32::NAN; H], &[H]),
            );
            let (r, syms) = traced(ctx, |c| {
                c.gpu.inkling2_fz_gemv_conv_res(
                    &wo.w.buf,
                    H,
                    EATTN,
                    &xr,
                    &y_f,
                    &sw,
                    &st_f,
                    stride,
                    2048,
                    inv,
                    with_res.then_some(&res),
                    &out_f,
                )
            });
            match r {
                Ok(()) => {
                    let mut bad = Vec::new();
                    for (n, a, b) in [
                        ("y", &y_f, &y_c),
                        ("out", &out_f, &out_c),
                        ("state", &st_f, &st_c),
                    ] {
                        let (nb, _) = bit_diff(&ctx.dl(a), &ctx.dl(b));
                        if nb != 0 {
                            bad.push((n.to_string(), nb));
                        }
                    }
                    probe(
                        ctx,
                        "row.fz_gemv_conv_res",
                        &format!("o proj res={with_res}"),
                        bad.is_empty(),
                        json!({"control": "weight_gemv_prerotated + inkling2_fz_conv_res", "mismatching_outputs": bad, "symbols": syms}),
                    );
                }
                Err(e) => probe(
                    ctx,
                    "row.fz_gemv_conv_res",
                    &format!("o proj res={with_res}"),
                    false,
                    json!({"error": format!("{e:?}").chars().take(400).collect::<String>()}),
                ),
            }
            for t in [x, xr, res, st_c, st_f, y_c, out_c, y_f, out_f] {
                ctx.free(t);
            }
        }
        ctx.free(sw);
        free_dense(ctx, wo);
        for (_, d) in ws {
            free_dense(ctx, d);
        }
    }

    /// `inkling2_fz_route_row` (top-8, scatter tables, per-slot producer into the A8 sidecar, one launch)
    /// against the split chain a gfx11 card runs: `ffn_moe_router_topk_f32`, `moe_scatter_fused_k8`,
    /// `ink_pf_rotate_awq_slots_i8`; every output byte compared.
    pub fn gate_row_route(ctx: &mut Ctx, hfq: &HfqFile, layer: usize) {
        use rdna_compute::ffn_activation::{MoeRouterTopK, RouterKind};
        use rdna_compute::inkling2_fuse_row::Inkling2FzRouteRow;
        pf_ensure(ctx);
        let (s1, s2) = mq_signs(ctx);
        let pfx = format!("model.llm.layers.{layer}.");
        let bias_h: Option<Vec<f32>> =
            hfq.tensor_data(&format!("{pfx}mlp.gate.bias"))
                .map(|(_, b)| {
                    if b.len() == E * 4 {
                        b.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    } else {
                        f16_to_f32(b)
                    }
                });
        let bias_t = bias_h.as_ref().map(|b| ctx.up_f32(b, &[E]));
        let tabs = awq_tabs(ctx, hfq, layer, false);
        let (eps, scale) = (1e-20f32, ctx.cfg.route_scale);
        let bound = hipfire_dispatch::families::moe::grouped_moe_m_total_bound(TOPK, E);
        for seed in 0..6u64 {
            let mut lg = acts(1, E, 0x10c + seed);
            if seed == 5 {
                for e in [3usize, 5, 9] {
                    lg[e] = 6.0; // exact tie
                }
            }
            let logits = ctx.up_f32(&lg, &[E]);
            let x = ctx.up_f32(&acts(1, H, 0x20c + seed), &[H]);
            let poison_i = |c: &mut Ctx, n: usize| c.up_i32(&vec![-7; n], &[n]);
            // fused
            let fo = (
                poison_i(ctx, TOPK),
                ctx.up_f32(&vec![f32::NAN; TOPK], &[TOPK]),
                poison_i(ctx, E),
                poison_i(ctx, E + 1),
                poison_i(ctx, bound),
                poison_i(ctx, bound / 16),
                poison_i(ctx, TOPK),
            );
            let r = ctx.gpu.inkling2_fz_route_row(&Inkling2FzRouteRow {
                logits: &logits,
                correction_bias: bias_t.as_ref(),
                eps,
                scale,
                topk_idx: &fo.0,
                topk_w: &fo.1,
                counts: &fo.2,
                offsets: &fo.3,
                sorted: &fo.4,
                tiles: &fo.5,
                inverse: &fo.6,
                x: &x,
                awq_ptrs: &tabs.gu_ptrs,
                n_experts: E,
                top_k: TOPK,
                k: H,
                m_total_max: bound,
                block_m: 16,
            });
            let prep = match r {
                Ok(p) => p,
                Err(e) => {
                    probe(
                        ctx,
                        "row.fz_route_row",
                        &format!("seed={seed}"),
                        false,
                        json!({"error": format!("{e:?}").chars().take(400).collect::<String>()}),
                    );
                    for t in [fo.0, fo.1, fo.2, fo.3, fo.4, fo.5, fo.6, logits, x] {
                        ctx.free(t);
                    }
                    continue;
                }
            };
            ctx.sync();
            let xq_ptr = ok(
                ctx.gpu.int8_mmq_prepared_ptr(&prep, H, TOPK),
                "prepared ptr",
            );
            let q_bytes = fz_q8_bytes(TOPK, H);
            let got_q = dl_bytes_at(ctx, xq_ptr, q_bytes);
            // split chain
            let so = (
                poison_i(ctx, TOPK),
                ctx.up_f32(&vec![f32::NAN; TOPK], &[TOPK]),
                poison_i(ctx, E),
                poison_i(ctx, E + 1),
                poison_i(ctx, bound),
                poison_i(ctx, bound / 16),
                poison_i(ctx, TOPK),
            );
            ok(
                ctx.gpu.ffn_moe_router_topk_f32(&MoeRouterTopK {
                    kind: RouterKind::SigmoidBiasRenorm { eps, scale },
                    logits: &logits,
                    correction_bias: bias_t.as_ref(),
                    topk_indices: &so.0,
                    topk_weights: &so.1,
                    rows: 1,
                    n_experts: E,
                    top_k: TOPK,
                }),
                "router topk",
            );
            ok(
                ctx.gpu.moe_scatter_fused_k8(
                    &so.0, &so.2, &so.3, &so.4, &so.5, &so.6, TOPK, E, bound, 16,
                ),
                "scatter",
            );
            let res = ok(ctx.gpu.reserve_int8_mmq(H, TOPK), "reserve");
            let ptr = res.ptr();
            poison_at(ctx, ptr, q_bytes, 0x5a);
            let mut b = KernargBlob::new();
            b.push_ptr(p(&x));
            b.push_ptr(ptr as *const c_void);
            b.push_ptr(p(&tabs.gu_ptrs));
            b.push_ptr(p(&so.0));
            b.push_ptr(s1);
            b.push_ptr(s2);
            b.push_i32(H as i32);
            b.push_i32(E as i32);
            b.push_i32(TOPK as i32);
            b.push_i32(TOPK as i32);
            let (_, split_syms) = traced(ctx, |c| {
                launch(
                    c,
                    "ink_pf_rotate_awq_slots_i8",
                    [((H / 256) * TOPK) as u32, 1, 1],
                    [32, 1, 1],
                    0,
                    b,
                )
            });
            let want_q = dl_bytes_at(ctx, ptr, q_bytes);
            let mut bad: Vec<(String, usize)> = Vec::new();
            for (name, a, b) in [
                ("topk_idx", &fo.0, &so.0),
                ("counts", &fo.2, &so.2),
                ("offsets", &fo.3, &so.3),
                ("sorted", &fo.4, &so.4),
                ("tiles", &fo.5, &so.5),
                ("inverse", &fo.6, &so.6),
            ] {
                let (nb, _) = bit_diff(&ctx.dl(a), &ctx.dl(b));
                if nb != 0 {
                    bad.push((name.to_string(), nb));
                }
            }
            let (nb, _) = bit_diff(&ctx.dl(&fo.1), &ctx.dl(&so.1));
            if nb != 0 {
                bad.push(("topk_w".into(), nb));
            }
            let (nb, _) = byte_diff(&got_q, &want_q);
            if nb != 0 {
                bad.push(("a8_sidecar".into(), nb));
            }
            probe(
                ctx,
                "row.fz_route_row",
                &format!("seed={seed}{}", if seed == 5 { " (exact tie)" } else { "" }),
                bad.is_empty(),
                json!({"control": "ffn_moe_router_topk_f32 + moe_scatter_fused_k8 + ink_pf_rotate_awq_slots_i8", "mismatching_outputs": bad, "split_symbols": split_syms, "fused_symbol": "inkling2_fz_route_row_f32"}),
            );
            for t in [
                fo.0, fo.1, fo.2, fo.3, fo.4, fo.5, fo.6, so.0, so.1, so.2, so.3, so.4, so.5, so.6,
                logits, x,
            ] {
                ctx.free(t);
            }
        }
        free_awq(ctx, tabs);
        if let Some(b) = bias_t {
            ctx.free(b);
        }
    }

    /// Entry of `gates`: the selected gate groups on this card.
    pub fn run(ctx: &mut Ctx, hfq: &HfqFile, layer: usize, only: &[String], _a: &[String]) {
        // `timing` runs only when named (it is a timing-class job); every other group is default.
        let want = |s: &str| (only.is_empty() && s != "timing") || only.iter().any(|o| o == s);
        if want("caps") {
            gate_caps(ctx);
        }
        if want("pf") {
            let tabs = awq_tabs(ctx, hfq, layer, false);
            gate_pf_rotate(ctx, &tabs);
            free_awq(ctx, tabs);
            gate_pf_kv_commit(ctx);
            gate_pf_gemv(ctx, 64);
        }
        if want("fz") {
            gate_fz_mix(ctx, false);
            gate_fz_gate_rot(ctx, false);
            gate_fz_conv_res(ctx);
            gate_fz_conv_state(ctx);
            gate_fz_attn_post(ctx);
        }
        if want("q8") {
            gate_fz_mix(ctx, true);
            gate_fz_gate_rot(ctx, true);
            gate_q8_consumer(ctx, hfq, layer);
        }
        if want("negctl") {
            gate_negctl_producers(ctx, hfq, layer);
        }
        if want("timing") {
            gate_timing_dense(ctx, hfq, layer);
            gate_timing_experts(ctx, hfq, layer);
        }
        if want("dense") {
            gate_dense(ctx, hfq, layer, &[2, 63, 64, 512, 1024, 2048]);
        }
        if want("unembed") {
            gate_unembed(ctx, hfq);
        }
        if want("router") {
            gate_router(ctx, hfq, layer);
        }
        if want("row") {
            gate_row_gemv(ctx, hfq, layer);
            gate_row_route(ctx, hfq, layer);
        }
        if want("experts") {
            gate_experts(ctx, hfq, layer, &[2, 16, 64, 512, 2048]);
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("teacher") => teacher_main(&a),
        Some("unembed") => teacher_unembed(&a),
        Some("run") => run_main(&a),
        Some("gates") => gates_main(&a),
        _ => die::<()>(
            "usage: inkling_xts_routes teacher|unembed|run|gates ... (see the file header)",
        ),
    }
}
