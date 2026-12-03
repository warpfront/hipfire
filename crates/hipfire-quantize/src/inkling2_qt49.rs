// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `hipfire-quantize inkling2-qt49`: offline, CPU-only conversion of an Inkling-2-Mini (arch 24)
//! `qt44-padded-awq-v1` artifact whose routed-expert gate/up (GU) units hold 3-bit grids *inside*
//! qt44 groups (the emulation artifact: every group symmetric, codes `c44` in `[4, 11]`, the same
//! `d`, `z = f16(-8 d)`) into the native wire format: qt49 (`MQ3G256V2`) symmetric, 104 B per 256 K.
//!
//! ```text
//! qt44 group (136 B)  [d0 z0 d1 z1] f16 | 256 nibbles (byte i = code[2i] | code[2i+1] << 4)
//! qt49 group (104 B)  [d0 z0 d1 z1] f16 | 96 B LSB-first 3-bit stream (8 codes -> 3 bytes)
//!   c3 = c44 - 4 (0..=7), same d bits, z = f16(-4 d); d == 0: z = -0, every code 4 (c44 = 8)
//! ```
//!
//! Every other tensor, and the whole metadata JSON, are carried byte for byte; the metadata only
//! gains the key [`QT49_UNITS_KEY`] naming the converted `(layer, gate_up)` units, which the
//! loader certifies against the census of qt49 tensors. A GU unit (the 128 experts of one layer)
//! converts only when *every* group of *every* expert is valid 3-bit-in-qt44; a partially valid
//! unit is refused. `--verify` reopens the output, restores every converted tensor to qt44 and
//! checks it byte-equal to the input, and every other tensor byte-equal too.

use clap::Parser;
use hipfire_arch_inkling2::config::{Qt49Units, QT49_UNITS_KEY};
use hipfire_arch_inkling2::weights::routed_gate_up_unit;
use hipfire_runtime::hfq::HfqFile;
use rayon::prelude::*;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::hfq::{write_hfq_streamed, HfqIndexEntry};

const QT44: u8 = 44;
const QT49: u8 = 49;
/// qt44 / qt49 group bytes (per 256 K).
const G44: usize = 136;
const G49: usize = 104;
/// Routed experts per layer of Inkling-2-Mini.
const MINI_EXPERTS: usize = 128;
/// Groups per rayon work item of a tensor conversion.
const GROUPS_PER_ITEM: usize = 64;

#[derive(Debug, Parser)]
#[command(
    name = "hipfire-quantize inkling2-qt49",
    about = "Convert the 3-bit-in-qt44 emulation gate/up units of an Inkling-2-Mini artifact to native qt49 (MQ3G256V2 symmetric)",
    long_about = "Re-pack every routed-expert gate/up unit (one layer's 128 experts) whose groups are all valid 3-bit-in-qt44 \
                  (symmetric, codes 4..=11) to qt49 symmetric (104 B per 256 K), set quant_type 49, rewrite the HFQ index, \
                  and add the hipfire_inkling2_qt49_units metadata key. Everything else is byte-identical. \
                  A unit that is not uniformly valid across its experts is refused. The report is JSON on stdout."
)]
pub(crate) struct Args {
    /// The emulation artifact (qt44 everywhere).
    #[arg(long, value_name = "EMU.hfq")]
    pub input: PathBuf,

    /// The native artifact to write (an existing file is refused, unless `--verify-only`).
    #[arg(long, value_name = "NATIVE.hfq")]
    pub output: PathBuf,

    /// Convert only these layers (comma list / ranges, e.g. `0-23` or `0,5,7`): each must be
    /// wholly valid. Default: every layer whose experts are all valid; a layer with none valid stays
    /// qt44; a layer with only some valid is refused.
    #[arg(long, value_name = "LAYERS")]
    pub layers: Option<String>,

    /// After writing, reopen the output and prove native -> emulation round-trips byte-equal.
    #[arg(long)]
    pub verify: bool,

    /// Only verify an existing `--output` against `--input` (no conversion).
    #[arg(long)]
    pub verify_only: bool,
}

/// Entry point for `hipfire-quantize inkling2-qt49 …` (`argv` excludes the program name and the
/// subcommand word). Returns the process exit code.
pub(crate) fn run(argv: Vec<String>) -> i32 {
    let args =
        Args::parse_from(std::iter::once("hipfire-quantize inkling2-qt49".to_string()).chain(argv));
    match run_inner(&args, MINI_EXPERTS) {
        Ok(report) => {
            println!("{report}");
            0
        }
        Err(e) => {
            eprintln!("error: inkling2-qt49: {e}");
            1
        }
    }
}

fn run_inner(args: &Args, experts: usize) -> Result<String, String> {
    let mut report = serde_json::Map::new();
    if !args.verify_only {
        if args.output.exists() {
            return Err(format!(
                "{} exists; refusing to overwrite",
                args.output.display()
            ));
        }
        if args.output == args.input {
            return Err("--output is the --input".to_string());
        }
        let layers = args.layers.as_deref().map(parse_layers).transpose()?;
        let r = convert(&args.input, &args.output, layers.as_deref(), experts)?;
        report.insert("convert".into(), r);
    }
    if args.verify || args.verify_only {
        let r = verify(&args.input, &args.output, experts)?;
        report.insert("verify".into(), r);
    }
    serde_json::to_string_pretty(&serde_json::Value::Object(report))
        .map_err(|e| format!("serialize report: {e}"))
}

/// `0-23`, `0,5,7`, `0-3,10`: ascending unique layer indices.
fn parse_layers(s: &str) -> Result<Vec<usize>, String> {
    let mut out = BTreeSet::new();
    for part in s.split(',').filter(|p| !p.is_empty()) {
        let bad = || format!("--layers: {part:?} is not N or A-B");
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (usize, usize) =
                    (a.parse().map_err(|_| bad())?, b.parse().map_err(|_| bad())?);
                if a > b {
                    return Err(bad());
                }
                out.extend(a..=b);
            }
            None => {
                out.insert(part.parse::<usize>().map_err(|_| bad())?);
            }
        }
    }
    if out.is_empty() {
        return Err("--layers names no layer".to_string());
    }
    Ok(out.into_iter().collect())
}

// ── group codecs ────────────────────────────────────────────────────────────

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

/// f16 bits of `-k * d` for a finite f16 `d` given as bits, `-0` for `d == 0`.
fn neg_scaled_bits(d_bits: u16, k: f32) -> u16 {
    half::f16::from_f32(-k * half::f16::from_bits(d_bits).to_f32()).to_bits()
}

/// One qt44 group (136 B) -> one qt49 group (104 B), or why the group is not valid
/// 3-bit-in-qt44.
fn group_to_qt49(src: &[u8], dst: &mut [u8]) -> Result<(), String> {
    debug_assert_eq!(src.len(), G44);
    debug_assert_eq!(dst.len(), G49);
    for h in 0..2 {
        let d_bits = le16(src, 4 * h);
        let z_bits = le16(src, 4 * h + 2);
        let d = half::f16::from_bits(d_bits).to_f32();
        if d_bits & 0x8000 != 0 || !d.is_finite() {
            return Err(format!(
                "half {h}: d=0x{d_bits:04x} is not finite and >= +0"
            ));
        }
        let want_z = neg_scaled_bits(d_bits, 8.0);
        if z_bits != want_z {
            return Err(format!(
                "half {h}: z=0x{z_bits:04x}, expected f16(-8d)=0x{want_z:04x} (d=0x{d_bits:04x})"
            ));
        }
        let (lo, hi, allowed) = if d == 0.0 {
            (8u8, 8u8, "8 (d == 0)")
        } else {
            (4, 11, "4..=11")
        };
        let nib = &src[8 + 64 * h..8 + 64 * (h + 1)];
        let out = &mut dst[8 + 48 * h..8 + 48 * (h + 1)];
        for (o, quad) in nib.chunks_exact(4).enumerate() {
            let mut v = 0u32;
            for (i, &b) in quad.iter().enumerate() {
                for (j, c) in [b & 15, b >> 4].into_iter().enumerate() {
                    if c < lo || c > hi {
                        return Err(format!(
                            "half {h}: code {c} at position {} is outside {allowed}",
                            64 * h + 8 * o + 2 * i + j
                        ));
                    }
                    v |= u32::from(c - 4) << (3 * (2 * i + j));
                }
            }
            out[3 * o..3 * o + 3].copy_from_slice(&v.to_le_bytes()[..3]);
        }
        dst[4 * h..4 * h + 2].copy_from_slice(&d_bits.to_le_bytes());
        dst[4 * h + 2..4 * h + 4].copy_from_slice(&neg_scaled_bits(d_bits, 4.0).to_le_bytes());
    }
    Ok(())
}

/// One qt49 group (104 B) -> the emulation qt44 group (136 B): same `d`, `z = f16(-8d)` (`0x8000`
/// for `d == 0`), `c44 = c3 + 4` packed two per byte.
fn group_to_qt44(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), G49);
    debug_assert_eq!(dst.len(), G44);
    for h in 0..2 {
        let d_bits = le16(src, 4 * h);
        dst[4 * h..4 * h + 2].copy_from_slice(&d_bits.to_le_bytes());
        dst[4 * h + 2..4 * h + 4].copy_from_slice(&neg_scaled_bits(d_bits, 8.0).to_le_bytes());
        let codes = &src[8 + 48 * h..8 + 48 * (h + 1)];
        let nib = &mut dst[8 + 64 * h..8 + 64 * (h + 1)];
        for (o, oct) in codes.chunks_exact(3).enumerate() {
            let v = u32::from(oct[0]) | u32::from(oct[1]) << 8 | u32::from(oct[2]) << 16;
            for i in 0..4 {
                let lo = ((v >> (6 * i)) & 7) as u8 + 4;
                let hi = ((v >> (6 * i + 3)) & 7) as u8 + 4;
                nib[4 * o + i] = lo | (hi << 4);
            }
        }
    }
}

/// A whole qt44 tensor -> qt49 bytes (rayon over groups).
fn tensor_to_qt49(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() % G44 != 0 {
        return Err(format!(
            "{} bytes is not a whole number of {G44}-byte groups",
            data.len()
        ));
    }
    let mut out = vec![0u8; data.len() / G44 * G49];
    out.par_chunks_mut(G49 * GROUPS_PER_ITEM)
        .zip(data.par_chunks(G44 * GROUPS_PER_ITEM))
        .enumerate()
        .try_for_each(|(w, (dst, src))| -> Result<(), String> {
            for (g, (d, s)) in dst
                .chunks_exact_mut(G49)
                .zip(src.chunks_exact(G44))
                .enumerate()
            {
                group_to_qt49(s, d)
                    .map_err(|e| format!("group {}: {e}", w * GROUPS_PER_ITEM + g))?;
            }
            Ok(())
        })?;
    Ok(out)
}

/// A whole qt49 tensor -> its emulation qt44 bytes.
fn tensor_to_qt44(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() % G49 != 0 {
        return Err(format!(
            "{} bytes is not a whole number of {G49}-byte groups",
            data.len()
        ));
    }
    let mut out = vec![0u8; data.len() / G49 * G44];
    out.par_chunks_mut(G44 * GROUPS_PER_ITEM)
        .zip(data.par_chunks(G49 * GROUPS_PER_ITEM))
        .for_each(|(dst, src)| {
            for (d, s) in dst.chunks_exact_mut(G44).zip(src.chunks_exact(G49)) {
                group_to_qt44(s, d);
            }
        });
    Ok(out)
}

/// Whether every group of a qt44 tensor is valid 3-bit-in-qt44 (no output kept).
fn tensor_valid3(data: &[u8]) -> Result<(), String> {
    if data.len() % G44 != 0 {
        return Err(format!(
            "{} bytes is not a whole number of {G44}-byte groups",
            data.len()
        ));
    }
    let mut scratch = [0u8; G49];
    for (g, s) in data.chunks_exact(G44).enumerate() {
        group_to_qt49(s, &mut scratch).map_err(|e| format!("group {g}: {e}"))?;
    }
    Ok(())
}

// ── metadata ────────────────────────────────────────────────────────────────

/// The input metadata JSON with `"hipfire_inkling2_qt49_units": {...}` appended as the last
/// member, every other byte of the text untouched.
fn metadata_with_units(old: &str, layers: &[usize]) -> Result<String, String> {
    let value: serde_json::Value =
        serde_json::from_str(old).map_err(|e| format!("input metadata is not JSON: {e}"))?;
    let obj = value
        .as_object()
        .ok_or("input metadata is not a JSON object")?;
    if obj.contains_key(QT49_UNITS_KEY) {
        return Err(format!("input metadata already carries {QT49_UNITS_KEY}"));
    }
    let close = old
        .rfind('}')
        .ok_or("input metadata has no closing brace")?;
    if !old[close + 1..].trim().is_empty() {
        return Err("input metadata has trailing text after the closing brace".to_string());
    }
    let sep = if obj.is_empty() { "" } else { "," };
    let member = Qt49Units::metadata_json(layers);
    Ok(format!(
        "{}{sep}\"{QT49_UNITS_KEY}\":{member}{}",
        &old[..close],
        &old[close..]
    ))
}

// ── conversion ──────────────────────────────────────────────────────────────

/// `layer -> experts' tensor indices` of the routed-expert GU weights of `src`, refusing a GU
/// tensor that is not qt44 or a layer without exactly `experts` of them.
fn gate_up_units(src: &HfqFile, experts: usize) -> Result<BTreeMap<usize, Vec<usize>>, String> {
    let mut units: BTreeMap<usize, BTreeMap<usize, usize>> = BTreeMap::new();
    for (i, t) in src.tensors().iter().enumerate() {
        let Some((layer, expert)) = routed_gate_up_unit(&t.name) else {
            continue;
        };
        if t.quant_type != QT44 {
            return Err(format!(
                "{}: qt{}; the input must be the qt44 emulation artifact",
                t.name, t.quant_type
            ));
        }
        if t.shape.len() != 2 || t.shape[1] % 256 != 0 {
            return Err(format!(
                "{}: shape {:?} is not [m, k % 256 == 0]",
                t.name, t.shape
            ));
        }
        let want = t.shape[0] as usize * (t.shape[1] as usize / 256) * G44;
        if t.data_size != want {
            return Err(format!(
                "{}: {} bytes, a qt44 {:?} tensor is {want}",
                t.name, t.data_size, t.shape
            ));
        }
        if units.entry(layer).or_default().insert(expert, i).is_some() {
            return Err(format!("{}: duplicate expert", t.name));
        }
    }
    let mut out = BTreeMap::new();
    for (layer, m) in units {
        if m.len() != experts || m.keys().copied().ne(0..experts) {
            return Err(format!(
                "layer {layer}: {} gate_up experts, expected exactly experts 0..{experts}",
                m.len()
            ));
        }
        out.insert(layer, m.into_values().collect());
    }
    if out.is_empty() {
        return Err("the input has no routed-expert gate_up tensors".to_string());
    }
    Ok(out)
}

/// Every tensor's bytes of `src`, in index order (mmap slices; `HfqFile` itself is not `Sync`, the
/// slices are).
fn all_bytes(src: &HfqFile) -> Result<Vec<&[u8]>, String> {
    src.tensors()
        .iter()
        .map(|t| {
            src.tensor_data(&t.name).map(|(_, d)| d).ok_or_else(|| {
                format!(
                    "cannot read tensor {} (mmap unavailable or file truncated)",
                    t.name
                )
            })
        })
        .collect()
}

/// Pick the layers to convert and prove each wholly valid; a partially valid layer is refused.
fn select_layers(
    src: &HfqFile,
    data: &[&[u8]],
    units: &BTreeMap<usize, Vec<usize>>,
    requested: Option<&[usize]>,
) -> Result<Vec<usize>, String> {
    if let Some(req) = requested {
        if let Some(l) = req.iter().find(|l| !units.contains_key(l)) {
            return Err(format!("--layers: layer {l} has no gate_up unit"));
        }
    }
    let candidates: Vec<usize> = match requested {
        Some(r) => r.to_vec(),
        None => units.keys().copied().collect(),
    };
    let tensors = src.tensors();
    let mut chosen = Vec::new();
    for layer in candidates {
        let idx = &units[&layer];
        let verdicts: Vec<Result<(), String>> = idx
            .par_iter()
            .map(|&i| {
                let t = &tensors[i];
                tensor_valid3(data[i]).map_err(|e| format!("{}: {e}", t.name))
            })
            .collect();
        let n_ok = verdicts.iter().filter(|v| v.is_ok()).count();
        if n_ok == idx.len() {
            chosen.push(layer);
        } else if requested.is_some() || n_ok != 0 {
            let (e, why) = verdicts
                .iter()
                .enumerate()
                .find_map(|(e, v)| v.as_ref().err().map(|w| (e, w.clone())))
                .expect("at least one invalid expert");
            return Err(format!(
                "layer {layer} gate_up unit is not uniformly valid 3-bit-in-qt44: {n_ok} of {} experts valid; first invalid expert {e}: {why}",
                idx.len()
            ));
        }
        // n_ok == 0 and no explicit request: a genuine 4-bit layer, left as it is.
    }
    if chosen.is_empty() {
        return Err("no gate_up unit is valid 3-bit-in-qt44: nothing to convert".to_string());
    }
    Ok(chosen)
}

fn convert(
    input: &Path,
    output: &Path,
    requested: Option<&[usize]>,
    experts: usize,
) -> Result<serde_json::Value, String> {
    let t0 = std::time::Instant::now();
    let src = HfqFile::open(input).map_err(|e| format!("open {}: {e}", input.display()))?;
    if src.arch_id != hipfire_arch_inkling2::config::ARCH_ID {
        return Err(format!(
            "{}: arch {} is not Inkling-2 (24)",
            input.display(),
            src.arch_id
        ));
    }
    let units = gate_up_units(&src, experts)?;
    let data = all_bytes(&src)?;
    let layers = select_layers(&src, &data, &units, requested)?;
    let converted: BTreeSet<usize> = layers.iter().copied().collect();
    let metadata = metadata_with_units(&src.metadata_json, &layers)?;

    let is_converted =
        |name: &str| routed_gate_up_unit(name).is_some_and(|(l, _)| converted.contains(&l));
    let entries: Vec<HfqIndexEntry> = src
        .tensors()
        .iter()
        .map(|t| {
            let conv = is_converted(&t.name);
            HfqIndexEntry {
                name: t.name.clone(),
                quant_type: if conv { QT49 } else { t.quant_type },
                shape: t.shape.clone(),
                group_size: t.group_size,
                data_len: if conv {
                    (t.data_size / G44 * G49) as u64
                } else {
                    t.data_size as u64
                },
            }
        })
        .collect();
    let mut n_tensors = 0usize;
    let (mut in_bytes, mut out_bytes) = (0u64, 0u64);
    write_hfq_streamed(output, src.arch_id, &metadata, &entries, |i, f| {
        let t = &src.tensors()[i];
        let data = data[i];
        if is_converted(&t.name) {
            let packed = tensor_to_qt49(data).map_err(|e| io_err(format!("{}: {e}", t.name)))?;
            n_tensors += 1;
            in_bytes += data.len() as u64;
            out_bytes += packed.len() as u64;
            f.write_all(&packed)
        } else {
            f.write_all(data)
        }
    })
    .map_err(|e| format!("write {}: {e}", output.display()))?;
    Ok(json!({
        "input": input.display().to_string(),
        "output": output.display().to_string(),
        "tensors": src.tensors().len(),
        "converted_layers": layers,
        "converted_tensors": n_tensors,
        "converted_in_bytes": in_bytes,
        "converted_out_bytes": out_bytes,
        "output_bytes": std::fs::metadata(output).map(|m| m.len()).unwrap_or(0),
        "seconds": t0.elapsed().as_secs_f64(),
    }))
}

fn io_err(e: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, e)
}

// ── verification ────────────────────────────────────────────────────────────

/// Prove `native` is `emulation` with exactly the manifest's GU units re-packed: metadata equal to
/// the input's plus the manifest key, tensor index identical except qt/size of converted tensors,
/// every converted tensor restores byte-equal to the input, every other tensor byte-equal, the
/// qt49 census equal to the manifest, and the runtime reader's own qt49 symmetric contract holds.
fn verify(emulation: &Path, native: &Path, experts: usize) -> Result<serde_json::Value, String> {
    let t0 = std::time::Instant::now();
    let a = HfqFile::open(emulation).map_err(|e| format!("open {}: {e}", emulation.display()))?;
    let b = HfqFile::open(native).map_err(|e| format!("open {}: {e}", native.display()))?;
    if a.arch_id != b.arch_id || a.format_version != b.format_version {
        return Err("arch / format version differ".to_string());
    }
    let meta: serde_json::Value = serde_json::from_str(&b.metadata_json)
        .map_err(|e| format!("native metadata is not JSON: {e}"))?;
    let units = Qt49Units::from_metadata(&meta)?;
    if units.is_empty() {
        return Err(format!("native metadata has no {QT49_UNITS_KEY}"));
    }
    let want_meta = metadata_with_units(&a.metadata_json, &units.gate_up)?;
    if b.metadata_json != want_meta {
        return Err(
            "native metadata is not the input metadata plus the qt49 manifest key".to_string(),
        );
    }
    let (ta, tb) = (a.tensors(), b.tensors());
    if ta.len() != tb.len() {
        return Err(format!(
            "{} tensors in the input, {} in the output",
            ta.len(),
            tb.len()
        ));
    }
    let (sa, sb) = (all_bytes(&a)?, all_bytes(&b)?);
    let converted =
        |name: &str| routed_gate_up_unit(name).is_some_and(|(l, _)| units.gate_up_is_qt49(l));
    let results: Vec<Result<bool, String>> = (0..ta.len())
        .into_par_iter()
        .map(|i| {
            let (x, y) = (&ta[i], &tb[i]);
            if x.name != y.name || x.shape != y.shape || x.group_size != y.group_size {
                return Err(format!(
                    "index entry {i}: {} differs from {}",
                    x.name, y.name
                ));
            }
            let (da, db) = (sa[i], sb[i]);
            if converted(&x.name) {
                if x.quant_type != QT44 || y.quant_type != QT49 {
                    return Err(format!(
                        "{}: qt{} -> qt{}, expected 44 -> 49",
                        x.name, x.quant_type, y.quant_type
                    ));
                }
                if db.len() != da.len() / G44 * G49 {
                    return Err(format!(
                        "{}: native is {} bytes for {} emulation bytes",
                        x.name,
                        db.len(),
                        da.len()
                    ));
                }
                if tensor_to_qt44(db)? != da {
                    return Err(format!(
                        "{}: native -> emulation is not byte-equal to the input",
                        x.name
                    ));
                }
                Ok(true)
            } else {
                if x.quant_type != y.quant_type || da != db {
                    return Err(format!(
                        "{}: not byte-identical to the input (qt{} vs qt{})",
                        x.name, x.quant_type, y.quant_type
                    ));
                }
                Ok(false)
            }
        })
        .collect();
    let mut n_converted = 0usize;
    for r in results {
        if r? {
            n_converted += 1;
        }
    }
    let want = units.gate_up.len() * experts;
    let n49 = tb.iter().filter(|t| t.quant_type == QT49).count();
    if n_converted != want || n49 != want {
        return Err(format!(
            "qt49 census: {n49} qt49 tensors, {n_converted} converted, manifest names {} layers x {experts} experts = {want}",
            units.gate_up.len()
        ));
    }
    b.validate_mq3v2_symmetric_groups()
        .map_err(|e| format!("runtime qt49 symmetric contract: {e}"))?;
    Ok(json!({
        "tensors": ta.len(),
        "converted_layers": units.gate_up,
        "converted_tensors": n_converted,
        "unchanged_tensors": ta.len() - n_converted,
        "native_to_emulation_byte_equal": true,
        "metadata_equal_plus_manifest": true,
        "runtime_qt49_symmetric_contract": "ok",
        "seconds": t0.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hfq::{write_hfq, HfqTensor, QuantType};
    use crate::quant_fwht::gen_fwht_signs;

    fn f16b(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    /// A valid emulation group: scales `d`, codes from `code(j)` (0..=7 added to 4), z = f16(-8d).
    fn emu_group(d: [f32; 2], code: impl Fn(usize) -> u8) -> Vec<u8> {
        let mut g = vec![0u8; G44];
        for h in 0..2 {
            let db = f16b(d[h]);
            g[4 * h..4 * h + 2].copy_from_slice(&db.to_le_bytes());
            g[4 * h + 2..4 * h + 4].copy_from_slice(&neg_scaled_bits(db, 8.0).to_le_bytes());
        }
        for i in 0..128 {
            let (lo, hi) = (code(2 * i), code(2 * i + 1));
            g[8 + i] = (lo + 4) | ((hi + 4) << 4);
        }
        g
    }

    /// The explicit byte formulas of `quant_mq.rs::quantize_mq3g256v2_impl`, for one octet.
    fn encoder_octet(q: [u8; 8]) -> [u8; 3] {
        [
            (q[0] & 7) | ((q[1] & 7) << 3) | ((q[2] & 3) << 6),
            ((q[2] >> 2) & 1) | ((q[3] & 7) << 1) | ((q[4] & 7) << 4) | ((q[5] & 1) << 7),
            ((q[5] >> 1) & 3) | ((q[6] & 7) << 2) | ((q[7] & 7) << 5),
        ]
    }

    #[test]
    fn group_packs_the_encoder_bitstream_and_round_trips() {
        let code = |j: usize| ((j * 5 + j / 7) % 8) as u8;
        let emu = emu_group([0.125, 0.03125], code);
        let mut native = vec![0u8; G49];
        group_to_qt49(&emu, &mut native).unwrap();
        for h in 0..2 {
            let db = le16(&emu, 4 * h);
            assert_eq!(le16(&native, 4 * h), db);
            assert_eq!(le16(&native, 4 * h + 2), neg_scaled_bits(db, 4.0));
            for o in 0..16 {
                let mut q = [0u8; 8];
                for (i, qi) in q.iter_mut().enumerate() {
                    *qi = code(128 * h + 8 * o + i);
                }
                let at = 8 + 48 * h + 3 * o;
                assert_eq!(native[at..at + 3], encoder_octet(q), "half {h} octet {o}");
            }
        }
        let mut back = vec![0u8; G44];
        group_to_qt44(&native, &mut back);
        assert_eq!(back, emu);
    }

    #[test]
    fn zero_scale_half_is_all_code_four_and_negative_zero() {
        let emu = emu_group([0.0, 0.5], |_| 4);
        // d == 0 half: z = -0 (0x8000) and every nibble 8 in the emulation.
        assert_eq!(le16(&emu, 0), 0);
        assert_eq!(le16(&emu, 2), 0x8000);
        let mut emu = emu;
        for b in &mut emu[8..8 + 64] {
            *b = 0x88;
        }
        let mut native = vec![0u8; G49];
        group_to_qt49(&emu, &mut native).unwrap();
        assert_eq!(le16(&native, 0), 0);
        assert_eq!(le16(&native, 2), 0x8000);
        for o in 0..16 {
            assert_eq!(native[8 + 3 * o..8 + 3 * o + 3], [0x24, 0x49, 0x92]);
        }
        let mut back = vec![0u8; G44];
        group_to_qt44(&native, &mut back);
        assert_eq!(back, emu);
        // d == 0 with a code other than 8 is refused.
        let mut bad = emu.clone();
        bad[8] = 0x98;
        assert!(group_to_qt49(&bad, &mut native)
            .unwrap_err()
            .contains("outside 8"));
    }

    #[test]
    fn invalid_groups_are_refused_with_the_half_and_reason() {
        let ok = emu_group([0.25, 0.25], |j| (j % 8) as u8);
        let mut out = vec![0u8; G49];
        group_to_qt49(&ok, &mut out).unwrap();
        // code 3 and code 12 sit outside 4..=11
        for (nib, what) in [(0x13u8, "code 3"), (0xC8, "code 12")] {
            let mut g = ok.clone();
            g[8 + 70] = nib; // half 1
            let e = group_to_qt49(&g, &mut out).unwrap_err();
            assert!(
                e.contains("half 1") && e.contains("outside 4..=11"),
                "{what}: {e}"
            );
        }
        // wrong z
        let mut g = ok.clone();
        g[2] ^= 1;
        assert!(group_to_qt49(&g, &mut out)
            .unwrap_err()
            .contains("expected f16(-8d)"));
        // negative d, non-finite d
        for d_bits in [0x8000u16 | f16b(0.25), 0x7C00, 0x7E00] {
            let mut g = ok.clone();
            g[0..2].copy_from_slice(&d_bits.to_le_bytes());
            assert!(
                group_to_qt49(&g, &mut out).unwrap_err().contains("half 0"),
                "{d_bits:#x}"
            );
        }
    }

    /// The native encoder's own output restores to an emulation group the converter re-packs
    /// to the same bytes (the wire format is the true qt49 symmetric one).
    #[test]
    fn converter_inverts_the_real_mq3_symmetric_encoder() {
        let (s1, s2) = (gen_fwht_signs(42, 256), gen_fwht_signs(1042, 256));
        let (m, k) = (3usize, 512usize);
        let mut w = vec![0f32; m * k];
        let mut x = 0x9E3779B9u32;
        for v in &mut w {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = ((x >> 8) as f32 / 16_777_216.0 - 0.5) * 0.37;
        }
        // a group whose half is exactly zero, so the d == 0 path is the encoder's too
        w[..128].iter_mut().for_each(|v| *v = 0.0);
        let native = crate::quant_mq::quantize_mq3g256v2_symmetric(&w, m, k, &s1, &s2);
        assert_eq!(native.len(), m * k / 256 * G49);
        let emu = tensor_to_qt44(&native).unwrap();
        assert_eq!(tensor_to_qt49(&emu).unwrap(), native);
    }

    fn tensor(name: &str, qt: QuantType, shape: &[u32], data: Vec<u8>) -> HfqTensor {
        HfqTensor {
            name: name.to_string(),
            quant_type: qt,
            shape: shape.to_vec(),
            group_size: if qt == QuantType::F16 { 0 } else { 256 },
            data,
            spilled_len: 0,
        }
    }

    fn gu_name(l: usize, e: usize) -> String {
        format!("model.llm.layers.{l}.mlp.experts.{e}.gate_up_proj.weight")
    }

    /// 3 layers x 4 experts; layer 0 and 1 hold 3-bit grids, layer 2 a genuine 4-bit grid.
    fn tiny_emulation(dir: &Path, bad_expert: Option<(usize, usize)>) -> PathBuf {
        let mut t = Vec::new();
        let (m, k) = (2usize, 512usize);
        for l in 0..3 {
            for e in 0..4 {
                let wide = l == 2;
                let mut data = Vec::new();
                for g in 0..m * k / 256 {
                    let salt = l * 1000 + e * 100 + g;
                    let mut grp = emu_group([0.01 + 0.001 * (salt % 7) as f32, 0.02], |j| {
                        ((j + salt) % 8) as u8
                    });
                    if wide {
                        grp[8] = 0x0F; // 4-bit codes 0 and 15
                    }
                    if bad_expert == Some((l, e)) && g == 1 {
                        grp[9] = 0xF0;
                    }
                    data.extend_from_slice(&grp);
                }
                t.push(tensor(
                    &gu_name(l, e),
                    QuantType::MQ4G256V2,
                    &[m as u32, k as u32],
                    data,
                ));
                t.push(tensor(
                    &format!("model.llm.layers.{l}.mlp.experts.{e}.gate_up_proj.awq_scale.weight"),
                    QuantType::F16,
                    &[k as u32],
                    vec![0x00, 0x3C].repeat(k),
                ));
                t.push(tensor(
                    &format!("model.llm.layers.{l}.mlp.experts.{e}.down_proj.weight"),
                    QuantType::MQ4G256V2,
                    &[2, 256],
                    (0..2 * G44).map(|i| (i * 7 + l + e) as u8).collect(),
                ));
            }
        }
        t.push(tensor(
            "model.llm.norm.weight",
            QuantType::F32,
            &[4],
            vec![7; 16],
        ));
        let meta = r#"{"architecture":"inkling2_loop","hipfire_inkling2_mq4_layout":"qt44-padded-awq-v1"}"#;
        let path = dir.join("emu.hfq");
        write_hfq(&path, 24, meta, &t, None).unwrap();
        path
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("qt49-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn converts_valid_units_verifies_and_leaves_four_bit_layers_alone() {
        let dir = tmp("ok");
        let emu = tiny_emulation(&dir, None);
        let out = dir.join("native.hfq");
        let args = Args {
            input: emu.clone(),
            output: out.clone(),
            layers: None,
            verify: true,
            verify_only: false,
        };
        let report = run_inner(&args, 4).unwrap();
        let r: serde_json::Value = serde_json::from_str(&report).unwrap();
        // layers 0 and 1 converted (3-bit grids), layer 2 (4-bit codes) stays qt44
        assert_eq!(r["convert"]["converted_layers"], json!([0, 1]));
        assert_eq!(r["convert"]["converted_tensors"], 8);
        assert_eq!(r["verify"]["converted_tensors"], 8);
        assert_eq!(r["verify"]["native_to_emulation_byte_equal"], true);
        let (a, b) = (HfqFile::open(&emu).unwrap(), HfqFile::open(&out).unwrap());
        let units =
            Qt49Units::from_metadata(&serde_json::from_str(&b.metadata_json).unwrap()).unwrap();
        assert_eq!(units.gate_up, [0, 1]);
        for (x, y) in a.tensors().iter().zip(b.tensors()) {
            let conv = routed_gate_up_unit(&x.name).is_some_and(|(l, _)| l < 2);
            assert_eq!(
                y.quant_type,
                if conv { 49 } else { x.quant_type },
                "{}",
                x.name
            );
            if conv {
                assert_eq!(y.data_size, x.data_size / G44 * G49, "{}", x.name);
            }
        }
        assert!(b
            .metadata_json
            .starts_with(&a.metadata_json[..a.metadata_json.len() - 1]));
        // verify-only agrees, and catches a flipped byte of a converted tensor
        let v = Args {
            input: emu,
            output: out.clone(),
            layers: None,
            verify: false,
            verify_only: true,
        };
        run_inner(&v, 4).unwrap();
        let b = HfqFile::open(&out).unwrap();
        let info = b
            .tensors()
            .iter()
            .find(|t| t.quant_type == 49)
            .unwrap()
            .clone();
        drop(b);
        let mut bytes = std::fs::read(&out).unwrap();
        bytes[info.data_offset + 8 + 50] ^= 0x08;
        std::fs::write(&out, &bytes).unwrap();
        assert!(run_inner(&v, 4).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_unit_with_one_invalid_expert_is_refused_whole() {
        let dir = tmp("bad");
        let emu = tiny_emulation(&dir, Some((1, 3)));
        let args = Args {
            input: emu,
            output: dir.join("native.hfq"),
            layers: None,
            verify: false,
            verify_only: false,
        };
        let e = run_inner(&args, 4).unwrap_err();
        assert!(
            e.contains("layer 1") && e.contains("3 of 4 experts valid") && e.contains("expert 3"),
            "{e}"
        );
        assert!(!dir.join("native.hfq").exists());
        // an explicit layer list must be wholly valid too
        let args = Args {
            layers: Some("0,2".into()),
            ..args
        };
        let e = run_inner(&args, 4).unwrap_err();
        assert!(e.contains("layer 2"), "{e}");
        assert!(!dir.join("native.hfq").exists());
        // an explicit valid subset converts exactly that subset
        let ok_dir = tmp("sub");
        let ok = tiny_emulation(&ok_dir, None);
        let args = Args {
            input: ok,
            output: ok_dir.join("native.hfq"),
            layers: Some("0".into()),
            ..args
        };
        let r: serde_json::Value = serde_json::from_str(&run_inner(&args, 4).unwrap()).unwrap();
        assert_eq!(r["convert"]["converted_layers"], json!([0]));
        std::fs::remove_dir_all(&ok_dir).ok();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn layer_list_parser() {
        assert_eq!(parse_layers("0-3,10").unwrap(), [0, 1, 2, 3, 10]);
        assert_eq!(parse_layers("7,5,5").unwrap(), [5, 7]);
        assert!(
            parse_layers("3-1").is_err() && parse_layers("x").is_err() && parse_layers("").is_err()
        );
    }

    #[test]
    fn metadata_gains_only_the_manifest_key() {
        let old = r#"{"a":1,"b":{"c":[1,2]}}"#;
        let new = metadata_with_units(old, &[0, 5]).unwrap();
        assert_eq!(
            new,
            r#"{"a":1,"b":{"c":[1,2]},"hipfire_inkling2_qt49_units":{"wire":"qt49-sym-v1","gate_up":[0,5]}}"#
        );
        assert!(metadata_with_units(&new, &[0])
            .unwrap_err()
            .contains("already carries"));
        let parsed: serde_json::Value = serde_json::from_str(&new).unwrap();
        assert_eq!(Qt49Units::from_metadata(&parsed).unwrap().gate_up, [0, 5]);
    }
}
