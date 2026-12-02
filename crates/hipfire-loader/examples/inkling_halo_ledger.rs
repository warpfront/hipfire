// Halo slice-0a evidence tool (lab measurement, no behaviour change): the ordered G0
// launch ledgers of ONE stock eager Inkling-2 decode step (`forward_decode_gpu`, the
// product eager path) and ONE frozen/arena step (`forward_decode_frozen`), with every
// kernarg word that is a live device allocation pointer resolved to its allocation.
//
//   inkling_halo_ledger --model M --ref R --ctx N --out DIR [--kv f16|q8] [--steps K] [--no-ledger] [--registry] [--tables]
//
// Writes DIR/ledger-{stock,frozen}-ctxN.jsonl (one line per launch: i, k, g, b, lds, ka,
// ptrs[{off,val,base,bytes}]), DIR/ledger-meta-ctxN.json (counts, digests, the decode
// arena allocation, the logits row and the staged-input record region) and
// DIR/arena-ctxN.bin (device copy of the whole decode arena after the frozen step,
// skipped above 64 MiB). `--steps K` then runs K further timed eager steps (per-step
// ms on stderr, no digest work between steps; for a kernel-trace run). `--no-ledger`
// skips the observed steps and their files.
// `--registry` turns the programmatic allocation registry on before the first device allocation (the
// slab-provenance load the owned decode program is built on); the ledger content does not depend on it.
// `--tables` (needs a typed-XTS load) also writes DIR/tables-ctxN.json: the loader's own pointer tables
// (`owned_program::expected_tables`), the live device bytes of each (checked equal to them), and the allocation
// probe of every table target, for the CPU census `r9_owned_census` (the real `seal_and_bind` inputs).
use hipfire_runtime::arch_model::ArchModel;

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};

const ARENA_BIN_MAX: u64 = 64 << 20;

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter()
        .position(|a| a == &format!("--{k}"))
        .and_then(|i| args.get(i + 1).cloned())
}

fn flag(args: &[String], k: &str) -> bool {
    args.iter().any(|a| a == &format!("--{k}"))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|x, y| x.1.total_cmp(y.1))
        .map_or(0, |(i, _)| i as u32)
}

fn logits_sha(row: &[f32]) -> String {
    let mut h = Sha256::new();
    for v in row {
        h.update(v.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

struct LedgerStats {
    ptr_words: usize,
    n_launches: usize,
    digest: String,
    per_symbol: BTreeMap<String, usize>,
    /// (base, bytes) -> pointer words resolved into that allocation.
    by_alloc: BTreeMap<(u64, u64), usize>,
}

/// Write one ledger; probes every aligned nonzero plausible-VA kernarg word in this
/// process while the model is resident.
fn write_ledger(
    gpu: &rdna_compute::Gpu,
    obs: &[rdna_compute::replay::G0Launch],
    path: &Path,
) -> Result<LedgerStats, String> {
    let mut probe: HashMap<u64, Option<(u64, u64)>> = HashMap::new();
    let mut st = LedgerStats {
        ptr_words: 0,
        n_launches: 0,
        digest: String::new(),
        per_symbol: BTreeMap::new(),
        by_alloc: BTreeMap::new(),
    };
    let mut dig = Sha256::new();
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    for (i, l) in obs.iter().enumerate() {
        dig.update(l.kernel.as_bytes());
        dig.update(format!("{:?}{:?}{}", l.grid, l.block, l.shared_mem).as_bytes());
        *st.per_symbol.entry(l.kernel.clone()).or_default() += 1;
        let mut ptrs = Vec::new();
        for (w, chunk) in l.kernarg.chunks_exact(8).enumerate() {
            let val = u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
            // Plausible device VA: above the null page region, within 48 bits.
            if val < 0x1_0000 || val >= (1u64 << 48) {
                continue;
            }
            let hit = *probe.entry(val).or_insert_with(|| {
                gpu.railgun_probe_allocation(val)
                    .ok()
                    .map(|bd| (bd.base, bd.bytes))
            });
            if let Some((base, bytes)) = hit {
                st.ptr_words += 1;
                *st.by_alloc.entry((base, bytes)).or_default() += 1;
                ptrs.push(serde_json::json!({"off": w * 8, "val": format!("{val:#x}"), "base": format!("{base:#x}"), "bytes": bytes}));
            }
        }
        writeln!(
            f,
            "{}",
            serde_json::json!({"i": i, "k": l.kernel, "g": l.grid, "b": l.block,
                "lds": l.shared_mem, "ka": hex(&l.kernarg), "ptrs": ptrs})
        )
        .map_err(|e| e.to_string())?;
    }
    f.flush().map_err(|e| e.to_string())?;
    st.digest = format!("{:x}", dig.finalize());
    st.n_launches = obs.len();
    Ok(st)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let model = PathBuf::from(arg(&args, "model").ok_or("--model")?);
    let rf = PathBuf::from(arg(&args, "ref").ok_or("--ref")?);
    let ctx: usize = arg(&args, "ctx")
        .ok_or("--ctx")?
        .parse()
        .map_err(|e| format!("{e}"))?;
    let out = PathBuf::from(arg(&args, "out").ok_or("--out")?);
    let steps: usize = match arg(&args, "steps") {
        Some(s) => s.parse().map_err(|e| format!("--steps: {e}"))?,
        None => 0,
    };
    let no_ledger = flag(&args, "no-ledger");
    if flag(&args, "registry") {
        hip_bridge::registry::enable_programmatic();
    }
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;

    let reference = saddle_quant::format::kldref::KldRef::open(&rf).map_err(|e| e.to_string())?;
    let file = std::fs::File::open(&rf).map_err(|e| e.to_string())?;
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let tokens = reference.tokens(&mmap).map_err(|e| e.to_string())?;
    let ids = &tokens[..ctx];

    let mut gpu = rdna_compute::Gpu::init().map_err(|e| format!("gpu init: {e:?}"))?;
    let kv = arg(&args, "kv").unwrap_or_else(|| "f16".to_string());
    let mut m = hipfire_loader::load_model(
        &model.display().to_string(),
        hipfire_arch_inkling2::INKLING2_MAX_CONTEXT,
        None,
        Some(kv.as_str()),
        None,
        None,
        1,
        hipfire_runtime::loader_api::SpecLoadCfg::default(),
        &mut gpu,
    )?;
    let b = m.inkling2_mut().ok_or("no Inkling-2 bundle")?;
    b.reset_session_state(&mut gpu)?;
    let mut last = Vec::new();
    hipfire_arch_inkling2::forward_prefill_gpu(
        b,
        &mut gpu,
        ids,
        0,
        hipfire_arch_inkling2::PrefillLogits::Last(&mut last),
    )?;
    let mut next = argmax(&last);
    let mut pos = ctx;
    let mut frow: Vec<f32> = Vec::new();
    // Warm (as the I0 tool): the first frozen step builds the decode arena and resolves
    // every lazy module.
    hipfire_arch_inkling2::forward_decode_frozen(b, &mut gpu, next, pos, &mut frow)?;
    next = argmax(&frow);
    pos += 1;

    // `--tables`: the loader's own pointer tables (`owned_program::expected_tables`, rebuilt from the loader's
    // owners, never from the device), the live device bytes of each table (which must equal them), and the
    // allocation probe of every table target, for the CPU census (`r9_owned_census --tables`).
    if flag(&args, "tables") {
        let gw = b.gpu_weights.as_ref().ok_or("no GPU weights")?;
        let expected = hipfire_arch_inkling2::owned_program::expected_tables(&b.config, gw)?;
        let mut probes: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        let mut tabs = Vec::new();
        for (base, et) in &expected {
            let live = gpu.railgun_read_allocation(et.table, et.bytes.len())?;
            hipfire_arch_inkling2::owned_program::check_table_bytes(&et.what, &et.bytes, &live)?;
            for t in &et.targets {
                if let std::collections::btree_map::Entry::Vacant(v) = probes.entry(t.start) {
                    let p = gpu.railgun_probe_allocation(t.start)?;
                    v.insert((p.base, p.bytes));
                }
            }
            tabs.push(serde_json::json!({
                "what": et.what, "base": format!("{base:#x}"), "bytes": et.table.bytes,
                "targets": et.targets.iter().map(|t| [t.start, t.len]).collect::<Vec<_>>(),
                "expected": hex(&et.bytes), "live": hex(&live),
            }));
        }
        let doc = serde_json::json!({
            "arch": gpu.arch, "kv_flag": kv, "tables": tabs,
            "probes": probes.iter().map(|(a, (b, n))| [*a, *b, *n]).collect::<Vec<_>>(),
        });
        std::fs::write(
            out.join(format!("tables-ctx{ctx}.json")),
            serde_json::to_string(&doc).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        eprintln!(
            "tables ctx {ctx}: {} tables, {} target probes, live == expected on every table",
            expected.len(),
            probes.len()
        );
    }

    if !no_ledger {
        let mut meta = serde_json::Map::new();
        meta.insert("arch".into(), gpu.arch.clone().into());
        meta.insert("ctx".into(), ctx.into());
        meta.insert(
            "kv_codec".into(),
            format!("{:?}", b.gpu_state.as_ref().map(|g| g.kv_codec)).into(),
        );
        meta.insert("kv_flag".into(), kv.clone().into());
        let mut frozen_stats: Option<LedgerStats> = None;
        for body in ["stock", "frozen"] {
            gpu.replay
                .begin_g0_observation()
                .map_err(|e| e.to_string())?;
            let e0 = hip_bridge::memory_effects::snapshot();
            let row: Vec<f32> = if body == "stock" {
                hipfire_arch_inkling2::forward_decode_gpu(b, &mut gpu, next, pos)?
            } else {
                hipfire_arch_inkling2::forward_decode_frozen(b, &mut gpu, next, pos, &mut frow)?;
                frow.clone()
            };
            let e1 = hip_bridge::memory_effects::snapshot();
            let obs = gpu
                .replay
                .finish_g0_observation()
                .map_err(|e| e.to_string())?;
            let d = e1.since(e0);
            let st = write_ledger(
                &gpu,
                &obs,
                &out.join(format!("ledger-{body}-ctx{ctx}.jsonl")),
            )?;
            meta.insert(
                body.into(),
                serde_json::json!({
                    "pos": pos,
                    "g0_observed_launches": obs.len(),
                    "hip_bridge_launches": d.launches,
                    "htod": d.htod, "dtoh": d.dtoh, "dtod": d.dtod, "memset": d.memset,
                    "ledger_digest_sha256": st.digest,
                    "logits_argmax": argmax(&row),
                    "logits_sha256": logits_sha(&row),
                    "ptr_words_resolved": st.ptr_words,
                    "per_symbol_launches": st.per_symbol,
                }),
            );
            eprintln!(
                "ledger {body} ctx {ctx} pos {pos}: G0 {} launches, hip-bridge launches {}, htod {} dtoh {} dtod {} memset {}, {} resolved pointer words",
                obs.len(), d.launches, d.htod, d.dtoh, d.dtod, d.memset, st.ptr_words
            );
            next = argmax(&row);
            pos += 1;
            if body == "frozen" {
                frozen_stats = Some(st);
            }
        }

        // The decode arena: the one allocation every frozen activation/scratch pointer is in.
        let n_embd = b.config.n_embd;
        let unpadded_vocab = b.config.unpadded_vocab_size;
        let arena = b
            .gpu_state
            .as_ref()
            .and_then(|g| g.decode_arena.as_ref())
            .ok_or("no decode arena after the frozen step")?;
        let base = arena.base_ptr() as u64;
        let abytes = arena.bytes();
        let live = gpu
            .railgun_probe_allocation(base)
            .map_err(|e| format!("arena probe: {e}"))?;
        let fs = frozen_stats.ok_or("no frozen ledger")?;
        let mut top: Vec<(&(u64, u64), &usize)> = fs.by_alloc.iter().collect();
        top.sort_by(|a, b| b.1.cmp(a.1));
        let top_json: Vec<_> = top
            .iter()
            .take(6)
            .map(|((bs, by), n)| serde_json::json!({"base": bs, "bytes": by, "ptr_words": n}))
            .collect();
        let regions: BTreeMap<&str, serde_json::Value> = arena
            .regions()
            .iter()
            .map(|r| {
                (
                    r.name,
                    serde_json::json!({"offset": r.offset, "bytes": r.bytes}),
                )
            })
            .collect();
        let region = |n: &str| {
            arena
                .regions()
                .iter()
                .find(|r| r.name == n)
                .map(|r| (r.offset, r.bytes))
        };
        let (io_off, io_bytes) = region("io").ok_or("arena has no io region")?;
        let (lg_off, _) = region("logits").ok_or("arena has no logits region")?;
        // stage_decode_input: ONE H2D of [pos:u32, pad to 16, packed qt44 embedding row]
        // into the io region (row bytes = n_embd/256*136).
        let row_bytes = n_embd / 256 * 136;
        let arena_in_top = top.first().is_some_and(|(k, _)| k.0 == live.base);
        let all = gpu
            .download_raw_bytes(arena.slab())
            .map_err(|e| format!("arena download: {e:?}"))?;
        if all.len() as u64 != abytes {
            return Err(format!(
                "arena download {} B != arena {} B",
                all.len(),
                abytes
            ));
        }
        let (bin_written, bin_note) = if abytes <= ARENA_BIN_MAX {
            std::fs::write(out.join(format!("arena-ctx{ctx}.bin")), &all)
                .map_err(|e| e.to_string())?;
            (
                true,
                "device copy of the whole arena after the frozen step".to_string(),
            )
        } else {
            (
                false,
                format!("skipped: arena {abytes} B exceeds {ARENA_BIN_MAX} B"),
            )
        };
        let stage_len = 16 + row_bytes;
        meta.insert("pos".into(), (pos - 1).into());
        meta.insert("kv".into(), kv.clone().into());
        meta.insert("launches".into(), fs.n_launches.into());
        meta.insert(
            "arena".into(),
            serde_json::json!({"base": format!("{base:#x}"), "bytes": abytes}),
        );
        meta.insert(
            "stage".into(),
            serde_json::json!({"offset": io_off, "bytes": stage_len}),
        );
        meta.insert(
            "stage_hex".into(),
            hex(&all[io_off..io_off + stage_len]).into(),
        );
        meta.insert(
            "logits".into(),
            serde_json::json!({"offset": lg_off, "bytes": unpadded_vocab * 4,
                "inside_arena": true}),
        );
        meta.insert(
            "decode_arena".into(),
            serde_json::json!({
                "base": base,
                "bytes": abytes,
                "probed_allocation": {"base": live.base, "bytes": live.bytes},
                "is_most_shared_allocation_of_frozen_ptrs": arena_in_top,
                "frozen_ptr_words_in_arena": fs.by_alloc.get(&(live.base, live.bytes)).copied().unwrap_or(0),
                "frozen_top_allocations_by_ptr_words": top_json,
                "regions": regions,
                "bin_written": bin_written,
                "bin_note": bin_note,
                "logits_row": {
                    "ptr": base + lg_off as u64,
                    "arena_offset": lg_off,
                    "len_f32": unpadded_vocab,
                    "len_bytes": unpadded_vocab * 4,
                },
                "staged_input": {
                    "arena_offset": io_off,
                    "region_bytes": io_bytes,
                    "record_bytes": 16 + row_bytes,
                    "layout": "[pos:u32 native-endian @0, pad to 16, packed qt44 embedding row of the token (n_embd/256*136 B) @16]",
                    "pos_word_offset": io_off,
                    "packed_row_offset": io_off + 16,
                    "packed_row_bytes": row_bytes,
                    "written_by": "stage_decode_input: one stream-ordered H2D of the whole record before the body",
                },
            }),
        );
        meta.insert(
            "inkling2_mix_pm".into(),
            serde_json::to_value(gpu.inkling2_mix_pm_stats().map(|s| serde_json::json!({
                "pm_launches": s.pm_total(),
                "pm_by_object": s.pm_by_object,
                "hipcc_at_bound_seams": s.hipcc_total(),
                "digests": gpu.inkling2_mix_pm_digests().iter().map(|d| serde_json::json!({"shape": d.0, "artifact_sha256": d.1, "receipt_sha256": d.2, "tier": d.3})).collect::<Vec<_>>(),
            })))
            .map_err(|e| e.to_string())?,
        );
        std::fs::write(
            out.join(format!("ledger-meta-ctx{ctx}.json")),
            serde_json::to_string_pretty(&serde_json::Value::Object(meta))
                .map_err(|e| e.to_string())?
                + "\n",
        )
        .map_err(|e| e.to_string())?;
    }

    let frozen_steps = match arg(&args, "body").as_deref() {
        None | Some("stock") => false,
        Some("frozen") => true,
        Some(other) => return Err(format!("--body: stock | frozen, got {other}")),
    };
    let mut frow: Vec<f32> = Vec::new();
    for s in 0..steps {
        let t = std::time::Instant::now();
        if frozen_steps {
            hipfire_arch_inkling2::forward_decode_frozen(b, &mut gpu, next, pos, &mut frow)?;
        } else {
            frow = hipfire_arch_inkling2::forward_decode_gpu(b, &mut gpu, next, pos)?;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        eprintln!("step {s} pos {pos}: {ms:.3} ms");
        next = argmax(&frow);
        pos += 1;
    }
    Ok(())
}
