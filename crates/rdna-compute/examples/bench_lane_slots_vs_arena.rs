// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.
//
// Timing-only comparison of Gemma 4 lane arena and descriptor attention.

use rdna_compute::kv_slots::KvSlotDesc;
use rdna_compute::{DType, Gpu, GpuTensor};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

const MAX_LANES: usize = 64;
const MAX_ROWS: usize = 64;
const MAX_CTX: usize = 32768;
const CONTEXTS: [usize; 5] = [1024, 4096, 8192, 16384, 32768];
const AR_ROWS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
const VERIFY4_ROWS: [usize; 5] = [4, 8, 16, 32, 64];

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShapeKind {
    Sliding,
    Full,
}

struct Shape {
    name: &'static str,
    kind: ShapeKind,
    nh: usize,
    nkv: usize,
    hd: usize,
    window: usize,
}

const SHAPES: [Shape; 2] = [
    Shape {
        name: "sliding",
        kind: ShapeKind::Sliding,
        nh: 16,
        nkv: 8,
        hd: 256,
        window: 1024,
    },
    Shape {
        name: "full",
        kind: ShapeKind::Full,
        nh: 16,
        nkv: 2,
        hd: 512,
        window: 0,
    },
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Ar,
    Verify4,
}

impl Layout {
    fn name(self) -> &'static str {
        match self {
            Self::Ar => "ar",
            Self::Verify4 => "verify4",
        }
    }

    fn rows(self) -> &'static [usize] {
        match self {
            Self::Ar => &AR_ROWS,
            Self::Verify4 => &VERIFY4_ROWS,
        }
    }
}

struct RowData {
    positions: Vec<i32>,
    row_slot: Vec<i32>,
    lanes: usize,
    active_mask: u64,
}

fn row_data(layout: Layout, rows: usize, ctx: usize) -> RowData {
    let lanes = match layout {
        Layout::Ar => rows,
        Layout::Verify4 => rows / 4,
    };
    let positions = (0..rows)
        .map(|r| match layout {
            Layout::Ar => ctx - 1,
            Layout::Verify4 => ctx - 4 + r % 4,
        } as i32)
        .collect();
    let row_slot = (0..rows)
        .map(|r| match layout {
            Layout::Ar => r,
            Layout::Verify4 => r / 4,
        } as i32)
        .collect();
    RowData {
        positions,
        row_slot,
        lanes,
        // The arena kernel tests the row bit before it looks up the lane.
        active_mask: u64::MAX >> (64 - rows),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShapeFilter {
    All,
    Sliding,
    Full,
}

impl ShapeFilter {
    fn includes(self, kind: ShapeKind) -> bool {
        match self {
            Self::All => true,
            Self::Sliding => kind == ShapeKind::Sliding,
            Self::Full => kind == ShapeKind::Full,
        }
    }
}

struct Args {
    iters: usize,
    shape: ShapeFilter,
    out: Option<PathBuf>,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Args, String> {
    let mut iters = 20;
    let mut shape = ShapeFilter::All;
    let mut out = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--iters" => {
                let value = args.next().ok_or("--iters needs a positive integer")?;
                iters = value
                    .parse()
                    .map_err(|_| "--iters needs a positive integer")?;
                if iters == 0 {
                    return Err("--iters needs a positive integer".into());
                }
            }
            "--shape" => {
                shape = match args.next().as_deref() {
                    Some("sliding") => ShapeFilter::Sliding,
                    Some("full") => ShapeFilter::Full,
                    Some("all") => ShapeFilter::All,
                    _ => return Err("--shape must be sliding, full, or all".into()),
                };
            }
            "--out" => {
                out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?));
            }
            _ => return Err(format!("unknown argument: {arg}")),
        }
    }
    Ok(Args { iters, shape, out })
}

fn upload_i32(gpu: &Gpu, values: &[i32]) -> Result<GpuTensor, String> {
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    gpu.upload_raw(&bytes, &[values.len()])
        .map_err(|e| format!("upload i32 data: {e}"))
}

fn pack_descs(descs: &[KvSlotDesc]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(descs.len() * 32);
    for desc in descs {
        bytes.extend_from_slice(&desc.block_table.to_le_bytes());
        bytes.extend_from_slice(&desc.legacy_k_base.to_le_bytes());
        bytes.extend_from_slice(&desc.legacy_v_base.to_le_bytes());
        bytes.extend_from_slice(&desc.seq_len.to_le_bytes());
        bytes.extend_from_slice(&desc.page_tokens.to_le_bytes());
    }
    bytes
}

fn time_us<F>(gpu: &mut Gpu, iters: usize, mut launch: F) -> Result<(f64, f64), String>
where
    F: FnMut(&mut Gpu) -> Result<(), String>,
{
    gpu.hip
        .device_synchronize()
        .map_err(|e| format!("pre-benchmark sync: {e}"))?;
    for _ in 0..3 {
        launch(gpu)?;
    }
    gpu.hip
        .device_synchronize()
        .map_err(|e| format!("warmup sync: {e}"))?;

    // Median over REPS blocks of `iters` back-to-back launches: one sync per
    // block keeps the host sync out of the per-launch time.
    const REPS: usize = 7;
    let mut times = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let start = Instant::now();
        for _ in 0..iters {
            launch(gpu)?;
        }
        gpu.hip
            .device_synchronize()
            .map_err(|e| format!("timed sync: {e}"))?;
        times.push(start.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64);
    }
    times.sort_by(f64::total_cmp);
    let mid = times.len() / 2;
    let median = if times.len() % 2 == 0 {
        (times[mid - 1] + times[mid]) * 0.5
    } else {
        times[mid]
    };
    Ok((median, times[0]))
}

fn timing_cell(value: Option<(f64, f64)>, skipped: &str) -> String {
    value
        .map(|(median, min)| format!("{median:.2} / {min:.2}"))
        .unwrap_or_else(|| skipped.to_owned())
}

fn run_shape(gpu: &mut Gpu, shape: &Shape, iters: usize) -> Result<String, String> {
    let row_bytes = shape.nkv * shape.hd / 32 * 34;
    let kv_bytes_each = MAX_LANES * MAX_CTX * row_bytes;
    let q_dim = shape.nh * shape.hd;
    let max_tiles = MAX_CTX.div_ceil(gpu.attn_tile_size());
    let slot_partials_len = MAX_ROWS * shape.nh * max_tiles * (2 + shape.hd);

    let k_cache = gpu
        .zeros(&[kv_bytes_each], DType::Raw)
        .map_err(|e| format!("{} K cache allocation: {e}", shape.name))?;
    let v_cache = gpu
        .zeros(&[kv_bytes_each], DType::Raw)
        .map_err(|e| format!("{} V cache allocation: {e}", shape.name))?;
    let q = gpu
        .zeros(&[MAX_ROWS * q_dim], DType::F32)
        .map_err(|e| format!("{} Q allocation: {e}", shape.name))?;
    let out = gpu
        .zeros(&[MAX_ROWS * q_dim], DType::F32)
        .map_err(|e| format!("{} output allocation: {e}", shape.name))?;
    let slot_partials = gpu
        .zeros(&[slot_partials_len], DType::F32)
        .map_err(|e| format!("{} slots partials allocation: {e}", shape.name))?;

    let splitk_max_ctx = CONTEXTS
        .iter()
        .copied()
        .filter(|&ctx| {
            gpu.attention_flash_q8_0_lanes_gemma_admitted(shape.nh, shape.nkv, shape.hd, ctx)
        })
        .max();
    let splitk_partials = if let Some(ctx) = splitk_max_ctx {
        let len = rdna_compute::attention::attention_flash_q8_0_lanes_gemma_partials_len(
            shape.nh, shape.hd, ctx, MAX_ROWS,
        );
        Some(
            gpu.zeros(&[len], DType::F32)
                .map_err(|e| format!("{} split-K partials allocation: {e}", shape.name))?,
        )
    } else {
        None
    };

    let lds_max = gpu.attention_q8_0_kv_independent_max_lane_capacity(shape.hd);
    let fixed_bytes = k_cache.byte_size()
        + v_cache.byte_size()
        + q.byte_size()
        + out.byte_size()
        + slot_partials.byte_size()
        + splitk_partials.as_ref().map_or(0, GpuTensor::byte_size);
    let metadata_bytes =
        MAX_ROWS * 2 * std::mem::size_of::<i32>() + MAX_LANES * std::mem::size_of::<KvSlotDesc>();
    println!(
        "{}: GPU bytes allocated: fixed={fixed_bytes} (K/V={} total, {} each), per-cell metadata <= {metadata_bytes}",
        shape.name,
        2 * kv_bytes_each,
        kv_bytes_each
    );

    let mut table = String::new();
    writeln!(&mut table, "### {}", shape.name).unwrap();
    writeln!(
        &mut table,
        "Times are median / min over 7 blocks of `iters` back-to-back launches, in microseconds per launch."
    )
    .unwrap();
    writeln!(
        &mut table,
        "| layout | ctx | rows | arena us | splitk us | slots us | slots/best-arena |"
    )
    .unwrap();
    writeln!(&mut table, "|---|---:|---:|---:|---:|---:|---:|").unwrap();

    for layout in [Layout::Ar, Layout::Verify4] {
        for ctx in CONTEXTS {
            for &rows in layout.rows() {
                let data = row_data(layout, rows, ctx);
                let positions = upload_i32(gpu, &data.positions)?;
                let row_slot = upload_i32(gpu, &data.row_slot)?;
                let descs: Vec<KvSlotDesc> = (0..data.lanes)
                    .map(|lane| {
                        let base = (lane * ctx * row_bytes) as u64;
                        KvSlotDesc {
                            block_table: 0,
                            legacy_k_base: base,
                            legacy_v_base: base,
                            seq_len: ctx as i32,
                            page_tokens: 0,
                        }
                    })
                    .collect();
                let desc_bytes = pack_descs(&descs);
                let slot_descs = gpu
                    .upload_raw(&desc_bytes, &[descs.len()])
                    .map_err(|e| format!("{} descriptor upload: {e}", shape.name))?;
                let row_lane = if layout == Layout::Verify4 {
                    Some(&row_slot)
                } else {
                    None
                };

                let arena = if ctx > lds_max {
                    None
                } else {
                    Some(
                        time_us(gpu, iters, |g| {
                            g.attention_q8_0_kv_independent_masked_windowed(
                                &q,
                                &k_cache,
                                &v_cache,
                                &out,
                                &positions,
                                shape.nh,
                                shape.nkv,
                                shape.hd,
                                ctx,
                                ctx,
                                rows,
                                data.active_mask,
                                shape.window,
                                row_lane,
                            )
                            .map_err(|e| e.to_string())
                        })
                        .map_err(|e| {
                            format!(
                                "{} {} ctx={ctx} rows={rows} arena launch failed: {e}",
                                shape.name,
                                layout.name()
                            )
                        })?,
                    )
                };

                let splitk = if layout == Layout::Ar
                    && gpu.attention_flash_q8_0_lanes_gemma_admitted(
                        shape.nh, shape.nkv, shape.hd, ctx,
                    ) {
                    let partials = splitk_partials.as_ref().ok_or_else(|| {
                        format!("{} split-K partials were not allocated", shape.name)
                    })?;
                    Some(
                        time_us(gpu, iters, |g| {
                            g.attention_flash_q8_0_lanes_gemma(
                                &q,
                                &k_cache,
                                &v_cache,
                                &out,
                                &positions,
                                shape.nh,
                                shape.nkv,
                                shape.hd,
                                ctx,
                                rows,
                                data.active_mask,
                                shape.window,
                                partials,
                            )
                            .map_err(|e| e.to_string())
                        })
                        .map_err(|e| {
                            format!(
                                "{} {} ctx={ctx} rows={rows} split-K launch failed: {e}",
                                shape.name,
                                layout.name()
                            )
                        })?,
                    )
                } else {
                    None
                };

                let slots = time_us(gpu, iters, |g| {
                    g.attention_flash_q8_0_batched_masked_slots(
                        &q,
                        &k_cache,
                        &v_cache,
                        &out,
                        &positions,
                        shape.nh,
                        shape.nkv,
                        shape.hd,
                        ctx,
                        ctx,
                        rows,
                        &slot_partials,
                        None,
                        0,
                        0,
                        shape.window as i32,
                        Some(&slot_descs),
                        Some(&row_slot),
                    )
                    .map_err(|e| e.to_string())
                })
                .map_err(|e| {
                    format!(
                        "{} {} ctx={ctx} rows={rows} slots launch failed: {e}",
                        shape.name,
                        layout.name()
                    )
                })?;

                let best_arena = [arena, splitk]
                    .into_iter()
                    .flatten()
                    .map(|(median, _)| median)
                    .min_by(f64::total_cmp);
                let ratio = best_arena
                    .map(|best| format!("{:.2}x", slots.0 / best))
                    .unwrap_or_else(|| "n/a".into());
                let arena_text = timing_cell(arena, "n/a(lds)");
                let splitk_text = timing_cell(splitk, "n/a");
                let slots_text = timing_cell(Some(slots), "n/a");
                writeln!(
                    &mut table,
                    "| {} | {ctx} | {rows} | {arena_text} | {splitk_text} | {slots_text} | {ratio} |",
                    layout.name()
                )
                .unwrap();

                for (name, tensor) in [
                    ("positions", positions),
                    ("row_slot", row_slot),
                    ("descriptors", slot_descs),
                ] {
                    gpu.free_tensor(tensor)
                        .map_err(|e| format!("{} free {name}: {e}", shape.name))?;
                }
            }
        }
    }

    for (name, tensor) in [
        ("K cache", k_cache),
        ("V cache", v_cache),
        ("Q", q),
        ("output", out),
        ("slots partials", slot_partials),
    ] {
        gpu.free_tensor(tensor)
            .map_err(|e| format!("{} free {name}: {e}", shape.name))?;
    }
    if let Some(tensor) = splitk_partials {
        gpu.free_tensor(tensor)
            .map_err(|e| format!("{} free split-K partials: {e}", shape.name))?;
    }
    Ok(table)
}

fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map(|s| s.trim().to_owned())
        .unwrap_or_else(|e| format!("unavailable ({e})"))
}

fn run(args: Args) -> Result<(), String> {
    let mut gpu = Gpu::init().map_err(|e| format!("GPU init failed: {e}"))?;
    let tile = gpu.attn_tile_size();
    println!(
        "start: gpu arch={} attn_tile_size={tile} loadavg={}",
        gpu.arch,
        loadavg()
    );

    let mut tables = String::new();
    for shape in &SHAPES {
        if args.shape.includes(shape.kind) {
            let table = run_shape(&mut gpu, shape, args.iters)?;
            print!("{table}");
            tables.push_str(&table);
        }
    }
    if let Some(path) = args.out {
        std::fs::write(&path, tables).map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    println!(
        "end: gpu arch={} attn_tile_size={tile} loadavg={}",
        gpu.arch,
        loadavg()
    );
    Ok(())
}

fn main() {
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(2);
        }
    };
    if let Err(err) = run(args) {
        eprintln!("{err}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bench_options() {
        let args = parse_args(
            ["--iters", "7", "--shape", "full", "--out", "timings.md"]
                .into_iter()
                .map(String::from),
        )
        .unwrap();
        assert_eq!(args.iters, 7);
        assert_eq!(args.shape, ShapeFilter::Full);
        assert_eq!(args.out, Some(PathBuf::from("timings.md")));
    }

    #[test]
    fn rejects_bad_options() {
        assert!(parse_args(["--iters", "0"].into_iter().map(String::from)).is_err());
        assert!(parse_args(["--shape", "other"].into_iter().map(String::from)).is_err());
    }

    #[test]
    fn arena_processes_every_query_row() {
        for layout in [Layout::Ar, Layout::Verify4] {
            for &rows in layout.rows() {
                let data = row_data(layout, rows, 1024);
                assert_eq!(data.active_mask.count_ones() as usize, rows);
                assert_eq!(data.active_mask.trailing_ones() as usize, rows);
            }
        }
    }

    #[test]
    fn row_layouts_keep_rows_on_the_intended_lanes() {
        let ar = row_data(Layout::Ar, 4, 1024);
        assert_eq!(ar.positions, [1023; 4]);
        assert_eq!(ar.row_slot, [0, 1, 2, 3]);
        assert_eq!(ar.lanes, 4);

        let verify4 = row_data(Layout::Verify4, 8, 1024);
        assert_eq!(
            verify4.positions,
            [1020, 1021, 1022, 1023, 1020, 1021, 1022, 1023]
        );
        assert_eq!(verify4.row_slot, [0, 0, 0, 0, 1, 1, 1, 1]);
        assert_eq!(verify4.lanes, 2);
    }
}
