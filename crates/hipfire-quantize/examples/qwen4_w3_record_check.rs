// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Validate one generated W3 (MQ3-I4) R1 record against the packer's importer
//! before a whole-tree `qwen4_i4_slabs` run. Dev tool, never a runtime path.
//!
//!   cargo run -p hipfire-quantize --release --example qwen4_w3_record_check -- L0/E0.npz

use hipfire_arch_qwen4::expert_slabs::ExpertFormat;
use hipfire_quantize::i4_records::{I4ExpertFinalCodeRecord, I4RecordShapes};
use std::path::Path;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: qwen4_w3_record_check <L{L}/E{e}.npz>");
    let shapes = I4RecordShapes {
        gate_up: [1024, 2048],
        down: [2048, 512],
    };
    let rec = I4ExpertFinalCodeRecord::import_npz_file(
        Path::new(&path),
        0,
        0,
        ExpertFormat::Mq3I4,
        shapes,
    )
    .unwrap_or_else(|e| panic!("{path}: {e}"));
    println!(
        "OK {path} rule={} grid={} slab_bytes={} gate_up_bytes={} down_bytes={}",
        rec.scale_rule,
        rec.grid,
        rec.slab_len(),
        rec.gate_up.bytes.len(),
        rec.down.bytes.len()
    );
    let mut h = 0u8;
    for &b in rec.gate_up.bytes.iter().chain(rec.down.bytes.iter()) {
        h = h.wrapping_add(b);
    }
    println!("checksum(byte-sum)={h}");
}
