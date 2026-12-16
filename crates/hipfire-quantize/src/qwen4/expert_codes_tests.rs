//! `--qwen4-expert-codes`: the apply side, on compact fixtures (CPU only).

use super::*;
use crate::qwen4_expert_codes::{
    receipt_file_name, record_dir_name, record_file_name, sha256_hex, ExpertRecord, MatrixCodes,
    RECEIPT_SCHEMA,
};
use hipfire_quantize::float16::{bf16_to_f32, f32_to_f16};
use tempfile::{tempdir, NamedTempFile};

const EXPERTS: usize = 2;
const GATE_ROWS: usize = 2;
const GATE_K: usize = 256;
const DOWN_ROWS: usize = 2;
const DOWN_K: usize = 128;

const GATE_NAME: &str = "model.language_model.layers.0.mlp.experts.gate_up_proj";
const DOWN_NAME: &str = "model.language_model.layers.0.mlp.experts.down_proj";
const MTP_DOWN_NAME: &str = "mtp.layers.0.mlp.experts.down_proj";

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

fn bf16_bits(value: f32) -> u16 {
    (half::bf16::from_f32(value)).to_bits()
}

fn named_source(name: &str, bytes: &[u8], shape: Vec<u64>) -> (NamedTempFile, SourceTensor) {
    use std::io::Write as _;
    let mut file = NamedTempFile::new().expect("temp source");
    file.write_all(bytes).expect("source bytes");
    file.as_file().sync_all().expect("sync source");
    let path = file.path().to_path_buf();
    let shard = Arc::new(SourceShard {
        path: path.clone(),
        kind: SourceKind::Local {
            file: Arc::new(file.reopen().expect("reopen source")),
        },
        file_len: bytes.len() as u64,
        local_identity: Some(local_file_identity(&path).expect("source identity")),
    });
    (
        file,
        SourceTensor {
            name: name.to_string(),
            dtype: "BF16".to_string(),
            shape,
            data_start: 0,
            data_end: bytes.len() as u64,
            shard,
        },
    )
}

/// The fixture checkpoint: one PLE shard, one trunk expert block pair (layer 0)
/// and a native-MTP down block. `values` are the BF16-rounded source weights.
struct Fixture {
    _files: Vec<NamedTempFile>,
    source: SourceSet,
    tensors: Vec<SourceTensor>,
    gate: Vec<f32>,
    down: Vec<f32>,
    mtp_down: Vec<f32>,
}

fn fixture() -> Fixture {
    let mut seed = 0x5eed_u64;
    let mut block = |count: usize| -> (Vec<u8>, Vec<f32>) {
        let bits: Vec<u16> = (0..count)
            .map(|_| bf16_bits(0.2 * lcg(&mut seed)))
            .collect();
        let values = bits.iter().map(|&b| bf16_to_f32(b)).collect();
        (bits.iter().flat_map(|b| b.to_le_bytes()).collect(), values)
    };
    let (ple_bytes, _) = (
        vec![0u8; (PleGeometry::flash_next().row_width * 2) as usize],
        (),
    );
    let (gate_bytes, gate) = block(EXPERTS * GATE_ROWS * GATE_K);
    let (down_bytes, down) = block(EXPERTS * DOWN_ROWS * DOWN_K);
    let (mtp_bytes, mtp_down) = block(EXPERTS * DOWN_ROWS * DOWN_K);
    let (ple_file, ple) = named_source(
        "model.ple.ngram_embedding.shard_0.weight",
        &ple_bytes,
        vec![1, PleGeometry::flash_next().row_width],
    );
    let (gate_file, gate_t) = named_source(
        GATE_NAME,
        &gate_bytes,
        vec![EXPERTS as u64, GATE_ROWS as u64, GATE_K as u64],
    );
    let (down_file, down_t) = named_source(
        DOWN_NAME,
        &down_bytes,
        vec![EXPERTS as u64, DOWN_ROWS as u64, DOWN_K as u64],
    );
    let (mtp_file, mtp_t) = named_source(
        MTP_DOWN_NAME,
        &mtp_bytes,
        vec![EXPERTS as u64, DOWN_ROWS as u64, DOWN_K as u64],
    );
    let path = ple_file.path().to_path_buf();
    let identity = local_file_identity(&path).expect("identity");
    Fixture {
        source: SourceSet::Local {
            paths: vec![path],
            identities: vec![identity],
        },
        tensors: vec![ple, gate_t, down_t, mtp_t],
        _files: vec![ple_file, gate_file, down_file, mtp_file],
        gate,
        down,
        mtp_down,
    }
}

/// A solved record with real-looking content: scales from the data's own range
/// and one zero-scale group.
fn record(expert: u32, status: RecordStatus, salt: u8) -> ExpertRecord {
    let matrix = |rows: usize, k: usize| {
        let groups = rows * k / GROUP;
        let scales: Vec<u16> = (0..groups)
            .map(|g| {
                if g == 1 {
                    0
                } else {
                    f32_to_f16(0.004 * (g as f32 + 1.0) + f32::from(salt) * 1e-4)
                }
            })
            .collect();
        let codes: Vec<u8> = (0..rows * k)
            .map(|i| {
                let group = i / GROUP;
                if scales[group] == 0 {
                    8
                } else {
                    ((i as u32 * 7 + u32::from(salt) * 3 + group as u32) % 16) as u8
                }
            })
            .collect();
        MatrixCodes::from_codes(rows, k, scales, &codes).unwrap()
    };
    ExpertRecord {
        layer: 0,
        expert,
        status,
        alpha: 0.25,
        gate_up: matrix(GATE_ROWS, GATE_K),
        down: matrix(DOWN_ROWS, DOWN_K),
    }
}

const GROUP: usize = crate::qwen4_expert_codes::GROUP;

/// Write `records` of layer 0 plus a receipt; returns the directory.
fn write_codes(
    dir: &Path,
    layer: usize,
    dims: ((usize, usize), (usize, usize)),
    records: &[ExpertRecord],
) {
    fs::create_dir_all(dir.join(record_dir_name(layer))).unwrap();
    let mut listed = Vec::new();
    for record in records {
        let bytes = record.encode();
        let file = record_file_name(record.expert as usize);
        fs::write(dir.join(record_dir_name(layer)).join(&file), &bytes).unwrap();
        listed.push(json!({
            "expert": record.expert,
            "status": record.status.as_str(),
            "file": file,
            "sha256": sha256_hex(&bytes),
        }));
    }
    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "calibration": EXPERT_CALIBRATION,
        "layer": layer,
        "experts": EXPERTS,
        "gate_up": {"rows": dims.0 .0, "k": dims.0 .1},
        "down": {"rows": dims.1 .0, "k": dims.1 .1},
        "records": listed,
    });
    fs::write(
        dir.join(receipt_file_name(layer)),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
}

const DIMS: ((usize, usize), (usize, usize)) = ((GATE_ROWS, GATE_K), (DOWN_ROWS, DOWN_K));

struct Written {
    summary: Qwen4Summary,
    plan: Qwen4ReopenPlan,
    file: File,
}

impl Written {
    fn entry(&self, name: &str) -> Vec<u8> {
        let entry = self
            .plan
            .entries
            .iter()
            .find(|entry| entry.name == name)
            .unwrap_or_else(|| panic!("artifact has no {name}"));
        let mut bytes = vec![0u8; entry.data_len as usize];
        read_exact_at(&self.file, entry.data_offset, &mut bytes).unwrap();
        bytes
    }

    fn metadata(&self) -> Value {
        serde_json::from_str(&self.plan.metadata_json).unwrap()
    }
}

fn write_artifact(fixture: &Fixture, codes: Option<&Path>) -> Result<Written, Qwen4Error> {
    write_artifact_with(fixture, codes, false)
}

fn write_artifact_with(
    fixture: &Fixture,
    codes: Option<&Path>,
    symmetric_experts: bool,
) -> Result<Written, Qwen4Error> {
    let destination = tempdir().unwrap();
    let output = destination.path().join("fixture.hfq");
    let mut options = Qwen4Options::compact_fixture(Path::new("unused"), &output);
    options.expert_codes = codes;
    options.symmetric_experts = symmetric_experts;
    let summary = write_compact_artifact(
        &options,
        &fixture.source,
        fixture.tensors.clone(),
        &json!({}),
    )?;
    let plan = Qwen4ReopenPlan::open(&output).expect("reopen");
    let file = File::open(&output).unwrap();
    // The artifact outlives its directory through the open descriptor.
    drop(destination);
    Ok(Written {
        summary,
        plan,
        file,
    })
}

fn signs() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    (
        gen_fwht_signs(42, 256),
        gen_fwht_signs(1042, 256),
        gen_fwht_signs(43, 128),
        gen_fwht_signs(1043, 128),
    )
}

/// Decode a packed MQ4G256V2 block back to FWHT-basis weights.
fn decode_mq4g256v2(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for group in bytes.chunks_exact(136) {
        for half in 0..2 {
            let scale = f16_to_f32(u16::from_le_bytes([group[half * 4], group[half * 4 + 1]]));
            let zero = f16_to_f32(u16::from_le_bytes([
                group[half * 4 + 2],
                group[half * 4 + 3],
            ]));
            for i in 0..128 {
                let byte = group[8 + half * 64 + i / 2];
                let code = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
                out.push(f32::from(code) * scale + zero);
            }
        }
    }
    out
}

fn decode_mq4g128v2(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for group in bytes.chunks_exact(68) {
        let scale = f16_to_f32(u16::from_le_bytes([group[0], group[1]]));
        let zero = f16_to_f32(u16::from_le_bytes([group[2], group[3]]));
        for i in 0..128 {
            let byte = group[4 + i / 2];
            let code = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
            out.push(f32::from(code) * scale + zero);
        }
    }
    out
}

use hipfire_quantize::float16::f16_to_f32;

#[test]
fn records_are_packed_exactly_and_unrecorded_experts_fall_back_to_symmetric_rtn() {
    let fixture = fixture();
    let codes = tempdir().unwrap();
    let solved = record(0, RecordStatus::Measured, 1);
    write_codes(codes.path(), 0, DIMS, std::slice::from_ref(&solved));

    let written = write_artifact(&fixture, Some(codes.path())).expect("write with records");
    let (s1_256, s2_256, s1_128, s2_128) = signs();
    let gate_bytes = written.entry(GATE_NAME);
    let down_bytes = written.entry(DOWN_NAME);
    let per_gate = GATE_ROWS * GATE_K / 256 * 136;
    let per_down = DOWN_ROWS * DOWN_K / 128 * 68;

    // Expert 0: the record's bytes, and decoding them returns the record values.
    assert_eq!(
        &gate_bytes[..per_gate],
        solved.gate_up.pack_mq4g256v2().unwrap()
    );
    assert_eq!(
        &down_bytes[..per_down],
        solved.down.pack_mq4g128v2().unwrap()
    );
    let decoded = decode_mq4g256v2(&gate_bytes[..per_gate]);
    for (index, value) in decoded.iter().enumerate() {
        assert_eq!(
            *value,
            solved.gate_up.dequant(index).unwrap(),
            "gate weight {index}"
        );
    }
    let decoded = decode_mq4g128v2(&down_bytes[..per_down]);
    for (index, value) in decoded.iter().enumerate() {
        assert_eq!(
            *value,
            solved.down.dequant(index).unwrap(),
            "down weight {index}"
        );
    }

    // Expert 1 (no record): the symmetric RTN encoder on its BF16 rows.
    let gate_rows = GATE_ROWS * GATE_K;
    assert_eq!(
        &gate_bytes[per_gate..],
        quantize_mq4g256v2_symmetric(
            &fixture.gate[gate_rows..],
            GATE_ROWS,
            GATE_K,
            &s1_256,
            &s2_256
        )
    );
    let down_rows = DOWN_ROWS * DOWN_K;
    assert_eq!(
        &down_bytes[per_down..],
        quantize_mq4g128v2_symmetric(
            &fixture.down[down_rows..],
            DOWN_ROWS,
            DOWN_K,
            &s1_128,
            &s2_128
        )
        .unwrap()
    );
    // The native MTP experts have no solved layer: all symmetric RTN.
    assert_eq!(
        written.entry(MTP_DOWN_NAME),
        quantize_mq4g128v2_symmetric(
            &fixture.mtp_down,
            EXPERTS * DOWN_ROWS,
            DOWN_K,
            &s1_128,
            &s2_128
        )
        .unwrap()
    );

    // Counts: expert 0's two matrices from a measured record; expert 1 (two
    // matrices) and both MTP down experts without one.
    assert_eq!(
        written.summary.expert_codes,
        Some(ExpertCodesSummary {
            measured_matrices: 2,
            rtn_fallback_matrices: 0,
            no_record_matrices: 4,
        })
    );
    let metadata = written.metadata();
    let provenance = &metadata[EXPERT_CALIBRATION_KEY];
    assert_eq!(provenance["calibration"], EXPERT_CALIBRATION);
    assert_eq!(provenance["records"], 1);
    assert_eq!(provenance["measured_records"], 1);
    assert_eq!(provenance["expert_matrices_without_record"], 4);
    assert_eq!(
        provenance["record_set_sha256"].as_str().unwrap(),
        ExpertCodeSet::open(codes.path())
            .unwrap()
            .record_set_sha256()
    );
}

#[test]
fn without_records_the_producer_is_unchanged_and_an_empty_layer_is_all_symmetric_rtn() {
    let fixture = fixture();
    let (s1_256, s2_256, s1_128, s2_128) = signs();

    // No flag: the existing asymmetric encoders, no calibration metadata.
    let plain = write_artifact(&fixture, None).expect("plain write");
    assert_eq!(plain.summary.expert_codes, None);
    assert!(plain.metadata().get(EXPERT_CALIBRATION_KEY).is_none());
    assert_eq!(
        plain.entry(GATE_NAME),
        quantize_mq4g256v2(&fixture.gate, EXPERTS * GATE_ROWS, GATE_K, &s1_256, &s2_256)
    );
    assert_eq!(
        plain.entry(DOWN_NAME),
        quantize_mq4g128v2(&fixture.down, EXPERTS * DOWN_ROWS, DOWN_K, &s1_128, &s2_128).unwrap()
    );

    // A receipt that lists no expert: every expert is encoded here, byte for
    // byte what the production symmetric encoders write, and counted.
    let codes = tempdir().unwrap();
    write_codes(codes.path(), 0, DIMS, &[]);
    let fallback = write_artifact(&fixture, Some(codes.path())).expect("fallback write");
    assert_eq!(
        fallback.entry(GATE_NAME),
        quantize_mq4g256v2_symmetric(&fixture.gate, EXPERTS * GATE_ROWS, GATE_K, &s1_256, &s2_256)
    );
    assert_eq!(
        fallback.entry(DOWN_NAME),
        quantize_mq4g128v2_symmetric(&fixture.down, EXPERTS * DOWN_ROWS, DOWN_K, &s1_128, &s2_128)
            .unwrap()
    );
    assert_eq!(
        fallback.summary.expert_codes,
        Some(ExpertCodesSummary {
            measured_matrices: 0,
            rtn_fallback_matrices: 0,
            no_record_matrices: 6,
        })
    );
    // Everything but the routed experts is identical to the plain artifact.
    assert_eq!(
        fallback.entry(MTP_DOWN_NAME).len(),
        plain.entry(MTP_DOWN_NAME).len()
    );
}

#[test]
fn a_solver_rtn_record_counts_as_a_record_not_a_missing_one() {
    let fixture = fixture();
    let codes = tempdir().unwrap();
    write_codes(
        codes.path(),
        0,
        DIMS,
        &[
            record(0, RecordStatus::Measured, 2),
            record(1, RecordStatus::RtnFallback, 3),
        ],
    );
    let written = write_artifact(&fixture, Some(codes.path())).expect("write");
    assert_eq!(
        written.summary.expert_codes,
        Some(ExpertCodesSummary {
            measured_matrices: 2,
            rtn_fallback_matrices: 2,
            no_record_matrices: 2,
        })
    );
}

#[test]
fn records_that_do_not_describe_the_checkpoint_are_refused() {
    let fixture = fixture();
    // A matrix shape that is not the checkpoint's.
    let wrong_shape = tempdir().unwrap();
    write_codes(
        wrong_shape.path(),
        0,
        ((GATE_ROWS, 512), (DOWN_ROWS, DOWN_K)),
        &[],
    );
    let error = write_artifact(&fixture, Some(wrong_shape.path()))
        .err()
        .expect("shape");
    assert!(error.to_string().contains("describe"), "{error}");

    // A layer the checkpoint does not have.
    let wrong_layer = tempdir().unwrap();
    write_codes(wrong_layer.path(), 9, DIMS, &[]);
    let error = write_artifact(&fixture, Some(wrong_layer.path()))
        .err()
        .expect("layer");
    assert!(error.to_string().contains("layer 9"), "{error}");

    // A directory with no receipt at all.
    let empty = tempdir().unwrap();
    let error = write_artifact(&fixture, Some(empty.path()))
        .err()
        .expect("empty");
    assert!(error.to_string().contains("receipt"), "{error}");
}

#[test]
fn a_record_that_no_longer_matches_its_receipt_is_refused_and_nothing_is_published() {
    let fixture = fixture();
    let codes = tempdir().unwrap();
    write_codes(
        codes.path(),
        0,
        DIMS,
        &[record(0, RecordStatus::Measured, 4)],
    );
    let path = codes
        .path()
        .join(record_dir_name(0))
        .join(record_file_name(0));
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 0x11;
    fs::write(&path, bytes).unwrap();

    let destination = tempdir().unwrap();
    let output = destination.path().join("fixture.hfq");
    let mut options = Qwen4Options::compact_fixture(Path::new("unused"), &output);
    options.expert_codes = Some(codes.path());
    let error = write_compact_artifact(
        &options,
        &fixture.source,
        fixture.tensors.clone(),
        &json!({}),
    )
    .expect_err("tampered record");
    assert!(error.to_string().contains("SHA-256"), "{error}");
    assert!(!output.exists());
    assert_eq!(fs::read_dir(destination.path()).unwrap().count(), 0);
}

#[test]
fn symmetric_grid_without_records_equals_the_codes_route_fallback() {
    let fixture = fixture();
    let (s1_256, s2_256, s1_128, s2_128) = signs();
    let symmetric = write_artifact_with(&fixture, None, true).expect("symmetric write");

    // Every routed expert, trunk and MTP, is the symmetric RTN encoder's output.
    assert_eq!(
        symmetric.entry(GATE_NAME),
        quantize_mq4g256v2_symmetric(&fixture.gate, EXPERTS * GATE_ROWS, GATE_K, &s1_256, &s2_256)
    );
    assert_eq!(
        symmetric.entry(DOWN_NAME),
        quantize_mq4g128v2_symmetric(&fixture.down, EXPERTS * DOWN_ROWS, DOWN_K, &s1_128, &s2_128)
            .unwrap()
    );
    assert_eq!(
        symmetric.entry(MTP_DOWN_NAME),
        quantize_mq4g128v2_symmetric(
            &fixture.mtp_down,
            EXPERTS * DOWN_ROWS,
            DOWN_K,
            &s1_128,
            &s2_128
        )
        .unwrap()
    );

    // ... and the bytes the codes route writes for experts with no record.
    let codes = tempdir().unwrap();
    write_codes(codes.path(), 0, DIMS, &[]);
    let fallback = write_artifact(&fixture, Some(codes.path())).expect("fallback write");
    for name in [GATE_NAME, DOWN_NAME, MTP_DOWN_NAME] {
        assert_eq!(symmetric.entry(name), fallback.entry(name), "{name}");
    }

    assert_eq!(
        symmetric.summary.expert_codes,
        Some(ExpertCodesSummary {
            measured_matrices: 0,
            rtn_fallback_matrices: 0,
            no_record_matrices: 6,
        })
    );
    let metadata = symmetric.metadata();
    let provenance = &metadata[EXPERT_CALIBRATION_KEY];
    assert_eq!(provenance["calibration"], "rtn-sym");
    assert_eq!(provenance["grid"], "symmetric");
    assert_eq!(provenance["records"], 0);
    assert_eq!(provenance["expert_matrices_without_record"], 6);
    assert!(provenance.get("record_set_sha256").is_none());
}
