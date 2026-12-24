use super::*;
use crate::quant_fwht::{quantize_mq4g128v2_symmetric, quantize_mq4g256v2_symmetric};
use crate::qwen4_expert_codes::ExpertCodeSet;
use std::io::Write;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
}

const HIDDEN: usize = 256;
const INTER: usize = 128;

/// A routed-input distribution: correlated gate/up inputs and a heavy-tailed
/// per-channel down input, so both GPTQ and the AWQ fold have something to win.
struct Distribution {
    gate_mix: Vec<f64>,
    down_mix: Vec<f64>,
    channel: Vec<f64>,
}

const LATENT: usize = 24;

impl Distribution {
    fn new(rng: &mut Rng) -> Self {
        Self {
            gate_mix: (0..LATENT * HIDDEN).map(|_| rng.normal()).collect(),
            down_mix: (0..LATENT * INTER).map(|_| rng.normal()).collect(),
            channel: (0..INTER).map(|_| (1.2 * rng.normal()).exp()).collect(),
        }
    }

    /// `(sum p^2 x x^T, sum p^2 h h^T)` unnormalized over `tokens` routed tokens.
    fn hessians(&self, rng: &mut Rng, tokens: usize) -> (Vec<f64>, Vec<f64>) {
        let mut gate = vec![0.0f64; HIDDEN * HIDDEN];
        let mut down = vec![0.0f64; INTER * INTER];
        for _ in 0..tokens {
            let p = 0.2 + 0.8 * rng.uniform();
            let z: Vec<f64> = (0..LATENT).map(|_| rng.normal()).collect();
            let x: Vec<f64> = (0..HIDDEN)
                .map(|j| {
                    (0..LATENT)
                        .map(|l| z[l] * self.gate_mix[l * HIDDEN + j])
                        .sum::<f64>()
                        + 0.3 * rng.normal()
                })
                .collect();
            let h: Vec<f64> = (0..INTER)
                .map(|j| {
                    self.channel[j]
                        * ((0..LATENT)
                            .map(|l| z[l] * self.down_mix[l * INTER + j])
                            .sum::<f64>()
                            + 0.3 * rng.normal())
                })
                .collect();
            for i in 0..HIDDEN {
                for j in 0..HIDDEN {
                    gate[i * HIDDEN + j] += p * p * x[i] * x[j];
                }
            }
            for i in 0..INTER {
                for j in 0..INTER {
                    down[i * INTER + j] += p * p * h[i] * h[j];
                }
            }
        }
        (gate, down)
    }
}

fn weights(rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
    let gate: Vec<f32> = (0..2 * INTER * HIDDEN)
        .map(|_| (0.05 * rng.normal()) as f32)
        .collect();
    let down: Vec<f32> = (0..HIDDEN * INTER)
        .map(|_| (0.05 * rng.normal()) as f32)
        .collect();
    (gate, down)
}

fn expert_hessians(sums: &(Vec<f64>, Vec<f64>), count: u64) -> ExpertHessians {
    ExpertHessians::from_sums(
        sums.0.iter().copied(),
        HIDDEN,
        sums.1.iter().copied(),
        INTER,
        count,
    )
    .unwrap()
}

#[test]
fn f64_fwht_matches_the_production_f32_transform_and_rotates_hessians() {
    let mut rng = Rng(7);
    for (n, seeds, production) in [(256usize, GATE_UP_SEEDS, true), (128, DOWN_SEEDS, false)] {
        let transform = Fwht::new(n, seeds);
        let x: Vec<f32> = (0..n).map(|_| rng.normal() as f32).collect();
        let mut expected = x.clone();
        let (s1, s2) = (gen_fwht_signs(seeds.0, n), gen_fwht_signs(seeds.1, n));
        if production {
            cpu_fwht_256(&mut expected, &s1, &s2);
        } else {
            cpu_fwht_128(&mut expected, &s1, &s2);
        }
        let mut actual: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        transform.apply(&mut actual);
        for (a, e) in actual.iter().zip(&expected) {
            assert!((a - f64::from(*e)).abs() < 1e-5, "n={n}: {a} vs {e}");
        }

        // R (sum x x^T) R^T == sum (R x)(R x)^T.
        let k = 2 * n;
        let rows: Vec<Vec<f64>> = (0..40)
            .map(|_| (0..k).map(|_| rng.normal()).collect())
            .collect();
        let gram = |rows: &[Vec<f64>]| {
            let mut h = Dense::zeros(k, k);
            for row in rows {
                for i in 0..k {
                    for j in 0..k {
                        h.data[i * k + j] += row[i] * row[j];
                    }
                }
            }
            h
        };
        let mut rotated_rows = rows.clone();
        for row in &mut rotated_rows {
            for block in row.chunks_exact_mut(n) {
                transform.apply(block);
            }
        }
        let mut via_matrix = gram(&rows);
        transform.rotate_symmetric(&mut via_matrix);
        let direct = gram(&rotated_rows);
        for (a, b) in via_matrix.data.iter().zip(&direct.data) {
            assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "n={n}: {a} vs {b}");
        }
    }
}

#[test]
fn rtn_record_packs_to_the_production_symmetric_encoder_bytes() {
    let mut rng = Rng(11);
    let (mut gate, mut down) = weights(&mut rng);
    // An all-zero 128 group in each matrix exercises the zero-scale group.
    gate[300..300 + 128].fill(0.0);
    down[128 * 3..128 * 4].fill(0.0);
    let record = rtn_record(
        3,
        9,
        &ExpertWeights {
            gate_up: &gate,
            down: &down,
            hidden: HIDDEN,
            inter: INTER,
        },
    )
    .unwrap();
    assert_eq!(record.status, RecordStatus::RtnFallback);
    let expected_gate = quantize_mq4g256v2_symmetric(
        &gate,
        2 * INTER,
        HIDDEN,
        &gen_fwht_signs(42, 256),
        &gen_fwht_signs(1042, 256),
    );
    assert_eq!(record.gate_up.pack_mq4g256v2().unwrap(), expected_gate);
    let expected_down = quantize_mq4g128v2_symmetric(
        &down,
        HIDDEN,
        INTER,
        &gen_fwht_signs(43, 128),
        &gen_fwht_signs(1043, 128),
    )
    .unwrap();
    assert_eq!(record.down.pack_mq4g128v2().unwrap(), expected_down);
    assert_eq!(ExpertRecord::decode(&record.encode()).unwrap(), record);
}

#[test]
fn solve_improves_train_and_held_out_objectives_and_keeps_a_valid_grid() {
    let mut rng = Rng(23);
    let distribution = Distribution::new(&mut rng);
    let (gate, down) = weights(&mut rng);
    let train = expert_hessians(&distribution.hessians(&mut rng, 600), 600);
    let test = expert_hessians(&distribution.hessians(&mut rng, 600), 600);
    let config = SolverConfig {
        alphas: DEFAULT_ALPHAS.to_vec(),
        awq_groups: true,
        bits: 4,
        trellis: false,
        down_bits: 4,
        down_trellis: false,
    };
    let (record, report) = solve_expert(
        4,
        2,
        &ExpertWeights {
            gate_up: &gate,
            down: &down,
            hidden: HIDDEN,
            inter: INTER,
        },
        &train,
        Some(&test),
        &config,
    )
    .unwrap();
    assert_eq!(record.status, RecordStatus::Measured);
    assert_eq!(report.status, RecordStatus::Measured);
    assert!(DEFAULT_ALPHAS.contains(&report.alpha));
    assert_eq!(report.awq_objective.len(), DEFAULT_ALPHAS.len());
    assert!(
        report
            .awq_objective
            .iter()
            .all(|(a, _)| DEFAULT_ALPHAS.contains(a)),
        "the grid is the search space"
    );
    let chosen = report
        .awq_objective
        .iter()
        .find(|(a, _)| *a == report.alpha)
        .unwrap()
        .1;
    // The heavy-tailed channels make the fold worth taking, and the alpha
    // search is an argmin over the grid (the group search can only improve it).
    let baseline = report.awq_objective[0].1;
    assert!(
        chosen <= baseline && report.alpha > 0.0,
        "alpha {}",
        report.alpha
    );
    assert_eq!(report.group_alphas.as_ref().unwrap().len(), INTER / 128);

    for (name, split) in [
        ("train", report.train.unwrap()),
        ("test", report.test.unwrap()),
    ] {
        for (matrix, objective) in [("gate_up", split.gate_up), ("down", split.down)] {
            assert!(
                objective.final_ < objective.rtn,
                "{name} {matrix}: final {} !< rtn {}",
                objective.final_,
                objective.rtn
            );
        }
    }

    // The record is a sound symmetric grid: nonnegative finite scales, codes in
    // range, zero-scale groups on the mid code, and it packs.
    for matrix in [&record.gate_up, &record.down] {
        assert!(matrix
            .scales
            .iter()
            .all(|&s| crate::qwen4_expert_codes::group_header(s).is_ok()));
        for (group, &scale) in matrix.scales.iter().enumerate() {
            if scale == 0 {
                assert!((0..128).all(|i| matrix.code(group * 128 + i) == 8));
            }
        }
    }
    record.gate_up.pack_mq4g256v2().unwrap();
    record.down.pack_mq4g128v2().unwrap();
}

#[test]
fn scale_refit_only_lowers_the_objective_it_is_accepted_on() {
    let mut rng = Rng(31);
    let distribution = Distribution::new(&mut rng);
    let sums = distribution.hessians(&mut rng, 400);
    let hessians = expert_hessians(&sums, 400);
    let (gate, _) = weights(&mut rng);
    let rows = 2 * INTER;
    let rotated = rotate_rows(&gate, rows, HIDDEN, GATE_UP_ROTATION, GATE_UP_SEEDS);
    let mut h = hessians.gate_up.clone();
    Fwht::new(GATE_UP_ROTATION, GATE_UP_SEEDS).rotate_symmetric(&mut h);
    let solved = gptq3_matrix(&rotated, rows, HIDDEN, &h, 4).unwrap();
    let rtn = rtn_objective(&rotated, rows, HIDDEN, &h, 4, false);
    let q = dequant(&scales_f32(&solved.scales), &solved.codes);
    let final_ = trace_form(&weighted_error(&rotated, &q, rows, None), rows, &h);
    assert!(final_ < rtn, "gptq {final_} !< rtn {rtn}");
    assert!(solved.refit_rounds <= MAX_REFIT_ROUNDS);
}

// ─── CLI fixture ───────────────────────────────────────────────────────────

fn write_hfhs(path: &Path, layer: usize, sums: &[(Vec<f64>, Vec<f64>)]) {
    let mut file = fs::File::create(path).unwrap();
    file.write_all(b"HFHS").unwrap();
    file.write_all(&1u32.to_le_bytes()).unwrap();
    file.write_all(&((2 * sums.len()) as u64).to_le_bytes())
        .unwrap();
    file.write_all(&0u64.to_le_bytes()).unwrap();
    for (expert, (gate, down)) in sums.iter().enumerate() {
        for (matrix, k, values) in [("gate_up_proj", HIDDEN, gate), ("down_proj", INTER, down)] {
            let name = format!("model.language_model.layers.{layer}.mlp.experts.{matrix}");
            file.write_all(&(name.len() as u32).to_le_bytes()).unwrap();
            file.write_all(name.as_bytes()).unwrap();
            file.write_all(&(expert as u32).to_le_bytes()).unwrap();
            file.write_all(&(k as u32).to_le_bytes()).unwrap();
            file.write_all(&1u32.to_le_bytes()).unwrap();
            for &v in values {
                file.write_all(&(v as f32).to_le_bytes()).unwrap();
            }
        }
    }
}

fn write_capture(
    dir: &Path,
    layer: usize,
    split: &str,
    counts: &[u64],
    even: &[u64],
    odd: &[u64],
    sums: &[(Vec<f64>, Vec<f64>)],
) {
    fs::create_dir_all(dir).unwrap();
    write_hfhs(&dir.join(format!("L{layer:02}.p2.hfhs")), layer, sums);
    let receipt = json!({
        "schema": "hipfire.qwen4.hessian_capture.layer.v1",
        "layer": layer,
        "weights": "p2",
        "split": split,
        "window_tokens": 512,
        "geometry": {"hidden": HIDDEN, "moe_intermediate": INTER, "experts": counts.len(), "top_k": 2},
        "count": counts,
        "count_even": even,
        "count_odd": odd,
        "run": {"engine_commit": "fixture"},
    });
    fs::write(
        dir.join(format!("L{layer:02}.json")),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
        .collect()
}

fn bf16_round(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect()
}

#[test]
fn layer_cli_writes_records_and_a_receipt_the_apply_side_can_read() {
    const LAYER: usize = 5;
    const EXPERTS: usize = 3;
    let mut rng = Rng(99);
    let distribution = Distribution::new(&mut rng);
    let mut gates = Vec::new();
    let mut downs = Vec::new();
    for _ in 0..EXPERTS {
        let (g, d) = weights(&mut rng);
        gates.push(g);
        downs.push(d);
    }
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("model");
    fs::create_dir_all(&model).unwrap();
    {
        use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
        let gate_bytes: Vec<u8> = gates.iter().flat_map(|g| bf16_bytes(g)).collect();
        let down_bytes: Vec<u8> = downs.iter().flat_map(|d| bf16_bytes(d)).collect();
        let prefix = format!("model.language_model.layers.{LAYER}.mlp.experts");
        let tensors = vec![
            (
                format!("{prefix}.gate_up_proj"),
                TensorView::new(Dtype::BF16, vec![EXPERTS, 2 * INTER, HIDDEN], &gate_bytes)
                    .unwrap(),
            ),
            (
                format!("{prefix}.down_proj"),
                TensorView::new(Dtype::BF16, vec![EXPERTS, HIDDEN, INTER], &down_bytes).unwrap(),
            ),
        ];
        serialize_to_file(tensors, None, &model.join("model.safetensors")).unwrap();
    }
    // Experts 0 and 1 are well sampled; expert 2 has 10 odd-window tokens.
    let even = [500u64, 500, 500];
    let odd = [500u64, 500, 10];
    let train: Vec<_> = (0..EXPERTS)
        .map(|_| distribution.hessians(&mut rng, 500))
        .collect();
    let test: Vec<_> = (0..EXPERTS)
        .map(|_| distribution.hessians(&mut rng, 500))
        .collect();
    let (train_dir, test_dir) = (root.path().join("even"), root.path().join("odd"));
    write_capture(&train_dir, LAYER, "even", &even, &even, &odd, &train);
    write_capture(&test_dir, LAYER, "odd", &odd, &even, &odd, &test);

    let out = root.path().join("codes");
    let args = SolveArgs {
        layer: LAYER,
        model: model.clone(),
        capture: train_dir.clone(),
        test_capture: Some(test_dir.clone()),
        out: out.clone(),
        workers: 2,
        min_tokens: 128,
        alphas: DEFAULT_ALPHAS.to_vec(),
        awq_groups: false,
        experts: None,
        force: false,
        bits: 4,
        trellis: false,
        down_bits: None,
        down_trellis: false,
        reuse_gate_up: None,
    };
    // A partial run writes no receipt; the rest resumes into the same layer.
    let partial = SolveArgs {
        experts: Some("0-1".to_string()),
        ..args_clone(&args)
    };
    let message = run_solve(&partial).unwrap();
    assert!(message.contains("receipt not written"), "{message}");
    assert!(!out.join(receipt_file_name(LAYER)).exists());
    run_solve(&args).unwrap();
    assert!(
        run_solve(&args).unwrap_err().contains("--force"),
        "a finished layer is not silently re-solved"
    );

    let receipt: Value =
        serde_json::from_slice(&fs::read(out.join(receipt_file_name(LAYER))).unwrap()).unwrap();
    assert_eq!(receipt["summary"]["measured"], 2);
    assert_eq!(receipt["summary"]["rtn_fallback"], 1);
    assert_eq!(receipt["records"][2]["status"], "rtn_fallback");
    for expert in 0..2 {
        let record = &receipt["records"][expert];
        for split in ["train", "test"] {
            for matrix in ["gate_up", "down"] {
                let ratio = record[split][matrix]["ratio"].as_f64().unwrap();
                assert!(
                    ratio < 1.0,
                    "expert {expert} {split} {matrix} ratio {ratio}"
                );
            }
        }
    }

    let set = ExpertCodeSet::open(&out).unwrap();
    assert_eq!(set.total_records(), 3);
    assert_eq!(set.measured_records(), 2);
    let measured = set.load(LAYER, 1).unwrap().unwrap();
    assert_eq!(measured.status, RecordStatus::Measured);
    let fallback = set.load(LAYER, 2).unwrap().unwrap();
    assert_eq!(fallback.status, RecordStatus::RtnFallback);
    // The below-floor expert is exactly what the production symmetric encoder writes.
    let source_gate = bf16_round(&gates[2]);
    let source_down = bf16_round(&downs[2]);
    assert_eq!(
        fallback.gate_up.pack_mq4g256v2().unwrap(),
        quantize_mq4g256v2_symmetric(
            &source_gate,
            2 * INTER,
            HIDDEN,
            &gen_fwht_signs(42, 256),
            &gen_fwht_signs(1042, 256)
        )
    );
    assert_eq!(
        fallback.down.pack_mq4g128v2().unwrap(),
        quantize_mq4g128v2_symmetric(
            &source_down,
            HIDDEN,
            INTER,
            &gen_fwht_signs(43, 128),
            &gen_fwht_signs(1043, 128)
        )
        .unwrap()
    );
    assert!(set.load(LAYER + 1, 0).unwrap().is_none());

    // A train capture without the even split cannot be paired with a test split.
    write_capture(&train_dir, LAYER, "all", &even, &even, &odd, &train);
    let leaking = SolveArgs {
        out: root.path().join("other"),
        ..args_clone(&args)
    };
    assert!(run_solve(&leaking).unwrap_err().contains("leak"));

    // Parity-skipping captures run only their own windows: the train capture's odd count
    // reads 0 and the test capture's even count reads 0. Admission takes each parity from
    // the run that accumulated it, so the same two experts are measured.
    let skipped = |dir: &Path, split: &str, count: &[u64], e: &[u64], o: &[u64], sums| {
        write_capture(dir, LAYER, split, count, e, o, sums);
        let path = dir.join(format!("L{LAYER:02}.json"));
        let mut receipt: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        receipt["parity_counts_complete"] = json!(false);
        fs::write(&path, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
    };
    let zeros = [0u64; EXPERTS];
    skipped(&train_dir, "even", &even, &even, &zeros, &train);
    skipped(&test_dir, "odd", &odd, &zeros, &odd, &test);
    let parity_out = root.path().join("parity");
    run_solve(&SolveArgs {
        out: parity_out.clone(),
        ..args_clone(&args)
    })
    .unwrap();
    let receipt: Value =
        serde_json::from_slice(&fs::read(parity_out.join(receipt_file_name(LAYER))).unwrap())
            .unwrap();
    assert_eq!(receipt["summary"]["measured"], 2);
    assert_eq!(receipt["summary"]["rtn_fallback"], 1);
    assert_eq!(receipt["records"][0]["count_odd"], 500);
    // Without the held-out capture the odd parity is unknown: refuse, never fall back.
    let blind = SolveArgs {
        out: root.path().join("blind"),
        test_capture: None,
        ..args_clone(&args)
    };
    assert!(run_solve(&blind)
        .unwrap_err()
        .contains("parity_counts_complete"));
}

fn args_clone(args: &SolveArgs) -> SolveArgs {
    SolveArgs {
        layer: args.layer,
        model: args.model.clone(),
        capture: args.capture.clone(),
        test_capture: args.test_capture.clone(),
        out: args.out.clone(),
        workers: args.workers,
        min_tokens: args.min_tokens,
        alphas: args.alphas.clone(),
        awq_groups: args.awq_groups,
        experts: args.experts.clone(),
        force: args.force,
        bits: args.bits,
        trellis: args.trellis,
        down_bits: args.down_bits,
        down_trellis: args.down_trellis,
        reuse_gate_up: args.reuse_gate_up.clone(),
    }
}

#[test]
fn w5_and_w6_solve_improve_objective_and_pack_planar_wire_bytes() {
    let mut rng = Rng(41);
    let distribution = Distribution::new(&mut rng);
    let (gate, down) = weights(&mut rng);
    let train = expert_hessians(&distribution.hessians(&mut rng, 600), 600);
    for (bits, group_bytes) in [(5u8, 82usize), (6u8, 98usize)] {
        let config = SolverConfig {
            alphas: DEFAULT_ALPHAS.to_vec(),
            awq_groups: false,
            bits,
            trellis: false,
            down_bits: bits,
            down_trellis: false,
        };
        let (record, report) = solve_expert(
            0,
            1,
            &ExpertWeights {
                gate_up: &gate,
                down: &down,
                hidden: HIDDEN,
                inter: INTER,
            },
            &train,
            None,
            &config,
        )
        .unwrap();
        let obj = report.train.expect("train objective present");
        assert!(obj.gate_up.final_ < obj.gate_up.rtn, "bits={bits} gate_up");
        assert!(obj.down.final_ < obj.down.rtn, "bits={bits} down");
        let encoded = record.encode();
        let decoded = ExpertRecord::decode(&encoded).unwrap();
        assert_eq!(decoded, record, "QXC1 roundtrip bits={bits}");
        let packed_gu = if bits == 5 {
            record.gate_up.pack_w5().unwrap()
        } else {
            record.gate_up.pack_w6().unwrap()
        };
        assert_eq!(packed_gu.len(), (2 * INTER) * (HIDDEN / 128) * group_bytes);
        let packed_dn = if bits == 5 {
            record.down.pack_w5().unwrap()
        } else {
            record.down.pack_w6().unwrap()
        };
        assert_eq!(packed_dn.len(), HIDDEN * (INTER / 128) * group_bytes);
    }
}

#[test]
fn receipt_format_and_resume_width_check_guard_against_mixed_bits() {
    use crate::qwen4_expert_codes::MatrixCodec;
    assert_eq!(
        receipt_format_and_grid(4, false, 4, false).unwrap(),
        (
            "MQ4G256V2",
            "MQ4G128V2",
            "symmetric, z = f16(-8 s)".to_string(),
            1
        )
    );
    assert_eq!(
        receipt_format_and_grid(5, false, 5, false).unwrap(),
        (
            "W5G256",
            "W5G128",
            "symmetric, z = f16(-16 s)".to_string(),
            3
        )
    );
    assert_eq!(
        receipt_format_and_grid(6, false, 6, false).unwrap(),
        (
            "W6G256",
            "W6G128",
            "symmetric, z = f16(-32 s)".to_string(),
            2
        )
    );
    assert_eq!(
        receipt_format_and_grid(3, true, 4, false).unwrap(),
        (
            "TQ3G256",
            "MQ4G128V2",
            "symmetric, gate_up 3-bit TQ3 trellis, down z = f16(-8 s)".to_string(),
            5
        )
    );
    assert_eq!(
        receipt_format_and_grid(2, false, 4, false).unwrap(),
        (
            "W2G256",
            "MQ4G128V2",
            "symmetric, gate_up 2-bit symmetric planar, down z = f16(-8 s)".to_string(),
            5
        )
    );

    let mut rng = Rng(77);
    let (gate, down) = weights(&mut rng);
    let w = ExpertWeights {
        gate_up: &gate,
        down: &down,
        hidden: HIDDEN,
        inter: INTER,
    };
    let dir =
        std::env::temp_dir().join(format!("hipfire-gptq3-resume-bits-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for (gu_b, gu_t, dn_b, dn_t) in [
        (4u8, false, 4u8, false),
        (5, false, 5, false),
        (6, false, 6, false),
        (3, false, 3, false),
        (3, true, 4, false),
        (2, false, 4, false),
    ] {
        let rec = rtn_record_with_codecs(0, 0, &w, gu_b, gu_t, dn_b, dn_t).unwrap();
        let path = dir.join(format!("E000_b{gu_b}_{gu_t}_{dn_b}_{dn_t}.qxc"));
        fs::write(&path, rec.encode()).unwrap();
        let gu_c = MatrixCodec::from_bits_trellis(gu_b, gu_t).unwrap();
        let dn_c = MatrixCodec::from_bits_trellis(dn_b, dn_t).unwrap();
        assert!(check_existing_record_codecs(&path, gu_c, dn_c).is_ok());
        let other = if dn_c == MatrixCodec::Mq4 {
            MatrixCodec::W5
        } else {
            MatrixCodec::Mq4
        };
        assert!(check_existing_record_codecs(&path, gu_c, other).is_err());
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn asymmetric_w4_w5_w6_pairs_qxc1_v5_roundtrip_and_reuse_gate_up_guards() {
    use crate::qwen4_expert_codes::MatrixCodec;
    let mut rng = Rng(53);
    let distribution = Distribution::new(&mut rng);
    let (gate, down) = weights(&mut rng);
    let train = expert_hessians(&distribution.hessians(&mut rng, 600), 600);
    let w = ExpertWeights {
        gate_up: &gate,
        down: &down,
        hidden: HIDDEN,
        inter: INTER,
    };
    for (gu_bits, down_bits) in [(4u8, 5u8), (5, 6), (6, 4)] {
        let config = SolverConfig {
            alphas: DEFAULT_ALPHAS.to_vec(),
            awq_groups: false,
            bits: gu_bits,
            trellis: false,
            down_bits,
            down_trellis: false,
        };
        let (record, report) = solve_expert(0, 2, &w, &train, None, &config).unwrap();
        let obj = report.train.expect("train objective present");
        assert!(obj.gate_up.final_ < obj.gate_up.rtn);
        assert!(obj.down.final_ < obj.down.rtn);
        let encoded = record.encode();
        assert_eq!(
            u32::from_le_bytes(encoded[4..8].try_into().unwrap()),
            crate::qwen4_expert_codes::RECORD_VERSION_MIXED
        );
        let decoded = ExpertRecord::decode(&encoded).unwrap();
        assert_eq!(decoded, record);
    }

    // Positive --reuse-gate-up check: preserves gate_up bytes verbatim and solves down at new width.
    let prior_cfg = SolverConfig {
        alphas: DEFAULT_ALPHAS.to_vec(),
        awq_groups: false,
        bits: 5,
        trellis: false,
        down_bits: 5,
        down_trellis: false,
    };
    let (prior, _) = solve_expert(0, 0, &w, &train, None, &prior_cfg).unwrap();
    let (reused, reuse_report) = solve_down_reusing_gate_up(&prior, &w, &train, 6, false).unwrap();
    assert_eq!(reused.gate_up, prior.gate_up);
    assert_eq!(reused.down.codec(), MatrixCodec::W6);
    assert!(reuse_report.train.unwrap().down.final_ < reuse_report.train.unwrap().down.rtn);

    // Validation guards on prior receipt: awq_groups, capture SHA mismatch, and gate_up codec mismatch.
    let dir =
        std::env::temp_dir().join(format!("hipfire-gptq3-reuse-guard-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let write_receipt = |awq_groups: bool, sha: &str, bits: u8, trellis: bool| {
        let fmt = match (bits, trellis) {
            (5, false) => "W5G256",
            (3, true) => "TQ3G256",
            _ => "MQ4G256V2",
        };
        let receipt = json!({
            "bits": bits,
            "trellis": trellis,
            "gate_up": {"format": fmt},
            "method": {"awq_groups": awq_groups, "bits": bits, "trellis": trellis},
            "capture": {"train_receipt_sha256": sha},
            "records": [{"expert": 0, "group_alphas": if awq_groups { json!([0.2]) } else { Value::Null }}],
        });
        fs::write(
            dir.join(receipt_file_name(0)),
            serde_json::to_vec_pretty(&receipt).unwrap(),
        )
        .unwrap();
    };
    write_receipt(false, "sha-aaa", 5, false);
    assert!(validate_reuse_layer_receipt(&dir, 0, "sha-aaa", 5, false, false).is_ok());
    assert!(validate_reuse_layer_receipt(&dir, 0, "sha-aaa", 5, false, true).is_err());
    assert!(validate_reuse_layer_receipt(&dir, 0, "sha-bbb", 5, false, false).is_err());
    assert!(validate_reuse_layer_receipt(&dir, 0, "sha-aaa", 4, false, false).is_err());
    write_receipt(false, "sha-aaa", 3, true);
    assert!(validate_reuse_layer_receipt(&dir, 0, "sha-aaa", 3, true, false).is_ok());
    assert!(validate_reuse_layer_receipt(&dir, 0, "sha-aaa", 3, false, false).is_err());
    write_receipt(true, "sha-aaa", 5, false);
    assert!(validate_reuse_layer_receipt(&dir, 0, "sha-aaa", 5, false, false).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn w3_solve_improves_objective_and_packs_to_exact_mq_i4_wire_bytes() {
    let mut rng = Rng(41);
    let distribution = Distribution::new(&mut rng);
    let (gate, down) = weights(&mut rng);
    let train = expert_hessians(&distribution.hessians(&mut rng, 600), 600);
    let config = SolverConfig {
        alphas: DEFAULT_ALPHAS.to_vec(),
        awq_groups: false,
        bits: 3,
        trellis: false,
        down_bits: 3,
        down_trellis: false,
    };
    let (record, report) = solve_expert(
        0,
        1,
        &ExpertWeights {
            gate_up: &gate,
            down: &down,
            hidden: HIDDEN,
            inter: INTER,
        },
        &train,
        None,
        &config,
    )
    .unwrap();
    let obj = report.train.expect("train objective present");
    assert!(obj.gate_up.final_ < obj.gate_up.rtn);
    assert!(obj.down.final_ < obj.down.rtn);
    let packed_gu = record.gate_up.pack_w3().unwrap();
    assert_eq!(packed_gu.len(), (2 * INTER) * (HIDDEN / 128) * 50);
    let packed_dn = record.down.pack_w3().unwrap();
    assert_eq!(packed_dn.len(), HIDDEN * (INTER / 128) * 50);
    // Verify packed bytes decode identically through hipfire_runtime::mq_i4 (W3).
    let decoded = hipfire_runtime::mq_i4::decode_tensor(
        hipfire_runtime::mq_i4::MqI4Profile::MQ3_R128,
        HIDDEN,
        INTER,
        &packed_dn,
    )
    .unwrap();
    assert_eq!(decoded.scale_bits, record.down.scales);
    for idx in 0..HIDDEN * INTER {
        let want = if record.down.scales[idx / GROUP] == 0 {
            4
        } else {
            record.down.code(idx)
        };
        assert_eq!(decoded.codes[idx], want, "mismatch at index {idx}");
    }
}

#[test]
fn tq3_qtip_solve_beats_rtn_and_w3_and_roundtrips_qxc1_v4() {
    let mut rng = Rng(41);
    let distribution = Distribution::new(&mut rng);
    let (gate, down) = weights(&mut rng);
    let train = expert_hessians(&distribution.hessians(&mut rng, 600), 600);
    let w3_cfg = SolverConfig {
        alphas: DEFAULT_ALPHAS.to_vec(),
        awq_groups: false,
        bits: 3,
        trellis: false,
        down_bits: 3,
        down_trellis: false,
    };
    let (_, w3_report) = solve_expert(
        0,
        1,
        &ExpertWeights {
            gate_up: &gate,
            down: &down,
            hidden: HIDDEN,
            inter: INTER,
        },
        &train,
        None,
        &w3_cfg,
    )
    .unwrap();
    let tq3_cfg = SolverConfig {
        alphas: DEFAULT_ALPHAS.to_vec(),
        awq_groups: false,
        bits: 3,
        trellis: true,
        down_bits: 3,
        down_trellis: true,
    };
    let (record, tq3_report) = solve_expert(
        0,
        1,
        &ExpertWeights {
            gate_up: &gate,
            down: &down,
            hidden: HIDDEN,
            inter: INTER,
        },
        &train,
        None,
        &tq3_cfg,
    )
    .unwrap();
    let w3_obj = w3_report.train.expect("w3 train objective");
    let tq3_obj = tq3_report.train.expect("tq3 train objective");
    eprintln!(
        "gate_up: TQ3-RTN={:.4} -> TQ3-QTIP={:.4} (W3-GPTQ3={:.4}); down: TQ3-RTN={:.4} -> TQ3-QTIP={:.4} (W3-GPTQ3={:.4})",
        tq3_obj.gate_up.rtn,
        tq3_obj.gate_up.final_,
        w3_obj.gate_up.final_,
        tq3_obj.down.rtn,
        tq3_obj.down.final_,
        w3_obj.down.final_,
    );
    assert!(
        tq3_obj.gate_up.final_ < tq3_obj.gate_up.rtn,
        "TQ3-QTIP gate_up must beat TQ3-RTN"
    );
    assert!(
        tq3_obj.down.final_ < tq3_obj.down.rtn,
        "TQ3-QTIP down must beat TQ3-RTN"
    );
    assert!(
        tq3_obj.gate_up.final_ < w3_obj.gate_up.final_,
        "TQ3-QTIP gate_up must beat W3-GPTQ3"
    );
    assert!(
        tq3_obj.down.final_ < w3_obj.down.final_,
        "TQ3-QTIP down must beat W3-GPTQ3"
    );

    // Roundtrip through QXC1 v4 wire bytes and pack_tq3().
    let encoded = record.encode();
    let decoded = ExpertRecord::decode(&encoded).unwrap();
    assert_eq!(decoded, record);
    let packed_gu = decoded.gate_up.pack_tq3().unwrap();
    assert_eq!(packed_gu.len(), (2 * INTER) * (HIDDEN / 128) * 52);
    let packed_dn = decoded.down.pack_tq3().unwrap();
    assert_eq!(packed_dn.len(), HIDDEN * (INTER / 128) * 52);
}

#[test]
fn asymmetric_tq3_gate_up_mq4_down_roundtrips_qxc1_v5() {
    let mut rng = Rng(43);
    let distribution = Distribution::new(&mut rng);
    let (gate, down) = weights(&mut rng);
    let train = expert_hessians(&distribution.hessians(&mut rng, 600), 600);
    let cfg = SolverConfig {
        alphas: DEFAULT_ALPHAS.to_vec(),
        awq_groups: false,
        bits: 3,
        trellis: true,
        down_bits: 4,
        down_trellis: false,
    };
    let (record, report) = solve_expert(
        0,
        2,
        &ExpertWeights {
            gate_up: &gate,
            down: &down,
            hidden: HIDDEN,
            inter: INTER,
        },
        &train,
        None,
        &cfg,
    )
    .unwrap();
    let obj = report.train.expect("asymmetric train objective");
    eprintln!(
        "asym TQ3+MQ4 (alpha={:.2}): gate_up {:.4} -> {:.4}; down {:.4} -> {:.4}",
        report.alpha, obj.gate_up.rtn, obj.gate_up.final_, obj.down.rtn, obj.down.final_
    );
    assert!(obj.gate_up.final_ < obj.gate_up.rtn);
    assert!(obj.down.final_ < obj.down.rtn);

    let encoded = record.encode();
    let version = u32::from_le_bytes(encoded[4..8].try_into().unwrap());
    assert_eq!(version, crate::qwen4_expert_codes::RECORD_VERSION_MIXED);
    let decoded = ExpertRecord::decode(&encoded).unwrap();
    assert_eq!(decoded, record);
    let packed_gu = decoded.gate_up.pack_tq3().unwrap();
    assert_eq!(packed_gu.len(), (2 * INTER) * (HIDDEN / 128) * 52);
    let packed_dn = decoded.down.pack_mq4g128v2().unwrap();
    assert_eq!(packed_dn.len(), HIDDEN * (INTER / 128) * 68);
}

#[test]
fn asymmetric_w2_gate_up_mq4_down_solve_and_pack_roundtrip() {
    let mut rng = Rng(47);
    let distribution = Distribution::new(&mut rng);
    let (gate, down) = weights(&mut rng);
    let train = expert_hessians(&distribution.hessians(&mut rng, 600), 600);
    let cfg = SolverConfig {
        alphas: DEFAULT_ALPHAS.to_vec(),
        awq_groups: false,
        bits: 2,
        trellis: false,
        down_bits: 4,
        down_trellis: false,
    };
    let (record, report) = solve_expert(
        0,
        3,
        &ExpertWeights {
            gate_up: &gate,
            down: &down,
            hidden: HIDDEN,
            inter: INTER,
        },
        &train,
        None,
        &cfg,
    )
    .unwrap();
    let obj = report.train.expect("w2+mq4 train objective");
    eprintln!(
        "asym W2+MQ4 (alpha={:.2}): gate_up {:.4} -> {:.4}; down {:.4} -> {:.4}",
        report.alpha, obj.gate_up.rtn, obj.gate_up.final_, obj.down.rtn, obj.down.final_
    );
    assert!(obj.gate_up.final_ < obj.gate_up.rtn);
    assert!(obj.down.final_ < obj.down.rtn);

    let encoded = record.encode();
    let decoded = ExpertRecord::decode(&encoded).unwrap();
    assert_eq!(decoded, record);
    let packed_gu = decoded.gate_up.pack_w2().unwrap();
    assert_eq!(packed_gu.len(), (2 * INTER) * (HIDDEN / 128) * 34);
    let packed_dn = decoded.down.pack_mq4g128v2().unwrap();
    assert_eq!(packed_dn.len(), HIDDEN * (INTER / 128) * 68);

    // Verify packed W2 wire bytes decode to the exact same 2-bit codes and f16 scales.
    let codes_bytes = (2 * INTER) * (HIDDEN / 4);
    for g in 0..((2 * INTER) * (HIDDEN / 128)) {
        let sc = u16::from_le_bytes([
            packed_gu[codes_bytes + g * 2],
            packed_gu[codes_bytes + g * 2 + 1],
        ]);
        assert_eq!(sc, decoded.gate_up.scales[g]);
        for j in 0..128 {
            let c_packed = (packed_gu[g * 32 + (j / 4)] >> ((j % 4) * 2)) & 0x3;
            let nib = decoded.gate_up.nibbles[g * 64 + (j / 2)];
            let c_rec = if j % 2 == 0 { nib & 0x0f } else { nib >> 4 };
            if sc != 0 {
                assert_eq!(c_packed, c_rec, "group {g} weight {j}");
            }
        }
    }
}
