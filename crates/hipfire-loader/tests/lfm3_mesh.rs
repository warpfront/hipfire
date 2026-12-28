// SPDX-License-Identifier: Apache-2.0
//! Compare the singleton mesh against a separate legacy state at each committed row.
use hipfire_arch_lfm3::{forward, lfm3::Lfm3State};
use hipfire_runtime::mesh_family::{DecodeOut, MeshFamily, MeshRunner};
use hipfire_runtime::multi_gpu::Gpus;
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};

fn state_digest(gpu: &Gpu, state: &Lfm3State) -> [u8; 32] {
    let mut hash = Sha256::new();
    let kv = &state.kv;
    assert!(kv.quant_q8);
    let used = state.n_tokens * (kv.kv_dim / 32) * 34;
    for tensor in kv.k_gpu.iter().chain(&kv.v_gpu) {
        hash.update(&gpu.download_raw_bytes(tensor).unwrap()[..used]);
    }
    for tensor in &state.conv_states {
        hash.update(gpu.download_raw_bytes(tensor).unwrap());
    }
    hash.finalize().into()
}

#[test]
#[ignore = "requires gfx1151 and LFM3_MODEL pointing to lfm3-1.7b.mq4p"]
fn lfm3_mesh_matches_legacy() -> Result<(), String> {
    let mut gpu = Gpu::init().unwrap();
    let mut model = hipfire_loader::load_model(
        &std::env::var("LFM3_MODEL").unwrap(),
        512,
        None,
        None,
        None,
        None,
        1,
        Default::default(),
        &mut gpu,
    )?;
    let m = model.lfm3_mut().unwrap();
    let mut reference = Lfm3State::new_with_max_seq(&mut gpu, &m.config, 512)?;
    let mut gpus = Gpus::single(gpu, m.config.num_hidden_layers);
    let mut runner = MeshRunner::new(gpus.mesh.clone())?;
    let request = runner.begin(m, &mut gpus)?;
    let prompt = [1];
    m.begin_prompt(&mut gpus, &prompt, 0)?;
    let mut token = prompt[0];
    let mut digest = Sha256::new();
    for pos in 0..16 {
        let expected = forward::decode_step(
            &m.config,
            &m.weights,
            &mut reference,
            &mut gpus.devices[0],
            token,
            pos,
        )?;
        let actual = if pos == 0 {
            runner
                .prompt_epoch(&request, m, &mut gpus, &prompt, 1)?
                .1
                .unwrap()
        } else {
            // After the host seed, consume the prior logits on device. Read each
            // result only for the oracle, not as the input of the next epoch.
            let input = (pos == 1).then_some(token);
            let (ran, out) = runner.decode_epoch(&request, m, &mut gpus, input, false, false)?;
            assert_eq!(ran, token);
            let DecodeOut::Logits(row) = out else {
                panic!("expected logits")
            };
            row
        };
        assert_eq!(actual.len(), expected.len());
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "logits at {pos}"
        );
        assert_eq!(m.position(), pos as usize + 1);
        assert_eq!(m.position(), reference.n_tokens);
        let gpu = &gpus.devices[0];
        let state = state_digest(gpu, &m.state);
        assert_eq!(state, state_digest(gpu, &reference), "KV or conv at {pos}");
        digest.update(state);
        token = actual
            .iter()
            .enumerate()
            .rev()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        digest.update(token.to_le_bytes());
        for value in actual {
            digest.update(value.to_le_bytes());
        }
    }
    println!(
        "16 rows, tokens/logits/KV/conv sha256={:x}",
        digest.finalize()
    );
    runner.end(request, &mut gpus)?;
    reference.free_gpu(&mut gpus.devices[0]);
    hipfire_loader::unload_model(model, &mut gpus.devices[0])
}
