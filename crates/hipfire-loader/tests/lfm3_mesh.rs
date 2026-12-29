// SPDX-License-Identifier: Apache-2.0
//! Compare the singleton mesh against a separate legacy state at each committed row.
use hipfire_arch_lfm3::{forward, lfm3::Lfm3State};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::mesh_family::{DecodeOut, MeshFamily, MeshRunner};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::session_cache::SessionRoute;
use hipfire_runtime::vision::{
    EmbedSplicePlan, ImageFingerprint, MediaIdentity, MediaSlot, PrefillMedia, SpliceSpan,
};
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};

const SESSION_STRIDE: usize = 256;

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
    compare_rows("LFM3_MODEL", false)
}

#[test]
#[ignore = "requires gfx1151, LFM3_VL_MODEL pointing to lfm3-vl-2b.mq4p, HIPFIRE_ENGINE_LOOP=engine, and HIPFIRE_SESSION_CACHE_BYTES>0"]
fn lfm3_visual_row_matches_legacy() -> Result<(), String> {
    compare_rows("LFM3_VL_MODEL", true)
}

fn compare_rows(model_var: &str, visual: bool) -> Result<(), String> {
    let mut gpu = Gpu::init().unwrap();
    let mut model = hipfire_loader::load_model(
        &std::env::var(model_var).unwrap(),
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
    let dim = m.config.hidden_size;
    let span = SpliceSpan {
        slot_start: SESSION_STRIDE - 1,
        len: 2,
        emb_row_start: 0,
    };
    let mut prompt = vec![1; if visual { SESSION_STRIDE + 1 } else { 1 }];
    let mut visual_rows = Vec::new();
    let media_identity = if visual {
        prompt[span.slot_start..span.slot_start + span.len]
            .fill(m.vision_config.as_ref().unwrap().image_token_id);
        visual_rows = (0..span.len * dim)
            .map(|i| (i % 31) as f32 / 64.0 - 0.25 + (i / dim) as f32 * 0.125)
            .collect();
        MediaIdentity::new(vec![MediaSlot {
            fingerprint: ImageFingerprint::from_bytes(b"visual span"),
            slot_start: span.slot_start,
            len: span.len,
        }])
    } else {
        MediaIdentity::empty()
    };
    let media_for = |gpu: &mut Gpu| -> Result<PrefillMedia, String> {
        Ok(PrefillMedia {
            plan: EmbedSplicePlan::new(vec![span], 0, prompt.len(), None)?,
            visual_embeds: Some(
                gpu.upload_f32(&visual_rows, &[span.len, dim])
                    .map_err(|error| error.to_string())?,
            ),
            identity: media_identity.clone(),
        })
    };
    let mut request = runner.begin(m, &mut gpus)?;
    let mut digest = Sha256::new();
    if visual {
        assert!(m.session_cache_attached());
        let media = media_for(&mut gpus.devices[0])?;
        m.begin_multimodal_prompt(&mut gpus, &prompt, 0, Some(media))?;
        for pos in 0..SESSION_STRIDE {
            let _expected = if (span.slot_start..span.slot_start + span.len).contains(&pos) {
                let row_start = (pos - span.slot_start) * dim;
                forward::decode_step_with_embed(
                    &m.config,
                    &m.weights,
                    &mut reference,
                    &mut gpus.devices[0],
                    &visual_rows[row_start..row_start + dim],
                    pos as u32,
                )?
            } else {
                forward::decode_step(
                    &m.config,
                    &m.weights,
                    &mut reference,
                    &mut gpus.devices[0],
                    prompt[pos],
                    pos as u32,
                )?
            };
            let (end, logits) = runner.prompt_epoch(&request, m, &mut gpus, &prompt, 1)?;
            assert_eq!(end, pos + 1);
            assert!(logits.is_none());
            assert_eq!(m.position(), pos + 1);
            assert_eq!(m.position(), reference.n_tokens);
            let state = state_digest(&gpus.devices[0], &m.state);
            assert_eq!(
                state,
                state_digest(&gpus.devices[0], &reference),
                "KV or conv at {pos}"
            );
            digest.update(state);
        }
        // Move the resident to 257, beyond the reuse cap. The reference stays
        // at 256, where only the pool snapshot can restore the poisoned KV.
        let (end, _) = runner.prompt_epoch(&request, m, &mut gpus, &prompt, 1)?;
        assert_eq!(end, prompt.len());
        assert_eq!(reference.n_tokens, SESSION_STRIDE);
        runner.end(request, &mut gpus)?;
        m.session_commit();
        m.state.reset(&mut gpus.devices[0])?;
        for tensor in m.state.kv.k_gpu.iter().chain(&m.state.kv.v_gpu) {
            gpus.devices[0]
                .hip
                .memset(&tensor.buf, 0xA5, tensor.buf.size())
                .map_err(|e| format!("{e:?}"))?;
        }
        let reused = m.session_plan_media(&prompt, SessionRoute::Ar, Some(&media_identity));
        assert_eq!(reused, SESSION_STRIDE);
        assert!(span.slot_start < reused && reused < span.slot_start + span.len);
        request = runner.begin(m, &mut gpus)?;
        let media = media_for(&mut gpus.devices[0])?;
        m.begin_multimodal_prompt(&mut gpus, &prompt, reused, Some(media))?;
        assert_eq!(m.position(), reused);
        assert_eq!(
            state_digest(&gpus.devices[0], &m.state),
            state_digest(&gpus.devices[0], &reference)
        );
    } else {
        m.begin_prompt(&mut gpus, &prompt, 0)?;
    }

    let pos = m.position();
    let expected = if visual {
        forward::decode_step_with_embed(
            &m.config,
            &m.weights,
            &mut reference,
            &mut gpus.devices[0],
            &visual_rows[dim..span.len * dim],
            pos as u32,
        )?
    } else {
        forward::decode_step(
            &m.config,
            &m.weights,
            &mut reference,
            &mut gpus.devices[0],
            prompt[pos],
            pos as u32,
        )?
    };
    let (end, actual) = runner.prompt_epoch(&request, m, &mut gpus, &prompt, 1)?;
    assert_eq!(end, prompt.len());
    let actual = actual.unwrap();
    assert_eq!(actual.len(), expected.len());
    assert!(
        actual
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "logits at {pos}"
    );
    assert_eq!(m.position(), pos + 1);
    assert_eq!(m.position(), reference.n_tokens);
    let state = state_digest(&gpus.devices[0], &m.state);
    assert_eq!(
        state,
        state_digest(&gpus.devices[0], &reference),
        "KV or conv at {pos}"
    );
    digest.update(state);
    let mut token = actual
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
    for _ in 0..15 {
        let pos = m.position();
        let expected = forward::decode_step(
            &m.config,
            &m.weights,
            &mut reference,
            &mut gpus.devices[0],
            token,
            pos as u32,
        )?;
        let input = (pos == prompt.len()).then_some(token);
        let (ran, out) = runner.decode_epoch(&request, m, &mut gpus, input, false, false)?;
        assert_eq!(ran, token);
        let DecodeOut::Logits(actual) = out else {
            panic!("expected logits")
        };
        assert_eq!(actual.len(), expected.len());
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "logits at {pos}"
        );
        assert_eq!(m.position(), pos + 1);
        assert_eq!(m.position(), reference.n_tokens);
        let state = state_digest(&gpus.devices[0], &m.state);
        assert_eq!(
            state,
            state_digest(&gpus.devices[0], &reference),
            "KV or conv at {pos}"
        );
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
        "{} rows, tokens/logits/KV/conv sha256={:x}",
        m.position(),
        digest.finalize()
    );
    runner.end(request, &mut gpus)?;
    reference.free_gpu(&mut gpus.devices[0]);
    hipfire_loader::unload_model(model, &mut gpus.devices[0])
}
