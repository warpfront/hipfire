// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-1597 S1: a DFlash speculator whose state moved into a window lane
//! (`take_vmm_lane`, as the lane park does) stays driver-owned for the next
//! resident request. The engine plan picks the floor policy before the
//! request's prefill rebuilds the state (`ensure_live`); a vacant speculator
//! that reported `FloorControl::Unsupported` there ran that request with the
//! `off` floor.
//!
//! ```bash
//! HIPFIRE_DEVICES=<uuid> HIPFIRE_TEST_TARGET=<27b.mq4-xts> HIPFIRE_TEST_DRAFT=<dflash.hfq> \
//!   cargo test --release -p hipfire-arch-qwen35 --test dflash_vacant_floor_hw \
//!   -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Without both variables the test reports a skip before any GPU
//! initialisation.

use hipfire_arch_qwen35::dflash_spec::{load_dflash_state, DflashSpeculator};
use hipfire_arch_qwen35::speculative::{KvMode, ModelSlot, ModelSlotConfig};
use hipfire_runtime::spec::{FloorControl, SpecRequestConfig, SpecTarget, Speculator};
use rdna_compute::Gpu;

const CTX: usize = 4096;

fn driver_owned(spec: &mut DflashSpeculator) -> bool {
    spec.supports_ar_step() && matches!(spec.floor_control(), FloorControl::Driver(_))
}

#[test]
#[ignore = "needs a real GPU and a 27B DFlash pair"]
fn a_vacant_dflash_speculator_keeps_the_driver_floor() -> Result<(), Box<dyn std::error::Error>> {
    let (Ok(target), Ok(draft)) = (
        std::env::var("HIPFIRE_TEST_TARGET"),
        std::env::var("HIPFIRE_TEST_DRAFT"),
    ) else {
        eprintln!("skipping: HIPFIRE_TEST_TARGET / HIPFIRE_TEST_DRAFT not set");
        return Ok(());
    };
    let mut gpu = Gpu::init()?;
    let cfg = ModelSlotConfig {
        max_seq: CTX + 64,
        kv_mode: KvMode::Q8,
        ..ModelSlotConfig::default()
    };
    let mut slot = ModelSlot::load(&mut gpu, std::path::Path::new(&target), "vacant-floor", cfg)
        .map_err(|e| format!("load target: {e:?}"))?;
    let df = load_dflash_state(
        &draft,
        CTX,
        &slot.config,
        &slot.dn_state,
        &mut gpu,
        &slot.weights,
        slot.kv_cache.quant_q8,
        slot.kv_cache.uses_vmm_backend(),
        slot.scratch.flash_partials.numel(),
        true,
        false,
        16,
    )?;
    let tok = slot
        .load_tokenizer()
        .map_err(|e| format!("tokenizer: {e:?}"))?;
    let mut spec = DflashSpeculator::new(df, 2048, 8, false, false);
    let prompt = tok.encode("Write a short story about a lighthouse keeper.");
    let never = || false;
    let mut prefill =
        |spec: &mut DflashSpeculator, gpu: &mut Gpu| -> Result<(), Box<dyn std::error::Error>> {
            slot.reset_recurrent(gpu)?;
            slot.kv_cache.compact_offset = 0;
            spec.configure_request(SpecRequestConfig::default());
            spec.prefill(gpu, &mut slot, &prompt, &prompt, 0, false, None, &never)?;
            Ok(())
        };

    prefill(&mut spec, &mut gpu)?;
    assert!(driver_owned(&mut spec), "a live speculator owns the floor");
    let snapshot = spec.take_vmm_lane(&mut gpu, prompt.len())?;
    assert!(spec.is_vacant());
    assert!(
        driver_owned(&mut spec),
        "the plan of the next resident request sees the driver floor"
    );
    snapshot.free_gpu(&mut gpu);
    spec.reset(&mut gpu)?;
    prefill(&mut spec, &mut gpu)?;
    assert!(!spec.is_vacant(), "the resident prefill rebuilds the state");
    assert!(driver_owned(&mut spec));
    Box::new(spec).free(&mut gpu);
    Ok(())
}
