// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

//! hipfire-quantize: Quantize raw FP16/BF16/FP32 model weights to Q4_F16 format.
//!
//! Usage: hipfire-quantize --input <model_dir-or-gguf> --output <output.hfq> [--format mq4]
//!
//! Reads safetensors files from a HuggingFace model directory OR a single
//! `.gguf` file and produces a `.hfq` (HipFire Quantized) file with
//! RDNA-native quantized weights.

mod calibration;
mod cli;
mod dequant;
#[cfg(test)]
mod diagnostics;
mod e8;
mod e8_gptq;
mod gguf_input;
mod hc8;
mod hfq;
mod inkling2_dspark;
mod inkling2_qt49;
mod inkling2_xts;
mod lloyd_gpu;
mod maple;
mod model_filter;
mod pipeline;
mod pipeline_deepseek;
mod pipeline_flux;
mod pipeline_maple;
mod pipeline_nemochonk;
mod ple_hot_pack;
mod ple_hot_rank;
mod quant_e8;
mod quant_fwht;
mod quant_hfp4;
mod quant_mq;
mod quant_mq4v2_lloyd;
mod quant_q4;
mod qwen4;
mod qwen4_expert_codes;
mod qwen4_gptq3;
mod raon;
mod reap_overlay;
mod removed_formats;
mod trunk_overlay;

fn main() {
    // `ple-hot-rank`, `ple-hot-pack`, `trunk-overlay`, `hc8`, `qwen4-gptq3` and `inkling2-qt49` are standalone offline
    // tools with their own flags; they never enter the quantize pipeline's argument surface.
    let mut argv = std::env::args().skip(1);
    match argv.next().as_deref() {
        Some("ple-hot-rank") => std::process::exit(ple_hot_rank::run(argv.collect())),
        Some("ple-hot-pack") => std::process::exit(ple_hot_pack::run(argv.collect())),
        Some("trunk-overlay") => std::process::exit(trunk_overlay::run(argv.collect())),
        Some("hc8") => std::process::exit(hc8::run(argv.collect())),
        Some("qwen4-gptq3") => std::process::exit(qwen4_gptq3::run(argv.collect())),
        Some("inkling2-qt49") => std::process::exit(inkling2_qt49::run(argv.collect())),
        _ => {}
    }
    pipeline::run();
}
