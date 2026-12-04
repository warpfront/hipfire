# Qwen4-35B-A3B support

Status: tracking note. No implementation is included. This records what blocks the
open-weight `Qwen/Qwen4-35B-A3B` and the smallest path to get it loading, so
maintainers and contributors can pick up the work in pieces.

## What the model is

`Qwen/Qwen4-35B-A3B` is a post-trained MoE in the Qwen4 family. It is the same
architecture hipfire already runs as arch 16 (`hipfire-arch-qwen4` for
Qwen3.8-Flash-Next): hybrid Gated DeltaNet plus Qwen Sparse Attention, 4-stream
hyper-connections, PLE n-gram embeddings on layer 2, and one native MTP layer. The
tokenizer is the same 248320-padded vocab, the head dimension, rope base, partial
rotary factor, indexer budget and compression ratio all match Flash-Next.

The differences are size. The 35B-A3B is a smaller trunk: 40 layers instead of 48,
hidden 2048 instead of 2560, 256 experts with top-8 routing instead of 512 with
top-10, and a 10M n-gram base instead of 20M. The HF release is also a multimodal
checkpoint (the class is `Qwen4MoeForConditionalGeneration` and it ships a vision
tower). The plan here is text-only; vision stays out of scope.

## Why it does not load today

Three separate refusals stand between the released checkpoint and a running model.

1. The model type is not recognized. hipfire derives arch 16 only from the source
   strings `qwen4_exp` and `qwen4_exp_text`, and the arch crate expects the class
   `Qwen4ExpForConditionalGeneration` (`crates/hipfire-runtime/src/arch_mapping.rs`,
   `crates/hipfire-arch-qwen4/src/config.rs`). The release uses `qwen4_moe`,
   `qwen4_moe_text` and `Qwen4MoeForConditionalGeneration`. `arch_mapping.rs` carries
   a test that asserts `qwen4` and `qwen4_exp_moe` fail closed, so the loader stops
   before it reads any weights.

2. Directory loads are refused for arch 16. `Qwen4Carrier::claims_arch_id` in
   `crates/hipfire-loader/src/carriers.rs` returns true only when the source is not a
   directory, that is, only for HFQ files. The release is a Transformers directory.
   The quantizer's only Qwen4 entry point is `--qwen4-flash-next`, and that path is
   pinned to the Flash-Next recipe.

3. The geometry is pinned to Flash-Next. `Qwen4Config::validate_flash_next` asserts an
   exact shape. The production parser also hard-selects `Qwen4Profile::FlashNext` for
   every config it accepts; there is no branch to a different profile. The fields that
   differ from the release:

   | Field | hipfire Flash-Next pin | Qwen4-35B-A3B |
   |---|---:|---:|
   | hidden_size | 2560 | 2048 |
   | num_hidden_layers | 48 | 40 |
   | num_attention_heads | 24 | 16 |
   | linear_num_value_heads | 48 | 32 |
   | num_experts | 512 | 256 |
   | num_experts_per_tok | 10 | 8 |
   | moe_intermediate_size | 640 | 512 |
   | shared_expert_intermediate_size | 640 | 512 |
   | hc_lowrank | 320 | 256 |
   | ple_embed_dim | 2560 | 2048 |
   | ngram_vocab_size_base | 20,000,000 | 10,000,000 |
   | make_ngram_vocab_size_divisible_by | 128 | 512 |
   | max_position_embeddings | 262,144 | 1,048,576 |

   The fields that match include head_dim 256, vocab 248320, rope_theta 1e7,
   partial_rotary_factor 0.25, the indexer (4 heads, 1 kv, 128 dim, budget 2048,
   ratio 4), full_attention_interval 4, hc_count 4, the PLE layer id, ngram_size 3, and
   split_ngram_parts 128.

## Approach: a second profile, not a rewrite

Add the 35B-A3B as a new `Qwen4Profile` variant next to `FlashNext`, still on arch id
16. Keep every Flash-Next path and its bitwise gates untouched. The equations are the
same, only the constants change, so the work is mostly teaching the config layer that a
second set of constants exists and routing to it.

A first pass that only needs to be correct, not fast:

1. Source classification. Map `qwen4_moe` and `qwen4_moe_text` to arch 16. Decide
   whether they go in the executable table or stay reserved, and update the tests that
   assert the qwen4 near-misses fail closed.

2. Profile selection in the parser. In the nested conditional-generation parser, pick
   the new profile when the text model type is `qwen4_moe_text`, and keep returning
   `FlashNext` for the existing strings. Today that site always returns `FlashNext`.

3. Geometry validation. Add a `validate_qwen4_35b_a3b` (or an equivalent profile match
   arm) with the pins from the table. Build the typed `Qwen4FfnConfig` for 256 experts /
   top-8 / 512 intermediate and the `Qwen4PleConfig` for the 10M base, and compare
   against those instead of the Flash-Next constructors.

4. Kernel admission. The MoE router and the grouped gate/up and down kernels are
   specialized for 512 experts and top-10 (see the `expert_keep` check and the
   `qwen4_moe_*` kernel names). The first pass runs the generic reference or SIMT path
   for the new geometry. A 256/top-8 kernel path is a separate, later change. Basic
   support means it decodes correct text, not that it is fast.

5. Getting weights in. Two options, pick one:
   - a quantizer mode (`--qwen4-moe`) that reads the directory and writes an arch-16
     HFQ stamped with the new profile; or
   - safetensors-directory admission for arch 16 by relaxing the `!is_dir` clause on the
     carrier for the new profile.
   The quantizer route matches how Flash-Next ships today and keeps the loader narrow.

6. Sidecars. MTP and PLE reuse the existing machinery but size by the new geometry: 40
   layers, ngram base 10M, split 128.

7. Catalog and tests. Add a registry card, a row in `docs/architecture-ids.md`, and a
   unit test that parses the release `config.json` and asserts the new profile validates.

## Out of scope for the base

Perf work (specialized kernels, expert parallelism, the MTP AR floor and n-gram copy
lane), Redline retained replay, sampled MTP, and the vision tower. Those are follow-ups
once a text model loads and matches a reference.

## Milestones

- M0: the release `config.json` parses into the new profile and passes validation
  behind a test. No GPU needed.
- M1: a real directory quantizes to an arch-16 HFQ and loads on one device.
- M2: greedy decode matches a reference for a few prompts, text-only.
- M3: kernel and quant-format work for throughput.

## Open questions

- Should `qwen4_moe` become an executable arch-16 source string, or should the smaller
  model get its own arch id? Sharing arch 16 keeps the engine, MTP and KV code in one
  place and is the bias of this note. A separate id is cleaner only if the pinned
  512/top-10 router kernels resist generalizing.
- The release is a vision conditional-generation model. Text-only load means reading the
  `text_config` subtree and ignoring `vision_config` and the tower weights. Worth
  confirming that matches how the maintainers want multimodal Qwen4 handled, since arch
  16 refuses vision today.
