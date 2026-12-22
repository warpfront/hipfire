#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run under the halo GPU lock: test_lfm2_auto_legacy_smoke.py DAEMON [MODELS_DIR]

Verifies `generation.engine_loop = auto` vs `legacy` selection, lane staging,
and coherent output across gated LFM2.5 text fixtures (1.2B MQ4 dense, 8B-A1B
MQ4 MoE, and 350M Q8 dense).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_loop_ab import Daemon, arm_env, greedy

DAEMON = sys.argv[1]
MODELS_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / ".hipfire" / "models"
MODELS = [
    ("1.2b-mq4-auto", MODELS_DIR / "lfm2.5-1.2b.mq4", "auto", "engine", False, "State the capital of France in one short sentence.", "Paris", 2),
    ("1.2b-mq4-legacy", MODELS_DIR / "lfm2.5-1.2b.mq4", "legacy", "legacy", False, "State the capital of France in one short sentence.", "Paris", 2),
    ("1.2b-mq4-ngram-auto", MODELS_DIR / "lfm2.5-1.2b.mq4", "auto", "engine", True, "State the capital of France in one short sentence.", "Paris", 2),
    ("8b-a1b-mq4-auto", MODELS_DIR / "lfm2.5-8b-a1b.mq4", "auto", "engine", False, "State the capital of France in one short sentence.", "Paris", 2),
    ("8b-a1b-mq4-ngram-auto", MODELS_DIR / "lfm2.5-8b-a1b.mq4", "auto", "engine", True, "State the capital of France in one short sentence.", "Paris", 2),
    ("350m-q8-auto", MODELS_DIR / "lfm2.5-350m.q8", "auto", "engine", False, "Name the capital of France and the river that runs through it in two short sentences.", "Paris", 4),
]

rc = 0
with tempfile.TemporaryDirectory() as tmp:
    for name, model, flag, expect_loop, ngram, prompt_text, expect_substr, min_toks in MODELS:
        env = arm_env({
            "env": {
                "HIPFIRE_SPECULATION": "ngram" if ngram else "off",
                "HIPFIRE_NGRAM_DRAFT": "1" if ngram else "0",
                "HIPFIRE_SERVE_VMM_BATCH": "1",
                "HIPFIRE_SERVE_BATCH_SPEC": "1",
                "HIPFIRE_SERVE_BATCH_SAMPLED": "1",
            }
        }, flag)
        d = Daemon(DAEMON, env, f"{tmp}/{name}", 600)
        try:
            load_params = {
                "max_seq": 4096,
                "continuous_batch_size": 4,
                "serve_vmm_batch": {
                    "spec": True,
                    "nonexact": False,
                    "sampled": True,
                    "max_batch_tokens": 4096,
                    "prefill_min_tokens": 1,
                },
                "ngram_draft": ngram,
                "ngram_k": 12,
                "ngram_min_count": 2,
                "dflash_mode": "off",
                "mtp_mode": "off",
                "dspark_mode": "off",
            }
            ack = d.load(str(model), load_params)
            messages = [{"role": "user", "content": prompt_text}]
            res = d.generate("q1", greedy(prompt_text, 128, messages=messages, thinking_enabled=False))
            done = res["done"]
            el = ack.get("engine", {})
            print(f"=== {name} ===", flush=True)
            print("  arch:", ack.get("arch"), "eos:", ack.get("eos_token_ids"), "engine:", json.dumps(el), flush=True)
            print("  done.loop:", done.get("loop"), "finish:", done.get("finish_reason"), "toks:", len(res["ids"]), "text:", repr(res["text"]), flush=True)
            assert el.get("loop") == expect_loop, f"{name}: expected ack loop {expect_loop}, got {el}"
            assert done.get("loop") == expect_loop, f"{name}: expected done loop {expect_loop}, got {done}"
            if expect_loop == "engine":
                assert el.get("ar", {}).get("engine") is True, el
                assert el.get("session_reuse") is True, el
                lanes = el.get("lanes", {})
                assert lanes.get("capacity", 0) >= 4 and lanes.get("records") is True, el
                if ngram:
                    assert el.get("verify", {}).get("engine") is True, el
            assert len(res["ids"]) >= min_toks, f"{name}: expected >= {min_toks} toks, got {len(res['ids'])}"
            assert expect_substr in res["text"], f"{name}: unexpected output {res['text']!r}"
        finally:
            rc |= d.close()

print("ALL SMOKE CHECKS PASSED" if rc == 0 else f"SMOKE FAILED rc={rc}")
sys.exit(1 if rc else 0)
