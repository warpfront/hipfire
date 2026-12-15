#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# hipfire — see LICENSE and NOTICE in the project root.
"""HIPF-1359: python3 scripts/tests/qwen2_cold_parity.py DAEMON qwen25-0.5b-instruct.mq4"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_loop_ab import Daemon


PROMPT = ("Q1-3. Write a C function that reverses a singly linked list in place, plus a small "
          "test harness in main() that builds, prints, reverses and frees a list. "
          "Explain the pointer manipulation step by step.")


def cold(binary, model, slots):
    env = dict(os.environ, HIPFIRE_ENGINE_LOOP="engine", HIPFIRE_EMIT_TOKEN_IDS="1",
               HIPFIRE_QWEN4_LANE_ROW_EXACT="off")
    with tempfile.TemporaryDirectory() as tmp:
        daemon = Daemon(binary, env, f"{tmp}/cold", 60)
        try:
            params = {"continuous_batch_size": slots, "max_seq": 4096, "speculation": "off"}
            if slots > 1:
                params["serve_vmm_batch"] = {"sampled": True}
            daemon.load(model, params)
            out = daemon.generate("cold", {
                "messages": [{"role": "user", "content": PROMPT}], "prompt": PROMPT,
                "temperature": 0.0, "top_p": 1.0, "repeat_penalty": 1.0, "min_p": 0.0,
                "max_tokens": 128, "serve_continuous_batch": slots > 1,
                "thinking_enabled": False, "assistant_prefix": "closed_think",
            })
        finally:
            rc = daemon.close()
    done = out["done"]
    assert rc == 0 and out["type"] == "done" and done["loop"] == "engine", done
    assert done["cached_tokens"] == 0 and len(out["ids"]) == done["tokens"] == 128, done
    if slots == 1:
        assert not done.get("continuous_batch"), done
    else:
        batch = done["continuous_batch"]
        assert batch["executed"] and batch["slots"] == slots and batch["max_active_lanes"] == 1, done
    return out


if __name__ == "__main__":
    ref, batch = (cold(*sys.argv[1:], slots=n) for n in (1, 4))
    for a, b in zip(ref["ids"], batch["ids"]):
        assert a == b, (a, b)
    assert ref["text"] == batch["text"]
    print("Cold k=1: 128 token IDs and text match", ref["sha"])
