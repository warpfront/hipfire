#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run under the halo GPU lock: test_llama_legacy_reuse.py DAEMON smollm2-360m-instruct.mq4"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_loop_ab import Daemon, arm_env, greedy


def check(daemon, model):
    daemon.load(model, {"max_seq": 4096, "continuous_batch_size": 1, "speculation": "off"})

    def turn(rid, messages, limit, loop, **options):
        request = greedy(messages[-1]["content"], limit, messages=messages, thinking_enabled=False,
                         assistant_prefix="closed_think", repeat_penalty=1.0, **options)
        row = daemon.generate(rid, request)
        assert row["type"] == "done" and row["done"]["loop"] == loop, row["done"]
        return row

    first = [{"role": "user", "content": "Write two short paragraphs about the color red."}]
    answer = turn("a1", first, 64, "engine")
    followup = first + [{"role": "assistant", "content": answer["text"]},
                        {"role": "user", "content": "Now name a second one and say why it is primary."}]
    warm = turn("warm", followup, 48, "engine")
    assert warm["done"]["cached_tokens"] > 0, warm["done"]

    # Recreate A's resident record, then overwrite the same KV with legacy B.
    again = turn("again", first, 64, "engine")
    assert again["ids"] == answer["ids"] and again["ids"]
    turn("b", [{"role": "user", "content": "Write a limerick about a cat who repairs bicycles in Paris on rainy days."}],
         96, "legacy", logprobs=True, top_logprobs=1)
    resumed = turn("a2", followup, 48, "engine")
    assert resumed["done"]["cached_tokens"] == 0, resumed["done"]
    assert resumed["ids"] == warm["ids"] and resumed["text"] == warm["text"]
    print(f"LLaMA follow-up: warm cached {warm['done']['cached_tokens']}, after legacy cached 0; IDs and text match")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        d = Daemon(sys.argv[1], arm_env({}, "engine"), f"{tmp}/llama", 60)
        try:
            check(d, sys.argv[2])
        finally:
            rc = d.close()
        sys.exit(1 if rc else 0)
