#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run under the halo GPU lock: test_minimax_legacy_reuse.py DAEMON MiniMax-M2.7.mq2

A legacy MiniMax turn between two engine turns must not leave the engine a stale
record. Two legacy paths: the AR route declines a `logprobs` request (HIPF-1540 B1),
and the n-gram route falls back to AR when prompt + max_tokens + one draft block
exceed the context (`spec_to_ar`, HIPF-1541 B1). Without the fix the engine
follow-up reused rows that the legacy turn overwrote. Batched prefill from a
different row gives other bits, so the IDs are not compared with the warm turn
(unlike `test_llama_legacy_reuse.py`).
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_loop_ab import Daemon, arm_env, greedy

MAX_SEQ = 4096
NGRAM_ENV = {"HIPFIRE_SPECULATION": "ngram", "HIPFIRE_NGRAM_DRAFT": "1", "HIPFIRE_NGRAM_DRAFT_K": "12",
             "HIPFIRE_NGRAM_MIN_COUNT": "2"}
NGRAM_LOAD = {"ngram_draft": True, "ngram_k": 12, "ngram_min_count": 2}
FIRST = [{"role": "user", "content": "Write two short paragraphs about the color red."}]
LONG = ("The river town wakes early. Bakers light their ovens, fishermen check their nets, and the old bridge "
        "creaks as the first carts cross it. ") * 80 + "Summarize this text in one sentence."


def turn(daemon, rid, messages, limit, loop, **options):
    request = greedy(messages[-1]["content"], limit, messages=messages, thinking_enabled=False, **options)
    row = daemon.generate(rid, request)
    assert row["type"] == "done" and (loop is None or row["done"]["loop"] == loop), row["done"]
    return row


def conversation(daemon):
    """A's turn, a warm follow-up that reuses it, and A's turn again (its resident record)."""
    answer = turn(daemon, "a1", FIRST, 64, "engine")
    followup = FIRST + [{"role": "assistant", "content": answer["text"]},
                        {"role": "user", "content": "Now name a second one and say why it is primary."}]
    warm = turn(daemon, "warm", followup, 48, "engine")
    assert warm["done"]["cached_tokens"] > 0, warm["done"]
    return followup, warm["done"]["cached_tokens"]


def check_ar(daemon, model):
    daemon.load(model, {"max_seq": MAX_SEQ, "continuous_batch_size": 1, "speculation": "off"})
    followup, warm = conversation(daemon)
    turn(daemon, "again", FIRST, 64, "engine")
    turn(daemon, "b", [{"role": "user", "content": "Write a limerick about a cat who repairs bicycles in Paris."}],
         96, "legacy", logprobs=True, top_logprobs=1)
    resumed = turn(daemon, "a2", followup, 48, "engine")
    assert resumed["done"]["cached_tokens"] == 0, resumed["done"]
    print(f"MiniMax AR follow-up: warm cached {warm}, after legacy logprobs cached 0")


def check_ngram(daemon, model):
    daemon.load(model, {"max_seq": MAX_SEQ, "continuous_batch_size": 1, **NGRAM_LOAD})
    followup, warm = conversation(daemon)
    long = [{"role": "user", "content": LONG}]
    probe = turn(daemon, "b-probe", long, 1, None)["done"]
    budget = MAX_SEQ - probe["cached_tokens"] - probe["prefill_tokens"]
    turn(daemon, "again", FIRST, 64, "engine")
    # prompt + budget fits the context, prompt + budget + one draft block does not.
    turn(daemon, "b", long, budget, "legacy")
    resumed = turn(daemon, "a2", followup, 48, "engine")
    assert resumed["done"]["cached_tokens"] == 0, resumed["done"]
    print(f"MiniMax n-gram follow-up: warm cached {warm}, after legacy spec_to_ar cached 0")


if __name__ == "__main__":
    rc = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, env, check in (("ar", {}, check_ar), ("ngram", NGRAM_ENV, check_ngram)):
            d = Daemon(sys.argv[1], arm_env({"env": env}, "engine"), f"{tmp}/{name}", 900)
            try:
                check(d, sys.argv[2])
            finally:
                rc |= d.close()
    sys.exit(1 if rc else 0)
