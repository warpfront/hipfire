#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run under the halo GPU lock: test_lfm2_legacy_reuse.py DAEMON MODEL.mq4

A legacy LFM2 turn between two engine turns must not leave the engine a stale
live state record. Two legacy paths:
1. The AR route declines a `logprobs` request (`no_admission`), and
2. The n-gram route falls back to AR when prompt + max_tokens + one draft block
   exceed the context (`spec_to_ar`).

After each legacy fall-through, the follow-up engine turn must not reuse dirty
live KV/conv state (its tokens must match the clean warm follow-up bit-for-bit,
whether rebuilt cold or restored from an immutable pre-legacy snapshot).
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_loop_ab import Daemon, arm_env, greedy

MAX_SEQ = 4096
NGRAM_ENV = {
    "HIPFIRE_SPECULATION": "ngram",
    "HIPFIRE_NGRAM_DRAFT": "1",
    "HIPFIRE_NGRAM_DRAFT_K": "12",
    "HIPFIRE_NGRAM_MIN_COUNT": "2",
}
NGRAM_LOAD = {"ngram_draft": True, "ngram_k": 12, "ngram_min_count": 2}
FIRST = [{"role": "user", "content": "State the capital of France in one short sentence."}]
LONG = (
    "The river town wakes early. Bakers light their ovens, fishermen check their nets, "
    "and the old bridge creaks as the first carts cross it. "
) * 80 + "Summarize this text in one sentence."


def visible_text(row):
    toks = "".join(val for kind, val in row["events"] if kind == "token")
    return toks if toks else row["text"]


def turn(daemon, rid, messages, limit, loop, **options):
    request = greedy(
        messages[-1]["content"],
        limit,
        messages=messages,
        thinking_enabled=False,
        **options,
    )
    row = daemon.generate(rid, request)
    assert row["type"] == "done" and (loop is None or row["done"]["loop"] == loop), row["done"]
    return row


def conversation(daemon):
    """Run turn 1, then a warm follow-up (proving live/snapshot reuse), then turn 1 again."""
    answer = turn(daemon, "a1", FIRST, 128, "engine")
    followup = FIRST + [
        {"role": "assistant", "content": visible_text(answer)},
        {"role": "user", "content": "Now name a river that runs through it."},
    ]
    warm = turn(daemon, "warm", followup, 48, "engine")
    assert warm["done"]["cached_tokens"] > 0, warm["done"]
    return followup, warm


def check_ar(daemon, model):
    daemon.load(model, {"max_seq": MAX_SEQ, "continuous_batch_size": 1, "speculation": "off"})
    followup, warm = conversation(daemon)
    turn(daemon, "again", FIRST, 128, "engine")
    turn(
        daemon,
        "b",
        [{"role": "user", "content": "Write a limerick about a cat who repairs bicycles in Paris."}],
        96,
        "legacy",
        logprobs=True,
        top_logprobs=1,
    )
    resumed = turn(daemon, "a2", followup, 48, "engine")
    assert resumed["ids"] == warm["ids"], (resumed["ids"], warm["ids"])
    assert resumed["text"] == warm["text"], (resumed["text"], warm["text"])
    print(
        f"LFM2 AR follow-up: warm cached={warm['done']['cached_tokens']}, "
        f"after legacy logprobs cached={resumed['done']['cached_tokens']}, ids=EXACT"
    )


def check_ngram(daemon, model):
    daemon.load(model, {"max_seq": MAX_SEQ, "continuous_batch_size": 1, **NGRAM_LOAD})
    followup, warm = conversation(daemon)
    long_msg = [{"role": "user", "content": LONG}]
    probe = turn(daemon, "b-probe", long_msg, 1, None)["done"]
    budget = MAX_SEQ - probe["cached_tokens"] - probe["prefill_tokens"]
    turn(daemon, "again", FIRST, 128, "engine")
    # prompt + budget fits the context, prompt + budget + one draft block does not.
    turn(daemon, "b", long_msg, budget, "legacy")
    resumed = turn(daemon, "a2", followup, 48, "engine")
    assert resumed["ids"] == warm["ids"], (resumed["ids"], warm["ids"])
    assert resumed["text"] == warm["text"], (resumed["text"], warm["text"])
    print(
        f"LFM2 n-gram follow-up: warm cached={warm['done']['cached_tokens']}, "
        f"after legacy spec_to_ar cached={resumed['done']['cached_tokens']}, ids=EXACT"
    )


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
