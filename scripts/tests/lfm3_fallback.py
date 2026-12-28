#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GPU regression: a legacy fallback must not leave resident KV for the next turn."""
import sys
import tempfile
from pathlib import Path

from engine_loop_ab import Daemon, arm_env, chat_start, greedy


def run(daemon, model, out, home, engine):
    env = arm_env({}, "engine")
    env["HIPFIRE_HOME"] = home
    if not engine:
        del env["HIPFIRE_ENGINE_LOOP"]
    loop = "engine" if engine else "legacy"
    d = Daemon(daemon, env, out / loop, 120)

    def generate(rid, req, fallback=False):
        row = d.generate(rid, req)
        done = row["done"]
        print(loop, rid, done, row["sha"], flush=True)
        assert row["type"] == "done" and done["finish_reason"] in ("stop", "length")
        assert done["loop"] == ("legacy" if fallback else loop)
        if fallback:
            assert done["fallback"][0]["kind"] == "no_admission"
        else:
            assert not done.get("fallback")
        assert len(row["ids"]) == done["tokens"] > 0
        assert all(type(v) is int and v >= 0 for pair in row["ids"] for v in pair)
        return row

    try:
        ack = d.load(model, {"max_seq": 4096})
        assert ack["cache_capable"] is engine and ack["engine"]["session_reuse"] is engine
        history = chat_start({"chat_system": True}, "A")

        def turn(rid, prompt):
            history.append({"role": "user", "content": prompt})
            return generate(rid, greedy(prompt, 64, messages=history, thinking_enabled=False))

        first = turn("a", "Name three primes.")
        assert first["done"]["prefill_tokens"] > 256
        history.append({"role": "assistant", "content": first["text"]})
        if engine:
            # Overwrite even the first complete stride, not just the tail of A.
            b = generate("b", greedy("List the colors. " * 150, 8, logprobs=True, top_logprobs=1), True)
            assert b["done"]["prefill_tokens"] >= first["done"]["prefill_tokens"]
        last = turn("extension", "Add them and explain the calculation.")
        cached = last["done"]["cached_tokens"]
        assert cached >= 256 if engine else cached == 0
        return [(r["ids"], r["text"], r["done"]["finish_reason"]) for r in (first, last)]
    finally:
        rc = d.close()
        assert rc == 0


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run this regression with assertions enabled.")
    daemon, model, directory = sys.argv[1:]
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as home:
        cold = run(daemon, model, out, home, False)
        restored = run(daemon, model, out, home, True)
        assert restored == cold, "A or its extension differs from the cold control"
