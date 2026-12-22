#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run under the halo GPU lock: test_lfm2_ngram_trim_reuse.py DAEMON [MODEL.mq4]

Verifies mid-window lane rollback (`MeshLanes::trim_window`) on LFM2.5 n-gram
lanes in both execution modes:
1. Shared verify lanes (`HIPFIRE_QWEN4_LANE_ROW_EXACT=off`, k=2 concurrent turn 1):
   exercises `commit_verify_lanes` second rollback.
2. Singleton verify lanes (`HIPFIRE_QWEN4_LANE_ROW_EXACT=greedy`, k=2 concurrent
   turn 1): exercises `trim_singleton_window_lane` pre-window snapshot restore
   plus `decode_device` prefix replay.

Prompt history includes prior assistant turns ending with the target phrase
followed by `<|im_end|>\n` (with distinct prefixes so `asst_turn_cache` keys do
not collide with turn 1's output). Turn 1's n-gram drafter proposes past
`<|im_end|>` and stops on `Verdict::Eos` strictly inside an accepted window
(`len(t1_ids) < 1 + cycles + round(tau * cycles)`). Turn 2 then runs a
follow-up on the same daemon and asserts:
- `cached_tokens == turn1_prompt + len(turn1_ids)` (exact trimmed lane record
  reuse), and
- turn-2 token ids match a cold single-request daemon bit-for-bit.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_loop_ab import Daemon, arm_env, batch_req, greedy

PHRASE = "alpha beta gamma delta epsilon zeta eta"
FOLLOWUP_Q = "Now list the three Greek letters that follow delta in one short sentence."


def visible_text(row):
    toks = "".join(val for kind, val in row["events"] if kind == "t")
    return toks if toks else row["text"]


def make_env(exact_mode):
    return arm_env(
        {
            "env": {
                "HIPFIRE_SPECULATION": "ngram",
                "HIPFIRE_NGRAM_DRAFT": "1",
                "HIPFIRE_NGRAM_DRAFT_K": "12",
                "HIPFIRE_NGRAM_MIN_COUNT": "2",
                "HIPFIRE_SERVE_VMM_BATCH": "1",
                "HIPFIRE_SERVE_BATCH_SPEC": "1",
                "HIPFIRE_QWEN4_LANE_ROW_EXACT": exact_mode,
            }
        },
        "engine",
    )


def load_params():
    return {
        "max_seq": 4096,
        "continuous_batch_size": 4,
        "serve_vmm_batch": {
            "spec": True,
            "nonexact": False,
            "sampled": True,
            "max_batch_tokens": 4096,
            "prefill_min_tokens": 1,
        },
        "ngram_draft": True,
        "ngram_k": 12,
        "ngram_min_count": 2,
        "dflash_mode": "off",
        "mtp_mode": "off",
        "dspark_mode": "off",
    }


def cold_followup(daemon_bin, model_path, messages, tmp, tag):
    d = Daemon(daemon_bin, make_env("greedy"), f"{tmp}/cold-{tag}", 600)
    try:
        d.load(model_path, load_params())
        res = d.generate(f"cold-{tag}", batch_req(messages, 32))
        assert res["done"]["loop"] == "engine", res["done"]
        return res
    finally:
        assert d.close() == 0


def check_mode(daemon_bin, model_path, exact_mode, tmp):
    warm_results = []
    d = Daemon(daemon_bin, make_env(exact_mode), f"{tmp}/eos-{exact_mode}", 600)
    try:
        ack = d.load(model_path, load_params())
        assert ack["engine"]["loop"] == "engine", ack["engine"]
        expect_exact = exact_mode == "greedy"
        assert bool(ack.get("continuous_batch_exact_greedy")) is expect_exact, (
            f"{exact_mode}: expected continuous_batch_exact_greedy={expect_exact}, got ack={ack}"
        )

        msgs_a = [
            {"role": "user", "content": f"Prefix with A: {PHRASE}"},
            {"role": "assistant", "content": f"A: {PHRASE}"},
            {"role": "user", "content": f"Prefix with B: {PHRASE}"},
            {"role": "assistant", "content": f"B: {PHRASE}"},
            {
                "role": "user",
                "content": f"Now repeat only the words from alpha to eta with no prefix: {PHRASE}",
            },
        ]
        msgs_b = [
            {"role": "user", "content": f"Prefix with C: {PHRASE}"},
            {"role": "assistant", "content": f"C: {PHRASE}"},
            {"role": "user", "content": f"Prefix with D: {PHRASE}"},
            {"role": "assistant", "content": f"D: {PHRASE}"},
            {
                "role": "user",
                "content": f"Now repeat only the words from alpha to eta with no prefix: {PHRASE}",
            },
        ]
        req_a = batch_req(msgs_a, 64)
        req_b = batch_req(msgs_b, 64)
        batch_t1 = d.generate_many([("eos-a", req_a, None), ("eos-b", req_b, None)])

        for rid, base_msgs in (("eos-a", msgs_a), ("eos-b", msgs_b)):
            t1 = batch_t1[rid]
            done1 = t1["done"]
            cycles = done1.get("cycles") or 0
            tau = float(done1.get("tau") or 0.0)
            est_committed = 1 + cycles + round(tau * cycles)
            t1_prompt = (done1.get("prefill_tokens") or 0) + (done1.get("cached_tokens") or 0)
            t1_ids = t1["ids"]
            cb_route = done1.get("continuous_batch") or {}
            max_active = cb_route.get("max_active_lanes") or 0
            assert done1.get("loop") == "engine", done1
            assert done1.get("finish_reason") == "stop", done1
            assert max_active >= 2, (
                f"{exact_mode} {rid}: expected concurrent lane execution (max_active_lanes>=2), got {done1}"
            )
            # Uncommitted EOS accounts for 1 unemitted token; est_committed >= len(t1_ids) + 2
            # proves at least one token AFTER EOS was committed in the final window, so
            # window_epoch stopped at i + 1 < committed.len() and called MeshLanes::trim_window.
            assert cycles >= 1 and tau > 0.0 and est_committed >= len(t1_ids) + 2, (
                f"{exact_mode} {rid}: expected mid-window EOS trim (est >= emitted + 2) "
                f"(emitted={len(t1_ids)}, cycles={cycles}, tau={tau}, est={est_committed}, text={t1['text']!r})"
            )

            vis1 = visible_text(t1)
            followup_msgs = base_msgs + [
                {"role": "assistant", "content": vis1},
                {"role": "user", "content": FOLLOWUP_Q},
            ]
            t2 = d.generate(f"t2-{rid}", batch_req(followup_msgs, 32))
            warm_results.append(
                (rid, t1_prompt, t1_ids, cycles, tau, est_committed, max_active, followup_msgs, t2)
            )
    finally:
        assert d.close() == 0

    for (
        rid,
        t1_prompt,
        t1_ids,
        cycles,
        tau,
        est_committed,
        max_active,
        followup_msgs,
        t2,
    ) in warm_results:
        done2 = t2["done"]
        expected_cached = t1_prompt + len(t1_ids)
        cold = cold_followup(daemon_bin, model_path, followup_msgs, tmp, f"{exact_mode}-{rid}")
        row = {
            "mode": exact_mode,
            "req": rid,
            "t1_max_active_lanes": max_active,
            "t1_prompt": t1_prompt,
            "t1_emitted": len(t1_ids),
            "t1_cycles": cycles,
            "t1_tau": tau,
            "t1_est_committed": est_committed,
            "t2_cached": done2.get("cached_tokens"),
            "t2_expected_cached": expected_cached,
            "t2_prefill": done2.get("prefill_tokens"),
            "t2_ids_match_cold": t2["ids"] == cold["ids"],
            "t2_len": len(t2["ids"]),
        }
        print(json.dumps(row), flush=True)
        assert done2.get("loop") == "engine", done2
        assert done2.get("cached_tokens") == expected_cached, (
            f"{exact_mode} {rid}: expected cached_tokens={expected_cached}, got {done2}"
        )
        assert t2["ids"] == cold["ids"], (
            f"{exact_mode} {rid}: warm turn-2 ids != cold ids:\n"
            f"  warm={t2['ids']}\n  cold={cold['ids']}"
        )


def main():
    daemon_bin = sys.argv[1]
    model_path = (
        sys.argv[2]
        if len(sys.argv) > 2
        else str(Path.home() / ".hipfire" / "models" / "lfm2.5-1.2b.mq4")
    )
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("off", "greedy"):
            check_mode(daemon_bin, model_path, mode, tmp)
    print("PASS test_lfm2_ngram_trim_reuse (shared + singleton mid-window EOS trim)")


if __name__ == "__main__":
    main()
