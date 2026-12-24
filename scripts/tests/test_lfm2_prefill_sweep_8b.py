#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run under the halo GPU lock: test_lfm2_prefill_sweep_8b.py DAEMON [MODEL.mq4] [OUT.json]

Greedy 17..=64-row prefill numerics sweep for LFM2.5-8B-A1B (HIPF-1281).

Compares across 12 prompts (8 cold prompts of 17..=64 tokens and 4 multi-turn
suffixes of 17..=64 tokens):
1. AR engine vs AR legacy (1-token decode_device on both).
2. n-gram engine vs n-gram legacy (batched Path 2 prefill_resident_moe on both).
3. n-gram (Path 2 batched prefill) vs AR (1-token FP32 decode_device): prints
   prefill_tokens, cached_tokens, first divergence index, and match counts.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_loop_ab import Daemon, arm_env, greedy

COLD_PROMPTS = [
    ("cold-17", "List three prime numbers greater than ten."),
    ("cold-24", "Explain in two short sentences why ice floats on liquid water."),
    ("cold-32", "Write a concise Python function to reverse a linked list iteratively and state its time complexity."),
    ("cold-40", "Compare TCP and UDP across ordering guarantees, connection setup, congestion control, and typical real-time workloads in four brief bullet points."),
    ("cold-48", "Explain how a hash table resolves collisions with open addressing versus separate chaining, including cache locality and load-factor tradeoffs, in one tight paragraph."),
    ("cold-56", "Write a short Rust function that performs binary search on a sorted slice of integers, returns Option<usize>, avoids midpoint overflow, and briefly explain why the loop invariant holds."),
    ("cold-63", "Summarize the differences between B-trees and LSM-trees for write-heavy versus read-heavy storage engines, covering write amplification, space amplification, compaction, and point-lookup latency in one concise technical paragraph."),
    ("cold-64", "Describe how virtual memory page tables, TLBs, and copy-on-write fork interact on modern 64-bit Linux systems, noting what triggers a minor page fault versus a major page fault and why huge pages reduce miss rates and improve overall memory throughput."),
]

FOLLOWUP_BASE = "State the capital of France in one short sentence."
SUFFIXES = [
    ("suf-17", "Now name the river flowing through that city."),
    ("suf-32", "Now compute the net force needed to accelerate a 12 kg sled at 3.5 meters per second squared, ignoring friction, and state the unit."),
    ("suf-48", "Now contrast inertial frames with rotating frames, naming centrifugal and Coriolis pseudo-forces and giving one clear Earth-scale example of the Coriolis effect in two short sentences."),
    ("suf-64", "Now explain how conservation of linear momentum follows from Newton's third law for an isolated two-body collision, distinguish elastic from inelastic collisions by kinetic energy conservation, and write the one-dimensional velocity formula after a perfectly inelastic collision."),
]


def run_arm(daemon_bin, model_path, name, loop_flag, ngram, tmp):
    env = arm_env(
        {
            "env": {
                "HIPFIRE_SPECULATION": "ngram" if ngram else "off",
                "HIPFIRE_NGRAM_DRAFT": "1" if ngram else "0",
                "HIPFIRE_SERVE_VMM_BATCH": "0",
            }
        },
        loop_flag,
    )
    d = Daemon(daemon_bin, env, f"{tmp}/{name}", 600)
    out = {}
    try:
        d.load(
            model_path,
            {
                "max_seq": 4096,
                "continuous_batch_size": 1,
                "ngram_draft": ngram,
                "ngram_k": 12,
                "ngram_min_count": 2,
                "dflash_mode": "off",
                "mtp_mode": "off",
                "dspark_mode": "off",
            },
        )
        for key, text in COLD_PROMPTS:
            msgs = [{"role": "user", "content": text}]
            r = d.generate(key, greedy(text, 64, messages=msgs, thinking_enabled=False))
            out[key] = {
                "prefill_tokens": r["done"].get("prefill_tokens"),
                "cached_tokens": r["done"].get("cached_tokens"),
                "ids": r["ids"],
                "text": r["text"],
                "loop": r["done"].get("loop"),
            }
        for key, suf in SUFFIXES:
            base_msgs = [{"role": "user", "content": FOLLOWUP_BASE}]
            b = d.generate(
                f"{key}-base",
                greedy(FOLLOWUP_BASE, 128, messages=base_msgs, thinking_enabled=False),
            )
            vis = "".join(v for k, v in b["events"] if k == "t") or b["text"]
            msgs = base_msgs + [
                {"role": "assistant", "content": vis},
                {"role": "user", "content": suf},
            ]
            r = d.generate(key, greedy(suf, 64, messages=msgs, thinking_enabled=False))
            out[key] = {
                "prefill_tokens": r["done"].get("prefill_tokens"),
                "cached_tokens": r["done"].get("cached_tokens"),
                "ids": r["ids"],
                "text": r["text"],
                "loop": r["done"].get("loop"),
            }
    finally:
        rc = d.close()
        assert rc == 0, f"{name} daemon close rc={rc}"
    return out


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    daemon_bin = sys.argv[1]
    model_path = (
        sys.argv[2]
        if len(sys.argv) > 2
        else str(Path.home() / ".hipfire" / "models" / "lfm2.5-8b-a1b.mq4")
    )
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    with tempfile.TemporaryDirectory() as tmp:
        ar_leg = run_arm(daemon_bin, model_path, "ar-legacy", "legacy", False, tmp)
        ar_eng = run_arm(daemon_bin, model_path, "ar-engine", "engine", False, tmp)
        ng_leg = run_arm(daemon_bin, model_path, "ng-legacy", "legacy", True, tmp)
        ng_eng = run_arm(daemon_bin, model_path, "ng-engine", "engine", True, tmp)

    rows = []
    for key in [k for k, _ in COLD_PROMPTS] + [k for k, _ in SUFFIXES]:
        row = {
            "case": key,
            "ar_prefill": ar_eng[key]["prefill_tokens"],
            "ar_cached": ar_eng[key]["cached_tokens"],
            "ng_eng_prefill": ng_eng[key]["prefill_tokens"],
            "ng_eng_cached": ng_eng[key]["cached_tokens"],
            "ng_leg_prefill": ng_leg[key]["prefill_tokens"],
            "ng_leg_cached": ng_leg[key]["cached_tokens"],
            "ar_eng_vs_leg_diff": first_diff(ar_leg[key]["ids"], ar_eng[key]["ids"]),
            "ng_eng_vs_leg_diff": first_diff(ng_leg[key]["ids"], ng_eng[key]["ids"]),
            "ng_eng_vs_ar_1tok_diff": first_diff(ar_eng[key]["ids"], ng_eng[key]["ids"]),
            "ng_leg_vs_ar_1tok_diff": first_diff(ar_leg[key]["ids"], ng_leg[key]["ids"]),
            "ar_len": len(ar_eng[key]["ids"]),
            "ng_len": len(ng_eng[key]["ids"]),
        }
        rows.append(row)
        print(json.dumps(row))

    if out_path is not None:
        out_path.write_text(json.dumps({"rows": rows}, indent=2))
    ar_exact = sum(1 for r in rows if r["ar_eng_vs_leg_diff"] is None)
    cold_rows = [r for r in rows if r["case"].startswith("cold-")]
    cold_ng_exact = sum(1 for r in cold_rows if r["ng_eng_vs_leg_diff"] is None)
    ng_eng_vs_ar_exact = sum(1 for r in rows if r["ng_eng_vs_ar_1tok_diff"] is None)
    ng_leg_vs_ar_exact = sum(1 for r in rows if r["ng_leg_vs_ar_1tok_diff"] is None)
    print(
        f"SUMMARY: ar_eng==ar_leg {ar_exact}/{len(rows)}, "
        f"cold ng_eng==ng_leg {cold_ng_exact}/{len(cold_rows)}, "
        f"ng_eng(path2)==ar(1tok) {ng_eng_vs_ar_exact}/{len(rows)}, "
        f"ng_leg(path2)==ar(1tok) {ng_leg_vs_ar_exact}/{len(rows)}"
    )
    assert ar_exact == len(rows) and cold_ng_exact == len(cold_rows), "engine vs legacy mismatch!"


if __name__ == "__main__":
    main()
