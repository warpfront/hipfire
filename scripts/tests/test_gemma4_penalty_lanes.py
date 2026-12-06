#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# hipfire — see LICENSE and NOTICE in the project root.
"""Halo C1/C4 regression for Gemma 4 lane row-exactness.

Run under the halo GPU lock, for example:
  flock ~/.halo-gpu.lock python3 scripts/tests/test_gemma4_penalty_lanes.py \
      --daemon target/release/daemon \
      --fixture ~/mesh-validation/HIPF-522/fixtures/gemma-4-26b-a4b-it.mq4 \
      --out ~/mesh-validation/HIPF-753/regression

Uses engine_loop_ab.Daemon and its existing JSONL generate/commit wire protocol.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_loop_ab as h

BATCH = 4
TIMEOUT = 180
LAUNCH_LIMIT = 100_000
LANE_WRITES = {"kv_cache_write_q8_0_independent", "kv_cache_write_q8_0_independent_masked"}


def make_request(text, max_tokens, *, temperature=0.0, seed=None, repeat_penalty=None):
    messages = [{"role": "user", "content": text}]
    req = {
        "prompt": text,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "thinking_enabled": False,
        "serve_continuous_batch": True,
    }
    if seed is not None:
        req.update(seed=seed, top_p=0.95)
    if repeat_penalty is not None:
        req["repeat_penalty"] = repeat_penalty
    return req


def penalty_requests():
    prompt_file = Path(__file__).resolve().parents[2] / "crates/hipfire-cli/src/bench_concurrency_prompts.json"
    measure = json.loads(prompt_file.read_text())["measure"][:16]
    if len(measure) != 16:
        raise ValueError(f"expected 16 measure prompts, found {len(measure)}")
    return [(f"P{i}", make_request(text, 128, repeat_penalty=1.10)) for i, text in enumerate(measure)]


def sparse_requests():
    # The short greedy rows take slots 0/1; the seeded sampled tail stays in 2/3.
    return [
        ("G0", make_request("Run 0. List the integers starting at 7.", 8)),
        ("G1", make_request("Run 0. Write a detailed argument for portable software.", 8)),
        ("S0", make_request("Run 0. Write a poem about Iceland.", 72, temperature=0.8, seed=2)),
        ("T0", make_request("Run 0. Tell a story about a castle.", 80, temperature=0.8, seed=3)),
    ]


def run_group(d, group, results, order):
    pending = {rid for rid, _ in group}
    if not 2 <= len(group) <= BATCH or len(pending) != len(group):
        raise ValueError(f"Concurrent groups must contain 2 to {BATCH} unique requests")
    for rid, req in group:
        results[rid] = {"type": None, "ids": [], "text": "", "done": {}, "max_tokens": req["max_tokens"]}
        d.send({"type": "generate", "id": rid, "attempt_id": 1, **req})
        order.append(("send", rid))
    while pending:
        event = d.recv()
        rid, typ = event.get("id"), event.get("type")
        if rid not in pending:
            continue
        row = results[rid]
        if typ in ("token", "reasoning"):
            row["text"] += event.get("text", "")
        elif typ == "committed":
            row["ids"].append([event.get("tok_id"), event.get("pos")])
            order.append(("committed", rid))
        elif typ == "commit_ready":
            d.send({"type": "commit", "id": rid, "attempt_id": 1})
        elif typ in ("done", "error"):
            row["type"] = typ
            row["done"] = {k: v for k, v in event.items() if k not in ("type", "id", "attempt_id")}
            pending.remove(rid)
            order.append((typ, rid))


def run_case(args, label, mode, requests, concurrent, *, row_budget=4096, trace=False):
    flags = {"HIPFIRE_QWEN4_LANE_ROW_EXACT": mode}
    if trace:
        flags["HIPFIRE_LAUNCH_DUMP"] = str(LAUNCH_LIMIT)
    env = h.arm_env({"env": flags}, "engine")
    d = h.Daemon(str(args.daemon), env, str(args.out / label), args.timeout)
    results, order = {}, []
    try:
        ack = d.load(str(args.fixture), {
            "max_seq": 4096,
            "continuous_batch_size": BATCH,
            "serve_vmm_batch": {"sampled": True, "max_batch_tokens": row_budget},
        })
        if concurrent:
            for i in range(0, len(requests), BATCH):
                run_group(d, requests[i:i + BATCH], results, order)
        else:
            for rid, req in requests:
                results[rid] = d.generate(rid, req)
    finally:
        rc = d.close()
    if rc != 0:
        raise RuntimeError(f"{label}: daemon exited with status {rc}")
    return ack, results, order


def first_difference(expected, actual):
    for i, (left, right) in enumerate(zip(expected, actual)):
        if left != right:
            return i, left, right
    if len(expected) != len(actual):
        return min(len(expected), len(actual)), expected[len(actual):], actual[len(expected):]
    return None


def completion_view(result):
    done = h.done_view(result["done"])
    # Scheduling metadata is expected to differ between C1 and C4; compare the
    # completion envelope's consumer-visible fields, not its lane receipt.
    done.pop("continuous_batch", None)
    return result["type"], done


def compare_results(label, requests, c1, c4, failures):
    for rid, _ in requests:
        expected, actual = c1[rid], c4[rid]
        if expected["type"] != "done" or actual["type"] != "done":
            failures.append(f"{label} {rid}: terminal types C1={expected['type']} C4={actual['type']}")
            continue
        if not expected["ids"] or not actual["ids"]:
            failures.append(f"{label} {rid}: missing committed token ids")
            continue
        diff = first_difference(expected["ids"], actual["ids"])
        if diff is not None:
            i, left, right = diff
            failures.append(f"{label} {rid}: (id,pos) differs at {i}: C1={left!r} C4={right!r} "
                            f"(lengths {len(expected['ids'])}/{len(actual['ids'])})")
        if expected["text"] != actual["text"]:
            failures.append(f"{label} {rid}: decoded completion text differs")
        if completion_view(expected) != completion_view(actual):
            failures.append(f"{label} {rid}: completion envelope differs")


def check_c4_overlap(label, requests, results, order, failures):
    ids = {rid for rid, _ in requests}
    first_done = next((i for i, (typ, rid) in enumerate(order) if rid in ids and typ in ("done", "error")), None)
    if first_done is None:
        failures.append(f"{label}: no terminal event")
        return
    before_done = Counter(rid for typ, rid in order[:first_done] if typ == "committed")
    for rid in ids:
        if results[rid]["type"] != "done":
            failures.append(f"{label}: {rid} did not complete successfully")
        if before_done[rid] < 2:
            failures.append(f"{label}: {rid} did not commit two tokens before the first request finished")
        receipt = results[rid]["done"].get("continuous_batch") or {}
        if receipt.get("executed") is not True:
            failures.append(f"{label}: {rid} has no executed continuous-batch receipt")


def check_sparse_pair(requests, results, order, failures):
    ids = {rid for rid, _ in requests}
    lanes = {
        rid: (results[rid]["done"].get("continuous_batch") or {}).get("lane")
        for rid in ids
    }
    if [lanes.get(rid) for rid in ("G0", "G1", "S0", "T0")] != [0, 1, 2, 3]:
        failures.append(f"sparse pair did not retain physical lane order 0/1/2/3: {lanes}")
    first_sample_done = next((i for i, (typ, rid) in enumerate(order)
                              if rid in ("S0", "T0") and typ in ("done", "error")), None)
    short_done = [next((i for i, (typ, got) in enumerate(order)
                        if got == rid and typ in ("done", "error")), None) for rid in ("G0", "G1")]
    if first_sample_done is None or any(i is None or i >= first_sample_done for i in short_done):
        failures.append("the short lane-0/1 requests did not finish before the sampled lane-2/3 tail")
        return
    tail = Counter(rid for typ, rid in order[max(short_done) + 1:first_sample_done]
                   if typ == "committed")
    for rid in ("S0", "T0"):
        if tail[rid] < 2:
            failures.append(f"sparse pair {rid} did not commit twice after slots 0/1 finished")
        receipt = results[rid]["done"].get("continuous_batch") or {}
        if receipt.get("executed") is not True:
            failures.append(f"sparse pair {rid} has no executed continuous-batch receipt")


def check_ack(label, ack, expected):
    for key, want in (("continuous_batch_exact", expected),
                      ("continuous_batch_nonexact", not expected)):
        if ack.get(key) is not want:
            raise AssertionError(f"{label}: {key} must be {want}, got {ack.get(key)!r}")


def check_dispatch(args, requests):
    short = [(rid, {**req, "max_tokens": 4 if i < 2 else 12})
             for i, (rid, req) in enumerate(requests)]
    for budget in (1, 2):
        label = f"budget-{budget}"
        ack, _, _ = run_case(args, label, "off", [], concurrent=False, row_budget=budget)
        if ack.get("continuous_batch_row_budget") != budget:
            raise AssertionError(f"{label}: wrong row budget in load receipt: {ack}")
        check_ack(label, ack, budget == 1)

    for permutation, expected_slots in (
        ((2, 3), (0, 1)),
        ((2, 0, 3, 1), (0, 2)),
        ((0, 1, 2, 3), (2, 3)),
    ):
        label = f"dispatch-{expected_slots[0]}-{expected_slots[1]}"
        group = [short[i] for i in permutation]
        _, results, order = run_case(args, label, "greedy", group, concurrent=True, trace=True)
        failures = []
        check_c4_overlap(label, group, results, order, failures)
        if failures:
            raise AssertionError("\n".join(failures))
        slots = tuple(results[rid]["done"]["continuous_batch"]["lane"] for rid in ("S0", "T0"))
        if slots != expected_slots:
            raise AssertionError(f"{label}: expected slots {expected_slots}, got {slots}")
        # Only the mixed forward scatters per-lane KV on this Gemma route.
        launches = writes = 0
        with (args.out / f"{label}.stderr").open() as log:
            for line in log:
                if line.startswith("[launch-dump] "):
                    launches += 1
                    writes += line.split(maxsplit=3)[2] in LANE_WRITES
        if not 0 < launches < LAUNCH_LIMIT:
            raise AssertionError(f"{label}: missing or truncated launch dump ({launches} launches)")
        if (writes > 0) != (slots == (0, 1)):
            raise AssertionError(f"{label}: unexpected mixed KV write count {writes}")
        print(f"{label}: {writes} mixed KV writes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon", required=True, type=Path, help="built hipfire daemon binary")
    parser.add_argument("--fixture", required=True, type=Path, help="Gemma 4 26B-A4B MQ4 fixture")
    parser.add_argument("--out", required=True, type=Path, help="directory for daemon JSONL and stderr logs")
    parser.add_argument("--timeout", type=int, default=TIMEOUT, help="per-event receive timeout in seconds")
    args = parser.parse_args()
    args.daemon = args.daemon.expanduser()
    args.fixture = args.fixture.expanduser()
    args.out = args.out.expanduser()
    args.out.mkdir(parents=True, exist_ok=True)

    penalty = penalty_requests()
    sparse = sparse_requests()
    c1_ack, c1, _ = run_case(args, "c1-seeded", "seeded", penalty + sparse, concurrent=False)
    off_ack, off, off_order = run_case(args, "c4-off", "off", penalty, concurrent=True)
    greedy_ack, greedy, greedy_order = run_case(args, "c4-greedy", "greedy", penalty + sparse, concurrent=True)

    failures = []
    # `off` permits mixed-row drift; it is checked for C4 execution, not parity.
    # P6 and P14 are the greedy exactness counterexamples from HIPF-753.
    compare_results("greedy", penalty + sparse, c1, greedy, failures)
    for i in range(0, len(penalty), BATCH):
        group = penalty[i:i + BATCH]
        check_c4_overlap(f"off P{i}-P{i + BATCH - 1}", group, off, off_order, failures)
        check_c4_overlap(f"greedy P{i}-P{i + BATCH - 1}", group, greedy, greedy_order, failures)
    check_sparse_pair(sparse, greedy, greedy_order, failures)
    if failures:
        raise AssertionError("C1/C4 greedy parity or overlap failed:\n  " + "\n  ".join(failures))

    # The completion parity gate runs first so a drift report remains the primary failure.
    check_ack("C1 seeded + sampled lanes", c1_ack, True)
    check_ack("C4 off + sampled lanes", off_ack, False)
    check_ack("C4 greedy + sampled lanes", greedy_ack, False)
    check_dispatch(args, sparse)
    print("PASS: Gemma 4 C1/C4 parity, exact acks, and dense/sparse pair dispatch")


if __name__ == "__main__":
    main()
