#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# hipfire — see LICENSE and NOTICE in the project root.
"""Live zero-token fallback and optional Glimmer fixed-lane reload checks."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_loop_ab as h

DECLINE_STEPS = ["spec_to_ar", "engine_to_legacy"]


def wire_since(d, offset):
    d.log.flush()
    with Path(d.log.name).open() as wire:
        wire.seek(offset)
        return [json.loads(line) for line in wire]


def reload_model(d, model, params):
    d.send({"type": "unload"})
    while (event := d.recv())["type"] not in ("unloaded", "error"):
        pass
    if event["type"] != "unloaded":
        raise RuntimeError(f"unload failed: {event}")
    return d.load(model, params)


def is_first_attempt(row):
    attempt = row.get("attempt_id")
    return type(attempt) is int and attempt == 1


def cancel_during_peer(d, peer, request):
    d.send({"type": "generate", "id": "other", "attempt_id": 1, **peer})
    pending = {"other"}
    tokens = 0
    while pending:
        row = d.recv()
        kind, rid = row["type"], row.get("id")
        if kind == "error":
            raise RuntimeError(f"Glimmer batch failed: {row}")
        if rid not in pending:
            continue
        if not is_first_attempt(row):
            raise RuntimeError(f"Glimmer batch returned the wrong attempt: {row}")
        if rid == "other" and kind in ("token", "reasoning"):
            tokens += 1
            if tokens == 2:
                key = {"id": "x", "attempt_id": 1}
                # Seed validation must fail if x reaches admission before the abort.
                burst = ({"type": "generate", **key, **request, "seed": -1},
                         {"type": "abort", **key})
                # Send both frames together so the inbox sees the abort at admission.
                d.p.stdin.write("".join(json.dumps(msg) + "\n" for msg in burst))
                d.p.stdin.flush()
                pending.add("x")
        elif kind == "commit_ready":
            d.send({"type": "commit", "id": rid, "attempt_id": 1})
        elif kind == "done":
            pending.remove(rid)


def check_glimmer_reload(d, model, *, cancel):
    """Reuse the Qwen4 fallback key on a Glimmer batch arrival after reload."""
    start = d.log.tell()
    d.generate("x", h.greedy("Say yes.", 4, repeat_penalty=1.1, thinking_enabled=False))
    seeds = [row for row in wire_since(d, start) if row["type"] == "done"]
    if (len(seeds) != 1 or seeds[0].get("id") != "x" or not is_first_attempt(seeds[0])
            or seeds[0].get("loop") != "legacy"
            or [step["kind"] for step in seeds[0].get("fallback", [])] != DECLINE_STEPS):
        return [f"Qwen4 seed (x, 1) did not take the required fallback: {seeds}"]

    ack = reload_model(d, model, {"max_seq": 512, "continuous_batch_size": 2})
    if ack.get("arch") != "muse_glimmer" or ack.get("continuous_batch_capable") is not True:
        return [f"load did not stage Glimmer fixed lanes: {ack}"]

    start = d.log.tell()
    peer = h.batch_req([{"role": "user", "content": h.COUNT}], 64)
    short = h.batch_req([{"role": "user", "content": "Name two planets."}], 4)
    if cancel:
        cancel_during_peer(d, peer, short)
    else:
        d.generate_many([("other", peer, None)], after={"other": (2, "x", short)})
    wire = wire_since(d, start)
    reused = [row for row in wire if row.get("id") == "x"]
    terminals = [row for row in reused if row["type"] in ("commit_ready", "done")]
    if cancel:
        if (not all(is_first_attempt(row) for row in reused)
                or [row["type"] for row in reused] != ["gen_start", "aborted", "done"]):
            return [f"Glimmer cancel did not return the expected (x, 1) events: {reused}"]
        done = terminals[0]
        count = done.get("completion_tokens")
        if (done.get("finish_reason") != "aborted" or type(count) is not int or count != 0
                or not any(row.get("id") == "other" and is_first_attempt(row)
                           and row["type"] in ("token", "reasoning")
                           for row in wire[wire.index(done) + 1:])):
            return [f"Glimmer reused key did not abort at zero during peer decode: {done}"]
    elif [row["type"] for row in terminals] != ["commit_ready", "done"]:
        return [f"Glimmer reused key did not produce both terminals: {terminals}"]

    failures = []
    for row in terminals:
        if not is_first_attempt(row) or row.get("loop") != "legacy":
            failures.append(f"Glimmer terminal has the wrong attempt or loop: {row}")
        if not cancel:
            batch = row.get("continuous_batch") or {}
            if row.get("tokens") != 4 or batch.get("executed") is not True or batch.get("max_active_lanes") != 2:
                failures.append(f"Glimmer reused key did not finish in a two-lane batch: {row}")
        if "fallback" in row:
            failures.append(f"Glimmer {row['type']} inherited fallback: {row['fallback']}")
    if not failures:
        print(f"Glimmer reload {'pre-admission cancel' if cancel else 'completion'} passed")
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--daemon", required=True)
    ap.add_argument("--route", required=True, help="Qwen4 MTP route JSON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--glimmer", help="Muse Glimmer model for the fixed-lane reload check")
    args = ap.parse_args()

    route = json.loads(Path(args.route).read_text())
    route.setdefault("name", Path(args.route).stem)
    route["model"] = os.path.expanduser(route["model"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = h.Daemon(args.daemon, h.arm_env(route, "engine"), str(out / route["name"]), 600)
    failures = []
    try:
        ack = d.load(route["model"], route.get("load", {}))
        eng = ack.get("engine") or {}
        ar, verify = eng.get("ar") or {}, eng.get("verify") or {}
        if ar.get("engine") is not False or verify.get("engine") is not True or verify.get("drafter") != "mtp":
            failures.append("load ack is not verify-only Qwen4 MTP: " + json.dumps(eng, sort_keys=True))
        else:
            row = d.generate("zero", h.greedy(h.LONG, 32, repeat_penalty=1.1, thinking_enabled=False), "start")
            done = row["done"]
            print(json.dumps(done, indent=1))
            if row["type"] != "done":
                failures.append(f"request ended as {row['type']!r}, not done")
            if done.get("loop") != "legacy":
                failures.append(f"loop is {done.get('loop')!r}, not 'legacy'")
            if done.get("finish_reason") != "aborted":
                failures.append(f"finish_reason is {done.get('finish_reason')!r}, not 'aborted'")
            if type(done.get("completion_tokens")) is not int or done["completion_tokens"] != 0:
                failures.append(f"completion_tokens is not integer zero: {done.get('completion_tokens')!r}")
            if row["events"] or row["ids"]:
                failures.append("request emitted token, reasoning, or committed events before done")
            fallback = done.get("fallback")
            if not isinstance(fallback, list):
                failures.append("fallback is not a list")
            else:
                kinds = [step.get("kind") if isinstance(step, dict) else None for step in fallback]
                if kinds != DECLINE_STEPS:
                    failures.append(f"fallback kinds are {kinds!r}, expected {DECLINE_STEPS!r}")
                if any(not isinstance(step, dict) or not isinstance(step.get("reason"), str)
                       or not step["reason"].strip() for step in fallback):
                    failures.append("fallback step has an empty or missing reason")
        if args.glimmer and not failures:
            model = os.path.expanduser(args.glimmer)
            failures.extend(check_glimmer_reload(d, model, cancel=False))
            reload_model(d, route["model"], route.get("load", {}))
            failures.extend(check_glimmer_reload(d, model, cancel=True))
    finally:
        daemon_rc = d.close()

    if daemon_rc != 0:
        failures.append(f"daemon exited with rc={daemon_rc}")
    if failures:
        print("FAIL: " + "; ".join(failures), file=sys.stderr)
        return 1
    print("fallback regression passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
