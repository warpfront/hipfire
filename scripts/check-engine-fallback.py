#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# hipfire — see LICENSE and NOTICE in the project root.
"""Live zero-token fallback and optional Glimmer fixed-lane reload checks."""

import argparse
import json
import os
import sys
from pathlib import Path

import engine_loop_ab as h

DECLINE_STEPS = ["spec_to_ar", "engine_to_legacy"]


def check_glimmer_reload(d, model):
    """Seed the slot on Qwen4, then reuse (x, 1) as a Glimmer batch arrival."""
    first = d.generate("x", h.greedy("Say yes.", 4, repeat_penalty=1.1, thinking_enabled=False))
    if (first["type"] != "done" or first["done"].get("loop") != "legacy"
            or [step["kind"] for step in first["done"].get("fallback", [])] != DECLINE_STEPS):
        return [f"Qwen4 request did not take the required fallback: {first['done']}"]

    d.send({"type": "unload"})
    while (event := d.recv())["type"] not in ("unloaded", "error"):
        pass
    if event["type"] != "unloaded":
        return [f"Qwen4 unload failed: {event}"]
    ack = d.load(model, {"max_seq": 512, "continuous_batch_size": 2})
    if ack.get("arch") != "muse_glimmer" or ack.get("continuous_batch_capable") is not True:
        return [f"load did not stage Glimmer fixed lanes: {ack}"]

    other = h.batch_req([{"role": "user", "content": h.COUNT}], 64)
    short = h.batch_req([{"role": "user", "content": "Name two planets."}], 4)
    d.generate_many([("other", other, None)], after={"other": (2, "x", short)})

    terminals = []
    d.log.flush()
    for line in Path(d.log.name).read_text().splitlines():
        row = json.loads(line)
        if row["type"] == "loaded":
            terminals.clear()
        elif row.get("id") == "x" and row["type"] in ("commit_ready", "done"):
            terminals.append(row)
    if [row["type"] for row in terminals] != ["commit_ready", "done"]:
        return [f"Glimmer reused key did not produce both terminals: {terminals}"]
    failures = []
    for row in terminals:
        batch = row.get("continuous_batch") or {}
        if (row.get("attempt_id") != 1 or row.get("loop") != "legacy"
                or row.get("tokens") != 4 or batch.get("executed") is not True
                or batch.get("max_active_lanes") != 2):
            failures.append(f"Glimmer reused key did not finish in a two-lane batch: {row}")
        if "fallback" in row:
            failures.append(f"Glimmer {row['type']} inherited fallback: {row['fallback']}")
    if not failures:
        print("Glimmer reload regression passed")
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
            failures.extend(check_glimmer_reload(d, os.path.expanduser(args.glimmer)))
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
