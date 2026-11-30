#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# hipfire — see LICENSE and NOTICE in the project root.
"""Live zero-token Qwen4 MTP decline/fallback regression."""

import argparse
import json
import os
import sys
from pathlib import Path

import engine_loop_ab as h


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--daemon", required=True)
    ap.add_argument("--route", required=True, help="Qwen4 MTP route JSON")
    ap.add_argument("--out", required=True)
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
            fallback = done.get("fallback")
            expected = ["spec_to_ar", "engine_to_legacy"]
            if not isinstance(fallback, list):
                failures.append("fallback is not a list")
            else:
                kinds = [step.get("kind") if isinstance(step, dict) else None for step in fallback]
                if kinds != expected:
                    failures.append(f"fallback kinds are {kinds!r}, expected {expected!r}")
                if any(not isinstance(step, dict) or not isinstance(step.get("reason"), str)
                       or not step["reason"].strip() for step in fallback):
                    failures.append("fallback step has an empty or missing reason")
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
