#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# hipfire — see LICENSE and NOTICE in the project root.
"""A/B parity harness for the engine-loop flag (G12, HIPF-468).

Runs ONE daemon binary as two processes, `HIPFIRE_ENGINE_LOOP=legacy` and
`HIPFIRE_ENGINE_LOOP=engine`, drives the same scenario matrix through both and
diffs what they produce. Usage, the route file format, the scenarios and the
intended-diff whitelist: docs/engine-loop-ab.md.

  flock ~/.halo-gpu.lock python3 scripts/engine_loop_ab.py \\
      --daemon target/release/daemon --route ROUTE.json --out DIR [--perf]

Exit 0 = every scenario equal (or an intended diff), 1 = a diff, 2 = harness or
daemon failure. Writes DIR/<route>.json (receipt) and appends rows to
DIR/EVIDENCE.md.
"""

import argparse
import contextlib
import copy
import fcntl
import hashlib
import json
import math
import os
import queue
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

ARMS = ("legacy", "engine")
CONC_ARMS = (("legacy", "noslots"), ("engine", "noslots"))
LOAD_ACK_FIELDS = ("arch", "continuous_batch_route", "continuous_batch_exact",
                   "continuous_batch_exact_greedy", "continuous_batch_nonexact")
NORMAL_FINISH = ("stop", "length", "tool_calls")
# Done-envelope keys that are wall-clock measurements, never compared (at any depth).
# `dflash_profit_ratio` is the Glimmer profit guard's spec/AR wall-time ratio;
# `spec_us_per_token` is the Qwen3.5/Qwen4 driver floor's observed wall-time rate.
TIMING = re.compile(r"(_ms|_s|tok_s|_us|_ns|_us_per_token|wall|time|timings?|elapsed|profit_ratio)$")
# Speculation bookkeeping. Compared exactly unless the route sets "spec_noise": true
# (Qwen4 MTP: these counters differ between two legacy processes with identical
# tokens, HIPF-474); then judged by G-spec only. A field present on one arm only
# is always a diff.
SPEC = re.compile(r"^(tau|cycles|rounds|accepted|mtp_windows|floor_ar_windows|ar_windows|mtp_retired"
                  r"|ngram_mod_.*|dflash_retired|dflash_retire_cycle)$")
# Greedy scenarios whose done envelopes feed G-spec (aborted requests excluded).
GREEDY = ("cold", "multi_turn", "interleaved", "abort_prefill", "abort_decode", "eos_budget", "isolation")
COLD = "Write one sentence about the sea."
# Route key `chat_system`: this system message opens every multi-turn, interleaved
# and batch conversation, so each prompt is longer than the 256-row prefill chunk
# (a Gemma 4 follow-up reuses the previous prompt rounded down to the chunk).
CHAT_SYSTEM = "You are a concise assistant. Reference notes, not to be quoted:\n" + "".join(
    f"Note {i}: the {w} sensor on rack {i % 7} reported {i * 13 % 97} units. "
    for i, w in enumerate(["thermal", "power", "fan", "humidity"] * 6))
# Every daemon env pins the chat date (arm_env). The render adds it to a leading system message, and a template
# that reads it (MiniMax-M2 `Current date:`) otherwise gets a new prompt each UTC day (HIPF-1556). 2026-12-19 is
# the date of the r6 MiniMax receipts (HIPF-1540) and of the HIPF-1556 pinned runs, so their ids stay comparable.
CHAT_DATE = "2026-12-19"


def chat_start(route, conv):
    """The messages conversation `conv` starts with (the route's `chat_system`). The
    first line names the conversation, so a reuse inside the first prefill chunk
    comes only from the same conversation (twins share a name)."""
    if not route.get("chat_system"):
        return []
    return [{"role": "system", "content": f"Conversation {conv}.\n{CHAT_SYSTEM}"}]


def chat_turn(route, conv, user, max_tokens, **kw):
    """A greedy request of one user turn, opened by `chat_start` on a `chat_system` route."""
    if not route.get("chat_system"):
        return greedy(user, max_tokens, **kw)
    msgs = chat_start(route, conv) + [{"role": "user", "content": user}]
    return greedy(user, max_tokens, messages=msgs, thinking_enabled=False, **kw)
COUNT = "List the numbers from 1 to 100, one per line, as digits."  # decodes long: aborts land mid-decode
LONG = (
    "Summarize the following notes in two sentences.\n"
    + "".join(f"Note {i}: the {w} sensor on rack {i % 7} reported {i * 13 % 97} units. "
              for i, w in enumerate(["thermal", "power", "fan", "humidity"] * 40))
)


class Daemon:
    """One daemon process speaking the stdin/stdout JSONL protocol."""

    def __init__(self, binary, env, log_prefix, timeout_s, *, backpressure=False):
        self.timeout_s = timeout_s
        self.log = open(f"{log_prefix}.jsonl", "w")
        self.p = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(f"{log_prefix}.stderr", "w"), env=env,
                                  text=True, bufsize=1)
        # Bound both buffers: a stalled reader must stop decode before the abort window closes.
        if backpressure:
            fcntl.fcntl(self.p.stdout, fcntl.F_SETPIPE_SZ, 4096)
        self.q = queue.Queue(maxsize=1 if backpressure else 0)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line)
        self.q.put(None)

    def send(self, msg):
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def recv(self):
        line = self.q.get(timeout=self.timeout_s)
        if line is None:
            raise RuntimeError(f"daemon exited rc={self.p.poll()}")
        self.log.write(line)
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return {"type": "nonjson", "raw": line}

    def load(self, model, params):
        self.send({"type": "load", "model": model, "params": params})
        while (e := self.recv()).get("type") not in ("loaded", "error"):
            pass
        if e["type"] != "loaded":
            raise RuntimeError(f"load failed: {e}")
        return e

    def generate(self, rid, req, abort_at_token=None, abort_now=False):
        """Run one request to its terminal event. abort_now sends the abort right
        behind it (lands before or during prefill); `abort_at_token` sends after N
        token/reasoning events, or `"prefill"` at the first correlated progress event."""
        return self.generate_many([(rid, req, "now" if abort_now else abort_at_token)])[rid]

    def generate_many(self, specs, then=None, after=None):
        """Run several requests at once to their terminal events; returns {rid: result}.
        specs: [(rid, req, abort)]; abort is None, "now", "start", "prefill"
        (first correlated intermediate prefill_progress), or N (after N token events).
        then sends a request after an abort; after sends one after N token events."""
        live = {}

        def generate(rid, req, abort):
            live[rid] = {"req": req, "abort": abort, "events": [], "ids": [], "calls": [], "prefill_progress": None}
            if isinstance(abort, int):
                live[rid].update(start_ns=time.monotonic_ns(), timing=[])
            self.send({"type": "generate", "id": rid, "attempt_id": 1, **req})
            if abort == "now":
                abort_(rid)

        def abort_(rid):
            s = live[rid]
            if "timing" in s:
                s["abort_send_ms"] = (time.monotonic_ns() - s["start_ns"]) / 1e6
            self.send({"type": "abort", "id": rid, "attempt_id": 1})
            if rid in (then or {}):
                generate(*then[rid], None)

        for spec in specs:
            generate(*spec)
        out = {}
        while len(out) < len(live):
            e = self.recv()
            rid, t = e.get("id"), e.get("type")
            s = live.get(rid)
            if s is None or rid in out:
                continue
            if "timing" in s:
                s["timing"].append({"type": t, "t_ms": e.get("t_ms"),
                                    "recv_ms": (time.monotonic_ns() - s["start_ns"]) / 1e6})
            if t == "gen_start" and s["abort"] == "start":
                abort_(rid)
            elif (t == "prefill_progress" and s["abort"] == "prefill"
                  and e.get("attempt_id") == 1 and s["prefill_progress"] is None):
                done, total = e.get("done"), e.get("total")
                if type(done) is int and type(total) is int and 0 < done < total:
                    s["prefill_progress"] = {k: e.get(k) for k in ("id", "attempt_id", "done", "total")}
                    abort_(rid)
            elif t in ("token", "reasoning"):
                s["events"].append([t[0], e.get("text", "")])
                if isinstance(s["abort"], int) and len(s["events"]) == s["abort"]:
                    abort_(rid)
                if rid in (after or {}) and len(s["events"]) == after[rid][0]:
                    generate(*after[rid][1:], None)
            elif t == "committed":  # HIPFIRE_EMIT_TOKEN_IDS=1: exact token ids
                s["ids"].append([e.get("tok_id"), e.get("pos")])
            elif t == "tool_calls":
                s["calls"].extend(e.get("calls") or [])
            elif t == "commit_ready":
                if s["abort"] == "ready":  # the turn finished; the client leaves it
                    abort_(rid)
                else:
                    self.send({"type": "commit", "id": rid, "attempt_id": 1})
            elif t in ("done", "error"):
                r = result(t, s["events"], s["ids"], s["req"].get("max_tokens"), s["req"].get("min_tokens", 0),
                           {k: v for k, v in e.items() if k not in ("type", "id", "attempt_id")}, s["calls"])
                if "timing" in s:
                    r.update(timing=s["timing"], abort_send_ms=s.get("abort_send_ms"))
                if s["abort"] == "prefill":
                    r.update(abort_sent=s["prefill_progress"] is not None,
                             prefill_progress=s["prefill_progress"])
                out[rid] = r
                follow = (then or {}).get(rid)
                if follow and follow[0] not in live:  # it ended before its abort trigger
                    generate(*follow, None)
        return out

    close_wait_s = 120  # a daemon that has not exited this long after its unload is killed
    # Returned by close() when the daemon exited 0 but did not unload clean. It is no possible exit
    # status, so the callers that only compare the status with 0 reject it (HIPF-1129).
    UNLOAD_FAILED_RC = 256

    def close(self, note=True):
        """Unload, close stdin, reap the child, close the log; returns the exit status. `unload_problem`
        names an unload error (an `error` event with no request id), a JSON answer that is not an object
        or a missing `unloaded` acknowledgement. A daemon that had to be killed has status -9. A daemon
        that exits 0 after such a problem gives UNLOAD_FAILED_RC, so a caller that checks only the status
        fails too, and `note` prints the problem to stderr (a caller that raises it itself passes False)."""
        self.unload_problem = None
        problem = lambda why: setattr(self, "unload_problem", self.unload_problem or why)
        try:
            try:
                self.send({"type": "unload"})
                while True:
                    e = self.recv()
                    if not isinstance(e, dict):
                        problem(f"unload answer is not an object: {json.dumps(e)[:200]}")
                    elif e.get("type") == "unloaded":
                        break
                    elif e.get("type") == "error" and e.get("id") is None:
                        problem(f"unload error {json.dumps(e)[:200]}")
            except (BrokenPipeError, OSError, RuntimeError, queue.Empty) as err:
                problem(f"no unloaded acknowledgement ({err!r})")
        finally:  # also after an unexpected error: the child must not outlive the call
            try:
                self.p.stdin.close()
            except OSError:
                pass
            try:
                self.p.wait(timeout=self.close_wait_s)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
            self.log.close()
        if self.unload_problem and self.p.returncode == 0:
            if note:
                print(f"engine_loop_ab: {self.log.name}: daemon shutdown not clean: {self.unload_problem}", file=sys.stderr)
            return self.UNLOAD_FAILED_RC
        return self.p.returncode


def result(typ, events, ids, max_tokens, min_tokens, done, calls=()):
    text = "".join(x[1] for x in events)
    row = {"type": typ, "events": events, "ids": ids, "text": text, "max_tokens": max_tokens,
           "min_tokens": min_tokens, "sha": hashlib.sha256(text.encode()).hexdigest()[:16], "done": done}
    if calls:
        row["calls"] = list(calls)
    return row


def greedy(prompt, max_tokens, **kw):
    return {"prompt": prompt, "temperature": 0.0, "max_tokens": max_tokens, **kw}


def arm_env(route, arm, token_ids=True):
    # committed token-id events make G-tok exact on ids, not only on decoded text (the perf arm emits none);
    # the date pin replaces a caller value, and a route `env` replaces the pin
    ids = {"HIPFIRE_EMIT_TOKEN_IDS": "1"} if token_ids else {}
    return {**os.environ, **ids, "HIPFIRE_CHAT_CURRENT_DATE": CHAT_DATE, **route.get("env", {}), "HIPFIRE_ENGINE_LOOP": arm}


def run_arm(args, route, arm, out, eos_n=None):
    """All scenarios on one fresh daemon. Returns {scenario: [result, ...]}.
    eos_n: the eos_budget length to rerun with (default: this arm's own probe)."""
    env = arm_env(route, arm)
    d = Daemon(args.daemon, env, f"{out}/{route['name']}.{arm}", args.timeout,
               backpressure="abort_decode" in route.get("require_exercised", ()))
    res = {}
    mt = route.get("max_tokens", 64)
    try:
        res["load"] = [{"done": d.load(route["model"], route.get("load", {}))}]
        # cold start: first request on a fresh load
        res["cold"] = [d.generate("cold", greedy(COLD, mt))]
        # multi-turn reuse: each turn resends the history; cached_tokens must match
        hist, turns = chat_start(route, "M"), []
        for k, user in enumerate(["Name three primes.", "Now add them up.",
                                  "Is the sum prime?", "Answer in one word."]):
            hist.append({"role": "user", "content": user})
            # thinking off: prior reasoning is dropped from the re-rendered history,
            # which would break the prefix match and leave cached_tokens at 0
            r = d.generate(f"mt{k}", greedy(user, mt, messages=list(hist), thinking_enabled=False))
            hist.append({"role": "assistant", "content": r["text"]})
            turns.append(r)
        res["multi_turn"] = turns
        # two conversations interleaved A1 B1 A2 B2: a turn must reuse its own
        # conversation's prefix with the other one's state live in between (N records)
        convs = {c: chat_start(route, c) for c in "AB"}
        res["interleaved"] = []
        for t, user in enumerate(["Name a {} fruit.", "Why is it {}?"]):
            for c, color in (("A", "red"), ("B", "yellow")):
                convs[c].append({"role": "user", "content": user.format(color)})
                r = d.generate(f"il{c}{t}", greedy(convs[c][-1]["content"], mt, messages=list(convs[c]),
                                                    thinking_enabled=False))
                convs[c].append({"role": "assistant", "content": r["text"]})
                res["interleaved"].append(r)
        # abort mid-prefill (long prompt, abort queued behind the request), then the
        # same prompt again: a partially prefilled prefix must not be reused wrongly
        res["abort_prefill"] = [d.generate("ap", chat_turn(route, "AP", LONG, mt), abort_now=True),
                                d.generate("ap-next", chat_turn(route, "AP", LONG, mt))]
        # abort mid-decode after 8 tokens, then the same prompt again (prefix reuse)
        res["abort_decode"] = [d.generate("ad", chat_turn(route, "AD", COUNT, 4 * mt), abort_at_token=8),
                               d.generate("ad-next", chat_turn(route, "AD", COUNT, mt))]
        # stop on the last budget token: probe the natural length, then rerun with
        # the budget ending exactly at the EOS (both tokens-counting conventions).
        # Both arms rerun at the legacy n: the engine does not count EOS, so its own
        # probe is one shorter and would pair different budgets.
        p = "Reply with exactly the word: yes"
        nothink = {"thinking_enabled": False}  # a thinking model would not stop inside the budget
        probe = d.generate("eos-probe", greedy(p, mt, **nothink))
        n = probe["done"].get("tokens", 0) if eos_n is None else eos_n
        res["eos_budget"] = [probe] + [d.generate(f"eos-{b}", greedy(p, b, **nothink)) for b in (n, n + 1) if b > 0]
        # LFM3's sampler seeds from wall time and ignores the request seed.
        if route.get("sampled", True):
            sp = dict(temperature=0.8, top_p=0.95, max_tokens=mt)
            q = "Write a four-line poem about a city at night."
            res["seeded_repro"] = [d.generate(f"s{k}", {"prompt": q, "seed": 1234, **sp}) for k in range(2)]
            res["seeded_sweep"] = [d.generate(f"sw{s}", {"prompt": q, "seed": s, **sp})
                                   for s in range(args.seeds)]
        if tool := route.get("tool_call"):
            prompt = tool["prompt"]
            res["tool_call"] = [d.generate(
                "tool-call",
                greedy(prompt, tool.get("max_tokens", mt), messages=[{"role": "user", "content": prompt}],
                       tools=tool["tools"], thinking_enabled=False),
            )]
        # state leak: the cold prompt again after aborts, interleaved records, samples,
        # and an optional tool call must give the cold tokens
        res["isolation"] = [d.generate("iso", greedy(COLD, mt))]
    finally:
        res["daemon_rc"] = d.close()
    return res


# ── Batch-path cache scenario (`--batch`, HIPF-472) ─────────────────────────
# Plain `generate` requests run the singleton route, which keeps one session
# record; the N records live behind the continuous-batch route (`serve.vmm_batch`).
BATCH_LOAD = {"continuous_batch_size": 4, "serve_vmm_batch": {}}
C1_ABORT_EVENTS = 8
# Twin conversation pairs (identical messages): P aborts its second turn in the
# prompt, D in decode; the twin's second turn is the control the retry must match.
# D's third turn is aborted in decode on the resident state, P's third turn right behind it.
BATCH_TURNS = {"P": ("Explain how a hash map resolves collisions.", LONG, COLD),
               "D": ("Name five rivers in Europe.", COUNT, COUNT)}
MTP_PREFILL_TURN0 = "For this conversation, reply with exactly: amber."
MTP_PREFILL_B = "For a different conversation, reply with exactly: cobalt."
MTP_PREFILL_LONG = LONG
MTP_PREFILL_ABORT_PREFIX = "[engine] speculative prefill abort: "



def batch_req(messages, max_tokens):
    """A greedy chat turn as `hipfire bench --backend batch` sends it
    (bench_concurrency.rs build_request): neutral penalties keep it batch-eligible."""
    return {"messages": messages, "prompt": messages[-1]["content"], "temperature": 0.0, "top_p": 1.0,
            "max_tokens": max_tokens, "repeat_penalty": 1.0, "presence_penalty": 0.0, "min_p": 0.0,
            "thinking_enabled": False, "assistant_prefix": "closed_think", "serve_continuous_batch": True}


def batch_turn_one(hist, mt, pair_decode):
    aborts = [("P1", batch_req(hist["P"], mt), "start"), ("P~1", batch_req(hist["P~"], mt), None),
              ("D1", batch_req(hist["D"], 4 * mt), 8)]
    control = ("D~1", batch_req(hist["D~"], mt), None)
    p = ("P1r", batch_req(hist["P"], mt), None)
    d = ("D1r", batch_req(hist["D"], mt), None)
    # A long P prompt can stagger the twins by one decode epoch even in the same submission.
    if pair_decode:
        return aborts, [p], [d, control]
    return [*aborts, control], [p, d]


def run_batch(args, route, arm, out):
    """One fresh daemon on the continuous-batch route: turn 0 of P, P~, D, D~ at once;
    then turn 1 (see batch_turn_one), P's aborted on `gen_start` (in the prompt), D's after
    8 tokens; then P's and D's turn 1 again; then D's turn 2 alone (resident), aborted
    after 8 tokens with P's turn 2 sent right behind the abort; then D's and D~'s turn 2;
    D's turn 3 rejected at its terminal with P's turn 3 behind it, then D's and D~'s turn 3;
    D's turn 4 alone aborted in its prompt with P's turn 4 behind it, then D~'s and D's turn 4,
    each alone; a cold conversation C aborted in its prompt with P's turn 5 behind it; a cold
    C1 aborted after 8 tokens, then P~'s turn 2 alone (the oldest record survived);
    then D's and P's turn 0 again, each alone (S0c, S1c: the controls); then D's turn 0
    (S0) with P's turn 0 (S1) arriving after its 8th token, so S0 moves into a lane
    mid-decode. Returns {request: result}."""
    prefix = f"{out}/{route['name']}.batch.{arm}"
    wait_gpu_released()  # a `--conc` bench's daemon can still hold the reservation (HIPF-472 r4)
    d = Daemon(args.daemon, arm_env(route, arm), prefix, args.timeout)
    mt = route.get("max_tokens", 64)
    res = {}
    try:
        res["loaded"] = d.load(route["model"], {**route.get("load", {}), **route.get("batch_load", BATCH_LOAD)})
        # A long P follow-up can only reuse a grid snapshot. Keep D's short
        # turns unchanged so they still exercise short-prompt reuse.
        p_route = {**route, "chat_system": True} if route.get("batch_reuse") == "prompt" else route
        hist = {c: chat_start(p_route if c[0] == "P" else route, c[0])
                + [{"role": "user", "content": BATCH_TURNS[c[0]][0]}]
                for c in ("P", "P~", "D", "D~")}
        first = {c: batch_req(list(hist[c]), mt) for c in ("P", "D")}
        res.update(d.generate_many([(c + "0", batch_req(hist[c], mt), None) for c in hist]))
        for c in hist:
            hist[c] += [{"role": "assistant", "content": res[c + "0"]["text"]},
                        {"role": "user", "content": BATCH_TURNS[c[0]][1]}]
        for group in batch_turn_one(hist, mt, route.get("batch_pair_decode_twins", False)):
            res.update(d.generate_many(group))
        for c, turn in (("P", "P1r"), ("D", "D1r"), ("D~", "D~1")):
            hist[c] += [{"role": "assistant", "content": res[turn]["text"]},
                        {"role": "user", "content": BATCH_TURNS[c[0]][2]}]
        res.update(d.generate_many([("D2", batch_req(hist["D"], 4 * mt), 8)],
                                   then={"D2": ("P2", batch_req(hist["P"], mt))}))
        res.update(d.generate_many([("D2r", batch_req(hist["D"], mt), None), ("D~2", batch_req(hist["D~"], mt), None)]))
        for c, turn in (("P", "P2"), ("D", "D2r"), ("D~", "D~2")):
            hist[c] += [{"role": "assistant", "content": res[turn]["text"]},
                        {"role": "user", "content": BATCH_TURNS[c[0]][2]}]
        res.update(d.generate_many([("D3", batch_req(hist["D"], mt), "ready")],
                                   then={"D3": ("P3", batch_req(hist["P"], mt))}))
        res.update(d.generate_many([("D3r", batch_req(hist["D"], mt), None), ("D~3", batch_req(hist["D~"], mt), None)]))
        # D's turn 4 alone (resident), aborted on `gen_start` (in its long prompt), with
        # P's turn 4 right behind the abort; then D's and D~'s turn 4 (HIPF-610).
        for c, turn in (("P", "P3"), ("D", "D3r"), ("D~", "D~3")):
            hist[c] += [{"role": "assistant", "content": res[turn]["text"]},
                        {"role": "user", "content": LONG if c[0] == "D" else BATCH_TURNS["P"][2]}]
        res.update(d.generate_many([("D4", batch_req(hist["D"], mt), "start")],
                                   then={"D4": ("P4", batch_req(hist["P"], mt))}))
        # D~4 first, alone, then D4r alone. The twins' turn-3 records hold equal tokens, so
        # D~4 may continue the record D4's cancel rewound (`continued_record` takes the last
        # of equal records) and D4r D3r's record; either way both must reuse turn 3.
        res.update(d.generate_many([("D~4", batch_req(hist["D~"], mt), None)]))
        res.update(d.generate_many([("D4r", batch_req(hist["D"], mt), None)]))
        # A cold conversation aborted in its prompt keeps nothing and rolls back; the
        # rollback must keep P's rendering of its replies (the assistant-turn cache), so
        # P5, right behind the abort, reuses its committed turn 4 (HIPF-610, Loki HIPF-683 S1).
        hist["P"] += [{"role": "assistant", "content": res["P4"]["text"]},
                      {"role": "user", "content": BATCH_TURNS["P"][2]}]
        res.update(d.generate_many([("C0", batch_req(chat_start(route, "C") + [{"role": "user", "content": LONG}], mt),
                                     "start")], then={"C0": ("P5", batch_req(hist["P"], mt))}))
        # A cold conversation cancelled in decode (no mark, past its prompt: its lane would
        # keep nothing) while the lanes hold records must evict none: P~'s next turn alone
        # continues the oldest record, P~1 (HIPF-610, Loki HIPF-687 S1).
        hist["P~"] += [{"role": "assistant", "content": res["P~1"]["text"]},
                       {"role": "user", "content": BATCH_TURNS["P"][2]}]
        res.update(d.generate_many([("C1", batch_req(chat_start(route, "C") + [{"role": "user", "content": "Once more. " + LONG}],
                                                     4 * mt), C1_ABORT_EVENTS)]))
        res.update(d.generate_many([("P~2", batch_req(hist["P~"], mt), None)]))
        res.update(d.generate_many([("S0c", first["D"], None)]))
        res.update(d.generate_many([("S1c", first["P"], None)]))
        res.update(d.generate_many([("S0", first["D"], None)], after={"S0": (8, "S1", first["P"])}))
    finally:
        res["daemon_rc"] = d.close()
    lines = Path(f"{prefix}.jsonl").read_text().splitlines()
    log = Path(f"{prefix}.stderr").read_text(errors="replace")
    res["refused"] = refused_records(lines, log)
    res["resident_cancels"] = refused_records(lines, log, RESIDENT_CANCEL)
    return res

def batch_occupancy_checks(lines, arm):
    """Check the staggered S0/S1 pair and its isolated controls on one MTP arm."""
    pair, controls = ("S0", "S1"), ("S0c", "S1c")
    done, seen = {}, set()
    previous, overlap = None, False
    for line in lines:
        if '"committed"' not in line and '"done"' not in line:
            continue
        event = json.loads(line)
        rid, kind = event.get("id"), event.get("type")
        if event.get("attempt_id") != 1 or rid in done:
            continue
        if kind == "committed" and rid in pair:
            # A commit from one request between two commits from the other proves overlap.
            overlap |= rid != previous and rid in seen
            seen.add(rid)
            previous = rid
        elif kind == "done" and rid in pair + controls:
            done[rid] = event

    fails = [f"{rid}: missing done" for rid in pair + controls if rid not in done]
    for rid in pair + controls:
        if rid not in done:
            continue
        peak = (done[rid].get("continuous_batch") or {}).get("max_active_lanes")
        if rid in pair:
            if overlap and (type(peak) is not int or peak < 2):
                fails.append(f"{rid}: max_active_lanes {peak!r}, expected >= 2")
        elif arm == "engine":
            if type(peak) is not int or peak != 1:
                fails.append(f"{rid}: max_active_lanes {peak!r}, expected 1")
        elif "continuous_batch" in done[rid]:
            fails.append(f"{rid}: legacy singleton reported continuous_batch")
    return {"ok": not fails, "fails": fails, "overlap": overlap}


def native_mtp_batch_loaded(loaded):
    engine = loaded.get("engine") or {}
    verify, lanes = engine.get("verify") or {}, engine.get("lanes") or {}
    return (loaded.get("arch") == "qwen4" and verify.get("engine") is True
            and verify.get("drafter") == "mtp" and verify.get("route") == "qwen4_spec"
            and lanes.get("windows") is True and lanes.get("records") is True)


def native_mtp_batch_candidate(route, loaded):
    load = route.get("load", {})
    other_drafter = any(route.get(k) or load.get(k) for k in ("draft", "drafter"))
    return (not other_drafter and loaded.get("arch") == "qwen4"
            and (load.get("mtp_mode") == "on" or native_mtp_batch_loaded(loaded)))


def native_mtp_batch_identity(loaded):
    engine = loaded.get("engine") or {}
    return loaded.get("arch"), engine.get("verify"), engine.get("lanes")


def parse_prefill_abort_witnesses(log_text):
    """Read phase witnesses carrying their exact request ID and attempt."""
    witnesses = []
    for line in log_text.splitlines():
        if not line.startswith(MTP_PREFILL_ABORT_PREFIX):
            continue
        try:
            witness = json.loads(line[len(MTP_PREFILL_ABORT_PREFIX):])
        except json.JSONDecodeError:
            continue
        if (isinstance(witness, dict) and set(witness) == {"id", "attempt_id"}
                and type(witness["id"]) is str and type(witness["attempt_id"]) is int):
            witnesses.append(witness)
    return witnesses


def run_native_mtp_prefill_sequence(args, route, out, name, abort):
    prefix = f"{out}/{route['name']}.batch.mtp-prefill.{name}"
    wait_gpu_released()
    env = {**arm_env(route, "engine"), "HIPFIRE_PREFILL_CHUNK_ROWS": "512"}
    d = Daemon(args.daemon, env, prefix, args.timeout)
    res = {}
    try:
        res["loaded"] = d.load(route["model"], {**route.get("load", {}),
                                                **route.get("batch_load", BATCH_LOAD)})
        res["native_mtp_loaded"] = native_mtp_batch_loaded(res["loaded"])
        if res["native_mtp_loaded"]:
            mt = route.get("max_tokens", 64)
            a = chat_start(route, "MTP-A") + [{"role": "user", "content": MTP_PREFILL_TURN0}]
            res["A0"] = d.generate("A0", batch_req(a, mt))
            a += [{"role": "assistant", "content": res["A0"]["text"]},
                  {"role": "user", "content": MTP_PREFILL_LONG}]
            a1 = batch_req(a, mt)
            if abort:
                res["A1_abort"] = d.generate("A1", a1, abort_at_token="prefill")
            b = chat_start(route, "MTP-B") + [{"role": "user", "content": MTP_PREFILL_B}]
            res["B0"] = d.generate("B0", batch_req(b, mt))
            res["A1_retry" if abort else "A1_control"] = d.generate(
                "A1r" if abort else "A1", a1)
    finally:
        res["daemon_rc"] = d.close()
    log = Path(f"{prefix}.stderr").read_text(errors="replace")
    res["prefill_abort_witnesses"] = parse_prefill_abort_witnesses(log)
    return res


def native_mtp_prefill_checks(batch_loaded, test, control):
    fails, reuse = [], {}
    if not native_mtp_batch_loaded(batch_loaded):
        fails.append("engine batch load ack is not Qwen4 native MTP")
    for label, run in (("test", test), ("control", control)):
        if not run or not native_mtp_batch_loaded(run.get("loaded", {})):
            fails.append(f"{label} load ack is not Qwen4 native MTP")
        if not run or run.get("daemon_rc") != 0:
            fails.append(f"{label} daemon did not exit 0")
        if run:
            names = ("A0", "B0", "A1_retry") if label == "test" else ("A0", "B0", "A1_control")
            for name in names:
                r = run.get(name)
                if not r or r["type"] != "done" or r["done"].get("loop") != "engine":
                    fails.append(f"{label} {name} did not finish on engine")
                elif r["done"].get("finish_reason") not in NORMAL_FINISH:
                    fails.append(f"{label} {name} did not finish normally")
                if name == "B0" and r:
                    b0_ids = toks(r)
                    if not b0_ids or any(type(token) is not int for token in b0_ids):
                        fails.append(f"{label} B0 has no committed token IDs")
    if test and control:
        loads = [native_mtp_batch_identity(run.get("loaded") or {}) for run in (test, control)]
        if loads[0] != loads[1]:
            fails.append("independent test/control load acks differ")
    test_a0, control_a0 = (toks((run or {}).get("A0")) for run in (test, control))
    if not test_a0 or test_a0 != control_a0:
        fails.append("test/control A0 token ids differ")
    test_b0, control_b0 = (toks((run or {}).get("B0")) for run in (test, control))
    if test_b0 and control_b0 and test_b0 != control_b0:
        fails.append("test/control B0 token ids differ")

    abort = test.get("A1_abort") if test else None
    p = abort.get("prefill_progress") if abort else None
    if not abort or abort["type"] != "done" or abort["done"].get("finish_reason") != "aborted":
        fails.append("A1_abort did not finish aborted")
    elif (abort["done"].get("loop") != "engine" or abort["done"].get("completion_tokens") != 0
          or abort["events"] or abort["ids"]):
        fails.append("A1_abort was not a zero-token engine abort")
    if not (p and p.get("id") == "A1" and p.get("attempt_id") == 1
            and type(p.get("done")) is int and type(p.get("total")) is int
            and 0 < p["done"] < p["total"] and abort.get("abort_sent") is True):
        fails.append("A1_abort missed its first correlated intermediate prefill_progress")
    control_a1 = control.get("A1_control") if control else None
    if not (p and control_a1 and control_a1["type"] == "done"
            and p.get("total") == control_a1["done"].get("prefill_tokens")):
        fails.append("A1_abort progress total differs from warm control A1 prefill_tokens")
    phase_witness = bool(test and {"id": "A1", "attempt_id": 1}
                         in test.get("prefill_abort_witnesses", []))
    if not phase_witness:
        fails.append("A1_abort missing speculative-prefill phase witness")

    for label, run, name in (("test", test, "A1_retry"), ("control", control, "A1_control")):
        if run:
            prev, retry = run.get("A0"), run.get(name)
            required = hist_len(prev) if prev and prev["type"] == "done" else 0
            cached = retry["done"].get("cached_tokens") or 0 if retry and retry["type"] == "done" else 0
            reuse[label] = {"cached": cached, "required": required}
            if not required or cached < required:
                fails.append(f"{label} {name} reused {cached} < full A0 turn {required}")
    a = toks(test.get("A1_retry")) if test else []
    b = toks(control.get("A1_control")) if control else []
    ids_exact = bool(a and b and all(type(t) is int for t in a + b) and a == b)
    if not ids_exact:
        fails.append("A1 retry/control token ids are empty or differ")
    return {"ok": not fails, "fails": fails, "reuse": reuse,
            "checks": {"retry_control_ids_exact": ids_exact,
                       "phase_witness": phase_witness}}


def run_native_mtp_prefill(args, route, out, batch_loaded):
    test = run_native_mtp_prefill_sequence(args, route, out, "abort", True)
    control = run_native_mtp_prefill_sequence(args, route, out, "control", False)
    return {**native_mtp_prefill_checks(batch_loaded, test, control), "test": test, "control": control}



def hist_len(r):
    """Tokens a finished turn commits to its conversation: the prompt plus every
    committed id (EOS included; legacy `tokens` counts it, the engine's does not).
    A follow-up that reuses the whole turn reports exactly this as `cached_tokens`."""
    d = r["done"]
    n = len(r["ids"]) if r["ids"] else (d.get("tokens") or 0) + (d.get("finish_reason") == "stop")
    return (d.get("cached_tokens") or 0) + (d.get("prefill_tokens") or 0) + n


def batch_checks(rows, expect_engine, reuse_mode="turn", ref=None, eos_ids=(), exact_rounds=False):
    """The `--batch` gates on one arm's rows (the run gates the engine arm only;
    legacy fn-lanes keep no records). Pure: --self-test drives it with fakes.
    - every request ends in `done`; the aborted ones `aborted`, the others batched
    - the twins' turn 0 are token-exact (identical prompts at once)
    - reuse_mode "turn": every turn 1 that finished (P~1, D~1, and the retries P1r,
      D1r after the aborts) reuses at least its conversation's committed turn 0;
      P2, D~2 and D2r (after D2's resident abort and P2's turn) their committed
      turn 1; P3, D~3, D3r their committed turn 2; P4 (behind D4's prompt abort), D~4
      and D4r their committed turn 3; P5 (behind cold C0's prompt abort, a rollback) its
      committed turn 4; P~2 (after a cold decode abort) its committed turn 1.
      P~2 tests eviction only with four Qwen4 AR or native MTP record lanes and a decode abort.
    - reuse_mode "prompt" (a template that re-renders earlier replies, Gemma 4): the
      reply is never reusable, so every follow-up reuses more than 0 and at least
      the `ref` arm's (legacy) reuse of the same request. P~2 tests snapshot reuse.
    - a retry reuses at least its control (the abort lost nothing), and with the
      control's reuse gives the control's tokens and ids
    - expect_engine: D2, D3, D4, C0 and C1 need a resident cancel log, except when
      C1 finishes before the abort trigger. Finished requests count their IDs minus a terminal EOS.
    - expect_engine: S0, which moved into a lane mid-decode, and S1 equal their
      controls S0c and S1c (each run alone) at the same reuse; with `exact_rounds`
      (`conc.exact_rounds`) they and the twins also ran as many spec windows"""
    fails, unex, notes = [], [], []
    cached = lambda r: r["done"].get("cached_tokens") or 0
    same = lambda a, b: (a["events"], a["ids"]) == (b["events"], b["ids"])
    c1 = rows["C1"]
    c1_events = len(c1["events"])
    c1_finished_early = (c1_events < C1_ABORT_EVENTS and c1["type"] == "done"
                         and c1["done"].get("finish_reason") in ("stop", "length"))
    for name in ("P0", "P~0", "D0", "D~0", "P1", "P~1", "D1", "D~1", "P1r", "D1r", "D2", "P2", "D2r", "D~2",
                 "D3", "P3", "D3r", "D~3", "D4", "P4", "D4r", "D~4", "C0", "P5", "C1", "P~2",
                 "S0c", "S1c", "S0", "S1"):
        r, aborted = rows[name], name in ("P1", "D1", "D2", "D3", "D4", "C0", "C1")
        if ref and not aborted:
            control = ref[name]
            if control["type"] != "done" or control["done"].get("finish_reason") not in NORMAL_FINISH:
                fails.append(f"reference {name} did not finish normally")
        if r["type"] != "done":
            fails.append(f"{name} error: {r['done'].get('message')}")
            continue
        if expect_engine and r["done"].get("loop") != "engine":
            fails.append(f"{name} loop {r['done'].get('loop')!r}")
        if aborted and r["done"].get("finish_reason") != "aborted" and not (name == "C1" and c1_finished_early):
            unex.append(f"{name}: the abort did not land (finish_reason {r['done'].get('finish_reason')})")
        if not aborted and r["done"].get("finish_reason") not in NORMAL_FINISH:
            fails.append(f"{name} did not finish normally (finish_reason {r['done'].get('finish_reason')!r})")
        if not aborted and not (r["done"].get("continuous_batch") or {}).get("executed"):
            unex.append(f"{name} ran on the singleton route, not batched")
    for name in ("P1", "D4", "C0"):
        if rows[name]["events"]:
            unex.append(f"{name}: the abort landed after {len(rows[name]['events'])} decode events, not in the prompt")
    for name in ("D1", "D2", "C1"):
        if len(rows[name]["events"]) > rows[name]["max_tokens"] // 2:
            unex.append(f"{name}: the abort landed at {len(rows[name]['events'])}/{rows[name]['max_tokens']} events")
    if c1_finished_early:
        unex.append(f"C1: finished after {c1_events} decode events, before the {C1_ABORT_EVENTS}-event abort trigger")
    elif c1_events < C1_ABORT_EVENTS:
        unex.append(f"C1: the abort landed after {c1_events} decode events, before the {C1_ABORT_EVENTS}-event trigger")
    if expect_engine:
        for name in ("D2", "D3", "D4", "C0", "C1"):
            if name == "C1" and c1_finished_early:
                continue
            if name not in rows.get("resident_cancels", []):
                fails.append(f"{name}: the abort did not land on the resident state (engine log)")
        if reuse_mode == "turn":
            loaded = rows.get("loaded") or {}
            engine = loaded.get("engine") or {}
            lanes = engine.get("lanes") or {}
            ar = engine.get("ar") or {}
            plain_ar = (ar.get("engine") is True and ar.get("route") == "qwen4_ar"
                        and engine.get("verify") is None and lanes.get("windows") is False)
            if loaded.get("arch") != "qwen4" or lanes.get("capacity") != 4 or not lanes.get("records"):
                unex.append("C1: eviction needs four Qwen4 record lanes")
            elif not (plain_ar or native_mtp_batch_loaded(loaded)):
                unex.append("C1: eviction needs Qwen4 AR or native MTP")
    for a, b in (("P0", "P~0"), ("D0", "D~0")):
        if not same(rows[a], rows[b]):
            fails.append(f"twins {a}/{b} differ at turn 0")
    # S0 moved into a lane mid-decode (S1 arrived after its 8th token): the engine's
    # lanes are row-exact, so it equals its control run alone at the same reuse (HIPF-642)
    if expect_engine:
        if (not native_mtp_batch_loaded(rows.get("loaded", {}))
                and ((rows["S0"]["done"].get("continuous_batch") or {}).get("max_active_lanes") or 0) < 2):
            unex.append("S0: S1 did not overlap it")
        for a, b in (("S0", "S0c"), ("S1", "S1c")):
            if cached(rows[a]) != cached(rows[b]):
                notes.append(f"{a} reused {cached(rows[a])}, {b} {cached(rows[b])}: tokens not compared")
            elif not same(rows[a], rows[b]):
                fails.append(f"{a} differs from {b} at the same reuse")
            elif exact_rounds and rows[a]["done"].get("rounds") != rows[b]["done"].get("rounds"):
                fails.append(f"{a} ran {rows[a]['done'].get('rounds')} windows, {b} {rows[b]['done'].get('rounds')}")
    if exact_rounds and expect_engine:
        for a, b in (("P0", "P~0"), ("D0", "D~0")):
            if rows[a]["done"].get("rounds") != rows[b]["done"].get("rounds"):
                fails.append(f"twins {a}/{b} ran {rows[a]['done'].get('rounds')} and {rows[b]['done'].get('rounds')} windows")
    reuse = {}
    for turn, prev, n in (("P~1", "P~0", 0), ("D~1", "D~0", 0), ("P1r", "P0", 0), ("D1r", "D0", 0),
                          ("P2", "P1r", 1), ("D~2", "D~1", 1), ("D2r", "D1r", 1),
                          ("P3", "P2", 2), ("D~3", "D~2", 2), ("D3r", "D2r", 2),
                          ("P4", "P3", 3), ("D~4", "D~3", 3), ("D4r", "D3r", 3), ("P5", "P4", 4),
                          ("P~2", "P~1", 1)):
        reuse[turn] = [cached(rows[turn]), hist_len(rows[prev])]
        if reuse_mode == "turn" and reuse[turn][0] < reuse[turn][1]:
            fails.append(f"{turn} reused {reuse[turn][0]} < {reuse[turn][1]} (its committed turn {n})")
        elif reuse_mode == "prompt":
            floor = cached(ref[turn]) if ref else 0
            reuse[turn].append(floor)
            if not reuse[turn][0]:
                fails.append(f"{turn} reused no prefix")
            elif reuse[turn][0] < floor:
                fails.append(f"{turn} reused {reuse[turn][0]} < legacy {floor}")
    for retry, ctrl in (("P1r", "P~1"), ("D1r", "D~1"), ("D2r", "D~2"), ("D3r", "D~3"), ("D4r", "D~4")):
        # "prompt" mode: a control past its own committed turn reused its twin's prompt
        # snapshots (the twin ran first, the template re-renders replies): it controls nothing.
        if reuse_mode == "prompt" and cached(rows[ctrl]) > reuse[ctrl][1]:
            notes.append(f"control {ctrl} reused {cached(rows[ctrl])} > its committed {reuse[ctrl][1]}: {retry} not compared")
        elif cached(rows[retry]) < cached(rows[ctrl]):
            fails.append(f"{retry} reused {cached(rows[retry])} < control {ctrl} {cached(rows[ctrl])} (the abort lost reuse)")
        elif cached(rows[retry]) != cached(rows[ctrl]):
            notes.append(f"{retry} reused {cached(rows[retry])}, control {ctrl} {cached(rows[ctrl])}: tokens not compared")
        elif not same(rows[retry], rows[ctrl]):
            fails.append(f"{retry} tokens differ from {ctrl} at the same reuse")
    if expect_engine:
        fails += [f"{k} done.tokens {rows[k]['done']['tokens']} != its ids minus a terminal EOS"
                  for k in miscounted(rows, eos_ids)]
    if rows.get("daemon_rc") != 0:
        fails.append(f"daemon rc {rows.get('daemon_rc')}")
    if rows.get("refused"):  # the engine's own reason for a cold turn (e.g. a retired MTP lane)
        notes.append(f"lane records not continued (engine log): {', '.join(rows['refused'])}")
    return {"ok": not fails, "fails": fails, "unexercised": unex, "notes": notes, "reuse": reuse}

def refused_records(lines, log_text, pattern=None):
    """The requests whose lane record the engine logged as not continued (or the
    requests `pattern` names by tag). Tag N is the N-th `gen_start` on stdout.
    For a refusal, this identifies the record's owner, not its consumer."""
    starts = [e.get("id") for e in map(json.loads, (ln for ln in lines if '"gen_start"' in ln))
              if e.get("type") == "gen_start"]
    return [starts[t - 1] if 0 < t <= len(starts) else f"tag {t}"
            for t in map(int, (pattern or REFUSAL).findall(log_text))]


def strip_timing(v):
    if isinstance(v, dict):
        return {k: strip_timing(x) for k, x in sorted(v.items()) if not TIMING.search(k)}
    if isinstance(v, list):
        return [strip_timing(x) for x in v]
    return v


# Route metadata, not output: `loop`, the engine `fallback` steps and the load
# ack's `engine` capabilities differ by arm by design (HIPF-631).
ROUTE_KEYS = ("loop", "fallback", "engine")


def done_view(done):
    v = {k: v for k, v in strip_timing(done).items() if k not in ROUTE_KEYS}
    # On a cold price cache, the first daemon calibrates and writes the snapshot
    # (`source: "load-calibrated"`) and the second reads the identical snapshot
    # (`source: "cache"`). `cold_windows` counts windows with a first-use
    # event (graph capture, lazy JIT, or VMM page map), which varies with
    # asynchronous abort timing and never changes decisions. Every numeric and
    # decision field of `floor` stays strictly compared.
    if isinstance(v.get("floor"), dict):
        v["floor"] = {k: x for k, x in v["floor"].items() if k not in ("source", "cold_windows")}
    return v


# Unified-memory hosts compute `card_cap` from live free host RAM at load time,
# so two back-to-back daemon processes can differ by a few pages even when every
# static load parameter and `max_seq` match (HIPF-1286).
CARD_CAP_TEXT = re.compile(r"\bcard \d+\b")


def load_view(done, load_opt_in=False, engine=False):
    v = {k: v for k, v in done_view(done).items() if k != "card_cap"}
    # LFM3 opts into the cache only on the engine arm; validate the exact values in compare.
    if load_opt_in and v.get("cache_capable") is engine:
        v.pop("cache_capable")
    summary = v.get("load_summary")
    if isinstance(summary, dict):
        s = dict(summary)
        for key in ("context", "line"):
            if isinstance(s.get(key), str):
                s[key] = CARD_CAP_TEXT.sub("card <live>", s[key])
        v["load_summary"] = s
    return v


# Note kinds. Only DIFF fails a scenario; UNEXERCISED marks a scenario that did not
# test what its name says (shown in the summary, does not fail it).
DIFF, INTENDED, SPEC_STAT, UNEXERCISED = "diff", "intended", "spec-stat", "unexercised"
# Prompt-side done fields, compared on sampled requests too.
PROMPT_SIDE = ("cached_tokens", "prefill_tokens")
# Scenario -> index of its first follow-up that should reuse a prefix the legacy
# loop drops (another conversation in between, an abort before it).
MORE_REUSE = {"interleaved": 2, "abort_prefill": 1, "abort_decode": 1}


def toks(r):
    """A result's committed token ids, without their positions."""
    ids = (r or {}).get("ids", ())
    if not isinstance(ids, (list, tuple)):
        return []
    return [pair[0] for pair in ids if isinstance(pair, (list, tuple)) and len(pair) == 2]


def valid_id_positions(ids):
    """JSON committed records are nonnegative integer (token id, position) pairs."""
    return (isinstance(ids, list)
            and all(isinstance(pair, list) and len(pair) == 2
                    and type(pair[0]) is int and pair[0] >= 0
                    and type(pair[1]) is int and pair[1] >= 0 for pair in ids))


def history_text(r):
    """The text a multi_turn run resends as the assistant turn (the joined events
    when a result carries no `text`)."""
    return r.get("text", "".join(e[1] for e in r["events"]))


def terminal_eos(r, eos_ids):
    """The request ends on an EOS the engine does not count: the last id is in
    `eos_ids` and the run is past the request's `min_tokens` (below it an EOS is
    an ordinary token). Decided from the request, not the engine's finish_reason."""
    ids = toks(r)
    return bool(ids) and ids[-1] in eos_ids and len(ids) > r.get("min_tokens", 0)


def miscounted(rows, eos_ids):
    """Finished engine requests whose `done.tokens` is not their committed ids
    minus a terminal EOS (intended diff 2: the engine counts the same on the
    resident state and in a lane, HIPF-572). A finished row with a count but no
    ids (the id tap is off) fails: nothing could be checked."""
    def bad(r):
        d = r["done"]
        if d.get("finish_reason") == "aborted" or d.get("tokens") is None:
            return False
        return d["tokens"] != len(toks(r)) - terminal_eos(r, eos_ids)
    return sorted(k for k, r in rows.items() if isinstance(r, dict) and r.get("type") == "done" and bad(r))


def compare(sc, a, b, spec_noise=False, positions=False, eos_ids=(), legacy_cold=False,
            eos_row=False, spec_eos=False, eos_drift=False, load_opt_in=False, require_token_ids=False):
    """Diff two result lists (a = legacy, b = engine). Returns (status, notes);
    notes are [kind, text]; status is diff|unexercised|intended|equal. legacy_cold:
    the legacy loop restarts every turn cold (route key `legacy_cold`), so the
    multi_turn reuse is judged on the engine arm, as MORE_REUSE. eos_row (route
    key `multi_turn_eos_row`): after a turn that stopped on EOS the legacy loop
    keeps one more row of the next prompt than the engine (the template's row
    after the EOS), so the engine reuses exactly one token fewer. eos_drift (route
    key `multi_turn_eos_row_drift`): on such a turn the engine prefills the row
    after the EOS that legacy decoded through its one-row path, so its tokens may
    differ; that turn and the later turns (another history) are not compared.
    spec_eos (route key `legacy_spec_eos`, intended diff 8): the legacy
    speculative window commits and counts the terminal EOS; the engine ends on it
    uncommitted."""
    notes = []
    more_reuse = {**MORE_REUSE, "multi_turn": 1} if legacy_cold else MORE_REUSE
    drift_at = None

    def note(kind, text):
        notes.append([kind, text])
    if len(a) != len(b):
        note(DIFF, f"{len(a)} vs {len(b)} requests")
    for i, (x, y) in enumerate(zip(a, b)):
        # an error outside an abort is a broken scenario, even when both arms agree
        for name, r in (("legacy", x), ("engine", y)):
            if sc != "load" and r["type"] == "error" and not (sc.startswith("abort") and i == 0):
                note(DIFF, f"[{i}] {name} error: {r['done'].get('message')}")
        dx, dy = done_view(x["done"]), done_view(y["done"])
        if sc == "load":
            if load_opt_in and (x["done"].get("cache_capable") is not False
                                or y["done"].get("cache_capable") is not True):
                note(DIFF, "cache_capable must be false on legacy and true on engine")
            if (load_view(x["done"], load_opt_in) != load_view(y["done"], load_opt_in, True)):
                note(DIFF, "loaded envelope differs")
            continue
        if sc.startswith("seeded"):
            for key in PROMPT_SIDE:
                if dx.get(key) != dy.get(key):
                    note(DIFF, f"[{i}] {key}: {dx.get(key)!r} vs {dy.get(key)!r}")
            continue
        for name, row in (("legacy", x), ("engine", y)):
            if (require_token_ids or "ids" in row) and not valid_id_positions(row.get("ids")):
                note(DIFF, f"[{i}] {name} has invalid committed ids or positions")
            if require_token_ids and row["events"] and not toks(row):
                note(DIFF, f"[{i}] {name} has visible events without committed ids")
            if require_token_ids and row["done"].get("finish_reason") != "aborted":
                if type(row["done"].get("tokens")) is not int or row["done"]["tokens"] < 0:
                    note(DIFF, f"[{i}] {name} has no valid token count")
        # the engine count follows its own ids, whatever the legacy arm does (HIPF-903 N1)
        if (require_token_ids or y.get("ids")) and miscounted({i: y}, eos_ids):
            note(DIFF, f"[{i}] engine tokens {dy.get('tokens')} != its ids minus a terminal EOS")
        # coverage, judged on the legacy arm
        if sc == "eos_budget" and i == 0 and dx.get("finish_reason") != "stop":
            note(UNEXERCISED, "the probe hit its budget before EOS")
        if sc == "multi_turn" and i > 0 and not legacy_cold and not dx.get("cached_tokens"):
            note(UNEXERCISED, f"[{i}] turn reused no prefix (cached_tokens {dx.get('cached_tokens')!r})")
        # A retry may recover cold; its success is separate from cached-prefix evidence below.
        normal = all(r["type"] == "done" and r["done"].get("finish_reason") in NORMAL_FINISH for r in (x, y))
        if sc in ("abort_prefill", "abort_decode") and i == 1 and not normal:
            note(DIFF, "[1] retry did not finish normally")
        if drift_at is not None:
            if not normal:
                note(DIFF, f"[{i}] finish_reason {dx.get('finish_reason')} vs {dy.get('finish_reason')} "
                           f"after the EOS-row drift of [{drift_at}]")
                continue
            # the engine still reuses at least the whole prompt of its previous turn
            p = b[i - 1]["done"]
            need = (p.get("cached_tokens") or 0) + (p.get("prefill_tokens") or 0)
            if (dy.get("cached_tokens") or 0) < need:
                note(DIFF, f"[{i}] the engine reused {dy.get('cached_tokens')!r} cached tokens, "
                           f"below the {need}-token prompt of [{i - 1}]")
                continue
            note(INTENDED, f"[{i}] follows the EOS-row drift of [{drift_at}]: not compared")
            continue
        eos_row_turn = False
        # reuse the legacy loop may lack (one live session record): judged on the
        # engine arm; more reuse than legacy over the same prompt is intended
        if sc in more_reuse and i >= more_reuse[sc]:
            cx, cy = dx.get("cached_tokens") or 0, dy.get("cached_tokens") or 0
            if not cy:
                note(UNEXERCISED, f"[{i}] the engine reused no prefix")
            if cy > cx and cx + (dx.get("prefill_tokens") or 0) == cy + (dy.get("prefill_tokens") or 0):
                note(INTENDED, f"[{i}] engine reused {cy} cached tokens, legacy {cx}")
                dx, dy = ({k: v for k, v in d.items() if k not in PROMPT_SIDE} for d in (dx, dy))
        if (eos_row and sc == "multi_turn" and i > 0
                and done_view(a[i - 1]["done"]).get("finish_reason") == "stop"):
            cx, cy = dx.get("cached_tokens") or 0, dy.get("cached_tokens") or 0
            if cx == cy + 1 and cx + (dx.get("prefill_tokens") or 0) == cy + (dy.get("prefill_tokens") or 0):
                note(INTENDED, f"[{i}] engine reused {cy} cached tokens, legacy {cx} (the row after EOS)")
                eos_row_turn = True
                dx, dy = ({k: v for k, v in d.items() if k not in PROMPT_SIDE} for d in (dx, dy))
        if sc == "abort_prefill" and i == 0:
            if any(toks(r) for r in (x, y)):
                note(DIFF, "prefill abort committed token ids")
            if any(r["type"] != "done" for r in (x, y)):
                note(DIFF, "prefill cancel did not return done")
            if dx.get("finish_reason") != "aborted" or dy.get("finish_reason") != "aborted":
                note(UNEXERCISED, f"abort did not land in prefill ({dx.get('finish_reason')} vs {dy.get('finish_reason')})")
            if x["events"] or y["events"]:
                note(UNEXERCISED,
                     f"abort landed after {len(x['events'])}/{len(y['events'])} legacy/engine decode events, not in prefill")
        if sc == "abort_decode" and i == 0:
            cancelled = all(r["type"] == "done" and r["done"].get("finish_reason") == "aborted"
                            for r in (x, y))
            if not cancelled:
                note(DIFF, "decode abort did not land on both arms")
                continue
            for name, row in (("legacy", x), ("engine", y)):
                n, budget = len(row["events"]), row.get("max_tokens")
                if type(budget) is not int or not 8 <= n <= budget // 2:
                    note(UNEXERCISED, f"{name} decode abort landed at {n}/{budget} events")
                if type(budget) is int and n > budget // 2 >= 8 and row.get("abort_send_ms") is not None:
                    # The token triggers the abort before its committed record arrives.
                    stamps = [e["t_ms"] for e in row["timing"] if e["type"] == "committed"]
                    if len(stamps) == n and all(type(v) is int for v in stamps):
                        lag = row["abort_send_ms"] - stamps[7]
                        window = stamps[budget // 2] - stamps[7]
                        if lag > window:
                            note(UNEXERCISED, f"{name} harness lag {lag:.1f} ms exceeded {window} ms decode window")
                        else:
                            note(DIFF, f"{name} decode exceeded the window despite timely abort ({lag:.1f} ms lag)")
            if not toks(x) or not toks(y):
                note(DIFF, "decode abort has no committed token prefix on both arms")
            # the abort lands asynchronously: only the common prefix is compared
            for f, xs, ys in (("events", x["events"], y["events"]), ("ids", toks(x), toks(y))):
                if xs[:len(ys)] != ys[:len(xs)]:
                    note(DIFF, f"{f} diverge before the abort")
            continue
        # the next turn's history is the text: only a changed text and changed ids drift it
        if (eos_drift and eos_row_turn and normal and toks(x) != toks(y)
                and history_text(x) != history_text(y)):
            note(INTENDED, f"[{i}] tokens differ after the EOS row ({x['sha']} vs {y['sha']}): "
                           "legacy decoded the row, the engine prefilled it")
            drift_at = i
            continue
        if x["events"] != y["events"]:
            note(DIFF, f"[{i}] tokens differ ({x['sha']} vs {y['sha']})")
        if sc == "tool_call" and x.get("calls") != y.get("calls"):
            note(DIFF, f"[{i}] tool_calls events differ")
        # Intended diff 8: legacy ids = engine ids + the terminal EOS of a spec
        # window, and each count follows its ids (legacy counts the EOS).
        x_ids = x.get("ids", [])
        y_ids = y.get("ids", [])
        x_ids = x_ids if isinstance(x_ids, list) else []
        y_ids = y_ids if isinstance(y_ids, list) else []
        spec_eos_drop = (spec_eos and terminal_eos(x, eos_ids) and x_ids[:-1] == y_ids
                         and (dx.get("tokens"), dy.get("tokens")) == (len(x_ids), len(x_ids) - 1))
        if toks(x) != toks(y):
            note(INTENDED if spec_eos_drop else DIFF,
                 f"[{i}] token ids differ" + (f" (legacy commits EOS {toks(x)[-1]})" if spec_eos_drop else ""))
        elif x.get("ids", []) != y.get("ids", []):
            # Intended diff 6 (`positions`, Gemma 4 EAGLE only): the engine
            # stamps every committed token with its conversation position;
            # legacy Gemma 4 EAGLE counts from the first generated token.
            note(INTENDED if positions else DIFF, f"[{i}] committed positions differ, token ids equal")
        for key in sorted(set(dx) | set(dy)):
            vx, vy = dx.get(key), dy.get(key)
            if vx == vy:
                continue
            # Intended diff 2: the engine does not count a terminal EOS in
            # `tokens` (resident or lane, HIPF-572). Judged on the ids and the
            # request's `min_tokens`, not the finish reason: a stop string gets no
            # allowance, and neither does an EOS below `min_tokens` (an ordinary token).
            ids = toks(x)
            if (key == "tokens" and ids == toks(y) and terminal_eos(x, eos_ids)
                    and (vx, vy) == (len(ids), len(ids) - 1)):
                note(INTENDED, f"[{i}] tokens {vx}->{vy} (terminal EOS {ids[-1]} not counted)")
            elif key == "tokens" and spec_eos_drop and (vx, vy) == (len(ids), len(ids) - 1):
                note(INTENDED, f"[{i}] tokens {vx}->{vy} (legacy spec window counts EOS {ids[-1]})")
            # Intended diff 3: a stop on the last budget token is `stop`.
            elif key == "finish_reason" and sc == "eos_budget" and (vx, vy) == ("length", "stop"):
                note(INTENDED, f"[{i}] finish_reason length->stop on last budget token")
            elif SPEC.match(key) and spec_noise and key in dx and key in dy:
                note(SPEC_STAT, f"[{i}] {key}: {vx!r} vs {vy!r}")
            else:
                note(DIFF, f"[{i}] {key}: {vx!r} vs {vy!r}")
    kinds = {k for k, _ in notes}
    status = next((k for k in (DIFF, UNEXERCISED, INTENDED) if k in kinds), "equal")
    return status, notes


def first_tokens(rows, k=8):
    hist = {}
    for r in rows:
        for e in r["events"][:k]:
            hist[e[1]] = hist.get(e[1], 0) + 1
    tot = sum(hist.values()) or 1
    return {t: c / tot for t, c in hist.items()}


def sampled_checks(res):
    """Intended diff 1 (per-request RNG): sampled output is not compared bitwise
    across arms. Each arm must reproduce itself, must honour the seed (as many
    distinct sweep outputs as legacy), and the arms' early-token distributions
    must stay close (total variation distance)."""
    out = {}
    for arm in ARMS:
        a, b = res[arm]["seeded_repro"]
        out[f"{arm}_reproducible"] = a["events"] == b["events"]
        out[f"{arm}_distinct"] = len({r["sha"] for r in res[arm]["seeded_sweep"]})
    p, q = first_tokens(res["legacy"]["seeded_sweep"]), first_tokens(res["engine"]["seeded_sweep"])
    out["tvd_first8"] = round(0.5 * sum(abs(p.get(t, 0) - q.get(t, 0)) for t in set(p) | set(q)), 4)
    out["bitwise_equal_across_arms"] = all(
        x["events"] == y["events"] for x, y in zip(res["legacy"]["seeded_sweep"], res["engine"]["seeded_sweep"]))
    return out


def loop_checks(res, route):
    """Every done envelope carries `loop` once an arm emits it at all; the value is
    `legacy` or the arm's own. With expect_engine, require `engine` except for
    declared sampled legacy scenarios. A load whose ack declares
    an engine route (HIPF-631: `engine.ar` or `engine.verify` with `engine: true`) names
    every engine-arm fallback: a legacy done there must carry `fallback`, unless it is
    an abort with an explicit integer zero `completion_tokens`."""
    def zero_token_abort(d):
        return (d.get("finish_reason") == "aborted"
                and type(d.get("completion_tokens")) is int
                and d["completion_tokens"] == 0)
    out, ok = {}, True
    for arm in ARMS:
        dones = []
        for sc, rows in res[arm].items():
            if sc in ("load", "daemon_rc"):
                continue
            completed = [r["done"] for r in rows if r["type"] == "done"]
            dones.extend(completed)
            if arm == "engine" and route.get("expect_engine"):
                if route.get("expect_sampled_legacy") and sc in ("seeded_repro", "seeded_sweep"):
                    ok &= all(d.get("loop") == "legacy" and d.get("fallback") for d in completed)
                else:
                    ok &= all(d.get("loop") == "engine" for d in completed)
        vals = [d.get("loop") for d in dones]
        out[arm] = {str(v): vals.count(v) for v in set(vals)}
        bad = [v for v in vals if v not in (None, "legacy", arm)]
        missing = None in vals and any(v is not None for v in vals)
        eng = ((res[arm].get("load") or [{}])[0].get("done") or {}).get("engine") or {}
        declares = any((eng.get(k) or {}).get("engine") for k in ("ar", "verify"))
        silent = arm == "engine" and declares and any(
            d.get("loop") == "legacy" and not zero_token_abort(d) and not d.get("fallback") for d in dones)
        if silent:
            out[arm]["silent_fallback"] = True
        ok = ok and not bad and not missing and not silent
    return ok, out



def tool_call_checks(res, route):
    """Require the configured structured tool call on both A/B arms."""
    spec = route.get("tool_call")
    if not spec:
        return None
    expected_name, expected_args = spec["expected_name"], spec.get("expected_arguments")
    fails, calls_by_arm = [], {}
    for arm in ARMS:
        rows = res[arm].get("tool_call", [])
        if len(rows) != 1:
            fails.append(f"{arm} emitted {len(rows)} tool-call requests")
            continue
        row, done = rows[0], rows[0]["done"]
        calls = row.get("calls") or []
        if row["type"] != "done" or done.get("finish_reason") != "tool_calls":
            fails.append(f"{arm} did not finish with tool_calls")
        if any(marker in row.get("text", "") for marker in ("<tool_call>", "<function=", "</tool_call>")):
            fails.append(f"{arm} leaked tool-call protocol text into content")
        if not calls:
            fails.append(f"{arm} emitted no tool_calls event")
        if calls != (done.get("calls") or []):
            fails.append(f"{arm} tool_calls event differs from terminal calls")
        if len(calls) != 1 or not isinstance(calls[0], dict):
            fails.append(f"{arm} emitted {len(calls)} calls, expected one")
        else:
            call = calls[0]
            if call.get("name") != expected_name:
                fails.append(f"{arm} called {call.get('name')!r}, expected {expected_name!r}")
            if expected_args is not None and call.get("arguments") != expected_args:
                fails.append(f"{arm} arguments {call.get('arguments')!r} != {expected_args!r}")
        calls_by_arm[arm] = calls
    return {"ok": not fails, "fails": fails, "calls": calls_by_arm}


def judge(res, route, tvd_max, perf=None):
    """All gates over both arms' results. Pure: --self-test drives it with fakes."""
    scenarios = {}
    for sc in res["legacy"]:
        if sc == "daemon_rc":
            continue
        status, notes = compare(sc, res["legacy"][sc], res["engine"][sc], route.get("spec_noise", False),
                                "drafter" in route.get("load", {}), route.get("eos_ids", ()),
                                route.get("legacy_cold", False), route.get("multi_turn_eos_row", False),
                                route.get("legacy_spec_eos", False), route.get("multi_turn_eos_row_drift", False),
                                route.get("load_opt_in", False), route.get("require_token_ids", False))
        scenarios[sc] = {"status": status, "notes": notes}
    if route.get("sampled", True):
        sampled = sampled_checks(res)
        sampled["ok"] = (sampled["legacy_reproducible"] and sampled["engine_reproducible"]
                         and sampled["engine_distinct"] >= sampled["legacy_distinct"]
                         and sampled["tvd_first8"] <= tvd_max)
    else:
        sampled = {"ok": True, "skipped": True}
    required = route.get("require_exercised", ())
    def exercised(sc):
        if sc not in scenarios or any(len(res[arm][sc]) < 2 for arm in ARMS):
            return False
        if sc in ("abort_prefill", "abort_decode"):
            # A cold retry is valid. The general UNEXERCISED result also covers
            # absence of cache reuse after rollback, a separate claim.
            for arm in ARMS:
                aborted, retry = res[arm][sc]
                if aborted["type"] != "done" or aborted["done"].get("finish_reason") != "aborted":
                    return False
                if sc == "abort_prefill" and (aborted["events"] or toks(aborted)):
                    return False
                if sc == "abort_decode":
                    budget = aborted.get("max_tokens")
                    if (type(budget) is not int or not 8 <= len(aborted["events"]) <= budget // 2
                            or not toks(aborted)):
                        return False
                if (retry["type"] != "done" or retry["done"].get("finish_reason") not in NORMAL_FINISH
                        or not toks(retry)):
                    return False
            return True
        return scenarios[sc]["status"] != UNEXERCISED

    missing = [sc for sc in required if not exercised(sc)]
    required_exercised = {"required": list(required), "missing": missing}
    tool_call = tool_call_checks(res, route)
    # G-spec: engine mean tau >= legacy - 1 %; an engine that drops tau fails. On a spec_noise
    # route ~150 windows spread ~1 % sd run to run (HIPF-615), so G-spec is report-only there
    # and the conc k=1 cells (500+ windows each) gate tau.
    taus = {arm: [r["done"]["tau"] for sc in GREEDY if sc in res[arm]
                  for r in res[arm][sc][int(sc.startswith("abort")):] if "tau" in r["done"]] for arm in ARMS}
    g_spec = None
    if taus["legacy"]:
        g_spec = (len(taus["engine"]) == len(taus["legacy"])
                  and statistics.mean(taus["engine"]) >= 0.99 * statistics.mean(taus["legacy"]))
    loop_ok, loops = loop_checks(res, route)
    isolation = {arm: isolation_check(res[arm]) for arm in ARMS if "isolation" in res[arm]}
    g_perf = perf["median"]["g_perf"] if perf else None
    ok = (all(s["status"] != DIFF for s in scenarios.values()) and sampled["ok"]
          and not missing and (tool_call is None or tool_call["ok"])
          and (g_spec is not False or route.get("spec_noise", False))
          and loop_ok and False not in isolation.values() and g_perf is not False
          and res["legacy"]["daemon_rc"] == res["engine"]["daemon_rc"] == 0)
    return {"ok": ok, "scenarios": scenarios, "sampled": sampled, "required_exercised": required_exercised,
            "tool_call": tool_call, "tau": taus, "g_spec": g_spec, "loop_ok": loop_ok, "loop": loops,
            "isolation": isolation, "g_perf": g_perf}


def isolation_check(rows):
    """No state leak: the cold prompt rerun last gives the cold tokens and ids. Judged
    when the rerun prefilled cold or restored the whole prompt; a partial prefix reuse
    is not token-exact with a cold prefill, so it is `unexercised`."""
    c, i = rows["cold"][0], rows["isolation"][0]
    prompt = (c["done"].get("cached_tokens") or 0) + (c["done"].get("prefill_tokens") or 0)
    if 0 < (i["done"].get("cached_tokens") or 0) < prompt:
        return UNEXERCISED
    return (c["events"], c.get("ids", [])) == (i["events"], i.get("ids", []))


def ab_unexercised(j):
    return ([f"scenario {sc} unexercised" for sc, v in j["scenarios"].items() if v["status"] == UNEXERCISED]
            + [f"{arm} isolation was partial" for arm, status in j["isolation"].items()
               if status == UNEXERCISED])


def tap_self_test():
    """The wire tap shows a daemon exit while the client keeps stdin open (HIPF-644)."""
    import select
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        daemon, tap = d / "daemon", d / "tap"
        daemon.write_text('#!/usr/bin/env bash\nIFS= read -r request\necho reply\nexit 71\n')
        tap.write_text(TAP)
        for f in (daemon, tap):
            f.chmod(0o755)
        env = {**os.environ, "TAP_DAEMON": str(daemon), "TAP_OUT": str(d / "wire"), "TAP_FILTER": TAP_FILTER,
               "TAP_LOAD": '{"spec": 3}', "TAP_INVOCATION": "tap-self-test"}
        with subprocess.Popen([str(tap)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as p:
            p.stdin.write(b'{"type": "load"}\n')
            p.stdin.flush()
            out = b""
            while select.select([p.stdout], [], [], 5)[0] and (c := os.read(p.stdout.fileno(), 4096)):
                out += c
            assert out == b"reply\n" and p.wait(timeout=5) == 71, out  # EOF and status before stdin closes
            p.stdin.close()
        assert json.loads((d / "wire.in").read_text()) == {"type": "load", "params": {"spec": 3}}
        assert (d / "wire").read_text() == "reply\n"
        ready = time.monotonic() + 5
        assert sealed_tape(d / "wire", env["TAP_INVOCATION"], ready) == out
        assert json.loads(sealed_tape(d / "wire.in", env["TAP_INVOCATION"], ready)) == {"type": "load", "params": {"spec": 3}}
        # `TAP_IMAGE` goes onto generate frames only; every other line stays byte-equal
        lines = '{"type": "load"}\n{"type":"generate","id":"a"}\n{"type": "abort"}\nnot json\n'
        run = lambda image, load="": subprocess.run([sys.executable, "-c", TAP_FILTER], input=lines, text=True, check=True,
                                                    capture_output=True, env={**env, "TAP_LOAD": load, "TAP_IMAGE": image}).stdout
        assert run("") == lines
        assert run("/x/dog.png") == lines.replace('{"type":"generate","id":"a"}',
                                                   '{"type": "generate", "id": "a", "image": "/x/dog.png"}')
        # a route with `conc.load` and no `conc.image` (EAGLE, DFlash): generate stays byte-equal
        assert run("", '{"spec": 3}') == lines.replace('{"type": "load"}', '{"type": "load", "params": {"spec": 3}}')


def seal_self_test():
    """A tape is accepted only with its seal: late seals wait, missing or wrong ones fail (HIPF-1345)."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        # Teardown slower than the old fixed 5 s window: the daemon closes its output 6 s after stdin EOF.
        daemon, tap = d / "daemon", d / "tap"
        daemon.write_text('#!/usr/bin/env bash\nIFS= read -r request\necho reply\nIFS= read -r eof\nsleep 6\n')
        tap.write_text(TAP)
        for f in (daemon, tap):
            f.chmod(0o755)
        env = {**os.environ, "TAP_DAEMON": str(daemon), "TAP_OUT": str(d / "wire"), "TAP_FILTER": TAP_FILTER,
               "TAP_LOAD": "{}", "TAP_INVOCATION": "seal-self-test"}
        with subprocess.Popen([str(tap)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, env=env) as p:
            p.stdin.write(b'{"type": "load"}\n')
            p.stdin.close()
            start = time.monotonic()
            assert sealed_capture(d / "wire", "seal-self-test") == (b"reply\n", b'{"type": "load"}\n')
            assert time.monotonic() - start > 5, "the seal did not arrive late"
        # Fail closed: a seal that never arrives, another invocation, another digest.
        tape = d / "t.jsonl"
        tape.write_bytes(b"x\n")
        good = hashlib.sha256(b"x\n").hexdigest()

        def refused(seal, text):
            if seal is None:
                Path(f"{tape}.complete").unlink(missing_ok=True)
            else:
                Path(f"{tape}.complete").write_text(seal)
            start = time.monotonic()
            try:
                sealed_tape(tape, "inv", start + 0.2)
            except ValueError as err:
                assert text in str(err), err
            else:
                raise AssertionError(f"{text}: accepted")
            assert time.monotonic() - start < 2  # the wait ends at the deadline
        refused(None, "capture did not complete")
        refused(f"other {good}\n", "invocation differs")
        refused("inv " + "0" * 64 + "\n", "digest differs")
        Path(f"{tape}.complete").write_text(f"inv {good}\n")
        assert sealed_tape(tape, "inv", time.monotonic()) == b"x\n"
        # The two tapes share one wait: the output seal arrives at 0.6 s, the request seal never.
        # A separate wait for each tape would end at 1.6 s, not at 1.0 s. A fake clock replaces `time`.
        # Only the sleeps of sealed_tape move it, so host load cannot delay the seal (HIPF-1949).
        wire = d / "w.jsonl"
        wire.write_bytes(b"y\n")
        Path(f"{wire}.in").write_bytes(b"z\n")
        seal = "inv " + hashlib.sha256(b"y\n").hexdigest() + "\n"
        now = 0.0

        def sleep(s):
            nonlocal now
            if now < 0.6 <= now + s:
                Path(f"{wire}.complete").write_text(seal)
            now += s
        old_time = time
        try:
            globals()["time"] = types.SimpleNamespace(monotonic=lambda: now, sleep=sleep)
            sealed_capture(wire, "inv", wait=1.0)
        except ValueError as err:
            assert "w.jsonl.in: capture did not complete" in str(err), err
        else:
            raise AssertionError("a capture without a request seal was accepted")
        finally:
            globals()["time"] = old_time
        assert 1.0 <= now < 1.1, now


def self_test():
    """GPU-free check of the diff rules and gates (`--self-test`)."""
    def r(text, typ="done", **done):
        return {"type": typ, "events": [["t", c] for c in text], "sha": text, "done": done, "max_tokens": 64}

    def st(sc, a, b, **kw):
        return compare(sc, a, b, **kw)[0]
    same = [r("ab", tokens=3, finish_reason="stop", prefill_ms=1.0)]
    assert st("cold", same, [r("ab", tokens=3, finish_reason="stop", prefill_ms=9.0, loop="engine")]) == "equal"
    assert st("cold", [r("ab", floor={"x_ms": 1, "spec_us_per_token": 12.3, "source": "load-calibrated", "cold_windows": 2, "k": 2})],
              [r("ab", floor={"x_ms": 5, "spec_us_per_token": 14.7, "source": "cache", "cold_windows": 3, "k": 2})]) == "equal"
    assert st("cold", [r("ab", floor={"x_ms": 1, "k": 2})], [r("ab", floor={"x_ms": 1, "k": 3})]) == "diff"
    # Live free-RAM `card_cap` moves between unified-memory processes, while
    # `max_seq` and every static load field stay strictly compared (HIPF-1286).
    assert st("load", [r("", typ="loaded", max_seq=8192, card_cap=16287584,
                         load_summary={"context": "8192 (model 262144, card 16287584)", "line": "card 16287584"})],
              [r("", typ="loaded", max_seq=8192, card_cap=16287429,
                 load_summary={"context": "8192 (model 262144, card 16287429)", "line": "card 16287429"})]) == "equal"
    assert st("load", [r("", typ="loaded", max_seq=8192, card_cap=16287584)],
              [r("", typ="loaded", max_seq=4096, card_cap=16287429)]) == "diff"

    lfm3_legacy = [r("", typ="loaded", arch="lfm3", cache_capable=False)]
    lfm3_engine = [r("", typ="loaded", arch="lfm3", cache_capable=True)]
    assert st("load", lfm3_legacy, lfm3_engine, load_opt_in=True) == "equal"
    assert st("load", lfm3_legacy, lfm3_legacy, load_opt_in=True) == "diff"
    assert st("load", lfm3_engine, lfm3_engine, load_opt_in=True) == "diff"
    assert st("load", lfm3_legacy, lfm3_engine) == "diff"
    assert st("cold", [r("ab", w=[{"t_ms": 1}])], [r("ab", w=[{"t_ms": 2}])]) == "equal"
    assert st("cold", same, [r("ac", tokens=3, finish_reason="stop")]) == "diff"
    # Intended diff 2 needs the terminal id (HIPF-666 repro): a counted EOS
    # (stop or tool_calls) is intended, an uncounted stop-string token is not.
    def ids(*t):
        return [[x, p] for p, x in enumerate(t)]

    id_row = {**r("ab", tokens=2, finish_reason="stop"), "ids": [[1, 0], [2, 1]]}
    assert st("cold", [id_row], [id_row], require_token_ids=True) == "equal"
    empty_ids = {**r("ab", tokens=1, finish_reason="stop"), "ids": []}
    assert st("cold", [empty_ids], [empty_ids], require_token_ids=True) == "diff"
    for bad_ids in ([[True, 0]], [[1, False]], [[-1, 0]], [[1, -1]], [[1]], None):
        invalid = {**id_row, "ids": bad_ids}
        assert st("cold", [invalid], [invalid], require_token_ids=True) == "diff", bad_ids
    eos = {"eos_ids": [9]}
    for fin in ("stop", "tool_calls"):
        legacy = [{**r("ab", tokens=3, finish_reason=fin), "ids": ids(1, 2, 9)}]
        engine = [{**r("ab", tokens=2, finish_reason=fin), "ids": ids(1, 2, 9)}]
        assert st("cold", legacy, engine, **eos) == "intended"
        assert st("cold", legacy, engine) == "diff"  # route declares no EOS id
    legacy = [{**r("ab", tokens=3, finish_reason="stop"), "ids": ids(1, 2, 3)}]
    assert st("cold", legacy, [{**r("ab", tokens=2, finish_reason="stop"), "ids": ids(1, 2, 3)}], **eos) == "diff"
    assert st("cold", same, [r("ab", tokens=2, finish_reason="stop")], **eos) == "diff"  # no ids
    # the allowance is exactly ids -> ids - 1, not any one-token drop
    assert st("cold", [{**r("ab", tokens=2, finish_reason="stop"), "ids": ids(1, 2, 9)}],
              [{**r("ab", tokens=1, finish_reason="stop"), "ids": ids(1, 2, 9)}], **eos) == "diff"
    # an EOS below min_tokens on an engine length finish is counted (HIPF-669 N1)
    eos_len = [{**r("ab", tokens=3, finish_reason="length"), "ids": ids(1, 9, 9), "min_tokens": 3}]
    assert st("cold", eos_len, eos_len, **eos) == "equal"
    assert st("cold", eos_len, [{**eos_len[0], "done": {"tokens": 2, "finish_reason": "length"}}], **eos) == "diff"
    # legacy `length` on its last budget token vs engine `stop`: the EOS still is not counted
    stop9 = {**r("ab", tokens=2, finish_reason="stop"), "ids": ids(1, 2, 9)}
    assert st("eos_budget", [stop9, {**r("ab", tokens=3, finish_reason="length"), "ids": ids(1, 2, 9)}],
              [stop9, stop9], **eos) == "intended"
    # Qwen4 declares two terminators; min_tokens makes the first one ordinary (HIPF-669 S1)
    qwen = {"eos_ids": [248046, 248044]}
    two = ids(9405, 248046, 198, 248044)
    assert st("cold", [{**r("ab", tokens=4, finish_reason="stop"), "ids": two}],
              [{**r("ab", tokens=3, finish_reason="stop"), "ids": two}], **qwen) == "intended"
    # the terminal EOS comes from the request, not the engine finish_reason (HIPF-903 S1):
    # a length finish on a terminal EOS past min_tokens must not count it
    bypass = {**r("ab", tokens=2, finish_reason="length"), "ids": ids(9405, 248046)}
    assert st("cold", [bypass], [bypass], **qwen) == "diff"
    # the allowance needs the last id to be the EOS, not any id (HIPF-903 S2)
    assert st("cold", [{**r("ab", tokens=3, finish_reason="stop"), "ids": ids(9, 2, 3)}],
              [{**r("ab", tokens=2, finish_reason="stop"), "ids": ids(9, 2, 3)}], **eos) == "diff"
    # ... and exactly ids -> ids - 1 (legacy 3, engine 1 and legacy 5, engine 2 are not drops of one)
    assert st("cold", [{**r("ab", tokens=3, finish_reason="stop"), "ids": ids(1, 2, 9)}],
              [{**r("ab", tokens=1, finish_reason="stop"), "ids": ids(1, 2, 9)}], **eos) == "diff"
    assert st("cold", [{**r("ab", tokens=5, finish_reason="stop"), "ids": ids(1, 2, 9)}],
              [{**r("ab", tokens=2, finish_reason="stop"), "ids": ids(1, 2, 9)}], **eos) == "diff"
    # below min_tokens the EOS is an ordinary token: no allowance, and the ids must be equal
    assert st("cold", [{**r("ab", tokens=3, finish_reason="stop"), "ids": ids(1, 2, 9), "min_tokens": 3}],
              [{**r("ab", tokens=2, finish_reason="stop"), "ids": ids(1, 2, 9)}], **eos) == "diff"
    assert st("cold", [{**r("ab", tokens=3, finish_reason="stop"), "ids": ids(1, 2, 9)}],
              [{**r("ab", tokens=2, finish_reason="stop"), "ids": ids(1, 5, 9)}], **eos) == "diff"
    # a correct engine `length` finish on a terminal EOS past min_tokens gets the allowance (HIPF-910 S2)
    assert st("cold", [{**r("ab", tokens=2, finish_reason="length"), "ids": ids(9405, 248046)}],
              [{**r("ab", tokens=1, finish_reason="length"), "ids": ids(9405, 248046)}], **qwen) == "intended"
    # the engine count follows its own ids even when legacy is equal (HIPF-903 N1)
    stop_eos = {**r("ab", tokens=3, finish_reason="stop"), "ids": ids(1, 2, 9)}
    assert st("eos_budget", [stop_eos], [stop_eos], **eos) == "diff"
    assert st("cold", same, [r("ab", tokens=1, finish_reason="stop")]) == "diff"
    assert st("cold", [r("ab", tokens=3, finish_reason="length")],
              [r("ab", tokens=2, finish_reason="length")]) == "diff"
    assert st("cold", same, [r("ab", tokens=3, finish_reason="stop", cached_tokens=4)]) == "diff"
    assert st("cold", same, same + same) == "diff"
    probe = r("ab", tokens=2, finish_reason="stop")
    budget = [probe, r("ab", tokens=2, finish_reason="length")]
    assert st("eos_budget", budget, [probe, r("ab", tokens=2, finish_reason="stop")]) == "intended"
    assert st("cold", budget, [probe, r("ab", tokens=2, finish_reason="stop")]) == "diff"
    assert st("eos_budget", [probe, probe], [probe, r("ab", tokens=2, finish_reason="length")]) == "diff"
    assert st("eos_budget", budget[1:], budget[1:]) == "unexercised"
    err = [r("", "error", message="ctx")]
    assert st("cold", err, err) == "diff"
    assert st("load", [{"done": {"arch": "a", "load_ms": 1}}], [{"done": {"arch": "a", "load_ms": 2}}]) == "equal"
    assert st("load", [{"done": {"arch": "a"}}], [{"done": {"arch": "b"}}]) == "diff"
    # spec counters: exact by default, loose with spec_noise, a dropped field always a diff
    sx, sy = [r("ab", tau=1.2, cycles=4)], [r("ab", tau=0.9, cycles=5)]
    assert st("cold", sx, sy) == "diff"
    assert st("cold", sx, sy, spec_noise=True) == "equal"
    assert st("cold", sx, [r("ab", cycles=5)], spec_noise=True) == "diff"
    # the Glimmer profit ratio is a wall-time ratio; the guard decision stays exact
    assert st("cold", [r("ab", dflash_profit_ratio=0.83)], [r("ab", dflash_profit_ratio=0.82)]) == "equal"
    assert st("cold", [r("ab", dflash_retired=False)], [r("ab", dflash_retired=True)]) == "diff"
    # intended diff 8 (legacy_spec_eos): legacy commits and counts the spec window's terminal EOS
    leg = [{**r("ab", tokens=3, finish_reason="stop"), "ids": ids(1, 2, 9)}]
    eng = [{**r("ab", tokens=2, finish_reason="stop"), "ids": ids(1, 2)}]
    assert st("cold", leg, eng, spec_eos=True, **eos) == "intended"
    assert st("cold", leg, eng, **eos) == "diff"
    assert st("cold", leg, [{**eng[0], "ids": ids(1, 5)}], spec_eos=True, **eos) == "diff"
    assert st("cold", leg, [{**r("ab", tokens=1, finish_reason="stop"), "ids": ids(1, 2)}],
              spec_eos=True, **eos) == "diff"
    assert st("cold", [{**leg[0], "ids": ids(1, 2, 3)}], eng, spec_eos=True, **eos) == "diff"
    # ... only when each count follows its ids: equal, missing or wrong counts are diffs
    assert st("cold", leg, [{**eng[0], "done": {"tokens": 3, "finish_reason": "stop"}}],
              spec_eos=True, **eos) == "diff"
    no_count = [{**leg[0], "done": {"finish_reason": "stop"}}]
    assert st("cold", no_count, [{**eng[0], "done": {"finish_reason": "stop"}}], spec_eos=True, **eos) == "diff"
    lone = [{**r("ab", tokens=1, finish_reason="stop"), "ids": ids(9)}]
    assert st("cold", lone, [{**r("ab", tokens=0, finish_reason="stop"), "ids": []}], spec_eos=True, **eos) == "intended"
    assert st("cold", lone, [{**r("ab", tokens=1, finish_reason="stop"), "ids": []}], spec_eos=True, **eos) == "diff"
    # A cold retry proves recovery, not reuse. A decode cancel needs a real prefix.
    fx = r("x", tokens=1, finish_reason="stop", cached_tokens=3)
    ad = {**r("abcdefgh", finish_reason="aborted"), "ids": ids(*range(1, 9))}
    assert st("abort_decode", [ad, fx], [ad, fx]) == "equal"
    assert st("abort_decode", [ad, fx],
              [{**r("abcdefgX", finish_reason="aborted"), "ids": ids(*range(1, 9))}, fx]) == "diff"
    absent = r("abcdefgh", finish_reason="stop")
    assert st("abort_decode", [absent, fx], [absent, fx]) == "diff"
    late = {**r("x" * 33, finish_reason="aborted"), "ids": ids(*range(33))}
    assert st("abort_decode", [late, fx], [late, fx]) == "unexercised"
    timed = capture_late_abort()
    status, reasons = compare("abort_decode", [late, fx], [timed, fx])
    assert status == UNEXERCISED and any("harness lag" in text for _, text in reasons)
    assert st("abort_decode", [late, fx], [dict(timed, abort_send_ms=80), fx]) == DIFF
    # the window ends at stamps[budget // 2] (320 ms here): a send at 320 ms is still
    # timely, so the overrun is a DIFF; only a later send (321 ms above) is harness lag
    assert st("abort_decode", [late, fx], [dict(timed, abort_send_ms=320), fx]) == DIFF
    early = {**r("x" * 7, finish_reason="aborted"), "ids": ids(*range(7))}
    assert st("abort_decode", [early, fx], [early, fx]) == "unexercised"
    no_prefix = {**ad, "ids": []}
    assert st("abort_decode", [ad, fx], [no_prefix, fx]) == "diff"
    cold_retry = r("x", tokens=1, finish_reason="stop", cached_tokens=0)
    assert st("abort_decode", [ad, cold_retry], [ad, cold_retry]) == "unexercised"
    failed_retry = r("", finish_reason="aborted")
    assert st("abort_decode", [ad, failed_retry], [ad, failed_retry]) == "diff"
    assert st("abort_decode", [ad, r("", "error", message="m")],
              [ad, r("", "error", message="m")]) == "diff"
    cancelled_error = r("", "error", finish_reason="aborted")
    assert st("abort_decode", [cancelled_error, fx], [cancelled_error, fx]) == "diff"
    prefill = r("", finish_reason="aborted")
    assert st("abort_prefill", [prefill, fx], [prefill, fx]) == "equal"
    prefill_commit = {**prefill, "ids": ids(1)}
    assert st("abort_prefill", [prefill_commit, fx], [prefill_commit, fx]) == "diff"
    prefill_missed = r("", finish_reason="stop")
    assert st("abort_prefill", [prefill_missed, fx], [prefill_missed, fx]) == "unexercised"
    prefill_late = r("a", finish_reason="aborted")
    assert st("abort_prefill", [prefill_late, fx], [prefill_late, fx]) == "unexercised"
    assert st("abort_prefill", [cancelled_error, fx], [cancelled_error, fx]) == "diff"
    mt = [r("a", cached_tokens=0), r("b", cached_tokens=0)]
    assert st("multi_turn", mt, mt) == "unexercised"
    assert st("multi_turn", mt, [mt[0], r("b", cached_tokens=0, tokens=-1)]) == "diff"
    mt2 = [r("a", cached_tokens=0), r("b", cached_tokens=0, tokens=3, finish_reason="stop")]
    assert st("multi_turn", mt2, [mt2[0], r("b", cached_tokens=0, tokens=3, finish_reason="stop")]) == "unexercised"
    # sampled requests: tokens free, prompt-side fields exact
    assert st("seeded_sweep", [r("ab", cached_tokens=0)], [r("xy", cached_tokens=0)]) == "equal"
    assert st("seeded_sweep", [r("ab", cached_tokens=0)], [r("xy", cached_tokens=5)]) == "diff"
    # token ids: exact, aborts on the common prefix
    ids = lambda x, i: {**x, "ids": i}
    assert st("cold", [ids(r("ab"), [[1, 0]])], [ids(r("ab"), [[2, 0]])]) == "diff"
    # positions: intended only on a Gemma 4 EAGLE route
    assert st("cold", [ids(r("ab"), [[1, 0]])], [ids(r("ab"), [[1, 5]])]) == "diff"
    assert st("cold", [ids(r("ab"), [[1, 0]])], [ids(r("ab"), [[1, 5]])], positions=True) == "intended"
    assert st("abort_decode", [ids(ad, [[1, 0], [2, 1]]), fx],
              [ids(ad, [[1, 0]]), fx]) == "equal"
    assert st("abort_decode", [ids(ad, [[1, 0], [2, 1]]), fx],
              [ids(ad, [[1, 0], [3, 1]]), fx]) == "diff"
    il = [r("a", cached_tokens=0), r("b", cached_tokens=0), r("c", cached_tokens=5), r("d", cached_tokens=0)]
    assert st("interleaved", il, il) == "unexercised"
    assert st("interleaved", il[:3], il[:3]) == "equal"
    assert st("interleaved", il[:3], il[:2] + [r("c", cached_tokens=4)]) == "diff"
    # the engine's N live records reuse what one legacy record dropped: intended, if the prompt is the same
    lx = il[:2] + [r("c", cached_tokens=0, prefill_tokens=10)]
    assert st("interleaved", lx, il[:2] + [r("c", cached_tokens=6, prefill_tokens=4)]) == "intended"
    assert st("interleaved", lx, il[:2] + [r("c", cached_tokens=6, prefill_tokens=5)]) == "diff"
    assert st("abort_decode", [ad, r("x", tokens=1, finish_reason="stop", cached_tokens=0, prefill_tokens=9)],
              [ad, r("x", tokens=1, finish_reason="stop", cached_tokens=8, prefill_tokens=1)]) == "intended"
    # legacy_cold: a legacy loop that restarts every turn cold; engine multi_turn reuse is intended
    mc = [r("a", cached_tokens=0, prefill_tokens=5), r("b", cached_tokens=0, prefill_tokens=9)]
    mw = [mc[0], r("b", cached_tokens=8, prefill_tokens=1)]
    assert st("multi_turn", mc, mw) == "diff"
    assert st("multi_turn", mc, mw, legacy_cold=True) == "intended"
    # multi_turn_eos_row: after a turn that stopped on EOS, legacy reuses one row more
    ms = [r("a", cached_tokens=0, prefill_tokens=5, finish_reason="stop"), r("b", cached_tokens=8, prefill_tokens=1)]
    m1 = [ms[0], r("b", cached_tokens=7, prefill_tokens=2)]
    assert st("multi_turn", ms, m1) == "diff"
    assert st("multi_turn", ms, m1, eos_row=True) == "intended"
    assert st("multi_turn", ms, [ms[0], r("b", cached_tokens=6, prefill_tokens=3)], eos_row=True) == "diff"
    assert st("multi_turn", mw, [mw[0], r("b", cached_tokens=7, prefill_tokens=2)], eos_row=True) == "diff"
    # multi_turn_eos_row_drift: the turn after the EOS row may decode other tokens; later turns are not compared
    def t(text, fin="length", **done):  # a finished turn with ids
        g = r(text, finish_reason=fin, **done)
        g["ids"] = [[ord(c), i] for i, c in enumerate(text)]
        return g
    e0 = t("a", "stop", cached_tokens=0, prefill_tokens=5)
    m3 = [e0, t("bc", cached_tokens=8, prefill_tokens=1), t("d", cached_tokens=12, prefill_tokens=3)]
    d3 = [e0, t("xy", cached_tokens=7, prefill_tokens=2), t("z", cached_tokens=10, prefill_tokens=6)]
    drift = {"eos_row": True, "eos_drift": True}
    assert st("multi_turn", m3, d3, eos_row=True) == "diff"
    assert st("multi_turn", m3, d3, **drift) == "intended"
    # after the drift the engine reuses at least the whole prompt of its previous turn (9 rows, HIPF-1675 S2)
    assert st("multi_turn", m3, [*d3[:2], t("z", cached_tokens=9, prefill_tokens=7)], **drift) == "intended"
    for cached in (0, 1, 8):
        assert st("multi_turn", m3, [*d3[:2], t("z", cached_tokens=cached, prefill_tokens=16 - cached)],
                  **drift) == "diff"
    # a fourth turn: the need is the engine's previous prompt (16 rows), not legacy's (15) or the drift turn's (9)
    m4 = [*m3, t("e", cached_tokens=17, prefill_tokens=2)]
    for cached, want in ((15, "diff"), (16, "intended")):
        assert st("multi_turn", m4, [*d3, t("w", cached_tokens=cached, prefill_tokens=20 - cached)],
                  **drift) == want
    assert st("multi_turn", m3, [e0, t("xy", cached_tokens=6, prefill_tokens=3), d3[2]], **drift) == "diff"  # not the EOS row
    assert st("multi_turn", m3, [e0, t("bc", cached_tokens=7, prefill_tokens=2), d3[2]], **drift) == "diff"  # equal turn, then a diff
    m3l = [t("a", cached_tokens=0, prefill_tokens=5), *m3[1:]]
    assert st("multi_turn", m3l, [m3l[0], *d3[1:]], **drift) == "diff"  # no EOS before the turn
    # an abort on the drift turn or on a later turn is a diff (HIPF-1665 B1)
    assert st("multi_turn", m3, [e0, t("xy", "aborted", cached_tokens=7, prefill_tokens=2), d3[2]], **drift) == "diff"
    assert st("multi_turn", m3, [*d3[:2], t("z", "aborted", cached_tokens=10, prefill_tokens=6)], **drift) == "diff"
    # ... also an abort on the legacy arm (HIPF-1675 S1)
    assert st("multi_turn", [e0, t("bc", "aborted", cached_tokens=8, prefill_tokens=1), m3[2]], d3, **drift) == "diff"
    assert st("multi_turn", [*m3[:2], t("d", "aborted", cached_tokens=12, prefill_tokens=3)], d3, **drift) == "diff"
    # equal text and ids in other event boundaries resend the same history: turn 2 is compared (HIPF-1665 B2)
    merged = t("bc", cached_tokens=7, prefill_tokens=2)
    merged["events"] = [["t", "bc"]]
    notes = compare("multi_turn", m3, [e0, merged, d3[2]], **drift)[1]
    assert [DIFF, "[1] tokens differ (bc vs bc)"] in notes and [DIFF, "[2] tokens differ (d vs z)"] in notes, notes
    # the drift needs both a changed text and changed ids: either one alone keeps turn 2 compared (HIPF-1675 S1)
    same_text = t("bc", cached_tokens=7, prefill_tokens=2)
    same_text["ids"] = [[1, 0], [2, 1]]
    same_ids = t("xy", cached_tokens=7, prefill_tokens=2)
    same_ids["ids"] = m3[1]["ids"]
    for turn, first in ((same_text, "[1] token ids differ"), (same_ids, "[1] tokens differ (bc vs xy)")):
        notes = compare("multi_turn", m3, [e0, turn, d3[2]], **drift)[1]
        assert [DIFF, first] in notes and [DIFF, "[2] tokens differ (d vs z)"] in notes, notes
    assert st("multi_turn", mc, mc, legacy_cold=True) == "unexercised"
    assert st("multi_turn", mc, [mc[0], r("b", cached_tokens=8, prefill_tokens=2)], legacy_cold=True) == "diff"

    # gates
    def arm(loop=None, tau=1.0, sweep=("abc", "bcd", "cde", "def"), repro=("p", "p"), rc=0, iso="ab"):
        def d(text):
            g = r(text, finish_reason="stop", tokens=len(text), cached_tokens=0, tau=tau, loop=loop)
            g["done"] = {k: v for k, v in g["done"].items() if v is not None}
            return g
        return {"load": [{"done": {"arch": "x"}}], "cold": [d("ab")], "isolation": [d(iso)],
                "seeded_repro": [d(repro[0]), d(repro[1])], "seeded_sweep": [d(s) for s in sweep], "daemon_rc": rc}

    def ok(eng, leg=None, route=None, perf=None):
        return judge({"legacy": leg or arm(), "engine": eng}, route or {}, 0.35, perf)["ok"]

    def gate(sc, legacy_rows, engine_rows, route=None):
        arms = {"legacy": {sc: legacy_rows, "daemon_rc": 0}, "engine": {sc: engine_rows, "daemon_rc": 0}}
        return judge(arms, {"sampled": False, **(route or {})}, 0.35)
    assert ok(arm())
    assert ok(arm(loop="engine"), route={"expect_engine": True})
    split = {"expect_engine": True, "expect_sampled_legacy": True}
    mixed = arm(loop="engine")
    for scenario in ("seeded_repro", "seeded_sweep"):
        for row in mixed[scenario]:
            row["done"].update(loop="legacy", fallback=[{"kind": "spec_to_ar"}, {"kind": "engine_to_legacy"}])
    assert ok(mixed, route=split)
    assert not ok(mixed, route={"expect_engine": True})
    mixed["seeded_repro"][0]["done"].pop("fallback")
    assert not ok(mixed, route=split)
    assert not ok(arm(loop="engine"), route=split)
    assert not ok(arm(rc=1))
    assert not ok(arm(repro=("p", "q")))
    assert not ok(arm(sweep=("xyz", "yzx", "zxy", "xzy")))  # distribution moved
    assert not ok(arm(sweep=("abc",) * 4))  # seed ignored
    assert not ok(arm(sweep=("abc",) * 4), leg=arm(sweep=("abc", "abd", "abe", "abf")))  # seed ignored, tvd 0.25
    assert not ok(arm(tau=0.5))  # exact spec counters
    assert not ok(arm(tau=None), route={"spec_noise": True})
    assert ok(arm(tau=0.5), route={"spec_noise": True})  # report-only; conc k=1 gates tau (HIPF-615)
    assert judge({"legacy": arm(), "engine": arm(tau=0.985)}, {}, 0.35)["g_spec"] is False  # 1 % A/B bound
    assert judge({"legacy": arm(), "engine": arm(tau=0.995)}, {}, 0.35)["g_spec"] is True
    assert not ok(arm(loop="legacy"), route={"expect_engine": True})  # silent fallback
    assert not ok(arm(loop="bogus"))
    assert not ok(arm(), leg=arm(loop="engine"))
    mixed = arm(loop="engine")
    mixed["cold"][0]["done"].pop("loop")
    assert not ok(mixed)
    # Each engine route independently requires a reason for a legacy finish.
    for caps in ({"ar": {"engine": True}, "verify": None},
                 {"ar": {"engine": False}, "verify": {"engine": True, "drafter": "mtp"}}):
        named = arm(loop="engine")
        named["load"][0]["done"]["engine"] = caps
        assert ok(named)
        done = named["cold"][0]["done"]
        done.update(loop="legacy", fallback=[{"kind": "engine_to_legacy", "reason": "x"}])
        assert ok(named)
        done.pop("fallback")
        assert not ok(named)  # silent fallback
    aborted = arm()
    aborted["cold"][0]["done"].update(finish_reason="aborted", completion_tokens=0)
    named["cold"][0]["done"].update(finish_reason="aborted", completion_tokens=0)
    assert ok(named, leg=aborted)  # explicit zero-token abort is exempt
    named["cold"][0]["done"].pop("completion_tokens")
    aborted["cold"][0]["done"].pop("completion_tokens")
    assert not ok(named, leg=aborted)  # missing count is not an exemption
    named["cold"][0]["done"]["completion_tokens"] = 5
    aborted["cold"][0]["done"]["completion_tokens"] = 5
    assert not ok(named, leg=aborted)  # a positive count is not an exemption
    # A load with no engine route (ack `engine: false`) or no ack runs legacy without fallback.
    for ack in ({"engine": {"ar": {"engine": False, "reason": "route lfm_ar has no engine loop"}}}, {}):
        off = arm(loop="legacy")
        off["load"][0]["done"].update(ack)
        assert ok(off), ack
    assert not ok(arm(), perf={"median": {"g_perf": False}})
    assert ok(arm(), perf={"median": {"g_perf": True}})
    assert ok(arm(), perf={"median": {"g_perf": "intended"}})
    chat_date_self_test()
    backpressure_self_test()
    run_perf_self_test()
    tool_call_self_test()
    assert not ok(arm(iso="ax"), leg=arm(iso="ax"))  # state leaked into a later request
    part = arm(iso="ax")
    part["cold"][0]["done"]["prefill_tokens"] = 5
    part["isolation"][0]["done"]["cached_tokens"] = 1  # partial reuse: not judged
    assert isolation_check(part) == UNEXERCISED and ok(part, leg=part)
    part["isolation"][0]["done"]["cached_tokens"] = 5  # the whole prompt restored: judged
    assert isolation_check(part) is False
    retry = ids(r("x", tokens=1, finish_reason="stop", cached_tokens=0), [[42, 0]])
    missing_reuse = gate("multi_turn",
                         [r("a", tokens=1, finish_reason="stop", cached_tokens=0, prefill_tokens=5),
                          r("b", tokens=1, finish_reason="stop", cached_tokens=0, prefill_tokens=5)],
                         [r("a", tokens=1, finish_reason="stop", cached_tokens=0, prefill_tokens=5),
                          r("b", tokens=1, finish_reason="stop", cached_tokens=0, prefill_tokens=5)],
                         {"legacy_cold": True})
    assert missing_reuse["ok"] and ab_unexercised(missing_reuse) == ["scenario multi_turn unexercised"]
    assert not gate("multi_turn", mt, mt, {"legacy_cold": True, "require_exercised": ["multi_turn"]})["ok"]
    for rows in ([late, retry], [early, retry]):
        partial = gate("abort_decode", rows, rows)
        assert partial["ok"] and partial["scenarios"]["abort_decode"]["status"] == UNEXERCISED
        assert not gate("abort_decode", rows, rows, {"require_exercised": ["abort_decode"]})["ok"]
    for cancel in (r("", finish_reason="stop"), r("a", finish_reason="aborted")):
        partial = gate("abort_prefill", [cancel, retry], [cancel, retry])
        assert partial["ok"] and partial["scenarios"]["abort_prefill"]["status"] == UNEXERCISED
        assert not gate("abort_prefill", [cancel, retry], [cancel, retry],
                        {"require_exercised": ["abort_prefill"]})["ok"]
    for scenario, cancel in (("abort_decode", ad), ("abort_prefill", prefill)):
        required = {"require_exercised": [scenario]}
        assert gate(scenario, [cancel, retry], [cancel, retry], required)["ok"]
        for rows in ([cancel], [cancelled_error, retry], [cancel, failed_retry]):
            assert not gate(scenario, rows, rows, required)["ok"]
    failed = gate("abort_decode", [ad, r("", finish_reason="aborted")],
                  [ad, r("", finish_reason="aborted")])
    assert not failed["ok"]
    prefill_commit = ids(r("", finish_reason="aborted"), [[1, 0]])
    assert not gate("abort_prefill", [prefill_commit, retry], [prefill_commit, retry])["ok"]
    assert gate("cold", [id_row], [id_row], {"require_token_ids": True})["ok"]
    visible = ids(r("a", tokens=0, finish_reason="stop"), [])
    assert not gate("cold", [visible], [visible], {"require_token_ids": True})["ok"]
    for bad_ids in ([], [[True, 0]], [[1, False]], [[-1, 0]], [[1, -1]], [[1, 0], [-1, 1]]):
        broken = ids(r("ab", tokens=2, finish_reason="stop"), bad_ids)
        assert not gate("cold", [broken], [broken], {"require_token_ids": True})["ok"]
    part["isolation"][0]["done"]["cached_tokens"] = 1
    part_j = judge({"legacy": part, "engine": part}, {"sampled": False}, 0.35)
    assert part_j["ok"] and ab_unexercised(part_j) == [
        "legacy isolation was partial", "engine isolation was partial"]
    # Exercise the published verdict, not just the judge's partial-coverage list.
    from unittest import mock
    with tempfile.TemporaryDirectory() as tmp:
        route_file = Path(tmp) / "partial.json"
        route_file.write_text(json.dumps({"model": __file__, "sampled": False}))
        argv = [__file__, "--route", str(route_file), "--daemon", __file__, "--out", str(Path(tmp) / "out")]
        rows = dict(part, eos_budget=[id_row])
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(globals(), {"run_arm": lambda *_: rows}), \
                contextlib.redirect_stdout(None):
            try:
                main()
            except SystemExit as exc:
                assert exc.code == 0
        receipt = json.loads((Path(tmp) / "out" / "partial.json").read_text())
        assert receipt["verdict"] == "pass-partial" and "legacy isolation was partial" in receipt["unexercised"]
    tap_self_test()
    seal_self_test()
    conc_self_test()
    perf_self_test()
    batch_occupancy_self_test()
    fixture_sha256_self_test()
    mem_wait_self_test()
    print("self-test ok")


def mem_wait_self_test():
    """The device-memory wait (HIPF-2209): the loader's host-available formula, the back
    condition and the wait loop, on synthetic counters. GPU-free."""
    from unittest import mock
    gib = 1 << 30
    fields = meminfo_bytes("\n".join([
        "MemTotal:       134217728 kB",   # 128 GiB
        "MemFree:          8388608 kB",   # 8 GiB
        "MemAvailable:    25165824 kB",   # 24 GiB
        "Buffers:               0 kB",
        "Cached:          16777216 kB",   # 16 GiB
        "SwapCached:            0 kB",
        "AnonPages:        2097152 kB",   # 2 GiB
        "Slab:             2097152 kB",   # 2 GiB
        "SReclaimable:     1048576 kB",   # 1 GiB
        "KReclaimable:     2097152 kB",   # 2 GiB
        "KernelStack:            0 kB",
        "PageTables:            0 kB",
        "CmaFree:               0 kB",
        "CmaTotal:              0 kB",
    ]))
    assert fields["MemTotal"] == 128 * gib and fields["MemAvailable"] == 24 * gib
    # tracked = 8 + 16 + 2 + 2 + (2 - 1) = 29 GiB; untracked = 128 - 29 - 79 - 4 = 16 GiB
    assert ttm_pool_estimate_bytes(fields, 79 * gib, 32000000) == 16 * gib
    assert ttm_pool_estimate_bytes(fields, 79 * gib, 1000) == 1000 * TTM_PAGE_BYTES  # the cap binds
    assert host_available_bytes(fields, 0, 79 * gib, 32000000) == 40 * gib   # 24 + 16
    assert host_available_bytes(fields, 4 * gib, 79 * gib, 32000000) == 36 * gib  # CMA out
    assert host_available_bytes({"MemTotal": 128 * gib}, 0, 0, 0) is None  # no MemAvailable
    assert zoneinfo_cma_bytes("Node 0, zone DMA\n  cma      0\nNode 0, zone DMA32\n  cma 262144\n") == 262144 * 4096
    base = {"gtt_used": 1 * gib, "host_available": 100 * gib}
    assert not mem_back(base, {"gtt_used": 80 * gib, "host_available": 40 * gib})  # arm resident
    assert mem_back(base, {"gtt_used": 2 * gib, "host_available": 97 * gib})  # back within margins
    assert not mem_back(base, {"gtt_used": 3 * gib, "host_available": 97 * gib})  # GTT margin
    assert not mem_back(base, {"gtt_used": 2 * gib, "host_available": 90 * gib})  # host margin
    # the wait loop over a scripted state sequence, without real sleeping
    saved_baseline = globals().get("_MEM_BASELINE")
    lines = []
    busy = {"gtt_used": 80 * gib, "vram_used": 0, "host_available": 40 * gib,
            "mem_available": 24 * gib, "pool_estimate": 16 * gib, "cards": {}}
    back = dict(busy, gtt_used=2 * gib, host_available=97 * gib)
    try:
        globals()["_MEM_BASELINE"] = base
        states = iter([busy, busy, back])
        with mock.patch.object(time, "sleep", lambda *_: None), \
                mock.patch.dict(globals(), {"device_memory_state": lambda: next(states)}):
            wait_device_memory(limit_s=60, log=lines.append)
        assert len(lines) == 3 and "back=False" in lines[0] and "back=True" in lines[-1], lines
        lines.clear()
        with mock.patch.object(time, "sleep", lambda *_: None), \
                mock.patch.dict(globals(), {"device_memory_state": lambda: busy}):
            wait_device_memory(limit_s=0, log=lines.append)
        assert len(lines) == 2 and "expired" in lines[-1], lines
        lines.clear()
        with mock.patch.dict(os.environ, {"AB_MEM_WAIT": "0"}):
            wait_device_memory(limit_s=60, log=lines.append)
        assert lines == [], lines
        with mock.patch.dict(globals(), {"device_memory_state": lambda: None}):
            wait_device_memory(limit_s=60, log=lines.append)
        assert lines == [], lines
    finally:
        globals()["_MEM_BASELINE"] = saved_baseline


def tool_call_self_test():
    call = {"name": "get_weather", "arguments": {"city": "Paris"}}
    row = {"type": "done", "events": [], "ids": [], "calls": [call], "text": "",
           "done": {"finish_reason": "tool_calls", "calls": [call]}}
    route = {"sampled": False, "tool_call": {"expected_name": "get_weather", "expected_arguments": {"city": "Paris"}}}

    def verdict(legacy, engine):
        return judge({"legacy": {"tool_call": [legacy], "daemon_rc": 0},
                      "engine": {"tool_call": [engine], "daemon_rc": 0}}, route, 0.35)

    assert verdict(row, row)["ok"]
    wrong_name = {"name": "get_forecast", "arguments": {"city": "Paris"}}
    wrong_args = {"name": "get_weather", "arguments": {"city": "Rome"}}
    for wrong in (wrong_name, wrong_args):
        both_wrong = {**row, "calls": [wrong], "done": {**row["done"], "calls": [wrong]}}
        assert not verdict(both_wrong, both_wrong)["ok"]
    markup = {**row, "text": "<tool_call><function=get_weather>"}
    assert not verdict(markup, markup)["ok"]
    no_payload = {**row, "calls": [], "done": {**row["done"], "calls": []}}
    assert not verdict(no_payload, no_payload)["ok"]
    no_terminal = {**row, "done": {"finish_reason": "tool_calls"}}
    assert not verdict(no_terminal, no_terminal)["ok"]
    discordant = {**row, "done": {**row["done"], "calls": [wrong_args]}}
    assert not verdict(discordant, discordant)["ok"]
    wrong_finish = {**row, "done": {**row["done"], "finish_reason": "stop"}}
    assert not verdict(wrong_finish, wrong_finish)["ok"]

    result = {arm: {"tool_call": [row], "daemon_rc": 0} for arm in ARMS}
    assert not judge(result, {**route, "require_exercised": ["multi_turn"]}, 0.35)["ok"]
    aborted = {**row, "done": {"finish_reason": "aborted"}, "calls": []}
    retry = {**row, "done": {"finish_reason": "stop", "tokens": 1}, "ids": [[42, 0]], "calls": []}
    gate = {**route, "require_exercised": ["abort_prefill"]}
    cold = {arm: {**result[arm], "abort_prefill": [aborted, retry]} for arm in ARMS}
    assert judge(cold, gate, 0.35)["ok"]  # normal cold retry is recovery, not reuse proof
    cold["engine"]["abort_prefill"] = [aborted, aborted]
    assert not judge(cold, gate, 0.35)["ok"]


def chat_date_self_test():
    """Each daemon env pins the chat date over a caller value, and a route `env` replaces the pin (HIPF-1557).
    A recorder in place of Daemon takes the env of each A/B, `--batch` and MTP prefill spawn and stops the run at
    its load (HIPF-1559). run_perf_self_test and conc_phases_self_test check the perf daemons and the bench."""
    from unittest import mock
    assert CHAT_DATE == "2026-12-19", CHAT_DATE  # the date of the r6 MiniMax receipts: another date changes their ids
    date = lambda route, arm, ids=True: arm_env(route, arm, ids)["HIPFIRE_CHAT_CURRENT_DATE"]
    dates = []

    class Stop(Exception):
        pass

    pressured = []

    class Recorder:
        def __init__(self, _binary, env, _log_prefix, _timeout, *, backpressure=False):
            dates.append(env.get("HIPFIRE_CHAT_CURRENT_DATE"))
            pressured.append(backpressure)

        def load(self, *_args, **_kwargs):
            raise Stop

        def close(self, note=True):
            return 0

    def spawn_dates(route):
        dates.clear()
        pressured.clear()
        args = argparse.Namespace(daemon="fake", timeout=1)
        for arm in ARMS:
            for site in (run_arm, run_batch):
                with contextlib.suppress(Stop):
                    site(args, route, arm, "unused")
        with contextlib.suppress(Stop):
            run_native_mtp_prefill_sequence(args, route, "unused", "t", True)
        return dates

    old_daemon, old_wait = Daemon, wait_gpu_released
    try:
        globals()["Daemon"], globals()["wait_gpu_released"] = Recorder, lambda *a, **k: None
        with mock.patch.dict(os.environ, {"HIPFIRE_CHAT_CURRENT_DATE": "2026-12-20"}):
            os.environ.pop("HIPFIRE_EMIT_TOKEN_IDS", None)  # a caller value reaches every env: the id check needs none
            assert {date({}, arm, ids) for arm in ARMS for ids in (True, False)} == {CHAT_DATE}
            assert {date({"env": {"HIPFIRE_CHAT_CURRENT_DATE": "2026-12-21"}}, arm) for arm in ARMS} == {"2026-12-21"}
            assert not any("HIPFIRE_EMIT_TOKEN_IDS" in arm_env({}, arm, False) for arm in ARMS), "token_ids=False emits ids"
            route = {"name": "t", "model": "m"}
            assert spawn_dates(route) == [CHAT_DATE] * 5, f"spawn dates {dates}"
            route["env"] = {"HIPFIRE_CHAT_CURRENT_DATE": "2026-12-21"}
            assert spawn_dates(route) == ["2026-12-21"] * 5, f"spawn dates {dates}"
            assert pressured == [False] * 5, f"backpressure {pressured}"
            route["require_exercised"] = ["multi_turn", "abort_prefill"]
            spawn_dates(route)  # no abort_decode: no daemon binds its output
            assert pressured == [False] * 5, f"backpressure {pressured}"
            route["require_exercised"].append("abort_decode")
            spawn_dates(route)  # only the two A/B daemons bound their output
            assert pressured == [True, False, True, False, False], f"backpressure {pressured}"
    finally:
        globals()["Daemon"], globals()["wait_gpu_released"] = old_daemon, old_wait


def capture_late_abort():
    """The reader stalls at token 8. The daemon completes the budget before it sees the abort."""
    from unittest import mock

    budget = 64
    received = 0
    sent_at = {}

    def frames():
        nonlocal received
        for i in range(budget):
            # The reader catches up after commit 33 but before the last commit.
            clock.return_value = max(i * 10, 321 if i >= 7 else 0) * 1_000_000
            received += 1
            yield {"type": "token", "id": "late", "text": "x"}
            received += 1
            yield {"type": "committed", "id": "late", "tok_id": i, "pos": i, "t_ms": i * 10}
        received += 1
        yield {"type": "done", "id": "late", "finish_reason": "aborted"}

    def record_send(message):
        if message.get("type") == "abort":
            sent_at["received"] = received

    daemon = mock.Mock(spec=Daemon)
    with mock.patch.object(time, "monotonic_ns", return_value=0) as clock:
        daemon.recv.side_effect = frames()
        daemon.send.side_effect = record_send
        row = Daemon.generate_many(daemon, [("late", {"max_tokens": budget}, 8)])["late"]
    daemon.send.assert_called_with({"type": "abort", "id": "late", "attempt_id": 1})
    assert len(row["events"]) == len(row["ids"]) == budget
    assert row["abort_send_ms"] == 321
    # The abort goes out as the 8th token event (frame 15, timing[14]) is received,
    # before the next receive (commit 8, timing[15]); that frame arrives at 321 ms.
    assert sent_at.get("received") == 15, f"abort sent after {sent_at.get('received')} receives"
    assert row["timing"][14]["recv_ms"] == 321
    stamps = [e["t_ms"] for e in row["timing"] if e["type"] == "committed"]
    assert len(stamps) == budget and stamps[budget // 2] < row["abort_send_ms"] < stamps[-1]
    return row


def backpressure_self_test():
    """A stalled reader stops a fast daemon inside the abort_decode window (HIPF-2002 B1). The fake daemon
    writes all 256 token/commit pairs at once unless the pipe blocks it, and it reads the abort before each
    pair (no reader thread, so the stop does not depend on thread scheduling); the reader stalls before the
    8th token."""
    fake = "\n".join([
        f"#!{sys.executable}",
        "import json, os, select",
        "buf, pending = b'', []",
        "def poll(block):",
        "    global buf",
        "    while block or select.select([0], [], [], 0)[0]:",
        "        data = os.read(0, 65536)",
        "        if not data:",
        "            raise SystemExit",
        "        *lines, buf = (buf + data).split(b'\\n')",
        "        pending.extend(json.loads(line) for line in lines if line.strip())",
        "        block = False",
        "out = lambda o: os.write(1, (json.dumps(o, separators=(',', ':')) + '\\n').encode())",
        "while True:",
        "    while not pending:",
        "        poll(True)",
        "    m = pending.pop(0)",
        "    if m['type'] == 'unload':",
        "        out({'type': 'unloaded'})",
        "        break",
        "    if m['type'] != 'generate':",
        "        continue",
        "    n, aborted = 0, False",
        "    while n < m['max_tokens'] and not aborted:",
        "        out({'type': 'token', 'id': m['id'], 'text': str(n), 'attempt_id': 1})",
        "        out({'type': 'committed', 'id': m['id'], 'tok_id': n, 'pos': n, 't_ms': n, 'attempt_id': 1})",
        "        n += 1",
        "        poll(False)",
        "        aborted = any(p['type'] == 'abort' for p in pending)",
        "    pending[:] = [p for p in pending if p['type'] != 'abort']",
        "    out({'type': 'done', 'id': m['id'], 'finish_reason': 'aborted' if aborted else 'length', 'attempt_id': 1})",
    ]) + "\n"

    class Stalled(Daemon):
        tokens = 0

        def recv(self):
            e = super().recv()
            if e.get("type") == "token":
                self.tokens += 1
                if self.tokens == 7:
                    time.sleep(0.5)
            return e

    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "fake"
        binary.write_text(fake)
        binary.chmod(0o755)
        d = Stalled(str(binary), dict(os.environ), f"{tmp}/d", 30, backpressure=True)
        try:
            r = d.generate("ad", {"prompt": "x", "max_tokens": 256}, abort_at_token=8)
        finally:
            assert d.close() == 0
        n = len(r["events"])
        assert r["done"].get("finish_reason") == "aborted" and 8 <= n <= 128, f"abort landed at {n}/256 events"


def run_perf_self_test():
    """Exercise the G-perf decision through run_perf with fake daemon data. Rep N of both arms gets the
    same prompt, so the gate pairs the reps: the median of the per-rep engine/legacy ratios must be at
    least 98 %, a gain of any size passes, and one metric cannot offset a loss in the other."""
    from unittest import mock
    rates = {"legacy": ((100.0, 50.0), (103.0, 51.5), (97.0, 48.5)), "engine": ()}

    class FakeDaemon:
        def __init__(self, _binary, env, _log_prefix, _timeout):
            want = route.get("env", {}).get("HIPFIRE_CHAT_CURRENT_DATE", CHAT_DATE)  # a route date replaces the pin
            assert env.get("HIPFIRE_CHAT_CURRENT_DATE") == want, f"the perf daemon env has no chat date {want}"
            assert "HIPFIRE_EMIT_TOKEN_IDS" not in env, "the perf daemon env emits token ids"
            self.arm = env["HIPFIRE_ENGINE_LOOP"]
            self.p = argparse.Namespace(pid=0, returncode=0)
            self.unload_problem = None

        def load(self, *_args, **_kwargs):
            return {"cache_capable": True}

        def generate(self, rid, *_args, **_kwargs):
            if rid == "warm":
                return {"type": "done", "done": {"finish_reason": "length", "cached_tokens": 0}}
            prefill, decode = rates[self.arm][int(rid[4:])]
            return {"type": "done", "done": {"finish_reason": "length", "cached_tokens": 0, "prefill_tokens": 2955,
                                             "prefill_tok_s": prefill, "decode_tok_s": decode}}

        def close(self, note=True):
            return 0

    old_daemon, old_host_state = Daemon, host_state
    try:
        globals()["Daemon"] = FakeDaemon
        globals()["host_state"] = lambda _pid: {}
        with mock.patch.dict(os.environ, {"HIPFIRE_CHAT_CURRENT_DATE": "2026-12-20"}):  # the pin replaces it
            os.environ.pop("HIPFIRE_EMIT_TOKEN_IDS", None)  # a caller value reaches every env: the id check needs none
            args = argparse.Namespace(perf_reps=3, daemon="fake", timeout=1)
            route = {"name": "self-test", "model": "fake", "perf_decode_gain": True}
            for engine, expected in (
                (((103.0, 53.0), (104.0, 54.0), (102.0, 52.0)), "intended"),
                (((98.0, 49.0), (99.0, 50.0), (97.0, 48.0)), True),
                # decode median ratio is 101 %: a gain under 102 % is True, not "intended"
                (((103.0, 50.5), (104.0, 52.0), (102.0, 49.0)), True),
                # a gain of x3 on both metrics passes
                (((300.0, 150.0), (309.0, 154.5), (291.0, 145.5)), "intended"),
                # all three reps under 98 % (97.996, 100.9 and 94.0 of legacy 100, 103 and 97): the median ratio is 97.96 %
                (((97.996, 53.0), (100.9, 55.0), (94.0, 54.0)), False),
                # prefill gains, decode median ratio is 97.09 %: one metric cannot offset the other
                (((103.0, 48.998), (104.0, 50.0), (102.0, 45.0)), False),
            ):
                rates["engine"] = engine
                median = run_perf(args, route, "unused")["median"]
                assert median["g_perf"] == expected, (engine, median)
            rates["engine"] = ((97.9996, 53.0), (97.9996, 54.0), (110.0, 55.0))
            median = run_perf(args, route, "unused")["median"]
            assert median["g_perf"] is False, median
            assert median["prefill_tok_s_delta_pct"] == -2.0004, median
            # one rep under 98 %, two over: the median of the paired ratios is +1.0268 %, so the gate passes. The
            # arm medians (97.996 against 100) would fail it. The receipt keeps the paired deltas to four decimals.
            rates["engine"] = ((97.996, 53.0), (110.0, 55.0), (97.996, 54.0))
            median = run_perf(args, route, "unused")["median"]
            assert median["g_perf"] == "intended", median
            assert median["prefill_tok_s_delta_pct"] == 1.0268, median
            assert median["paired_delta_pct"] == {"prefill_tok_s": [-2.004, 6.7961, 1.0268],
                                                  "decode_tok_s": [6.0, 6.7961, 11.3402]}, median
            route["env"] = {"HIPFIRE_CHAT_CURRENT_DATE": "2026-12-21"}  # FakeDaemon wants it at both perf daemons
            run_perf(args, route, "unused")
            # PERF_EPS: 41.16 / 42.0 is 0.9799999999999999, one ulp under 98 %, and it passes
            assert perf_ok({"prefill_tok_s": 1.0, "decode_tok_s": 1.0}, {"prefill_tok_s": 41.16 / 42.0, "decode_tok_s": 1.0}) is True
    finally:
        globals()["Daemon"], globals()["host_state"] = old_daemon, old_host_state


def conc_self_test():
    # wire parsing: warmups skipped, k from the sample number, turn from attempt_id
    order = bench_order(["stateless", "multiturn"], [1, 4], 2)
    assert order[:3] == [("stateless", 1), ("stateless", 4), ("stateless", 1)] and order[4] == ("multiturn", 1)
    w = [
        {"type": "token", "id": "bench-noslots-2-W1-0", "attempt_id": 1, "text": "w"},
        {"type": "done", "id": "bench-noslots-2-W1-0", "attempt_id": 1},
        {"type": "token", "id": "bench-noslots-2-Q1-3", "attempt_id": 1, "text": "a"},
        {"type": "committed", "id": "bench-noslots-2-Q1-3", "attempt_id": 1, "tok_id": 7, "pos": 9, "t_ms": 1},
        {"type": "done", "id": "bench-noslots-2-Q1-3", "attempt_id": 1, "cached_tokens": 0},
        {"type": "done", "id": "bench-noslots-5-Q1-3", "attempt_id": 1},
        {"type": "token", "id": "bench-noslots-5-Q1-3", "attempt_id": 2, "text": "b"},
        {"type": "done", "id": "bench-noslots-5-Q1-3", "attempt_id": 2, "cached_tokens": 4}, None]
    got = wire_requests(w, order, {("bench-noslots-2-Q1-3", 1): 0, ("bench-noslots-5-Q1-3", 1): 0,
                                  ("bench-noslots-5-Q1-3", 2): 0})
    assert sorted(got) == ["multiturn/1/1/3/0", "multiturn/1/1/3/1", "stateless/4/1/3/0"], got
    # the generate frame's min_tokens reaches the row: an EOS below it is an ordinary token (HIPF-910 S1)
    rid = "bench-batch-1-Q1-0"
    gen = {"type": "generate", "id": rid, "attempt_id": 1, "max_tokens": 4, "min_tokens": 4}
    tape = [{"type": "committed", "id": rid, "attempt_id": 1, "tok_id": t, "pos": p}
            for p, t in enumerate((9405, 248046, 198, 248046))]
    tape.append({"type": "done", "id": rid, "attempt_id": 1, "tokens": 4, "finish_reason": "length"})
    held = wire_requests(tape, [("stateless", 1)], wire_submissions([gen]))
    assert miscounted(held, [248046]) == []
    # a frame without min_tokens counts 0; min 3 on the same 4 ids makes the last id terminal
    for frame in ({k: v for k, v in gen.items() if k != "min_tokens"}, {**gen, "min_tokens": 0}, {**gen, "min_tokens": 3}):
        assert len(miscounted(wire_requests(tape, [("stateless", 1)], wire_submissions([frame])), [248046])) == 1, frame
    # the route's `conc.image` must be on every generate frame, and only there (HIPF-2050)
    assert wire_submissions([{**gen, "image": "/x/dog.png"}], "/x/dog.png") == {(rid, 1): 4}
    for frame, image in ((gen, "/x/dog.png"), ({**gen, "image": "/x/dog.png"}, None), ({**gen, "image": "/y.png"}, "/x/dog.png")):
        try:
            wire_submissions([frame], image)
        except ValueError as err:
            assert "image" in str(err), err
        else:
            raise AssertionError(f"accepted {frame} for image {image}")
    assert got["stateless/4/1/3/0"]["ids"] == [[7, 9]] and got["stateless/4/1/3/0"]["text"] == "a"
    # metrics: tok/s over the sample wall, TTFT from t_send (queue wait included)
    s = lambda t_send, t_first, t_end, tokens: {"t_send": t_send, "t_first": t_first, "t_end": t_end,
                                                 "tokens": tokens, "ok": True}
    m = cell_metrics({"status": "ok", "k": 2, "rejected_samples": [], "samples": [
        {"overlap": {}, "streams": [s(0, 1, 3, 11), s(0, 2, 4, 11)]}]})
    assert (m["out_tok_s"], m["ttft_p50_ms"], m["tpot_p50_ms"]) == (5.5, 1500.0, 200.0), m
    assert abs(pctl([1, 2, 3, 4], 0.99) - 3.97) < 1e-9

    # gates
    def req(text="ab", cached=0, tau=None, loop="engine", typ="done"):
        done = {k: v for k, v in (("cached_tokens", cached), ("tau", tau), ("loop", loop)) if v is not None}
        done["finish_reason"] = "length"
        return result(typ, [["t", c] for c in text], [[ord(c), i] for i, c in enumerate(text)], None, 0, done)
    assert conc_load_ack([{"type": "done"}, {"type": "loaded", "arch": "gemma4",
                                               "continuous_batch_route": "greedy",
                                               "continuous_batch_exact": True,
                                               "continuous_batch_exact_greedy": False,
                                               "continuous_batch_nonexact": True, "extra": 1}]) == {
        "arch": "gemma4", "continuous_batch_route": "greedy", "continuous_batch_exact": True,
        "continuous_batch_exact_greedy": False, "continuous_batch_nonexact": True}
    assert conc_load_ack([{"type": "loaded", "continuous_batch_exact_greedy": False},
                          {"type": "loaded", "continuous_batch_exact_greedy": True}]) == {
        "continuous_batch_exact_greedy": False}


    def conc_arm(loop, backend, tok_s=30.0, ttft=1000.0, k4=None, cached=5, tau=None, rc=0, stamp=None, mt4=None):
        reqs, stamp = {}, stamp or loop
        for wl in ("stateless", "multiturn"):
            for k in (1, 4):
                reqs[f"{wl}/{k}/1/0/0"] = req(tau=tau, loop=stamp)
                if wl == "multiturn":
                    reqs[f"{wl}/{k}/1/0/1"] = req("cd", cached=cached, tau=tau, loop=stamp)
        if k4:
            reqs["stateless/4/1/0/0"] = k4
        if mt4:
            reqs["multiturn/4/1/0/1"] = mt4
        cells = {f"{wl}/{k}": {"out_tok_s": tok_s, "ttft_p50_ms": ttft, "ttft_p99_ms": ttft,
                              "samples": 1, "serialized_samples": 0}
                 for wl in ("stateless", "multiturn") for k in (1, 4)}
        arm = {"loop": loop, "backend": backend, "rc": rc, "cells": cells, "reqs": reqs}
        if backend == "batch":
            arm["load_ack"] = {"continuous_batch_exact_greedy": False}
        return arm

    def cj(eng=None, leg=None, batch=None, c=None, expect=True):
        config = {"k": "1,4", "runs": 1, "args": ["--num-prompts", "1"],
                  **({"target": ["legacy", "batch"]} if c is None else c)}
        arms = {"legacy-noslots": leg or conc_arm("legacy", "noslots"),
                "engine-noslots": eng or conc_arm("engine", "noslots")}
        if batch is not None or config.get("target") == ["legacy", "batch"]:
            # The legacy concurrency results need not be row-exact.
            arms["legacy-batch"] = batch or conc_arm("legacy", "batch", tok_s=60.0, ttft=900.0,
                                                    k4=req("XY", loop="legacy"))
        return judge_conc(arms, config, expect)
    good = conc_arm("engine", "noslots", tok_s=61.0, ttft=900.0)
    assert cj(eng=good)["ok"], cj(eng=good)
    config = {"k": "1,4", "runs": 1, "args": ["--num-prompts", "1"], "target": ["legacy", "batch"]}
    assert cj(eng=good, c=config)["ok"]
    for arm, loop, backend in (("eng", "engine", "noslots"), ("leg", "legacy", "noslots"),
                               ("batch", "legacy", "batch")):
        incomplete = conc_arm(loop, backend, tok_s=61.0, ttft=900.0)
        incomplete["cells"].pop("stateless/4")
        verdict = cj(**({"eng": good} | {arm: incomplete}), c=config)
        assert not verdict["ok"] and f"{loop}-{backend}: missing cells stateless/4" in verdict["fails"], verdict
    missing = copy.deepcopy(good)
    missing["cells"] = {k: v for k, v in missing["cells"].items() if not k.endswith("/4")}
    missing["reqs"] = {k: v for k, v in missing["reqs"].items() if k.split("/")[1] != "4"}
    verdict = cj(eng=missing, c=config)
    assert not verdict["ok"] and "engine-noslots: expected requests missing 3" in verdict["fails"], verdict
    empty = copy.deepcopy(good)
    empty["cells"]["stateless/1"]["samples"] = 0
    verdict = cj(eng=empty, c=config)
    assert "engine-noslots: cells without samples stateless/1" in verdict["fails"], verdict
    assert "stateless/1" not in verdict["cells"]["engine-noslots"], verdict
    tau_arms = {f"{loop}-noslots": conc_arm(loop, "noslots", tau=2.0) for loop in ("legacy", "engine")}
    for arm in tau_arms.values():
        del arm["reqs"]["multiturn/1/1/0/1"]
    verdict = judge_conc(tau_arms, {**config, "target": None}, True)
    engine = verdict["engine"]["engine-noslots"]
    assert not verdict["ok"] and "multiturn/1" not in engine["tau"] and "multiturn/1" not in engine["g_spec"], verdict
    target = conc_arm("legacy", "batch", tok_s=60.0, ttft=900.0)
    del target["reqs"]["stateless/4/1/0/0"]
    assert "engine-noslots: expected requests missing 1" in cj(eng=good, batch=target, c=config)["fails"]
    key = "stateless/1/1/0/0"
    for arm, backend in (("leg", "noslots"), ("batch", "batch")):
        damaged = conc_arm("legacy", backend, tok_s=60.0, ttft=900.0)
        damaged["reqs"][key]["done"]["loop"] = "engine"
        verdict = cj(eng=good, c=config, **{arm: damaged})
        assert not verdict["ok"] and verdict["fails"] == [
            f"legacy-{backend}: wrong loop stamp 1 (first {key})"], verdict

    # `gate_arms` judges a legacy lane arm like an engine arm; `require_lane_exec` needs a lane-run request
    # in each k>1 cell, so tokens equal to ref cannot come from singletons alone (HIPF-2050)
    def stateless(arm):
        arm["reqs"] = {k: x for k, x in arm["reqs"].items() if k.startswith("stateless/")}
        arm["cells"] = {k: x for k, x in arm["cells"].items() if k.startswith("stateless/")}
        return arm

    def lane_arm(text="ab", executed=True):
        arm = stateless(conc_arm("legacy", "batch"))
        k4 = arm["reqs"]["stateless/4/1/0/0"] = req(text, loop="legacy")
        k4["done"]["continuous_batch"] = {"executed": executed}
        return arm
    gate = {"k": "1,4", "workloads": ["stateless"], "runs": 1, "args": ["--num-prompts", "1"],
            "arms": [["legacy", "noslots"], ["legacy", "batch"]], "gate_arms": [["legacy", "batch"]],
            "require_lane_exec": True}

    def gj(batch, c=gate):
        arms = {"legacy-noslots": stateless(conc_arm("legacy", "noslots")), "legacy-batch": batch}
        return judge_conc(arms, c, False)
    verdict = gj(lane_arm())
    assert verdict["ok"] and verdict["engine"]["legacy-batch"]["lane_exec"] == {"stateless/4": 1}, verdict
    verdict = gj(lane_arm(executed=False))
    assert verdict["fails"] == ["legacy-batch: no request executed in a lane 1"], verdict
    verdict = gj(lane_arm("XY"))
    assert verdict["fails"] == ["legacy-batch: C1 != CN 1", "legacy-batch: tokens != ref 1"], verdict
    ungated = {k: x for k, x in gate.items() if k != "gate_arms"}  # the legacy arm is no gate arm: nothing judges it
    verdict = gj(lane_arm("XY", executed=False), ungated)
    assert verdict["ok"] and verdict["unexercised"] == ["require_lane_exec: no gated batch arm"], verdict
    # the singleton fallback emits no `continuous_batch` at all (HIPF-1625 run 1): that is no lane execution
    singleton = lane_arm()
    del singleton["reqs"]["stateless/4/1/0/0"]["done"]["continuous_batch"]
    verdict = gj(singleton)
    assert verdict["fails"] == ["legacy-batch: no request executed in a lane 1"], verdict
    # a gated legacy arm satisfies `require_overlap` and leaves the reference baselines
    verdict = gj(lane_arm(), {**gate, "require_overlap": True})
    assert verdict["ok"] and verdict["unexercised"] == [], verdict
    assert "legacy-batch" not in verdict["reference_c1_ne_cn"], verdict
    no_evidence = lane_arm()
    del no_evidence["cells"]["stateless/4"]["serialized_samples"]
    verdict = gj(no_evidence, {**gate, "require_overlap": True})
    assert "stateless/4" not in verdict["cells"]["legacy-batch"], verdict
    # an engine noslots arm runs singletons by design: `require_lane_exec` neither judges nor counts it
    noslot_arms = {"legacy-noslots": stateless(conc_arm("legacy", "noslots")),
                   "engine-noslots": stateless(conc_arm("engine", "noslots"))}
    noslots = {**gate, "arms": [["legacy", "noslots"], ["engine", "noslots"]]}
    del noslots["gate_arms"]
    verdict = judge_conc(noslot_arms, noslots, False)
    assert verdict["ok"] and verdict["unexercised"] == ["require_lane_exec: no gated batch arm"], verdict

    meta = {"id": "bench-batch-1-Q1-0", "attempt_id": 1}
    terminal = {"type": "done", **meta, "loop": "legacy", "finish_reason": "length"}
    error = {"type": "error", **meta, "message": "request failed"}
    submitted = {(meta["id"], 1): 0, (meta["id"], 2): 0}
    def parsed(*frames):
        return wire_requests(frames, [("stateless", 1)], submitted)

    for rid in ("bench-batch-01-Q1-0", "bench-noslots-1-Q1-0"):
        alternate = {**terminal, "id": rid}
        assert not parsed(alternate)
        assert parsed(alternate, terminal) == parsed(terminal)
    control = {"type": "error", "id": meta["id"], "message": "control failed"}
    for frame in (control, *({**control, "attempt_id": v} for v in (None, "1", True, 1.0, -1, 1 << 64))):
        assert not parsed(frame)
        rows = parsed(frame, terminal)
        assert rows[key]["type"] == "done" and not rows[key].get("duplicate_terminal"), rows
    for first in (error, terminal):
        damaged = conc_arm("legacy", "batch", tok_s=60.0, ttft=900.0)
        damaged["reqs"].update(parsed(first, terminal))
        verdict = cj(eng=good, batch=damaged, c=config)
        assert not verdict["ok"] and f"legacy-batch: duplicate terminals 1 (first {key})" in verdict["fails"], verdict
        if first is error:
            assert damaged["reqs"][key]["done"]["message"] == "request failed"
            assert f"legacy-batch: incomplete requests 1 (first {key})" in verdict["fails"]
    next_token = {"type": "committed", **meta, "attempt_id": 2, "tok_id": 9, "pos": 17}
    next_terminal = {**terminal, "attempt_id": 2}
    early = {**error, "attempt_id": 2}
    assert "stateless/1/1/0/1" not in parsed(error, next_terminal)
    turns = parsed(early, {**next_token, "tok_id": 999}, terminal, next_token, terminal, next_terminal)
    assert turns["stateless/1/1/0/1"]["ids"] == [[9, 17]]
    assert not turns["stateless/1/1/0/1"].get("duplicate_terminal")
    frames = [terminal, early, next_token, next_terminal]
    turn2 = "stateless/1/1/0/1"
    assert wire_requests(frames, [("stateless", 1)], submitted, {1, 3, 4})[turn2]["ids"] == [[9, 17]]
    row = wire_requests(frames, [("stateless", 1)], submitted, {1, 2})[turn2]
    assert row["type"] == "error" and row["duplicate_terminal"]
    for arm, loop, backend, typ, finish in (
        ("batch", "legacy", "batch", "error", "length"),
        ("leg", "legacy", "noslots", "done", None),
        ("eng", "engine", "noslots", "done", "aborted"),
    ):
        damaged = conc_arm(loop, backend, tok_s=61.0, ttft=900.0)
        damaged["reqs"][key]["type"] = typ
        damaged["reqs"][key]["done"]["finish_reason"] = finish
        verdict = cj(**({"eng": good} | {arm: damaged}), c=config)
        assert not verdict["ok"] and any(f.startswith(f"{loop}-{backend}: incomplete requests 1")
                                         and key in f for f in verdict["fails"]), verdict
    legacy_only = {"legacy-noslots": conc_arm("legacy", "noslots")}
    legacy_grid = {**config, "arms": [["legacy", "noslots"]], "target": None}
    assert judge_conc(legacy_only, legacy_grid, False)["ok"]
    assert not judge_conc(legacy_only, legacy_grid, True)["ok"]
    assert not cj()["ok"]  # serialized engine: below the fn-lanes target
    assert cj(c={})["ok"]  # no target: correctness gates only
    # tok_tol_pct loosens out tok/s only, never TTFT (HIPF-642)
    slow = {"target": ["legacy", "batch"], "tok_tol_pct": 10.0}
    assert not cj(eng=conc_arm("engine", "noslots", tok_s=55.0, ttft=900.0))["ok"]
    assert cj(eng=conc_arm("engine", "noslots", tok_s=55.0, ttft=900.0), c=slow)["ok"]
    assert not cj(eng=conc_arm("engine", "noslots", tok_s=55.0, ttft=950.0), c=slow)["ok"]
    # D55a (board report HIPF-2263, HIPF-1878): with `p99_self_gate` the target p99 compares
    # the engine with itself (same-session previous qualified build, +tol) under the absolute
    # cap, never with legacy-batch; p50 and out tok/s stay against the target arm
    def p99_arm(p99, tok_s=61.0, ttft=900.0):
        arm = conc_arm("engine", "noslots", tok_s=tok_s, ttft=ttft)
        for cell in ("stateless/4", "multiturn/4"):
            arm["cells"][cell]["ttft_p99_ms"] = p99
        return arm
    low_ref = conc_arm("legacy", "batch", tok_s=60.0, ttft=900.0)
    for cell in ("stateless/4", "multiturn/4"):
        low_ref["cells"][cell]["ttft_p99_ms"] = 100.0
    d55a = {"target": ["legacy", "batch"],
            "p99_self_gate": {"cap_ms": {"4": 537.0},
                              "prev_engine_p99_ms": {"stateless/4": 460.0, "multiturn/4": 460.0},
                              "prev_engine_receipts": 2}}
    # 465 ms: under the 537 ms cap and within +2 % of the 460 ms same-session baseline, while
    # the legacy-batch p99 is 100 ms — the old rule fails this cell, D55a passes it
    verdict = cj(eng=p99_arm(465.0), batch=low_ref, c=d55a)
    assert verdict["ok"], verdict
    assert verdict["engine"]["engine-noslots"]["target_p99_self"]["stateless/4"] == {
        "measured_ms": 465.0, "cap_ms": 537.0, "prev_engine_ms": 460.0, "prev_engine_receipts": 2}, verdict
    # over the cap fails on its own (baseline 600 ms: 540 <= 612 but 540 > 537)
    over_cap = {**d55a, "p99_self_gate": {"cap_ms": {"4": 537.0},
                                          "prev_engine_p99_ms": {"stateless/4": 600.0, "multiturn/4": 600.0},
                                          "prev_engine_receipts": 2}}
    assert not cj(eng=p99_arm(540.0), batch=low_ref, c=over_cap)["ok"]
    # over the same-session baseline fails on its own (470 > 460 * 1.02, under the cap)
    assert not cj(eng=p99_arm(470.0), batch=low_ref, c=d55a)["ok"]
    # a cell with no cap entry or no same-session baseline is unexercised, not failed
    no_cap = {**d55a, "p99_self_gate": {"cap_ms": {},
                                        "prev_engine_p99_ms": d55a["p99_self_gate"]["prev_engine_p99_ms"],
                                        "prev_engine_receipts": 2}}
    verdict = cj(eng=p99_arm(465.0), batch=low_ref, c=no_cap)
    assert verdict["ok"] and any("no D55a p99 cap configured for k=4" in u
                                 for u in verdict["unexercised"]), verdict
    no_prev = {**d55a, "p99_self_gate": {"cap_ms": {"4": 537.0}, "prev_engine_p99_ms": {"stateless/4": 460.0},
                                         "prev_engine_receipts": 2}}
    verdict = cj(eng=p99_arm(465.0), batch=low_ref, c=no_prev)
    assert verdict["ok"] and any("multiturn/4" in u and "previous-engine" in u
                                 for u in verdict["unexercised"]), verdict
    # a baseline from fewer than 2 same-session receipts is not a valid gate (board ruling
    # on HIPF-1880, 2027-01-01T23:35Z): the clause is unexercised, not passed and not failed
    one_receipt = {**d55a, "p99_self_gate": {**d55a["p99_self_gate"], "prev_engine_receipts": 1}}
    verdict = cj(eng=p99_arm(465.0), batch=low_ref, c=one_receipt)
    assert verdict["ok"] and any("from 1 same-session receipt(s)" in u and "at least 2" in u
                                 for u in verdict["unexercised"]), verdict
    no_count = {**d55a, "p99_self_gate": {k: v for k, v in d55a["p99_self_gate"].items()
                                          if k != "prev_engine_receipts"}}
    verdict = cj(eng=p99_arm(465.0), batch=low_ref, c=no_count)
    assert verdict["ok"] and any("from 1 same-session receipt(s)" in u
                                 for u in verdict["unexercised"]), verdict
    # without the opt-in the p99 clause still compares against the target arm
    assert not cj(eng=p99_arm(465.0), batch=low_ref)["ok"]
    # the baseline helper takes the per-cell median over the same-session receipts
    r1 = {"cells": {"engine-batch": {"stateless/4": {"ttft_p99_ms": 460.0},
                                     "stateless/1": {"ttft_p99_ms": None}}}}
    r2 = {"cells": {"engine-batch": {"stateless/4": {"ttft_p99_ms": 480.0}, "multiturn/4": {}}}}
    assert prev_engine_p99_baseline([r1, r2]) == {"prev_engine_p99_ms": {"stateless/4": 470.0},
                                                  "prev_engine_receipts": 2}
    assert prev_engine_p99_baseline([r1]) == {"prev_engine_p99_ms": {"stateless/4": 460.0},
                                              "prev_engine_receipts": 1}
    c1 = cj(eng=conc_arm("engine", "noslots", k4=req("ax")),
            leg=conc_arm("legacy", "noslots", k4=req("ax", loop="legacy")), c={})
    assert c1["fails"] == ["engine-noslots: C1 != CN 1"], c1["fails"]
    assert not cj(eng=conc_arm("engine", "noslots", k4=req("ax")), c={})["ok"]  # != ref
    bad_ids = req()
    bad_ids["ids"] = [[0, 0]]
    assert not cj(eng=conc_arm("engine", "noslots", k4=bad_ids), c={})["ok"]
    assert not cj(eng=conc_arm("engine", "noslots", stamp="legacy"), c={})["ok"]  # silent fallback
    assert cj(eng=conc_arm("engine", "noslots", stamp="legacy"), c={}, expect=False)["ok"]
    assert not cj(eng=conc_arm("engine", "noslots", k4=req(typ="error")), c={})["ok"]
    assert not cj(eng=conc_arm("engine", "noslots", cached=4), c={})["ok"]  # reuses less than legacy
    assert cj(eng=conc_arm("engine", "noslots", cached=9), c={})["ok"]
    unex = cj(eng=conc_arm("engine", "noslots", cached=0), leg=conc_arm("legacy", "noslots", cached=0), c={})
    assert unex["ok"] and unex["unexercised"]
    rr = {"require_reuse": True, "k": "1,4", "runs": 1, "args": ["--num-prompts", "1"]}
    zero = cj(eng=conc_arm("engine", "noslots", cached=0), leg=conc_arm("legacy", "noslots", cached=0),
              c=rr)
    assert zero["fails"] == ["engine-noslots: follow-up reused 0 4"], zero["fails"]
    # require_reuse is strict on each request and on ref too, never exempts (Loki HIPF-639 S2)
    assert cj(c=rr)["ok"], cj(c=rr)
    one = conc_arm("engine", "noslots")
    one["reqs"]["multiturn/4/1/0/1"] = req("cd", cached=0)
    assert "engine-noslots: follow-up reused 0 1" in cj(eng=one, c=rr)["fails"]
    leg0 = conc_arm("legacy", "noslots")
    leg0["reqs"]["multiturn/1/1/0/1"] = req("cd", cached=0, loop="legacy")
    assert "engine-noslots: follow-up reused 0 1" in cj(leg=leg0, c=rr)["fails"]
    gone = conc_arm("engine", "noslots")  # a k>1 request missing from the engine arm only (Loki HIPF-672 N1)
    del gone["reqs"]["multiturn/4/1/0/1"]
    assert "engine-noslots: requests not in both arms 1" in cj(eng=gone, c=rr)["fails"]
    both = [conc_arm("engine", "noslots"), conc_arm("legacy", "noslots")]  # missing from both (HIPF-672 S1)
    for a in both:
        del a["reqs"]["multiturn/4/1/0/1"]
    absent = cj(eng=both[0], leg=both[1], c=rr)["fails"]
    assert "engine-noslots: expected requests missing 1" in absent
    assert "legacy-noslots: wrong measured request population" in absent
    for a in both:
        a["reqs"] = {k: x for k, x in a["reqs"].items() if k.split("/")[1] == "1"}  # no k=4 at all
    missing_k = cj(eng=both[0], leg=both[1], c=rr)["fails"]
    assert "engine-noslots: expected requests missing 3" in missing_k
    assert "legacy-noslots: wrong measured rounds in multiturn/4, stateless/4" in missing_k
    # a refused follow-up reusing less than ref and C1 (same ids) still fails (Loki HIPF-672 N2)
    ref_ = conc_arm("engine", "noslots", mt4=req("cd", cached=3))
    ref_["refused"] = ["multiturn/4/1/0/1"]
    assert cj(eng=ref_, c=rr)["fails"] == ["engine-noslots: cached_tokens < ref 1",
                                           "engine-noslots: cached_tokens < C1 1"], cj(eng=ref_, c=rr)
    assert cj(eng=ref_, c={"k": "1,4"})["fails"] == cj(eng=ref_, c=rr)["fails"]
    # expected keys come from the route, not from what is present (Loki HIPF-688 N1, N2)
    assert "engine-noslots: expected requests missing 6" in cj(c={**rr, "runs": 2})["fails"]
    legacy = {"legacy-noslots": conc_arm("legacy", "noslots")}
    cfg = {"k": "1,4", "runs": 2, "arms": [["legacy", "noslots"]], "args": ["--num-prompts", "1"]}
    verdict = judge_conc(legacy, cfg, False)
    assert not verdict["ok"] and "legacy-noslots: wrong measured rounds" in verdict["fails"][0], verdict
    for count in (["--num-prompts", "2"], ["--num-prompts=2"]):
        failures = cj(c={**rr, "args": count})["fails"]
        assert "legacy-noslots: wrong measured request population" in failures
        assert "engine-noslots: expected requests missing 6" in failures
    assert cj(c={**rr, "args": []})["fails"] == ["require_reuse needs an explicit --num-prompts"]
    assert cj(c={**rr, "args": ["--", "--num-prompts=1"]})["fails"] == [
        "require_reuse needs an explicit --num-prompts"]
    assert cj(c={**rr, "args": ["--num-prompts=1_0"]})["fails"] == [
        "--num-prompts must be a positive integer"]
    failed = {**conc_arm("engine", "noslots"), "rc": 2, "cells": {}, "reqs": {}}
    for count in (["--num-prompts", "bad"], ["--num-prompts"], ["--num-prompts=0"]):
        verdict = cj(eng=failed, c={**rr, "args": count})
        assert not verdict["ok"] and "--num-prompts must be a positive integer" in verdict["fails"]
        assert "engine-noslots: bench rc 2, 0 cells, 0 requests" in verdict["fails"]
    overflow = cj(eng=failed, c={**rr, "args": ["--num-prompts=18446744073709551616"]})
    assert not overflow["ok"] and "engine-noslots: bench rc 2, 0 cells, 0 requests" in overflow["fails"]
    nofollow = [conc_arm("engine", "noslots"), conc_arm("legacy", "noslots")]
    for a in nofollow:  # a follow-up missing at every k on both arms
        a["reqs"] = {k: x for k, x in a["reqs"].items() if not (k.startswith("multiturn/") and k.endswith("/1"))}
    assert "engine-noslots: expected requests missing 2" in cj(eng=nofollow[0], leg=nofollow[1], c=rr)["fails"]
    # one bench per k on a require_reuse or chat_system route (Loki HIPF-688 N2)
    assert conc_groups({"conc": {"require_reuse": True}}, [1, 2, 4]) == [[1], [2], [4]]
    assert conc_groups({"conc": {}, "chat_system": True}, [1, 4]) == [[1], [4]]
    assert conc_groups({"conc": {}}, [1, 4]) == [[1, 4]]
    # the bench's overlap-only rc 1 is tolerated only where `serialized` judges overlap (HIPF-688 S1)
    olog = "x\nhipfire: overlap check failed (streams did not decode simultaneously): batch/multiturn k=4\n"
    ro = {"require_overlap": True}
    assert bench_rc(1, olog, [{}], ro, "engine", "batch") == (0, olog.splitlines()[1][9:])
    for args in ((1, olog, [{}], {}, "engine", "batch"), (1, olog, [{}], ro, "legacy", "batch"),
                 (1, olog, [{}], ro, "engine", "noslots"), (1, olog, [], ro, "engine", "batch"),
                 (1, olog + "hipfire: other\n", [{}], ro, "engine", "batch"), (2, olog, [{}], ro, "engine", "batch")):
        assert bench_rc(*args) == (args[0], None), args
    assert bench_rc(1, olog, [{}], {"expect_serialized": True}, "engine", "batch") == (0, olog.splitlines()[1][9:])
    assert bench_rc(1, olog, [{}], {"expect_serialized": True}, "engine", "noslots") == (1, None)
    full = "overlap check failed (streams did not decode simultaneously, FAIL (serialized)): batch/stateless k=2"
    assert bench_rc(1, f"hipfire: {full}\n", [{}], ro, "engine", "batch") == (0, full)
    for bad in (f"hipfire: other\nhipfire: {full}\n", f"hipfire: {full} and more\n",
                "hipfire: overlap check failed\n"):  # one whole diagnostic, no other error (Loki HIPF-1817 N1)
        assert bench_rc(1, bad, [{}], ro, "engine", "batch") == (1, None), bad
    gated = {"require_overlap": True, "gate_arms": [["legacy", "batch"]]}  # a gated legacy lane arm (HIPF-2050)
    assert bench_rc(1, olog, [{}], gated, "legacy", "batch") == (0, olog.splitlines()[1][9:])
    assert bench_rc(1, olog, [{}], gated, "legacy", "noslots") == (1, None)
    def warm(loop):
        a = conc_arm(loop, "noslots", mt4=req("xx", cached=5, loop=loop))
        a["reqs"]["multiturn/4/1/0/0"] = req(cached=5, loop=loop)
        return a
    w = cj(eng=warm("engine"), leg=warm("legacy"), c={})
    assert w["ok"], w  # same wrong k=4 ids on both loops, exempt after a warm first turn
    w = cj(eng=warm("engine"), leg=warm("legacy"), c=rr)
    assert "engine-noslots: C1 != CN 1" in w["fails"] and "engine-noslots: warm first turn 2" in w["fails"], w
    # spec: an AR fallback (no spec, or no window) fails; require_overlap: a serialized k>1 cell fails (HIPF-633)
    def spec_arm(loop, spec="gemma4_eagle", rounds=3, rejected=0, arch=None, prefill=0):
        a = conc_arm(loop, "noslots")
        a["load_ack"] = {"arch": arch} if arch is not None else {}
        for x in a["reqs"].values():
            x["done"].update(spec=spec, rounds=rounds, tau=2.0, prefill_tokens=prefill)
            if loop == "engine":  # engine positions continue the prompt (intended diff 6)
                offset = x["done"]["cached_tokens"] + x["done"]["prefill_tokens"]
                x["ids"] = [[t, p + offset] for t, p in x["ids"]]
        for m in a["cells"].values():
            m.update(samples=1, overlap_rejected=rejected, serialized_samples=rejected,
                     overlapped_samples=1 - rejected)
        return a
    ngram = cj(eng=spec_arm("engine", spec="ngram", arch="gemma4", prefill=4),
               leg=spec_arm("legacy", spec="ngram", arch="gemma4", prefill=4), c={"spec": "ngram"})
    assert ngram["ok"], ngram
    wrong_arch = cj(eng=spec_arm("engine", spec="ngram", arch="qwen4", prefill=4),
                    leg=spec_arm("legacy", spec="ngram", arch="qwen4", prefill=4), c={"spec": "ngram"})
    assert "engine-noslots: tokens != ref 6" in wrong_arch["fails"], wrong_arch
    def ar_arm(loop):  # Gemma 4 AR: both loops stamp the conversation position (Loki-Opus HIPF-1524 B1)
        a = conc_arm(loop, "noslots")
        a["load_ack"] = {"arch": "gemma4"}
        for x in a["reqs"].values():
            x["done"]["prefill_tokens"] = 4
        return a
    gemma4_ar = cj(eng=ar_arm("engine"), leg=ar_arm("legacy"), c={})
    assert gemma4_ar["ok"], gemma4_ar
    eagle = {"spec": "gemma4_eagle", "require_overlap": True}
    sj = lambda eng, c=eagle: cj(eng=eng, leg=spec_arm("legacy"), batch=spec_arm("legacy"), c=c)
    assert sj(spec_arm("engine"))["ok"], sj(spec_arm("engine"))
    assert not sj(spec_arm("engine", spec=None))["ok"]
    assert not sj(spec_arm("engine", rounds=0))["ok"]
    for bad_tau in (None, True, float("inf"), float("nan")):
        invalid = spec_arm("engine")
        key = "stateless/1/1/0/0"
        invalid["reqs"][key]["done"]["tau"] = bad_tau
        verdict = sj(invalid)
        assert "engine-noslots: missing or invalid tau 1 (first stateless/1/1/0/0)" in verdict["fails"], verdict
        assert "stateless/1" not in verdict["engine"]["engine-noslots"]["g_spec"], verdict
    # a noslots arm serializes by design; a serialized batch arm fails (HIPF-642)
    assert sj(spec_arm("engine", rejected=1))["ok"]
    batch = spec_arm("engine", rejected=1)
    batch["backend"] = "batch"
    batch["load_ack"] = {"continuous_batch_exact_greedy": False}
    batch_grid = {"k": "1,4", "runs": 1, "arms": [["legacy", "noslots"], ["engine", "batch"]],
                  "args": ["--num-prompts", "1"], "spec": "gemma4_eagle", "ack_exact_greedy": False}
    batch_eagle = {**eagle, **batch_grid}
    ser = judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": batch}, batch_eagle, True)
    assert ser["fails"] == ["engine-batch: serialized ['multiturn/4', 'stateless/4']"], ser["fails"]
    batch["backend"] = "noslots"
    assert judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": batch}, batch_eagle, True)["ok"]
    batch["backend"] = "batch"
    assert judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": batch},
                      {**batch_grid, "spec": "gemma4_eagle"}, True)["ok"]
    # expect_serialized: lanes that decline every request keep each k>1 batch cell serialized;
    # an overlapped cell parked a request (HIPF-1801)
    declines = {**batch_grid, "expect_serialized": True}
    assert judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": batch}, declines, True)["ok"]
    parked = spec_arm("engine")
    parked["backend"], parked["load_ack"] = "batch", batch["load_ack"]
    over = judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": parked}, declines, True)
    assert over["fails"] == ["engine-batch: overlapped ['multiturn/4', 'stateless/4']"], over["fails"]
    uncounted = spec_arm("engine", rejected=1)  # a receipt from before `overlapped_samples`
    uncounted["backend"], uncounted["load_ack"] = "batch", batch["load_ack"]
    for m in uncounted["cells"].values():
        del m["overlapped_samples"]
    over = judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": uncounted}, declines, True)
    assert over["fails"] == ["engine-batch: overlap count missing in multiturn/4, stateless/4"], over["fails"]
    assert judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": parked}, batch_grid, True)["ok"]
    assert "require_overlap: no gated batch arm" in sj(spec_arm("engine"))["unexercised"]
    # exact_rounds: a k>1 request that equals C1 ran as many windows (Loki HIPF-660 S2)
    more = spec_arm("engine")
    more["reqs"]["stateless/4/1/0/0"]["done"]["rounds"] = 4
    assert sj(more, {**eagle, "exact_rounds": True})["fails"] == ["engine-noslots: rounds != C1 1"]
    assert sj(more)["ok"] and sj(spec_arm("engine"), {**eagle, "exact_rounds": True})["ok"]
    # lane_drift (HIPF-911): k>1 may drift and is counted; k=1, tau, lane count and the floor gate
    lane_drift = {**eagle, "lane_drift": True, "lane_drift_max_frac": 0.5}
    def shared(mutate=lambda a: None):
        a = spec_arm("engine")
        for k, x in a["reqs"].items():
            x["done"]["continuous_batch"] = {"max_active_lanes": int(k.split("/")[1])}
        for cell, m in a["cells"].items():  # a shared verify gains 33 % over k=1 (30 -> 40 tok/s), on a quiet host
            m["out_tok_s"] = 30.0 if cell.endswith("/1") else 40.0
        a["phases"] = {"k1": {"foreign_build_s": 0.0}, "k4": {"foreign_build_s": 0.0}}
        mutate(a)
        return a
    def dj(mutate=lambda a: None, c=lane_drift):
        return sj(shared(mutate), c)
    def drifted(a):  # stateless/4 request: other last id, same first id, length and finish; other window count
        a["reqs"]["stateless/4/1/0/0"]["ids"][1][0] += 1
        a["reqs"]["stateless/4/1/0/0"]["done"]["rounds"] = 4
    def as_batch(a, ack):
        arm = copy.deepcopy(a)
        arm["backend"] = "batch"
        arm["load_ack"] = {"continuous_batch_exact_greedy": ack}
        return arm
    def batch_verdict(arm, config):
        return judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": arm},
                          {**batch_grid, **config}, True)

    drift_case = spec_arm("engine")
    drifted(drift_case)
    assert not batch_verdict(as_batch(drift_case, True), {"ack_exact_greedy": True})["ok"]
    assert not batch_verdict(as_batch(drift_case, False), {"ack_exact_greedy": False})["ok"]
    assert batch_verdict(as_batch(spec_arm("engine"), False), {"ack_exact_greedy": False})["ok"]
    assert "engine-batch: ack_exact_greedy true != load ack false" in batch_verdict(
        as_batch(spec_arm("engine"), False), {"ack_exact_greedy": True})["fails"]
    assert "engine-batch: ack_exact_greedy false != load ack true" in batch_verdict(
        as_batch(spec_arm("engine"), True), {"ack_exact_greedy": False})["fails"]
    different_group_acks = as_batch(spec_arm("engine"), False)
    different_group_acks["load_ack_groups"] = [
        {"k": [1], "ack": {"continuous_batch_exact_greedy": False}},
        {"k": [4], "ack": {"continuous_batch_exact_greedy": False, "continuous_batch_exact": True}}]
    assert "engine-batch: load ack differs across groups" in batch_verdict(
        different_group_acks, {"ack_exact_greedy": False})["fails"]
    for key in ("continuous_batch_exact_greedy", "continuous_batch_exact", "continuous_batch_nonexact"):
        wrong_group_type = as_batch(spec_arm("engine"), True)
        ack = wrong_group_type["load_ack"]
        ack[key] = key != "continuous_batch_nonexact"
        wrong_group_type["load_ack_groups"] = [
            {"k": [1], "ack": ack}, {"k": [4], "ack": {**ack, key: int(ack[key])}}]
        assert f"engine-batch: load ack group {key} is not a bool" in batch_verdict(
            wrong_group_type, {"ack_exact_greedy": True})["fails"]
    # engine-noslots is a reference, not a lane arm; lane drift applies to engine-batch only.
    engine_noslots_ref = spec_arm("engine")
    engine_noslots_ref["reqs"]["multiturn/4/1/0/1"]["done"]["cached_tokens"] = 0
    engine_batch = as_batch(shared(), False)
    engine_ref_grid = {**batch_grid, "arms": [["engine", "noslots"], ["engine", "batch"]],
                       "ref": ["engine", "noslots"], "target": ["engine", "noslots"],
                       "lane_drift": True, "lane_drift_max_frac": 0.5}
    verdict = judge_conc({"engine-noslots": engine_noslots_ref, "engine-batch": engine_batch},
                         engine_ref_grid, True)
    assert verdict["ok"], verdict
    short_lane = copy.deepcopy(engine_batch)
    short_lane["reqs"]["stateless/4/1/0/0"]["done"]["continuous_batch"]["max_active_lanes"] = 3
    verdict = judge_conc({"engine-noslots": engine_noslots_ref, "engine-batch": short_lane},
                         engine_ref_grid, True)
    assert "engine-batch: max_active_lanes != k 1" in verdict["fails"], verdict["fails"]
    bad_reference = copy.deepcopy(engine_noslots_ref)
    bad_reference["reqs"]["stateless/4/1/0/0"]["ids"][0][0] += 1
    verdict = judge_conc({"engine-noslots": bad_reference, "engine-batch": engine_batch},
                         engine_ref_grid, True)
    assert "engine-noslots: C1 != CN 1" in verdict["fails"], verdict["fails"]
    low_cache_ref = copy.deepcopy(engine_noslots_ref)
    low_cache_batch = copy.deepcopy(engine_batch)
    for key in ("multiturn/1/1/0/1", "multiturn/4/1/0/1"):
        low_cache_ref["reqs"][key]["done"]["cached_tokens"] = 0
    low_cache_batch["reqs"]["multiturn/4/1/0/1"]["done"]["cached_tokens"] = 4
    verdict = judge_conc({"engine-noslots": low_cache_ref, "engine-batch": low_cache_batch},
                         engine_ref_grid, True)
    assert "engine-batch: cached_tokens < C1 1" in verdict["fails"], verdict["fails"]
    flat_reference = copy.deepcopy(engine_noslots_ref)
    flat_reference["phases"] = {"k1": {"foreign_build_s": 0.0}, "k4": {"foreign_build_s": 0.0}}
    verdict = judge_conc({"engine-noslots": flat_reference, "engine-batch": engine_batch},
                         engine_ref_grid, True)
    assert verdict["ok"], verdict
    changed_prefix = copy.deepcopy(engine_batch)
    changed_row = changed_prefix["reqs"]["stateless/1/1/0/0"]
    changed_row["done"]["cached_tokens"] = 1
    changed_row["events"][0][1], changed_row["ids"][0][0] = "z", ord("z")
    verdict = judge_conc({"engine-noslots": engine_noslots_ref, "engine-batch": changed_prefix},
                         engine_ref_grid, True)
    assert "engine-batch: tokens != ref 1" in verdict["fails"], verdict["fails"]


    # C1 parity on engine-batch cannot use a larger cached prefix as an exemption.
    parity_config = {"k": "1,4", "runs": 1, "args": ["--num-prompts", "1"],
                     "arms": [["legacy", "noslots"], ["engine", "batch"]]}
    for ack in (False, True):
        engine, reference = conc_arm("engine", "batch"), conc_arm("legacy", "noslots")
        engine["load_ack"] = {"continuous_batch_exact_greedy": ack}
        for arm in (engine, reference):
            arm["reqs"]["multiturn/4/1/0/0"]["done"]["cached_tokens"] = 1
            follow = req("abc", cached=186, loop=arm["loop"])
            follow["ids"][2][0] += 1
            arm["reqs"]["multiturn/4/1/0/1"] = follow
        engine["reqs"]["multiturn/1/1/0/1"] = req("abc", cached=185, loop="engine")
        reference["reqs"]["multiturn/1/1/0/1"] = req("abc", cached=185, loop="legacy")
        verdict = judge_conc({"legacy-noslots": reference, "engine-batch": engine},
                             {**parity_config, "ack_exact_greedy": ack}, True)
        assert verdict["fails"] == ["engine-batch: C1 != CN 1"], verdict["fails"]


    no_route_key = {key: value for key, value in batch_grid.items() if key != "ack_exact_greedy"}
    assert "engine-batch: route has no ack_exact_greedy" in judge_conc(
        {"legacy-noslots": spec_arm("legacy"), "engine-batch": as_batch(spec_arm("engine"), False)},
        no_route_key, True)["fails"]
    no_load_key = as_batch(spec_arm("engine"), False)
    no_load_key["load_ack"] = {}
    assert "engine-batch: load ack has no continuous_batch_exact_greedy" in batch_verdict(
        no_load_key, {"ack_exact_greedy": False})["fails"]
    drifted_shared = shared()
    drifted(drifted_shared)
    assert "engine-batch: C1 != CN 1" in batch_verdict(
        as_batch(drifted_shared, True),
        {**lane_drift, "ack_exact_greedy": True, "lane_drift_max_frac": 0.5,
         "require_overlap": False})["fails"]
    # An exact greedy ack restores the reference check for k>1 on lane_drift.
    reference_only = spec_arm("legacy")
    reference_only["reqs"]["stateless/4/1/0/0"]["ids"][0][0] += 1
    ref_verdict = judge_conc(
        {"legacy-noslots": reference_only, "engine-batch": as_batch(shared(), True)},
        {**batch_grid, **lane_drift, "ack_exact_greedy": True, "require_overlap": False}, True)
    assert ref_verdict["fails"] == ["engine-batch: tokens != ref 1"], ref_verdict["fails"]
    def more_rounds(a):  # same ids as C1, more windows
        a["reqs"]["multiturn/4/1/0/0"]["done"]["rounds"] = 4
    ok = dj()
    assert ok["ok"] and ok["engine"]["engine-noslots"]["lane_drift"] == {
        "requests": 3, "c1_ne_cn": 0, "rounds_ne_c1": 0, "ne_ref": 0}, ok
    both = dj(drifted)
    assert both["ok"] and both["engine"]["engine-noslots"]["lane_drift"] == {
        "requests": 3, "c1_ne_cn": 1, "rounds_ne_c1": 0, "ne_ref": 1}, both
    assert not dj(drifted, eagle)["ok"]  # without the key the same run fails on drift
    rounds = dj(more_rounds)
    assert rounds["ok"] and rounds["engine"]["engine-noslots"]["lane_drift"]["rounds_ne_c1"] == 1, rounds
    # a drifted k>1 request must keep C1's first id, finish_reason and ending (HIPF-929 S1)
    def drift_then(f):
        def go(a):
            drifted(a)
            f(a["reqs"]["stateless/4/1/0/0"])
        return go
    bad_req = "engine-noslots: drifted k>1 request differs from C1 in first id or ending 1"
    for name, f in (("first id", lambda x: x["ids"][0].__setitem__(0, 1)),
                    ("finish", lambda x: x["done"].update(finish_reason="stop")),
                    ("length", lambda x: x["ids"].pop()),
                    # the decoded text differs, the ids and the ending equal C1's: only finish_reason is bad
                    ("finish only", lambda x: (x["ids"][1].__setitem__(0, 98), x["events"][0].__setitem__(1, "Z"),
                                               x["done"].update(finish_reason="stop")))):
        fails = dj(drift_then(f))["fails"]
        assert bad_req in fails, (name, fails)
    def stop_same_end(a):  # C1 and CN both stop; the last id differs
        for key in ("stateless/1/1/0/0", "stateless/4/1/0/0"):
            a["reqs"][key]["done"]["finish_reason"] = "stop"
        drifted(a)
    assert bad_req in sj(shared(stop_same_end), lane_drift)["fails"], "stop with another last id"
    over = "engine-noslots: drifted k>1 requests over 25%"
    assert over in dj(drifted, {**lane_drift, "lane_drift_max_frac": 0.25})["fails"]
    default = {k: v for k, v in lane_drift.items() if k != "lane_drift_max_frac"}  # 1 of 3 drifted > the default 0.25
    assert over in dj(drifted, default)["fails"]
    # a follow-up whose turn 0 drifted has another prompt: another first id is legal there (HIPF-931 S1)
    def follow_up(a):
        a["reqs"]["multiturn/4/1/0/0"]["ids"][1][0] += 1
        a["reqs"]["multiturn/4/1/0/1"]["ids"][0][0] += 1
    assert "engine-noslots: drifted k>1 requests over 50%" in dj(follow_up, {**lane_drift, "lane_drift_max_frac": 0.5})["fails"]
    legal = dj(follow_up, {**lane_drift, "lane_drift_max_frac": 0.9})
    assert legal["ok"] and legal["engine"]["engine-noslots"]["lane_drift"]["c1_ne_cn"] == 2, legal
    # the exemption keys on the same conversation: another conversation's follow-up is still checked
    def two_prompts(a):
        for key in list(a["reqs"]):
            a["reqs"][key.replace("/1/0/", "/1/1/")] = copy.deepcopy(a["reqs"][key])
        return a
    drift_within_bound = two_prompts(shared())
    drifted(drift_within_bound)
    drift_route = {**lane_drift, "ack_exact_greedy": False, "lane_drift_max_frac": 0.25,
                   "args": ["--num-prompts", "2"], "require_overlap": False}
    assert judge_conc({"legacy-noslots": two_prompts(spec_arm("legacy")),
                       "engine-batch": as_batch(drift_within_bound, False)},
                      {**batch_grid, **drift_route}, True)["ok"]
    batch_931 = two_prompts(shared())
    follow_up(batch_931)
    assert judge_conc({"legacy-noslots": two_prompts(spec_arm("legacy")),
                       "engine-batch": as_batch(batch_931, False)},
                      {**batch_grid, **drift_route, "lane_drift_max_frac": 0.5}, True)["ok"]
    assert judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-noslots": shared()},
                      {**batch_grid, **lane_drift,
                       "arms": [["legacy", "noslots"], ["engine", "noslots"]],
                       "require_overlap": False}, True)["ok"]
    legacy_batch = conc_arm("legacy", "batch")
    legacy_batch["load_ack"] = {"continuous_batch_exact_greedy": True}
    assert judge_conc({"legacy-noslots": conc_arm("legacy", "noslots"),
                       "engine-noslots": conc_arm("engine", "noslots"),
                       "legacy-batch": legacy_batch},
                      {"k": "1,4", "runs": 1, "args": ["--num-prompts", "1"],
                       "arms": [["legacy", "noslots"], ["engine", "noslots"], ["legacy", "batch"]],
                       "ack_exact_greedy": False}, True)["ok"]

    def conv1(a):
        follow_up(a)  # conv 0: turn 0 drifted, its follow-up is exempt
        a["reqs"]["multiturn/4/1/1/1"]["ids"][0][0] += 1  # conv 1: turn 0 equal to C1, follow-up must fail
    def shared_two():
        a = two_prompts(shared())
        conv1(a)
        return a
    two = {**lane_drift, "lane_drift_max_frac": 0.9, "args": ["--num-prompts", "2"]}
    assert bad_req in judge_conc({"legacy-noslots": two_prompts(spec_arm("legacy")),
                                  "engine-noslots": shared_two()}, {"k": "1,4", "runs": 1, **two}, True)["fails"]
    # the exemption keys on round and k too: a drifted turn 0 of another k or round exempts nothing here
    def with_k2(a, drift=False):  # a complete k=2 cell, copied from k=4
        for key in list(a["reqs"]):
            if "/4/" in key:
                a["reqs"][key.replace("/4/", "/2/")] = copy.deepcopy(a["reqs"][key])
        for key, x in a["reqs"].items():  # a k=2 cell holds 2 lanes, not the 4 copied from k=4
            if "/2/" in key:
                x["done"]["continuous_batch"] = {"max_active_lanes": 2}
        for cell in [c_ for c_ in a["cells"] if c_.endswith("/4")]:
            a["cells"][cell.replace("/4", "/2")] = dict(a["cells"][cell])
        a["phases"] = {**a.get("phases", {}), "k2": {"foreign_build_s": 0.0}}
        if drift:
            a["reqs"]["multiturn/2/1/0/0"]["ids"][1][0] += 1  # k=2 turn 0 drifted
            a["reqs"]["multiturn/4/1/0/1"]["ids"][0][0] += 1  # k=4 follow-up of an equal turn 0
        return a
    k2 = {"k": "1,2,4", "runs": 1, "args": ["--num-prompts", "1"], **{**lane_drift, "lane_drift_max_frac": 0.9}}
    assert judge_conc({"legacy-noslots": with_k2(spec_arm("legacy")),
                       "engine-noslots": with_k2(shared(), True)}, k2, True)["fails"] == [bad_req]
    assert judge_conc({"legacy-noslots": with_k2(spec_arm("legacy")),
                       "engine-noslots": with_k2(shared())}, k2, True)["ok"]  # the clean k=2 fixture passes
    def busy_k2(a):  # the k=2 phase is busy and its ratio is below the gain; k=4 is quiet and passes
        a = with_k2(a)
        a["cells"]["multiturn/2"]["out_tok_s"] = 31.0
        a["phases"]["k2"] = {"foreign_build_s": 30.0}
        return a
    v = judge_conc({"legacy-noslots": with_k2(spec_arm("legacy")), "engine-noslots": busy_k2(shared())}, k2, True)
    assert v["ok"] and any(u.startswith("engine-noslots: shared gain of multiturn/2 unexercised") and "k2 (30.0 s)" in u
                           for u in v["unexercised"]), v
    assert "multiturn/2" not in v["engine"]["engine-noslots"]["shared_gain"]
    def two_rounds(a):
        for key in list(a["reqs"]):
            a["reqs"][key.replace("/1/0/", "/2/0/")] = copy.deepcopy(a["reqs"][key])
        a["reqs"]["multiturn/4/2/0/0"]["ids"][1][0] += 1  # round 2 turn 0 drifted
        a["reqs"]["multiturn/4/1/0/1"]["ids"][0][0] += 1  # round 1 follow-up of an equal turn 0
        return a
    assert bad_req in judge_conc({"legacy-noslots": two_rounds(spec_arm("legacy")), "engine-noslots": two_rounds(shared())},
                                 {"k": "1,4", "runs": 2, "args": ["--num-prompts", "1"], **{**lane_drift, "lane_drift_max_frac": 0.9}},
                                 True)["fails"]
    # the exemption keys on the workload: a drifted stateless request exempts no multiturn follow-up
    def other_workload(a):
        drifted(a)  # stateless/4/1/0/0 drifted
        a["reqs"]["multiturn/4/1/0/1"]["ids"][0][0] += 1  # multiturn turn 0 equal to C1
    assert dj(other_workload, {**lane_drift, "lane_drift_max_frac": 0.9})["fails"] == [bad_req]
    def turn0_ok(a):  # turn 0 equal to C1: the follow-up's first id must match
        a["reqs"]["multiturn/4/1/0/1"]["ids"][0][0] += 1
    assert bad_req in dj(turn0_ok, {**lane_drift, "lane_drift_max_frac": 0.9})["fails"]
    # lane_drift_after_length (HIPF-1600): a follow-up to a C1 turn cut at the token cap skips the check
    def turn0_stop(a):  # only the k=1 twin stopped before the cap; the k=4 turn 0 still ends on length
        turn0_ok(a)
        a["reqs"]["multiturn/1/1/0/0"]["done"]["finish_reason"] = "stop"
    cut = {**lane_drift, "lane_drift_max_frac": 0.9, "lane_drift_after_length": True}
    assert dj(turn0_ok, cut)["ok"] and dj(turn0_ok, cut)["engine"]["engine-noslots"]["lane_drift"]["c1_ne_cn"] == 1
    assert bad_req in dj(turn0_stop, cut)["fails"]  # the k=1 turn 0 stopped before the cap: still checked
    # the exempt follow-up still counts in the bound: 1 of 3 drifted is over 30 % (HIPF-1665 S1)
    capped = dj(turn0_ok, {**cut, "lane_drift_max_frac": 0.3})
    assert capped["fails"] == ["engine-noslots: drifted k>1 requests over 30%"], capped["fails"]
    def k1_drift(a):
        a["reqs"]["stateless/1/1/0/0"]["ids"][0][0] += 1
    # the k=1 request is also the C1 of its k=4 twin, which then no longer starts like it
    assert dj(k1_drift)["fails"] == [bad_req, "engine-noslots: tokens != ref 1"], dj(k1_drift)
    def low_tau(a, tau=1.9):  # 1.96 is ref 2.0 - 2 %
        a["reqs"]["stateless/4/1/0/0"]["done"]["tau"] = tau
    assert dj(low_tau)["fails"] == ["engine-noslots: G-spec"], dj(low_tau)
    assert dj(lambda a: low_tau(a, 1.97))["ok"]
    def one_lane(a):
        a["reqs"]["stateless/4/1/0/0"]["done"]["continuous_batch"]["max_active_lanes"] = 3
    assert dj(one_lane)["fails"] == ["engine-noslots: max_active_lanes != k 1"], dj(one_lane)
    more_lanes = lambda a: a["reqs"]["stateless/4/1/0/0"]["done"]["continuous_batch"].update(max_active_lanes=5)
    assert dj(more_lanes)["fails"] == ["engine-noslots: max_active_lanes != k 1"]
    # shared gain: k>1 out tok/s over the k=1 cell of the same run (HIPF-964 S1)
    def tok(cell, v):
        return lambda a: a["cells"][cell].update(out_tok_s=v)
    gain = "engine-noslots: shared gain over k=1 1"
    assert dj(tok("stateless/4", 31.0))["fails"] == [gain], dj(tok("stateless/4", 31.0))  # 1.033 < 1.05
    assert dj(tok("stateless/4", 31.5))["ok"]  # exactly 1.05
    ratios = dj()["engine"]["engine-noslots"]["shared_gain_ratio"]
    assert ratios == {"stateless/4": 1.33333, "multiturn/4": 1.33333}, ratios
    assert dj(c={**lane_drift, "lane_drift_min_gain": 0.5})["fails"] == [gain.replace(" 1", " 2")]
    def busy(cell_k, secs, v=31.0):
        def go(a):
            tok("stateless/4", v)(a)
            a["phases"][cell_k] = {"foreign_build_s": secs}
        return go
    unex = lambda v: [u for u in v["unexercised"] if u.startswith("engine-noslots: shared gain of stateless/4 unexercised")]
    v = dj(busy("k1", 30.0))  # a busy k=1 phase inflates the ratio: unexercised even when the ratio passes
    assert v["ok"] and unex(v), v
    v = dj(busy("k1", 30.0, 45.0))
    assert v["ok"] and unex(v), v
    v = dj(busy("k4", 30.0))  # a busy k>1 phase below the gain proves nothing
    assert v["ok"] and unex(v), v
    v = dj(busy("k4", 30.0, 45.0))  # above the gain it passes: a foreign build only lowers tok/s
    assert v["ok"] and not unex(v) and v["engine"]["engine-noslots"]["shared_gain"]["stateless/4"], v
    assert "stateless/4" not in dj(busy("k4", 30.0))["engine"]["engine-noslots"]["shared_gain"]  # unexercised: no verdict
    assert "stateless/4" not in dj(busy("k1", 30.0, 45.0))["engine"]["engine-noslots"]["shared_gain"]
    pre = "engine-noslots: shared gain of stateless/4 unexercised: foreign build or no host record in "
    assert unex(dj(busy("k1", 30.0))) == [pre + "k1 (30.0 s)"], unex(dj(busy("k1", 30.0)))
    assert unex(dj(busy("k4", 30.0))) == [pre + "k4 (30.0 s)"], unex(dj(busy("k4", 30.0)))
    assert unex(dj(busy("k4", 5.4)))[0].endswith("k4 (5.4 s)")
    def both_bad(a):
        busy("k1", 30.0)(a)
        a["phases"]["k4"] = {"foreign_build_s": 30.0}
    assert unex(dj(both_bad)) == [pre + "k1 (30.0 s), k4 (30.0 s)"], unex(dj(both_bad))
    def k1_bad_kk_passes(a):  # k=1 busy, k>1 busy above the gain: only k1 is named
        busy("k1", 30.0, 45.0)(a)
        a["phases"]["k4"] = {"foreign_build_s": 30.0}
    assert unex(dj(k1_bad_kk_passes)) == [pre + "k1 (30.0 s)"], unex(dj(k1_bad_kk_passes))
    assert dj(busy("k4", 5.0))["fails"] == [gain]  # 5 s is still quiet (limit is exclusive)
    assert not unex(dj(busy("k1", 5.0, 40.0)))  # the same for a k=1 phase
    assert dj(tok("stateless/4", 31.4))["fails"] == [gain]  # 1.047 < the default gain 1.05
    assert unex(dj(busy("k4", 5.5)))  # 5.5 s is busy
    assert dj(busy("k4", 29.0, 31.5))["ok"] is True and not unex(dj(busy("k4", 29.0, 31.5)))
    assert unex(dj(lambda a: (tok("stateless/4", 31.0)(a), a["phases"].pop("k4"))))  # no record for k4
    def no_host(a):
        tok("stateless/4", 31.0)(a)
        del a["phases"]
    assert dj(no_host)["ok"] and any("no host record" in u for u in dj(no_host)["unexercised"])
    def no_k4(a, v):  # no record for the k>1 phase: passes at or above the gain, unexercised below it
        tok("stateless/4", v)(a)
        a["phases"].pop("k4")
    assert not unex(dj(lambda a: no_k4(a, 45.0))) and dj(lambda a: no_k4(a, 45.0))["engine"]["engine-noslots"]["shared_gain"]["stateless/4"]
    assert unex(dj(lambda a: no_k4(a, 31.0))) and "k4 (no record)" in unex(dj(lambda a: no_k4(a, 31.0)))[0]
    assert dj(tok("stateless/4", 31.4999))["fails"] == [gain]  # raw 1.04999 is below the gate, though it rounds to 1.05
    assert unex(dj(busy("k4", 30.0, 31.4999)))  # a busy k>1 phase just below the gate is unexercised, not a pass
    def no_k1(a):  # no record for the k=1 phase: unexercised even above the gain
        tok("stateless/4", 45.0)(a)
        a["phases"].pop("k1")
    assert "k1 (no record)" in unex(dj(no_k1))[0] and "stateless/4" not in dj(no_k1)["engine"]["engine-noslots"]["shared_gain"]
    zero = dj(tok("stateless/1", 0.0))  # no k=1 throughput to compare with: a fail, not a crash
    assert gain in zero["fails"], zero["fails"]
    assert run_timed(["true"], None, None, None)[0] == 0
    conc_phases_self_test()
    import tempfile
    for names, busy_ in ((["python3", "bash"], False), (["bash", "rustc"], True), (["cargo"], True)):
        with tempfile.TemporaryDirectory() as tmp:  # a process named rustc or cargo is a foreign build
            for i, name in enumerate(names):
                (Path(tmp) / str(100 + i)).mkdir()
                (Path(tmp) / str(100 + i) / "comm").write_text(name + "\n")
            assert foreign_build_running(tmp) is busy_, names
    # intended diff 6 on an EAGLE route: positions may differ from legacy, ids may not
    shift = spec_arm("engine")
    leg50 = spec_arm("legacy")
    for x in leg50["reqs"].values():
        x["done"]["prefill_tokens"] = 50
    for x in shift["reqs"].values():
        x["done"]["prefill_tokens"] = 50
        x["ids"] = [[t, p + 50] for t, p in x["ids"]]
    s50 = lambda eng, c=eagle: cj(eng=eng, leg=leg50, batch=spec_arm("legacy"), c=c)
    assert s50(shift)["ok"] and not s50(shift, {})["ok"]
    off = copy.deepcopy(shift)  # a position error common to every engine path (Loki HIPF-646 S2)
    off["reqs"]["stateless/1/1/0/0"]["ids"][0][1] += 1
    assert not s50(off)["ok"]
    off = copy.deepcopy(shift)  # engine prefill_tokens +1 with every position +1 (Loki HIPF-690 N2)
    for x in off["reqs"].values():
        x["done"]["prefill_tokens"] += 1
        x["ids"] = [[t, p + 1] for t, p in x["ids"]]
    assert not s50(off)["ok"]
    off = copy.deepcopy(shift)  # engine prefill_tokens +1 alone, positions right (Loki HIPF-710 S2)
    off["reqs"]["stateless/1/1/0/0"]["done"]["prefill_tokens"] += 1
    assert not s50(off)["ok"]
    off = copy.deepcopy(shift)  # engine prefill_tokens -1 alone (Loki HIPF-881 N1)
    off["reqs"]["stateless/1/1/0/0"]["done"]["prefill_tokens"] -= 1
    assert not s50(off)["ok"]
    shift["reqs"]["stateless/1/1/0/0"]["ids"][0][0] += 1
    assert not s50(shift)["ok"]
    fb = spec_arm("engine")
    fb["reqs"]["stateless/1/1/0/0"]["done"]["fallback"] = [{"kind": "spec_to_ar"}]
    fallback = sj(fb)
    assert not fallback["ok"] and "stateless/1" not in fallback["cells"]["engine-noslots"], fallback
    fb["reqs"]["stateless/1/1/0/0"]["done"]["fallback"] = [{"kind": "lane_to_resident"}]
    assert sj(fb)["ok"]  # windows still run on the resident state (Loki HIPF-690 N1)
    # serialized (HIPF-646 S1, HIPF-690 S1/S2): frac < 0.5, or a first-wave stream waits for
    # another first-wave stream's whole decode; the bench's TTFT rule (overlap-rejected) is not used
    st_ = lambda d, f, e, n=8: {"conv": d, "t_send": 0.0, "t_dispatch": d * 0.01, "t_first": f, "t_end": e,
                                "tokens": n, "ok": True}
    smp = lambda frac, streams: {"streams": streams, "overlap": {"frac_all_decoding": frac}}
    together = [st_(0, 0.2, 2.0), st_(1, 0.3, 2.1)]
    waits = [st_(0, 0.25, 1.11), st_(1, 1.34, 2.5)]  # HIPF-471 conc6 MTP stateless/2 shape
    eos = [st_(0, 0.25, 0.3, n=1), st_(1, 1.34, 2.5)]  # a 1-token stream ended early: no witness
    # B ends with no token while A still decodes (HIPF-710 S1): not a wait
    early = [st_(0, 0.1, 4.0), st_(1, None, 0.2, n=0)]
    # B waits behind A's whole decode, then ends with no text (HIPF-881 S1): a wait
    wait0 = [st_(0, 0.1, 4.0), st_(1, None, 4.2, n=0)]
    cm = lambda frac, streams, rej: cell_metrics({"status": "ok", "k": 2, "samples": [] if rej else [smp(frac, streams)],
                                                   "rejected_samples": [smp(frac, streams)] if rej else []})
    assert [cm(f, s, r)["serialized_samples"] for f, s, r in (
        (0.8, together, True), (0.45, together, False), (0.0, together, False), (0.71, waits, False),
        (0.71, eos, False), (0.97, early, False), (0.45, early, False), (0.95, wait0, False))] == [0, 1, 1, 1, 0, 0, 1, 1]
    # expect_serialized counts overlapped samples over every round (Loki HIPF-1817 B1/S1): a TTFT-only
    # rejection that overlapped counts, and a round that stopped with no token does not hide another
    assert cm(0.8, together, True)["overlapped_samples"] == 1
    silent = [st_(0, None, 0.2, n=0), st_(1, None, 0.3, n=0)]
    two = cell_metrics({"status": "ok", "k": 2, "samples": [smp(0.9, together), smp(None, silent)],
                        "rejected_samples": []})
    assert (two["samples"], two["serialized_samples"], two["overlapped_samples"]) == (1, 1, 1), two
    rounds = spec_arm("engine", rejected=1)
    rounds["backend"], rounds["load_ack"] = "batch", batch["load_ack"]
    rounds["cells"]["stateless/4"].update({k: two[k] for k in ("samples", "serialized_samples", "overlapped_samples")})
    over = judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": rounds}, declines, True)
    assert over["fails"] == ["engine-batch: overlapped ['stateless/4']"], over["fails"]
    # judge wiring: the batch arm gates on serialized_samples, not on the bench's rejection
    wired = spec_arm("engine", rejected=1)
    wired["backend"] = "batch"
    wired["load_ack"] = {"continuous_batch_exact_greedy": False}
    for m in wired["cells"].values():
        m["serialized_samples"] = 0
    assert judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": wired}, batch_eagle, True)["ok"]
    wired["cells"]["stateless/4"]["serialized_samples"], wired["cells"]["stateless/4"]["overlap_rejected"] = 1, 0
    assert not judge_conc({"legacy-noslots": spec_arm("legacy"), "engine-batch": wired}, batch_eagle, True)["ok"]
    del wired["cells"]["stateless/4"]["serialized_samples"]
    old_arms = {"legacy-noslots": spec_arm("legacy"), "engine-batch": wired}
    gated = judge_conc(old_arms, batch_eagle, True)
    optional = judge_conc(old_arms, {**batch_eagle, "require_overlap": False}, True)
    reason = "engine-batch: overlap unexercised in stateless/4"
    assert reason in gated["fails"] and reason in gated["unexercised"], gated
    assert optional["ok"] and reason in optional["unexercised"], optional
    assert "stateless/4" in optional["cells"]["engine-batch"], optional
    assert not cj(eng=conc_arm("engine", "noslots", tau=2.9), leg=conc_arm("legacy", "noslots", tau=3.0), c={})["ok"]
    assert cj(eng=conc_arm("engine", "noslots", tau=2.98), leg=conc_arm("legacy", "noslots", tau=3.0), c={})["ok"]
    # done.tokens (HIPF-572): ids minus a terminal EOS ("b" = 98) passes; the old lane
    # count (EOS counted) fails, and so does an EOS the route does not declare
    def counted(n):
        x = req()
        x["done"].update(tokens=n, finish_reason="stop")
        return x
    arms = lambda n: {"legacy-noslots": conc_arm("legacy", "noslots"),
                      "engine-noslots": conc_arm("engine", "noslots", k4=counted(n))}
    grid = {"k": "1,4", "runs": 1, "args": ["--num-prompts", "1"]}
    assert judge_conc(arms(1), grid, True, [98])["ok"]
    assert "engine-noslots: done.tokens 1" in judge_conc(arms(2), grid, True, [98])["fails"]
    assert "engine-noslots: done.tokens 1" in judge_conc(arms(1), grid, True)["fails"]
    # every k is counted: k=1 multi-turn follow-ups also run in a lane (HIPF-669 N2)
    k1 = arms(1)
    k1["engine-noslots"]["reqs"]["stateless/1/1/0/0"] = counted(2)
    assert "engine-noslots: done.tokens 1" in judge_conc(k1, grid, True, [98])["fails"]
    # Intended diff 8 (legacy_spec_eos): legacy ref commits terminal EOS and counts it,
    # while engine omits it from ids and done.tokens with equal events.
    leg_eos = req("ab", loop="legacy")
    leg_eos["done"].update(tokens=2, finish_reason="stop")
    eng_no_eos = req("ab", loop="engine")
    eng_no_eos["ids"] = leg_eos["ids"][:-1]
    eng_no_eos["done"].update(tokens=1, finish_reason="stop")
    eos_arms = {"legacy-noslots": conc_arm("legacy", "noslots", k4=leg_eos),
                "engine-noslots": conc_arm("engine", "noslots", k4=eng_no_eos)}
    eos_arms["legacy-noslots"]["reqs"]["stateless/1/1/0/0"] = leg_eos
    eos_arms["engine-noslots"]["reqs"]["stateless/1/1/0/0"] = eng_no_eos
    assert judge_conc(eos_arms, grid, True, [98], legacy_spec_eos=True)["ok"]
    assert "engine-noslots: tokens != ref 2" in judge_conc(eos_arms, grid, True, [98], legacy_spec_eos=False)["fails"]
    assert "engine-noslots: tokens != ref 2" in judge_conc(eos_arms, grid, True, [99], legacy_spec_eos=True)["fails"]
    # k=1 bound is 2 % (HIPF-619 S1)
    assert not cj(eng=conc_arm("engine", "noslots", tau=2.93), leg=conc_arm("legacy", "noslots", tau=3.0), c={})["ok"]
    assert cj(eng=conc_arm("engine", "noslots", tau=2.95), leg=conc_arm("legacy", "noslots", tau=3.0), c={})["ok"]
    # report-only A/B G-spec needs a gating conc k=1 cell (HIPF-619 B1, HIPF-624 S1)
    sn, jab = {"spec_noise": True}, {"g_spec": True}
    gated = cj(eng=conc_arm("engine", "noslots", tau=3.0), leg=conc_arm("legacy", "noslots", tau=3.0), c={})
    no_k1 = {"engine": {"engine-noslots": {"g_spec": {}}}}
    assert spec_unexercised(sn, jab, None) == ["G-spec: report-only and no conc k=1 cell"]
    assert spec_unexercised(sn, jab, gated) == []
    assert spec_unexercised(sn, jab, no_k1) == ["G-spec: report-only and no conc k=1 cell"]
    assert spec_unexercised({}, jab, None) == [] and spec_unexercised(sn, {"g_spec": None}, None) == []

    # k>1 lane tau vs a stored engine baseline (HIPF-604): bound -15 %
    def runs3(loop, tau4, runs=3, tau2=None):
        a = conc_arm(loop, "noslots", tau=3.0)
        for wl in WORKLOADS:
            for k in ((1, 4) if tau2 is None else (1, 2, 4)):
                for n in range(1, runs + 1):
                    a["reqs"][f"{wl}/{k}/{n}/0/0"] = req(tau=3.0, loop=loop)
                    if wl == "multiturn":
                        a["reqs"][f"{wl}/{k}/{n}/0/1"] = req("cd", cached=5, tau=3.0, loop=loop)
        if tau2 is not None:
            a["cells"].update({f"{wl}/2": a["cells"][f"{wl}/4"] for wl in ("stateless", "multiturn")})
        for key, x in a["reqs"].items():
            if loop == "engine" and key.split("/")[1] in ("2", "4"):
                x["done"]["tau"] = tau4 if key.split("/")[1] == "4" else tau2
        return a
    prompt_args = ["--num-prompts", "1"]
    lt = {"lane_tau": {"bench": bench_params({"k": "1,4", "runs": 3, "args": prompt_args}),
                       "arms": {"engine-noslots": {"stateless/4": {"mean": 2.0}, "multiturn/4": {"mean": 2.0}}}}}
    lane = lambda eng, c=lt: cj(eng=eng, leg=runs3("legacy", 3.0), c={"runs": 3, **c})
    assert lane(runs3("engine", 1.71))["ok"]
    # reasoning-only streams (e.g. Inkling-2 message_frames) carry t_first and empty token text
    r_row = result("done", [["r", "think"]], [[7, 0]], None, None, {"tokens": 1, "finish_reason": "length"})
    r_cell = lambda tf, n=1: [{"workload": "stateless", "k": 1, "samples": [{
        "round": 1, "n": 1, "n_ok": 1, "text_md5": hashlib.md5(b"").hexdigest(),
        "streams": [{"conv": 0, "turn": 0, "t_send": 0.0, "t_dispatch": 0.01, "t_first": tf, "t_end": 1.0,
                     "tokens": n, "ok": True}],
    }], "rejected_samples": []}]
    reconcile_bench_requests(r_cell(0.1), {"stateless/1/1/0/0": r_row}, [("stateless", 1)])
    # Also exercise the fallback event counter when `done` omits `tokens`.
    r_row_no_count = result("done", [["r", "a"], ["r", "b"]], [[7, 0], [8, 1]], None, None, {"finish_reason": "length"})
    reconcile_bench_requests(r_cell(0.1, n=2), {"stateless/1/1/0/0": r_row_no_count}, [("stateless", 1)])
    try:
        reconcile_bench_requests(r_cell(None), {"stateless/1/1/0/0": r_row}, [("stateless", 1)])
        raise AssertionError("expected t_first mismatch on reasoning-only stream")
    except ValueError as err:
        assert "CLI t_first differs" in str(err)
    assert lane(runs3("engine", 1.69))["fails"] == ["engine-noslots: lane tau 2"]
    assert lane(runs3("engine", 2.0))["engine"]["engine-noslots"]["lane_tau"]["multiturn/4"]["n"] == [6, 6]
    no_tau = runs3("engine", 2.0)
    no_tau["reqs"]["multiturn/4/2/0/0"]["done"].pop("tau")
    assert lane(no_tau)["fails"] == ["engine-noslots: lane tau 1"]  # every lane request must report tau
    short = cj(eng=runs3("engine", 1.0, runs=2), leg=runs3("legacy", 3.0, runs=2), c={**lt, "runs": 2})
    assert short["ok"] and short["unexercised"] == ["engine-noslots: lane tau baseline bench params differ"], short
    for diff in ({"args": [*prompt_args, "--max-tokens", "64"]}, {"workloads": ["stateless"]}):
        assert lane(runs3("engine", 1.0), {**lt, **diff})["unexercised"] == [
            "engine-noslots: lane tau baseline bench params differ"], diff
    lt2 = {"k": "1,2,4", "lane_tau": {"bench": bench_params({"k": "1,2,4", "runs": 3, "args": prompt_args}),
           "arms": {"engine-noslots": {**lt["lane_tau"]["arms"]["engine-noslots"],
                                       "stateless/2": {"mean": 2.0}, "multiturn/2": {"mean": 2.0}}}}}
    k2 = lambda t: cj(eng=runs3("engine", 2.0, tau2=t), leg=runs3("legacy", 3.0, tau2=3.0), c={"runs": 3, **lt2})
    assert k2(1.71)["ok"] and k2(1.69)["fails"] == ["engine-noslots: lane tau 2"]  # k=2 cells gate too
    one = lane(runs3("engine", 1.0), {"lane_tau": {**lt["lane_tau"], "arms": {"engine-noslots": {
        "stateless/4": {"mean": 1.0}}}}})
    assert one["ok"] and one["unexercised"] == ["engine-noslots: lane tau multiturn/4 not in the baseline"], one
    assert lane(runs3("engine", 1.0), {"lane_tau": {**lt["lane_tau"], "arms": {}}})["unexercised"] == [
        "engine-noslots: no lane tau baseline"]
    no_c1 = lane(runs3("engine", 1.0), {**lt, "k": "4"})["unexercised"]
    assert "engine-noslots: lane tau baseline bench params differ" in no_c1
    assert sum("C1 parity unexercised" in why for why in no_c1) == 2, no_c1
    assert not lane(runs3("engine", 1.0), {})["fails"]  # no lane_tau: k>1 tau report-only
    assert not cj(eng=conc_arm("engine", "noslots", tau=None), leg=conc_arm("legacy", "noslots", tau=3.0), c={})["ok"]
    # k>1 tau is report-only: lanes accept fewer drafts per window than the singleton ref (HIPF-604/615)
    lanes4 = conc_arm("engine", "noslots", tau=2.9)
    for wl in ("stateless", "multiturn"):
        for k, x in lanes4["reqs"].items():
            if k.startswith(f"{wl}/4/"):
                x["done"]["tau"] = 2.2
    k4 = cj(eng=lanes4, leg=conc_arm("legacy", "noslots", tau=2.9), c={})
    assert k4["ok"] and k4["engine"]["engine-noslots"]["tau"]["stateless/4"]["pass"] is False, k4
    assert not cj(eng=conc_arm("engine", "noslots", tok_s=58.0, ttft=900.0))["ok"]  # throughput below target
    assert not cj(eng=conc_arm("engine", "noslots", tok_s=61.0, ttft=950.0))["ok"]  # TTFT above target
    assert not cj(eng=good, batch=conc_arm("legacy", "batch", rc=1))["ok"]  # an arm that did not run
    assert cj(eng=good)["engine"]["engine-noslots"]["target"] == {"stateless/4": True, "multiturn/4": True}
    # legacy drops the follow-up's prefix at k=4 and prefills it cold (other tokens); an
    # engine that keeps it is compared with the legacy request that reused as much (k=1)
    cold4 = conc_arm("legacy", "noslots", mt4=req("zz", cached=0, loop="legacy"))
    kept = cj(leg=cold4, c={})
    assert kept["ok"] and not kept["unexercised"] and kept["reference_c1_ne_cn"]["legacy-noslots"] == 1, kept
    lost = cj(eng=conc_arm("engine", "noslots", mt4=req("zz", cached=0)), leg=cold4, c={})
    assert lost["fails"] == ["engine-noslots: C1 != CN 1", "engine-noslots: cached_tokens < C1 1"], lost["fails"]
    odd = cj(eng=conc_arm("engine", "noslots", mt4=req("cd", cached=7)), leg=cold4, c={})
    assert odd["ok"] and odd["engine"]["engine-noslots"]["ref_reuse_unmatched"] == ["multiturn/4/1/0/1"]
    # An owner-only refusal cannot excuse a token or cache difference.
    shorter = conc_arm("engine", "noslots", mt4=req("cd", cached=3))
    lost_rec = cj(eng=shorter, leg=cold4, c={})
    assert lost_rec["fails"] == ["engine-noslots: cached_tokens < C1 1"], lost_rec["fails"]
    shorter["refused"] = ["multiturn/4/1/0/1"]
    assert cj(eng=shorter, leg=cold4, c={})["fails"] == lost_rec["fails"]
    below_ref = conc_arm("engine", "noslots", cached=0)  # legacy-noslots reused 5 on every follow-up
    assert not cj(eng=below_ref, c={})["ok"]
    below_ref["refused"] = [k for k in below_ref["reqs"] if k.startswith("multiturn") and k.endswith("/1")]
    assert any("< ref" in f for f in cj(eng=below_ref, c={})["fails"])
    cold_ref = conc_arm("engine", "noslots", mt4=req("zz", cached=0))
    cold_ref["refused"] = ["multiturn/4/1/0/1"]
    ex = cj(eng=cold_ref, leg=cold4, c={})
    assert not ex["ok"] and not ex["engine"]["engine-noslots"]["c1_ne_cn_exempt"], ex
    shared = conc_arm("engine", "noslots", mt4=req("zz", cached=5))
    shared["reqs"]["multiturn/4/1/0/0"] = req(cached=3)  # turn 0 reused a shared prefix C1 ran cold
    sx = cj(eng=shared, leg=cold4, c={})["engine"]["engine-noslots"]
    assert sx["c1_ne_cn"] == [] and "multiturn/4/1/0/0 reused 3 > C1 0" in sx["c1_ne_cn_exempt"]["multiturn/4/1/0/1"]

    batch_self_test()


def batch_occupancy_self_test():
    def event(kind, rid, **fields):
        return {"type": kind, "id": rid, "attempt_id": 1, **fields}

    a, b = (event("committed", rid, tok_id=17, pos=0) for rid in ("S0", "S1"))
    a2 = {**a, "pos": 1}
    for arm in ARMS:
        singleton = {"continuous_batch": {"max_active_lanes": 1}} if arm == "engine" else {}
        controls = [event("done", rid, **singleton) for rid in ("S0c", "S1c")]
        a_done, b_done = (event("done", rid, continuous_batch={"max_active_lanes": 2})
                          for rid in ("S0", "S1"))
        wire = [*controls, a, b, b_done, a2, a_done]

        def judge(trace):
            return batch_occupancy_checks(map(json.dumps, trace), arm)

        assert judge(wire) == {"ok": True, "fails": [], "overlap": True}
        for terminal in (a_done, b_done):
            bad = {**terminal, "continuous_batch": {"max_active_lanes": 1}}
            result = judge(bad if e is terminal else e for e in wire)
            assert not result["ok"] and result["overlap"]
            assert result["fails"] == [f"{terminal['id']}: max_active_lanes 1, expected >= 2"]
        low = {"continuous_batch": {"max_active_lanes": 1}}
        serialized = [*controls, a, a2, {**a_done, **low}, b, {**b_done, **low}]
        assert judge(serialized) == {"ok": True, "fails": [], "overlap": False}
        bad_control = {**controls[0], "continuous_batch": {"max_active_lanes": 2}}
        assert not judge([bad_control, *wire[1:]])["ok"]
        # A peer's commit for a different attempt does not prove overlap.
        assert not judge({**b, "attempt_id": 2} if e is b else e for e in wire)["overlap"]


def batch_schedule_self_test():
    """Check the turn-1 submissions from the route files, not just the schedule helper."""
    from unittest import mock

    def generate_many(specs, then=None, after=None):
        # run_batch extends the same message lists after each turn.
        groups.append(copy.deepcopy(specs))
        ids = [rid for rid, _, _ in specs]
        ids.extend(rid for rid, _ in (then or {}).values())
        ids.extend(rid for _, rid, _ in (after or {}).values())
        return {rid: {"text": rid} for rid in ids}

    args = argparse.Namespace(daemon="fake", timeout=1)
    routes = Path(__file__).resolve().parents[1] / "benchmarks/engine-loop-ab"
    paired = routes / "qwen38-27b-ar.json"
    assert paired.is_file()
    with tempfile.TemporaryDirectory() as out, mock.patch.multiple(
            __name__, Daemon=mock.DEFAULT, wait_gpu_released=mock.DEFAULT) as mocks:
        mocks["Daemon"].return_value.generate_many.side_effect = generate_many
        for path in sorted(routes.glob("*.json")):
            route = json.loads(path.read_text())
            if "model" not in route:
                assert path != paired
                continue
            mt = route.get("max_tokens", 64)
            for arm in ARMS:
                groups = []
                prefix = f"{out}/{route['name']}.batch.{arm}"
                Path(prefix + ".jsonl").touch()
                Path(prefix + ".stderr").touch()
                run_batch(args, route, arm, out)
                expected = ([["P1", "P~1", "D1"], ["P1r"], ["D1r", "D~1"]] if path == paired else
                            [["P1", "P~1", "D1", "D~1"], ["P1r", "D1r"]])
                ids = [[rid for rid, _, _ in group] for group in groups]
                assert ids[1:2 + len(expected)] == [*expected, ["D2"]], (path, arm, ids)
                first = {rid: req["messages"] for rid, req, _ in groups[0]}
                for group in groups[1:1 + len(expected)]:
                    for rid, req, abort in group:
                        start = rid.split("1")[0] + "0"
                        messages = first[start] + [{"role": "assistant", "content": start},
                                                   {"role": "user", "content": BATCH_TURNS[rid[0]][1]}]
                        assert req == batch_req(messages, 4 * mt if rid == "D1" else mt), (path, arm, rid)
                        assert abort == {"P1": "start", "D1": 8}.get(rid), (path, arm, rid)


def batch_self_test():
    batch_schedule_self_test()

    def row(text="ab", typ="done", cached=0, prefill=5, finish="stop", batched=True, loop="engine", mt=64):
        done = {"cached_tokens": cached, "prefill_tokens": prefill, "finish_reason": finish, "loop": loop,
                "continuous_batch": {"executed": batched}}
        return result(typ, [["t", c] for c in text], [[ord(c), i] for i, c in enumerate(text)], mt, 0, done)
    assert hist_len(row("abc", cached=2, prefill=5)) == 10  # prompt 7 + 3 committed ids
    assert hist_len({"ids": [], "done": {"prefill_tokens": 5, "tokens": 3, "finish_reason": "stop"}}) == 9

    def rows(**over):
        base = {"P0": row(), "P~0": row(), "D0": row(), "D~0": row(),  # turn 0 commits 5 + 2 = 7
                "P1": row("", finish="aborted"), "D1": row("x" * 8, finish="aborted", mt=256),
                "P~1": row("cd", cached=7), "D~1": row("ef", cached=7),
                "P1r": row("cd", cached=7), "D1r": row("ef", cached=7),  # turn 1 commits 7 + 5 + 2 = 14
                "D2": row("x" * 8, finish="aborted", mt=256), "P2": row("gh", cached=14),
                "D2r": row("ij", cached=14), "D~2": row("ij", cached=14),  # turn 2 commits 14 + 5 + 2 = 21
                "D3": row("kl", finish="aborted"), "P3": row("mn", cached=21),
                "D3r": row("kl", cached=21), "D~3": row("kl", cached=21),  # turn 3 commits 21 + 5 + 2 = 28
                "D4": row("", finish="aborted"), "P4": row("op", cached=28),
                "D4r": row("qr", cached=28), "D~4": row("qr", cached=28),  # P4 commits 28 + 5 + 2 = 35
                "C0": row("", finish="aborted"), "P5": row("st", cached=35), "daemon_rc": 0,
                "C1": row("x" * 8, finish="aborted", mt=256), "P~2": row("uv", cached=14),
                "resident_cancels": ["D2", "D3", "D4", "C0", "C1"],
                "loaded": {"arch": "qwen4", "engine": {
                    "ar": {"engine": True, "route": "qwen4_ar"}, "verify": None,
                    "lanes": {"capacity": 4, "records": True, "windows": False}}},
                "S0": row(), "S1": row(), "S0c": row(), "S1c": row()}
        base["S0"]["done"]["continuous_batch"]["max_active_lanes"] = 2
        return {**base, **over}
    good = batch_checks(rows(), True)
    assert good["ok"] and not good["unexercised"] and not good["notes"], good
    assert good["reuse"]["P1r"] == [7, 7]
    for reason in ("aborted", None):
        assert batch_checks(rows(P5=row("st", cached=35, finish=reason)), True)["fails"] == [
            f"P5 did not finish normally (finish_reason {reason!r})"]
    broken_ref = rows(P5=row("st", cached=35, finish="aborted"))
    assert batch_checks(rows(), True, ref=broken_ref)["fails"] == ["reference P5 did not finish normally"]
    # Spare or unreported record slots cannot prove that C1 would evict a record (HIPF-708).
    for loaded in ({"arch": "qwen4", "engine": {"lanes": {"capacity": 5, "records": True}}},
                   {"arch": "qwen4", "engine": {"lanes": {"capacity": 4, "records": False}}},
                   {"arch": "qwen4"}):
        partial = batch_checks(rows(loaded=loaded), True)
        assert partial["ok"] and partial["unexercised"] == [
            "C1: eviction needs four Qwen4 record lanes"], partial
    # A prompt abort never reached the no-mark park decision (HIPF-708).
    for n in (0, 7):
        partial = batch_checks(rows(C1=row("x" * n, finish="aborted", mt=256)), True)
        assert partial["ok"] and partial["unexercised"] == [
            f"C1: the abort landed after {n} decode events, before the 8-event trigger"], partial
    # Window support alone does not distinguish native MTP from DFlash2 (HIPF-735).
    w = rows()
    engine = w["loaded"]["engine"]
    engine["lanes"]["windows"] = True
    engine.update(ar={"engine": False, "route": "qwen4_ar"},
                  verify={"engine": True, "route": "qwen4_spec", "drafter": "mtp"})
    full = batch_checks(w, True)
    assert full["ok"] and not full["unexercised"], full
    engine["verify"]["drafter"] = "dflash2"
    partial = batch_checks(w, True)
    assert partial["ok"] and partial["unexercised"] == [
        "C1: eviction needs Qwen4 AR or native MTP"], partial
    # No cancel is sent when C1 stops before the trigger. Reuse is still mandatory.
    for finish in ("stop", "length"):
        w = rows(C1=row("", finish=finish, mt=256), resident_cancels=["D2", "D3", "D4", "C0"])
        partial = batch_checks(w, True)
        assert partial["ok"] and partial["unexercised"] == [
            "C1: finished after 0 decode events, before the 8-event abort trigger"], partial
        lost = batch_checks({**w, "P~2": row("uv", cached=0)}, True)
        assert not lost["ok"] and lost["fails"] == ["P~2 reused 0 < 14 (its committed turn 1)"]
        assert lost["unexercised"] == partial["unexercised"], lost
    w["C1"]["done"]["finish_reason"] = "aborted"
    assert batch_checks(w, True)["fails"] == [
        "C1: the abort did not land on the resident state (engine log)"]
    w = rows(**{"P~2": row("uv", cached=0)})
    w["loaded"]["engine"]["lanes"]["capacity"] = 5
    lost = batch_checks(w, True)
    assert not lost["ok"] and lost["fails"] == ["P~2 reused 0 < 14 (its committed turn 1)"]
    assert lost["unexercised"] == ["C1: eviction needs four Qwen4 record lanes"], lost
    # a lane that a peer's arrival moved mid-decode equals its twin, also in windows (HIPF-642)
    assert batch_checks(rows(S0=row("aX")), True)["fails"] == ["S0 differs from S0c at the same reuse"]
    assert batch_checks(rows(S0=row()), True)["unexercised"] == ["S0: S1 did not overlap it"]
    assert batch_checks(rows(S1=row("aX", cached=3)), True)["notes"] == [
        "S1 reused 3, S1c 0: tokens not compared"]
    w = rows()
    w["S1"]["done"]["rounds"], w["D~0"]["done"]["rounds"] = 3, 2
    assert batch_checks(w, True)["ok"]
    assert batch_checks(w, True, exact_rounds=True)["fails"] == [
        "S1 ran 3 windows, S1c None", "twins D0/D~0 ran None and 2 windows"], batch_checks(w, True, exact_rounds=True)
    p0 = row()
    p0["done"]["tokens"] = 2  # the old lane count: EOS "b" (98) counted
    assert batch_checks(rows(P0=p0), True, eos_ids=[98])["fails"] == [
        "P0 done.tokens 2 != its ids minus a terminal EOS"]
    p0["done"]["tokens"] = 1
    assert batch_checks(rows(P0=p0), True, eos_ids=[98])["ok"]
    assert batch_checks(rows(P0=p0), False, eos_ids=[])["ok"]  # the legacy reference is not counted
    # negative controls (HIPF-669): a stop-string terminal gets no allowance; a length
    # finish counts its EOS (below min_tokens); a count without ids fails
    def counted_row(text, n, finish="stop", ids=None, min_tokens=0):
        x = row(text, finish=finish)
        x["done"]["tokens"] = n
        x["min_tokens"] = min_tokens
        if ids is not None:
            x["ids"] = ids
        return x
    for p0, ok in ((counted_row("ac", 1), False), (counted_row("ac", 2), True),
                   (counted_row("ab", 1, min_tokens=1), True), (counted_row("ab", 2, min_tokens=1), False),
                   (counted_row("ab", 2, "length", min_tokens=2), True),
                   (counted_row("ab", 1, "length", min_tokens=2), False),
                   # the terminal EOS comes from the request: length on an EOS past min_tokens is not counted
                   (counted_row("ab", 2, "length"), False), (counted_row("ab", 1, "length"), True),
                   (counted_row("ab", 3, "tool_calls"), False), (counted_row("ab", 1, "tool_calls"), True),
                   # an EOS anywhere but last gets no allowance; a stop string ends on an ordinary id
                   (counted_row("bac", 2), False), (counted_row("bac", 3), True),
                   (counted_row("ab", 2, ids=[]), False), (counted_row("", 0, ids=[]), True)):
        assert (miscounted({"P0": p0}, [98]) == []) == ok, (p0, ok)
    # an aborted row is not judged on its count
    aborted = counted_row("ab", 5, "aborted")
    assert miscounted({"P0": aborted}, [98]) == []
    assert miscounted({"P0": {**aborted, "done": {**aborted["done"], "finish_reason": "stop"}}}, [98]) == ["P0"]
    assert batch_checks(rows(P1r=row("cd", cached=0)), True)["fails"] == [
        "P1r reused 0 < 7 (its committed turn 0)", "P1r reused 0 < control P~1 7 (the abort lost reuse)"]
    assert batch_checks(rows(**{"D~1": row("ef", cached=3)}), True)["fails"] == ["D~1 reused 3 < 7 (its committed turn 0)"]
    assert batch_checks(rows(D1r=row("eX", cached=7)), True)["fails"] == ["D1r tokens differ from D~1 at the same reuse"]
    assert batch_checks(rows(D2r=row("ij", cached=0)), True)["fails"] == [
        "D2r reused 0 < 14 (its committed turn 1)", "D2r reused 0 < control D~2 14 (the abort lost reuse)"]
    # a retry below its control fails even where the turn floor holds (a control that reused more)
    assert batch_checks(rows(**{"D~3": row("kl", cached=30), "D~4": row("qr", cached=37),
                                "D4r": row("qr", cached=37)}), True)["fails"] == [
        "D3r reused 21 < control D~3 30 (the abort lost reuse)"]
    # a prompt abort loses its own conversation or the next conversation's reuse (HIPF-610)
    assert batch_checks(rows(D4r=row("qr", cached=0), P4=row("op", cached=0)), True)["fails"] == [
        "P4 reused 0 < 28 (its committed turn 3)", "D4r reused 0 < 28 (its committed turn 3)",
        "D4r reused 0 < control D~4 28 (the abort lost reuse)"]
    # the rollback of a cold prompt abort dropped P's rendering of its replies (HIPF-683 S1)
    assert batch_checks(rows(P5=row("st", cached=0)), True)["fails"] == ["P5 reused 0 < 35 (its committed turn 4)"]
    # a cancel that kept nothing evicted the oldest record, P~1 (Loki HIPF-687 S1)
    assert batch_checks(rows(**{"P~2": row("uv", cached=0)}), True)["fails"] == [
        "P~2 reused 0 < 14 (its committed turn 1)"]
    assert batch_checks(rows(D4=row("x", finish="aborted")), True)["unexercised"] == [
        "D4: the abort landed after 1 decode events, not in the prompt"]
    # "prompt" mode: a control that reused its twin's prompt past its own turn controls nothing
    twin = rows(**{"D~4": row("qr", cached=40)})
    assert batch_checks(twin, True)["fails"] == ["D4r reused 28 < control D~4 40 (the abort lost reuse)"]
    tw = batch_checks(twin, True, "prompt", rows())
    assert tw["ok"] and "control D~4 reused 40 > its committed 28: D4r not compared" in tw["notes"], tw
    # "prompt" mode (Gemma 4): any reuse > 0 and >= legacy's; the committed turn is not required
    gem = rows(**{"P~1": row("cd", cached=3), "P1r": row("cd", cached=3)})
    leg = rows(**{"P~1": row("cd", cached=3), "D~1": row("ef", cached=2), "P1r": row("cd", cached=3)})
    assert batch_checks(gem, True)["fails"] == ["P~1 reused 3 < 7 (its committed turn 0)",
                                                "P1r reused 3 < 7 (its committed turn 0)"]
    gem["loaded"] = {"arch": "gemma4"}
    ok_g = batch_checks(gem, True, "prompt", leg)
    assert ok_g["ok"] and not ok_g["unexercised"] and ok_g["reuse"]["D~1"] == [7, 7, 2], ok_g
    assert batch_checks(rows(**{"D~1": row("ef", cached=1), "D1r": row("ef", cached=1)}), True, "prompt", leg
                        )["fails"] == ["D~1 reused 1 < legacy 2", "D1r reused 1 < legacy 7"]
    assert batch_checks(rows(**{"P~1": row("cd", cached=0)}), True, "prompt")["fails"] == ["P~1 reused no prefix"]
    assert batch_checks(rows(D2r=row("iX", cached=14)), True)["fails"] == ["D2r tokens differ from D~2 at the same reuse"]
    more = batch_checks(rows(D1r=row("eX", cached=9), D2r=row("ij", cached=16), D3r=row("kl", cached=23),
                             D4r=row("qX", cached=30)),
                        True)  # more than the control: not compared
    assert more["ok"] and more["notes"]
    assert batch_checks(rows(**{"P~0": row("aX")}), True)["fails"] == ["twins P0/P~0 differ at turn 0"]
    assert not batch_checks(rows(P0=row(loop="legacy")), True)["ok"]
    assert batch_checks(rows(P0=row(loop="legacy")), False)["ok"]
    assert not batch_checks(rows(D1r=row(typ="error")), True)["ok"]
    assert not batch_checks(rows(daemon_rc=1), True)["ok"]
    # D2's abort taken in a lane (the timing changed): the reuse gates pass, this one fails
    assert batch_checks(rows(resident_cancels=["D3", "D4", "C0", "C1"]), True)["fails"] == [
        "D2: the abort did not land on the resident state (engine log)"]
    assert batch_checks(rows(resident_cancels=[]), False)["ok"]  # the legacy reference logs none
    late = batch_checks(rows(P1=row("ab", finish="aborted"), D1=row("x" * 200, finish="aborted", mt=256)), True)
    assert late["ok"] and len(late["unexercised"]) == 2
    assert batch_checks(rows(D1=row("x" * 9, finish="length", mt=256)), True)["unexercised"]
    assert batch_checks(rows(P1r=row("cd", cached=7, batched=False)), True)["unexercised"]
    noted = batch_checks(rows(refused=["P0", "P~0"]), True)
    assert noted["ok"] and noted["notes"] == ["lane records not continued (engine log): P0, P~0"]
    starts = [json.dumps({"type": "gen_start", "id": i}) for i in ("P0", "P~0", "D0")] + ['{"type":"token","id":"P0"}']
    assert refused_records(starts, "[engine] lane record 2 not continued: x\n[engine] lane record 7 not continued: y\n"
                           ) == ["P~0", "tag 7"]
    assert refused_records(starts, "[engine] request 3 cancelled on the resident state\n", RESIDENT_CANCEL) == ["D0"]
    loaded = {"arch": "qwen4", "engine": {"verify": {"engine": True, "drafter": "mtp",
                                                       "route": "qwen4_spec"},
                                          "lanes": {"windows": True, "records": True}}}
    def mtp_rows():
        a0 = row("warm", prefill=10)
        a1 = row("retry", cached=hist_len(a0), prefill=12)
        abort = row("", finish="aborted")
        abort["done"]["completion_tokens"] = 0
        abort.update(abort_sent=True, prefill_progress={"id": "A1", "attempt_id": 1,
                                                         "done": 4, "total": 12})
        return ({"loaded": loaded, "native_mtp_loaded": True, "daemon_rc": 0, "A0": a0,
                 "B0": row("other"), "A1_abort": abort, "A1_retry": a1,
                 "prefill_abort_witnesses": [{"id": "A1", "attempt_id": 1}]},
                {"loaded": loaded, "native_mtp_loaded": True, "daemon_rc": 0, "A0": a0,
                 "B0": row("other"), "A1_control": a1})
    test, control = mtp_rows()
    assert native_mtp_prefill_checks(loaded, test, control)["ok"]
    test, control = mtp_rows()
    test["B0"]["ids"][0][0] += 1
    assert native_mtp_prefill_checks(loaded, test, control)["fails"] == ["test/control B0 token ids differ"]
    for label, name in (("test", "A0"), ("test", "A1_retry"), ("control", "A1_control")):
        test, control = mtp_rows()
        run = test if label == "test" else control
        run[name] = {**run[name], "done": {**run[name]["done"], "finish_reason": "aborted"}}
        assert native_mtp_prefill_checks(loaded, test, control)["fails"] == [
            f"{label} {name} did not finish normally"]
    for label in ("test", "control"):
        test, control = mtp_rows()
        run = test if label == "test" else control
        run["B0"]["done"]["finish_reason"] = "aborted"
        assert f"{label} B0 did not finish normally" in native_mtp_prefill_checks(
            loaded, test, control)["fails"]
    for label in ("test", "control"):
        test, control = mtp_rows()
        run = test if label == "test" else control
        run["B0"]["ids"] = []
        assert f"{label} B0 has no committed token IDs" in native_mtp_prefill_checks(
            loaded, test, control)["fails"]
    assert parse_prefill_abort_witnesses(
        '[engine] speculative prefill abort: {"id":"A1","attempt_id":1}\n'
    ) == [{"id": "A1", "attempt_id": 1}]
    test, control = mtp_rows()
    test["prefill_abort_witnesses"] = []
    test["A1_retry"]["done"]["cached_tokens"] = 0
    red = native_mtp_prefill_checks(loaded, test, control)
    assert any("phase witness" in f for f in red["fails"]) and any("full A0 turn" in f for f in red["fails"])
    for witness in ({"id": "A1", "attempt_id": 2}, {"id": "other", "attempt_id": 1}):
        test, control = mtp_rows()
        test["prefill_abort_witnesses"] = [witness]
        assert any("phase witness" in f for f in native_mtp_prefill_checks(
            loaded, test, control)["fails"])
    test, control = mtp_rows()
    test["A1_abort"]["events"] = [["t", "late"]]
    test["A1_abort"]["done"]["completion_tokens"] = 1
    assert not native_mtp_prefill_checks(loaded, test, control)["ok"]
    test, control = mtp_rows()
    test["A1_retry"] = row("different", cached=hist_len(test["A0"]))
    assert any("token ids" in f for f in native_mtp_prefill_checks(loaded, test, control)["fails"])
    test, control = mtp_rows()
    control["A0"] = row("cold")
    assert any("A0 token ids" in f for f in native_mtp_prefill_checks(loaded, test, control)["fails"])
    test, control = mtp_rows()
    test["A1_abort"]["prefill_progress"]["total"] = 11
    assert any("warm control A1" in f for f in native_mtp_prefill_checks(loaded, test, control)["fails"])
    test, control = mtp_rows()
    test["A1_abort"]["prefill_progress"]["attempt_id"] = 2
    assert any("prefill_progress" in f for f in native_mtp_prefill_checks(loaded, test, control)["fails"])
    assert not native_mtp_batch_loaded({"arch": "gemma4", "engine": loaded["engine"]})
    assert native_mtp_batch_candidate({"load": {"mtp_mode": "on"}}, {"arch": "qwen4"})
    assert native_mtp_batch_candidate({"load": {"mtp_mode": "auto"}}, loaded)
    assert not native_mtp_batch_candidate({"load": {"mtp_mode": "on"}},
                                          {"arch": "gemma4", "engine": loaded["engine"]})
    assert not native_mtp_batch_candidate({"load": {"mtp_mode": "on", "drafter": "other"}},
                                          {"arch": "qwen4"})
    test, control = mtp_rows()
    assert not native_mtp_prefill_checks({"arch": "qwen4"}, test, control)["ok"]
    absent = {"loaded": {"arch": "qwen4"}, "daemon_rc": 0}
    verdict = native_mtp_prefill_checks(absent["loaded"], absent, absent)
    assert not verdict["ok"] and "test load ack is not Qwen4 native MTP" in verdict["fails"]


def foreign_build_running(proc="/proc"):
    """A rustc or cargo process runs on the host: a foreign build costs a bench phase 10-24 % tok/s."""
    for comm in Path(proc).glob("[0-9]*/comm"):
        try:
            if comm.read_text().strip() in ("rustc", "cargo"):
                return True
        except OSError:
            pass
    return False


def run_timed(cmd, env, stdout, stderr, period=1.0):
    """Run cmd; return (rc, seconds of the run in which a foreign build ran, sampled every `period`)."""
    proc, busy = subprocess.Popen(cmd, env=env, stdout=stdout, stderr=stderr), 0.0
    while True:
        try:
            return proc.wait(timeout=period), busy
        except subprocess.TimeoutExpired:
            busy += period * foreign_build_running()


def conc_phases_self_test():
    """run_conc records the foreign-build seconds per bench phase: a fake `hipfire` is busy in k=2 only. The env
    of each bench pins the chat date over another caller date, and a route `env` replaces the pin (HIPF-1557,
    HIPF-1559, HIPF-1593)."""
    global foreign_build_running, wait_gpu_released
    from unittest import mock
    saved = foreign_build_running, wait_gpu_released
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fake = tmp / "hipfire"
        # the legacy arm only records its date: the phase check reads the engine arm
        fake.write_text('#!/bin/sh\nk=""; while [ $# -gt 0 ]; do [ "$1" = --concurrency ] && k=$2; shift; done\n'
                        f'echo "$HIPFIRE_CHAT_CURRENT_DATE" >> {tmp}/date; echo "$TAP_IMAGE" >> {tmp}/image\n'
                        '[ "$HIPFIRE_ENGINE_LOOP" = engine ] || exit 1\n'
                        f'[ "$k" = 2 ] && touch {tmp}/busy; sleep 2.5; rm -f {tmp}/busy; exit 1\n')
        fake.chmod(0o755)
        foreign_build_running, wait_gpu_released = (lambda: (tmp / "busy").exists()), (lambda *a, **k: None)
        try:
            route = {"model": "m", "name": "t", "chat_system": True,
                     "conc": {"k": "1,2", "runs": 1, "arms": [["engine", "batch"], ["legacy", "noslots"]],
                              "args": ["--num-prompts", "1"], "image": "/x/dog.png"}}
            route["conc"]["ack_exact_greedy"] = False
            args = types.SimpleNamespace(hipfire=str(fake), daemon="/bin/true")
            with mock.patch.dict(os.environ, {"HIPFIRE_CHAT_CURRENT_DATE": "2026-12-20"}):  # the pin replaces it
                arms = run_conc(args, route, tmp)
                route["env"] = {"HIPFIRE_CHAT_CURRENT_DATE": "2026-12-21"}  # and a route date replaces the pin
                run_conc(args, route, tmp)
        finally:
            foreign_build_running, wait_gpu_released = saved
        dates, images = (tmp / "date").read_text().split(), (tmp / "image").read_text().split()
    assert images == ["/x/dog.png"] * 8, images  # the tap of each bench gets the route's `conc.image` (HIPF-2050)
    phases = arms["engine-batch"]["phases"]
    assert phases["k1"]["foreign_build_s"] == 0.0 and 2.0 <= phases["k2"]["foreign_build_s"] <= 3.0, phases
    assert dates == [CHAT_DATE] * 4 + ["2026-12-21"] * 4, dates  # one bench per arm and k (chat_system)


def host_state(own_pid=None):
    kfd = []
    for pdir in Path("/proc").glob("[0-9]*"):
        try:
            if pdir.name != str(own_pid) and any(
                    os.readlink(f).startswith("/dev/kfd") for f in (pdir / "fd").iterdir()):
                kfd.append(f"{pdir.name}:{(pdir / 'comm').read_text().strip()}")
        except OSError:
            pass
    sclk = []
    for f in Path("/sys/class/drm").glob("card*/device/pp_dpm_sclk"):
        try:
            levels = f.read_text().splitlines()
        except OSError:  # a runtime-suspended GPU answers EBUSY
            sclk.append("unreadable")
            continue
        sclk += [ln.split(":")[1].strip(" *") for ln in levels if ln.endswith("*")]
    return {"loadavg": os.getloadavg(), "kfd": kfd, "gfxclk": sclk}


def _wait_gpu_lock(timeout_s):
    """Wait until no hipfire GPU reservation lock is held. False when the deadline hits."""
    deadline = time.time() + timeout_s
    for path in [*Path("/run/lock/hipfire").glob("gpu-*.lock"), *Path("/tmp/hipfire-locks").glob("gpu-*.lock")]:
        try:
            f = open(path)
        except OSError:
            continue
        with f:
            while True:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(f, fcntl.LOCK_UN)
                    break
                except BlockingIOError:
                    if time.time() > deadline:
                        return False
                    time.sleep(0.5)
    return True


# Device-memory wait (HIPF-2209). A bench can return while its daemon still holds the
# model, and the next arm's load then refuses on free device memory. On a unified-memory
# card the loader's guard reads min(hipMemGetInfo free, MemAvailable - CMA + the TTM
# page-pool estimate) (crates/rdna-compute/src/uma_memory.rs). The pool parks freed GTT
# pages outside every /proc/meminfo counter, so MemAvailable alone understates what a
# GTT allocation can take, and mem_info_gtt_used alone says nothing about the host side.
# The wait polls both figures until they are back at the run's baseline (sampled before
# any arm loaded) and logs every sample.

MEM_WAIT_LIMIT_S = 600.0        # cap of one wait; AB_MEM_WAIT_LIMIT_S overrides
MEM_WAIT_POLL_S = 1.0
MEM_WAIT_GTT_MARGIN = 1 << 30    # live GTT may stay this far above the baseline
MEM_WAIT_HOST_MARGIN = 4 << 30   # host-available may stay this far below the baseline
UNTRACKED_KERNEL_BYTES = 4 << 30  # kernel memory in no meminfo counter (uma_memory.rs)
TTM_PAGE_BYTES = 4096
MEMINFO_TRACKED = ("MemFree", "Buffers", "Cached", "SwapCached", "AnonPages", "Slab",
                   "KernelStack", "ShadowCallStack", "PageTables", "SecPageTables",
                   "VmallocUsed", "Percpu", "Hugetlb", "Zswap", "Unaccepted", "Balloon")


def meminfo_bytes(text):
    """{field: bytes} of a /proc/meminfo text."""
    fields = {}
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        words = rest.split()
        if sep and words and words[0].isdigit():
            fields[key] = int(words[0]) * 1024
    return fields


def zoneinfo_cma_bytes(text):
    """Bytes of CMA pageblocks: the sum of the per-zone `cma` lines (uma_memory.rs)."""
    total = 0
    for line in text.splitlines():
        words = line.split()
        if words[:1] == ["cma"] and len(words) > 1 and words[1].isdigit():
            total += int(words[1]) * TTM_PAGE_BYTES
    return total


def ttm_pool_estimate_bytes(fields, gtt_used, pool_size_pages):
    """Freed GTT pages TTM parks in its page pool, which no meminfo counter and no
    mem_info_gtt_used shows (uma_memory.rs ttm_pool_estimate_from)."""
    tracked = sum(fields.get(k, 0) for k in MEMINFO_TRACKED)
    tracked += max(fields.get("KReclaimable", 0) - fields.get("SReclaimable", 0), 0)
    untracked = fields.get("MemTotal", 0) - tracked - gtt_used - UNTRACKED_KERNEL_BYTES
    return max(min(untracked, pool_size_pages * TTM_PAGE_BYTES), 0)


def host_available_bytes(fields, cma_bytes, gtt_used, pool_size_pages):
    """Host RAM a GTT allocation can still take: MemAvailable - CMA + the pool estimate
    (uma_memory.rs host_available_from). None when MemAvailable is unreadable."""
    if "MemAvailable" not in fields:
        return None
    return max(fields["MemAvailable"] - cma_bytes, 0) + ttm_pool_estimate_bytes(
        fields, gtt_used, pool_size_pages)


def amdgpu_memory():
    """[(pci, gtt_used, vram_used)] of every amdgpu card, like amdgpu_gtt_used_bytes
    (uma_memory.rs): a host allocation can count against another card than the one the
    process runs on. [] when no card exposes the counters."""
    cards = []
    for card in sorted(Path("/sys/class/drm").glob("card*")):
        if not card.name[4:].isdigit():
            continue
        dev = card / "device"
        try:
            gtt = int((dev / "mem_info_gtt_used").read_text().strip())
            vram = int((dev / "mem_info_vram_used").read_text().strip())
            pci = dev.resolve().name
        except (OSError, ValueError):
            continue
        cards.append((pci, gtt, vram))
    return cards


def device_memory_state():
    """One snapshot of the memory the loader's guard sees, or None when the counters
    are unreadable (no amdgpu card, no meminfo): the wait then skips."""
    try:
        fields = meminfo_bytes(Path("/proc/meminfo").read_text())
        cma = max(fields.get("CmaFree", 0), fields.get("CmaTotal", 0),
                  zoneinfo_cma_bytes(Path("/proc/zoneinfo").read_text()))
        pool_pages = int(Path("/sys/module/ttm/parameters/page_pool_size").read_text().strip())
    except (OSError, ValueError):
        return None
    cards = amdgpu_memory()
    if not cards or "MemTotal" not in fields:
        return None
    gtt = sum(g for _, g, _ in cards)
    host = host_available_bytes(fields, cma, gtt, pool_pages)
    if host is None:
        return None
    return {"gtt_used": gtt, "vram_used": sum(v for _, _, v in cards), "host_available": host,
            "mem_available": fields.get("MemAvailable", 0),
            "pool_estimate": ttm_pool_estimate_bytes(fields, gtt, pool_pages),
            "cards": {pci: {"gtt_used": g, "vram_used": v} for pci, g, v in cards}}


_MEM_BASELINE = None


def mem_baseline_sample():
    """Take the run's device-memory baseline now, before any arm loaded (HIPF-2209)."""
    global _MEM_BASELINE
    if _MEM_BASELINE is None:
        _MEM_BASELINE = device_memory_state()


def mem_back(baseline, state):
    """Whether the device memory is back at its baseline: the live GTT is back (the
    previous arm's daemon has released it) and the host RAM a GTT allocation can take
    is back."""
    return (state["gtt_used"] <= baseline["gtt_used"] + MEM_WAIT_GTT_MARGIN
            and state["host_available"] >= baseline["host_available"] - MEM_WAIT_HOST_MARGIN)


def wait_device_memory(limit_s=None, log=None):
    """Wait until the previous arm's device memory is back (HIPF-2209), at most limit_s,
    logging every sample. Skips when AB_MEM_WAIT=0 or the counters are unreadable. The
    first call of a run takes the baseline when main did not sample it yet."""
    global _MEM_BASELINE
    if os.environ.get("AB_MEM_WAIT") == "0":
        return
    if limit_s is None:
        try:
            limit_s = float(os.environ.get("AB_MEM_WAIT_LIMIT_S", MEM_WAIT_LIMIT_S))
        except ValueError:
            limit_s = MEM_WAIT_LIMIT_S
    log = log or (lambda line: print(line, file=sys.stderr))
    state = device_memory_state()
    if state is None:
        return
    if _MEM_BASELINE is None:
        _MEM_BASELINE = state
    t0 = time.monotonic()
    while True:
        waited = time.monotonic() - t0
        back = mem_back(_MEM_BASELINE, state)
        log(f"mem-wait waited={waited:.1f}s back={back} gtt_used={state['gtt_used']} "
            f"vram_used={state['vram_used']} host_available={state['host_available']} "
            f"mem_available={state['mem_available']} pool_estimate={state['pool_estimate']} "
            f"cards={state['cards']}")
        if back:
            if waited >= MEM_WAIT_POLL_S:
                log(f"mem-wait memory back after {waited:.1f}s")
            return
        if waited >= limit_s:
            log(f"mem-wait limit {limit_s:.0f}s expired, memory not back")
            return
        time.sleep(MEM_WAIT_POLL_S)
        state = device_memory_state()
        if state is None:
            return


def wait_gpu_released(timeout_s=120):
    """Wait until no hipfire GPU reservation lock is held: the previous arm's daemon can still
    hold it after its bench returned (`FATAL ... already reserved`, Loki HIPF-557 N3).
    Then wait until that daemon's device memory is back (HIPF-2209)."""
    if _wait_gpu_lock(timeout_s):
        wait_device_memory()


PERF_EPS = 1e-9  # float noise only: a ratio of exactly 98 % passes, 97.9996 % does not


def perf_ok(legacy, engine, decode_gain=False):
    """G-perf: each engine median must stay at or above 98 % of legacy."""
    p, lp = engine.get("prefill_tok_s"), legacy.get("prefill_tok_s")
    d, ld = engine.get("decode_tok_s"), legacy.get("decode_tok_s")
    floor = 0.98 - PERF_EPS
    if not lp or not p or not ld or not d or p < floor * lp or d < floor * ld:
        return False
    return "intended" if decode_gain and d > 1.02 * ld else True


def positive_int(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n


PERF_RATES = ("prefill_tok_s", "decode_tok_s")


def perf_rates(arm, rid, r, cache_capable):
    """The rates and cached tokens of one finished perf-stage request. A failed request, a missing
    rate or a prefix reuse above 5 % of the prompt stops the run: G-perf pairs the reps of the two
    arms, so a missing rep must not shrink a median (HIPF-1129). A route that reports no
    `cached_tokens` is unknown (None), not zero, and fails when its load ack says `cache_capable`."""
    dn = r["done"]
    if r["type"] != "done" or dn.get("finish_reason") not in NORMAL_FINISH:
        raise RuntimeError(f"perf {arm} {rid} did not finish normally: {r['type']} {json.dumps(dn)[:200]}")
    cached = dn.get("cached_tokens")
    if cached is None and cache_capable:
        raise RuntimeError(f"perf {arm} {rid}: cache capable route reports no cached_tokens")
    fresh = dn.get("prefill_tokens") or 0
    if (cached or 0) > 0.05 * ((cached or 0) + fresh):
        raise RuntimeError(f"perf {arm} {rid} reused {cached} of {cached + fresh} prompt tokens")
    # Routes without the *_tok_s fields: same prompt on both arms, so a rate
    # from prefill_ms (and tokens/decode_ms) gives the same relative delta.
    pre = dn.get("prefill_tok_s") or (1000 / dn["prefill_ms"] if dn.get("prefill_ms") else None)
    dec = dn.get("decode_tok_s") or (1000 * dn.get("tokens", 0) / dn["decode_ms"] if dn.get("decode_ms") else None)
    if not pre or not dec:
        raise RuntimeError(f"perf {arm} {rid}: no prefill or decode rate in {json.dumps(dn)[:200]}")
    return {"prefill_tok_s": pre, "decode_tok_s": dec, "cached_tokens": cached,
            "prefill_field": "prefill_tok_s" if dn.get("prefill_tok_s") else "1000/prefill_ms"}


def run_perf(args, route, out):
    """One daemon per arm serves all --perf-reps (HIPF-1129), legacy arm first. Rep N sends the same
    prompt to both arms, and it opens with N, so no rep reuses the prefix of another beyond the chat
    template. The reps are different workloads (speculation follows the text), so G-perf takes the
    median of the per-rep deltas, not the delta of the arm medians."""
    rows = {arm: [] for arm in ARMS}
    for arm in ARMS:
        env = arm_env(route, arm, token_ids=False)
        d = Daemon(args.daemon, env, f"{out}/{route['name']}.perf.{arm}", args.timeout)
        try:
            cache_capable = bool(d.load(route["model"], route.get("load", {})).get("cache_capable"))
            w = d.generate("warm", greedy("Hello.", 8))
            if w["type"] != "done" or w["done"].get("finish_reason") not in NORMAL_FINISH:
                raise RuntimeError(f"perf {arm} warm did not finish normally: {w['type']} {json.dumps(w['done'])[:200]}")
            for rep in range(args.perf_reps):
                host = host_state(d.p.pid)
                # no ignore_eos on the wire: the counting tail keeps decode going to the budget
                prompt = f"{rep}. " + LONG + "\nThen count from 1 to 500, comma separated."
                r = d.generate(f"perf{rep}", greedy(prompt, route.get("perf_decode_tokens", 256)))
                rows[arm].append({**perf_rates(arm, f"perf{rep}", r, cache_capable), "host": host,
                                  "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16]})
        except BaseException as err:
            try:
                d.close(note=False)  # keep the request error; a daemon status after a failure is not the cause
            except OSError as cleanup:
                if isinstance(err, (RuntimeError, queue.Empty)):
                    what = str(err) or f"perf {arm}: no daemon output within --timeout ({args.timeout:g} s)"
                    raise RuntimeError(f"{what} (cleanup also failed: {cleanup})") from err
            raise
        try:
            rc = d.close(note=False)  # a problem is raised below
        except OSError as err:
            raise RuntimeError(f"perf {arm} daemon cleanup failed: {err}") from err
        if d.unload_problem:
            raise RuntimeError(f"perf {arm} daemon shutdown not clean: {d.unload_problem} (rc={d.p.returncode})")
        if rc != 0:
            raise RuntimeError(f"perf {arm} daemon exited rc={rc} after unload")
    summary = {arm: {k: statistics.median(x[k] for x in rows[arm]) for k in PERF_RATES} for arm in ARMS}
    # The reps are different workloads, so the gate compares the two arms rep by rep (engine/legacy ratio of
    # the same prompt) and takes the median ratio. perf_ok then reads it against a baseline of 1.0.
    ratios = {k: [e[k] / l[k] for l, e in zip(rows["legacy"], rows["engine"])] for k in PERF_RATES}
    ratio = {k: statistics.median(v) for k, v in ratios.items()}
    for k in PERF_RATES:
        summary[f"{k}_delta_pct"] = round(100 * (ratio[k] - 1), 4)
    summary["paired_delta_pct"] = {k: [round(100 * (x - 1), 4) for x in v] for k, v in ratios.items()}
    summary["g_perf"] = perf_ok({k: 1.0 for k in PERF_RATES}, ratio, route.get("perf_decode_gain", False))
    return {"policy": "resident-daemon", "reps": rows, "median": summary}


# A fake daemon for perf_self_test. FAKE_* env vars pick one fault: FAKE_CACHED=arm:rep:n,
# FAKE_ERROR=arm:id, FAKE_FINISH=arm:id:reason, FAKE_NORATE=arm:id, FAKE_NOCACHED=1, FAKE_CC=0,
# FAKE_EXIT=arm:code (exit status after the unload), FAKE_UNLOAD=arm:MODE (MODE: err_ack = an unload
# error, then `unloaded`; err_exit = an unload error, then exit 0; eof = exit 0 with no answer; null = a
# JSON null, then `unloaded`; null_silent = a JSON null, then silence; silent = no answer, exit 0 on stdin
# EOF; deaf = no answer, ignores stdin EOF), FAKE_SIGNAL=arm (SIGTERM after `unloaded`), FAKE_HANG=arm (no
# exit after `unloaded`), FAKE_PRE and FAKE_DEC (one engine rate factor for every rep). By default the
# engine arm is faster than legacy by a different factor in each rep.
# Reps 0 and 1 send explicit `prefill_tok_s` and `decode_tok_s` that differ from the rates that
# `prefill_ms` and `decode_ms` give, and a `tok_s` that is neither. Rep 2 and the warm request send ms only.
FAKE_PERF_DAEMON = '''#!PY
import json, os, signal, sys, time
arm, out = os.environ["HIPFIRE_ENGINE_LOOP"], os.environ["FAKE_OUT"]
PRE, DEC = (1.01, 1.03, 0.98), (0.97, 1.05, 1.015)
P_RATE, D_RATE = (800.0, 910.0), (50.0, 55.0)
log = lambda name, *x: open(f"{out}.{name}", "a").write(json.dumps(x) + "\\n")
log("events", "start", arm)
log("pids", arm, os.getpid())
def stop(code=0):
    log("events", "exit", arm)
    sys.exit(code)
for line in sys.stdin:
    m = json.loads(line)
    if m["type"] == "load":
        print(json.dumps({"type": "loaded", "cache_capable": os.environ.get("FAKE_CC") != "0"}))
    elif m["type"] == "unload":
        log("events", "unload", arm)
        mode = os.environ.get("FAKE_UNLOAD", "").split(":")
        mode = mode[1] if mode[0] == arm else ""
        if mode in ("err_ack", "err_exit"):
            print(json.dumps({"type": "error", "message": "unload failed"}), flush=True)
        if mode == "late_err":  # a late error of an earlier request is not an unload error
            print(json.dumps({"type": "error", "id": "old", "message": "late"}), flush=True)
        if mode in ("null", "null_silent"):
            print("null", flush=True)
        if mode in ("err_exit", "eof"):
            stop()
        if mode == "deaf":
            time.sleep(60)
        if mode in ("silent", "null_silent", "deaf"):
            continue
        print(json.dumps({"type": "unloaded"}), flush=True)
        if os.environ.get("FAKE_SIGNAL") == arm:
            os.kill(os.getpid(), signal.SIGTERM)
        if os.environ.get("FAKE_HANG") == arm:
            time.sleep(60)
    elif m["type"] == "generate":
        rid = m["id"]
        log("reqs", arm, rid, m["prompt"], m["max_tokens"])
        if os.environ.get("FAKE_MUTE", "").split(":")[:2] == [arm, rid]:
            continue  # a request that never gets an answer
        rep = int(rid[4:]) if rid.startswith("perf") else None
        pms, dms, prate, drate = 100.0, 40.0, None, None
        if rep is not None:
            pms, dms = 100 * 1.25 ** rep, 40.0 + 10 * rep
            prate, drate = (P_RATE[rep], D_RATE[rep]) if rep < 2 else (None, None)
            if arm == "engine":
                pf, df = float(os.environ.get("FAKE_PRE", PRE[rep])), float(os.environ.get("FAKE_DEC", DEC[rep]))
                pms, dms = pms / pf, dms / df
                if prate:
                    prate, drate = prate * pf, drate * df
        want = lambda name: os.environ.get(name, "").split(":")[:2] == [arm, rid]
        cached = 0
        c = os.environ.get("FAKE_CACHED", "").split(":")
        if c[:2] == [arm, str(rep)]:
            cached = int(c[2])
        done = {"type": "done", "id": rid, "tokens": 4, "prefill_ms": pms, "decode_ms": dms, "tok_s": 33.0,
                "finish_reason": "length", "cached_tokens": cached, "prefill_tokens": 2955 - cached}
        if prate:
            done.update(prefill_tok_s=prate, decode_tok_s=drate)
        if want("FAKE_FINISH"):
            done["finish_reason"] = os.environ["FAKE_FINISH"].split(":")[2]
        if want("FAKE_NORATE"):
            for k in ("prefill_ms", "prefill_tok_s"):
                done.pop(k, None)
        if os.environ.get("FAKE_NOCACHED"):
            del done["cached_tokens"]
        print(json.dumps({"type": "token", "id": rid, "text": "x"}))
        print(json.dumps({"type": "error", "id": rid, "message": "boom"} if want("FAKE_ERROR") else done))
    sys.stdout.flush()
code = os.environ.get("FAKE_EXIT", "").split(":")
stop(int(code[1]) if code[0] == arm else 0)
'''


def perf_self_test():
    """The shutdown notes that `Daemon.close` prints go to a buffer, so that a good run prints nothing."""
    import contextlib, io
    wait = Daemon.close_wait_s
    Daemon.close_wait_s = 1  # a fake daemon exits at once, or never
    try:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            _perf_self_test(err)
    finally:
        Daemon.close_wait_s = wait


def _perf_self_test(err):
    """run_perf: one daemon per arm, legacy stopped before engine starts, the same ordered requests on
    both arms, a distinct prompt for each rep, the explicit and the ms-derived rates, paired deltas
    that the gate reads unrounded (one-sided: 97.996 % of legacy fails, exactly 98 % and any gain pass), and a
    stop on a failed request, a missing rate, a missing cache count, an unload error or a missing
    `unloaded`, a daemon exit status (also a signal and a kill), a failed log close, or a prefix reuse
    above 5 % (147 of 2955 passes in engine rep 1, 148 fails in engine rep 0 and in legacy rep 2).
    Every daemon is reaped, also after a failure."""
    for bad in ("0", "-1"):  # argument parsing stops it, before any daemon starts
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--perf-reps", bad],
                           capture_output=True, text=True)
        assert r.returncode == 2 and "--perf-reps: must be 1 or more" in r.stderr, (bad, r.returncode, r.stderr[-200:])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        daemon = tmp / "daemon"
        daemon.write_text(FAKE_PERF_DAEMON.replace("PY", sys.executable, 1))
        daemon.chmod(0o755)
        n = [0]

        def run(reps=3, link=(), timeout=30, **fake):
            """link: arms whose daemon log is /dev/full, so that closing it fails."""
            n[0] += 1
            for f in tmp.glob("fake.*"):
                f.unlink()
            out = tmp / f"out{n[0]}"
            out.mkdir()
            for arm in link:
                (out / f"t.perf.{arm}.jsonl").symlink_to("/dev/full")
            args = types.SimpleNamespace(daemon=str(daemon), timeout=timeout, perf_reps=reps)
            route = {"name": "t", "model": "m", "perf_decode_tokens": 77, "env": {"FAKE_OUT": str(tmp / "fake"), **fake}}
            return run_perf(args, route, out)

        def log(name):
            return [json.loads(x) for x in (tmp / f"fake.{name}").read_text().splitlines()]

        def fails(why, *more, **fake):
            try:
                run(**fake)
            except RuntimeError as err:
                for w in (why, *more):
                    assert w in str(err), (w, err)
            else:
                raise AssertionError(f"run_perf passed {fake}")
            for _, pid in log("pids"):  # every daemon is stopped and reaped (a zombie still answers kill 0)
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    continue
                raise AssertionError(f"daemon {pid} not reaped after {fake}")

        got = run()
        assert got["policy"] == "resident-daemon"
        # one daemon per arm, legacy first and stopped before the engine daemon starts
        assert [e for e in log("events") if e[0] != "unload"] == [
            ["start", "legacy"], ["exit", "legacy"], ["start", "engine"], ["exit", "engine"]]
        reqs = {arm: [(rid, p) for a, rid, p, _ in log("reqs") if a == arm] for arm in ARMS}
        assert [t for _, _, _, t in log("reqs")] == [8, 77, 77, 77] * 2  # the route sets the perf decode budget
        assert [rid for rid, _ in reqs["legacy"]] == ["warm", "perf0", "perf1", "perf2"]
        assert reqs["legacy"] == reqs["engine"] and len({p for _, p in reqs["legacy"]}) == 4
        assert reqs["legacy"][0][1] == "Hello." and all(p.startswith(f"{i}. ") for i, (_, p) in enumerate(reqs["legacy"][1:]))
        for arm in ARMS:
            assert [x["cached_tokens"] for x in got["reps"][arm]] == [0, 0, 0]
            assert [x["prompt_sha256"] for x in got["reps"][arm]] == [
                hashlib.sha256(p.encode()).hexdigest()[:16] for _, p in reqs[arm][1:]]
            assert [x["prefill_field"] for x in got["reps"][arm]] == ["prefill_tok_s", "prefill_tok_s", "1000/prefill_ms"]
        m = got["median"]
        # paired deltas +1/+3/-2 % (prefill) and -3/+5/+1.5 % (decode); the arm medians would give +1 % and +5 %
        assert (m["prefill_tok_s_delta_pct"], m["decode_tok_s_delta_pct"]) == (1.0, 1.5) and m["g_perf"] is True
        # rates: explicit for reps 0 and 1 (800, 910 and 50, 55), the ms fallback for rep 2 (6.4 and 66.67)
        close = lambda a, b: abs(a - b) < 1e-6
        assert close(m["legacy"]["prefill_tok_s"], 800.0) and close(m["engine"]["prefill_tok_s"], 808.0)
        assert close(m["legacy"]["decode_tok_s"], 55.0) and close(m["engine"]["decode_tok_s"], 57.75)
        assert close(got["reps"]["legacy"][2]["prefill_tok_s"], 6.4) and close(got["reps"]["legacy"][2]["decode_tok_s"], 1000 * 4 / 60)
        # one-sided gate: at least 98 % of legacy on each metric, a gain of any size passes, and the gate reads
        # the unrounded medians (the receipt keeps four decimals)
        for fake, ok in (({"FAKE_PRE": "1.5"}, True), ({"FAKE_PRE": "3"}, True), ({"FAKE_PRE": "0.98004"}, True),
                         ({"FAKE_PRE": "0.97996"}, False), ({"FAKE_DEC": "1.5"}, True), ({"FAKE_DEC": "3"}, True),
                         ({"FAKE_DEC": "0.98004"}, True), ({"FAKE_DEC": "0.97996"}, False)):
            assert run(**fake)["median"]["g_perf"] is ok, fake
        # 97.99996 % prints as -2.0 and still fails
        fast = run(FAKE_PRE="0.9799996")["median"]
        assert fast["prefill_tok_s_delta_pct"] == -2.0 and fast["g_perf"] is False
        # exactly 98 % passes on both rates. With 2 reps the median is the mean of two pairs, and the rate
        # pairs 800 and 910 (prefill), 50 and 55 (decode) give a ratio of exactly 0.98 (run_perf_self_test pins PERF_EPS)
        for pre, dec, ok in (("0.98", "1.0", True), ("0.97996", "1.0", False), ("1.0", "0.98", True), ("1.0", "0.97996", False)):
            assert run(reps=2, FAKE_PRE=pre, FAKE_DEC=dec)["median"]["g_perf"] is ok, (pre, dec)
        assert run(FAKE_CACHED="engine:1:147")["reps"]["engine"][1]["cached_tokens"] == 147
        assert run(FAKE_NOCACHED="1", FAKE_CC="0")["reps"]["legacy"][0]["cached_tokens"] is None
        fails("engine perf0 reused 148 of 2955", FAKE_CACHED="engine:0:148")
        fails("legacy perf2 reused 148 of 2955", FAKE_CACHED="legacy:2:148")
        fails("perf engine perf1 did not finish normally", FAKE_ERROR="engine:perf1")
        fails("perf legacy warm did not finish normally", FAKE_ERROR="legacy:warm")
        fails("perf engine perf2 did not finish normally", FAKE_FINISH="engine:perf2:aborted")
        fails("perf legacy perf0: no prefill or decode rate", FAKE_NORATE="legacy:perf0")
        fails("perf engine perf2: no prefill or decode rate", FAKE_NORATE="engine:perf2")
        fails("cache capable route reports no cached_tokens", FAKE_NOCACHED="1")
        # a daemon that exits non-zero after a clean run fails the run; after a failed request the request error stays
        fails("perf engine daemon exited rc=17 after unload", FAKE_EXIT="engine:17")
        fails("perf legacy daemon exited rc=3 after unload", FAKE_EXIT="legacy:3")
        fails("perf engine perf1 did not finish normally", FAKE_ERROR="engine:perf1", FAKE_EXIT="engine:17")
        fails("perf engine daemon exited rc=-15 after unload", FAKE_SIGNAL="engine")  # a signal exit
        # the unload must be answered with `unloaded` and without an error, whatever the exit status
        fails("perf engine daemon shutdown not clean: unload error", FAKE_UNLOAD="engine:err_ack")
        fails("perf engine daemon shutdown not clean: unload error", FAKE_UNLOAD="engine:err_exit")
        fails("perf legacy daemon shutdown not clean: no unloaded acknowledgement", FAKE_UNLOAD="legacy:eof")
        fails("perf engine perf1 did not finish normally", FAKE_ERROR="engine:perf1", FAKE_UNLOAD="engine:eof")
        # a malformed answer (JSON null) is a protocol error and never replaces the request error
        fails("perf legacy daemon shutdown not clean: unload answer is not an object", FAKE_UNLOAD="legacy:null")
        fails("perf legacy perf0 did not finish normally", FAKE_ERROR="legacy:perf0", FAKE_UNLOAD="legacy:null_silent", timeout=1)
        # a live daemon that never answers the unload (queue.Empty): one that exits 0 on stdin EOF fails, and so does one
        # that ignores EOF and is killed
        n_err = len(err.getvalue())
        fails("perf legacy daemon shutdown not clean: no unloaded acknowledgement (Empty())", "rc=0",
              FAKE_UNLOAD="legacy:silent", timeout=1)
        assert len(err.getvalue()) == n_err  # run_perf raises the problem, so the daemon does not print it too
        fails("perf engine perf1 did not finish normally", FAKE_ERROR="engine:perf1", FAKE_UNLOAD="engine:silent", timeout=1)
        # a request that times out says so, also when the log close fails too
        fails("no daemon output within --timeout (1 s) (cleanup also failed", link=("legacy",), FAKE_MUTE="legacy:warm", timeout=1)
        # a daemon that does not exit after its unload is killed and reaped (status -9)
        fails("perf legacy daemon exited rc=-9 after unload", FAKE_HANG="legacy")
        # a daemon that ignores the unload and the stdin EOF is killed and reaped
        fails("perf legacy daemon shutdown not clean: no unloaded acknowledgement (Empty())", "rc=-9",
              FAKE_UNLOAD="legacy:deaf", timeout=1)
        # a log that cannot be closed (disk full) fails the run, and never replaces the request error
        if Path("/dev/full").exists():
            fails("perf legacy daemon cleanup failed", link=("legacy",))
            fails("perf engine perf1 did not finish normally", "cleanup also failed", link=("engine",), FAKE_ERROR="engine:perf1")
        # the callers that check only the status (A/B, batch, MTP prefill, two test scripts): a daemon that exits 0
        # without a clean unload does not give 0, a late error of an earlier request does not count as an unload error
        def direct(mode, note=True):
            for f in tmp.glob("fake.*"):
                f.unlink()
            env = {**os.environ, "HIPFIRE_ENGINE_LOOP": "legacy", "FAKE_OUT": str(tmp / "fake"), "FAKE_UNLOAD": mode}
            d = Daemon(str(daemon), env, str(tmp / "direct"), 1)
            d.load("m", {})
            return d, d.close(note=note)
        d, rc = direct("legacy:silent")
        assert rc == Daemon.UNLOAD_FAILED_RC != 0 and d.p.returncode == 0, (rc, d.p.returncode)
        assert "no unloaded acknowledgement" in d.unload_problem and "daemon shutdown not clean" in err.getvalue()
        d, rc = direct("legacy:err_ack")
        assert rc == Daemon.UNLOAD_FAILED_RC and d.unload_problem.startswith("unload error"), (rc, d.unload_problem)
        d, rc = direct("legacy:late_err")
        assert rc == 0 and d.unload_problem is None, (rc, d.unload_problem)
        d, rc = direct("")
        assert rc == 0 and d.unload_problem is None, (rc, d.unload_problem)
        # `note=False` keeps the stderr note back (run_perf raises the problem itself)
        n_err = len(err.getvalue())
        d, rc = direct("legacy:silent", note=False)
        assert rc == Daemon.UNLOAD_FAILED_RC and len(err.getvalue()) == n_err
        # an unexpected exception in the middle of the unload still reaps the child and closes the log
        for fake_exc in (ValueError("boom"), KeyboardInterrupt()):
            for f in tmp.glob("fake.*"):
                f.unlink()
            env = {**os.environ, "HIPFIRE_ENGINE_LOOP": "legacy", "FAKE_OUT": str(tmp / "fake"), "FAKE_UNLOAD": ""}
            d = Daemon(str(daemon), env, str(tmp / "direct"), 1)
            d.load("m", {})
            d.recv = lambda exc=fake_exc: (_ for _ in ()).throw(exc)
            try:
                d.close()
            except type(fake_exc):
                pass
            else:
                raise AssertionError(f"{fake_exc!r} swallowed by close")
            assert d.p.poll() is not None and d.log.closed, fake_exc
        # a daemon that never answers: the CLI exits 2 and names the timeout (queue.Empty has no message)
        mute = tmp / "mute"
        mute.write_text("#!/bin/sh\ncat > /dev/null\n")  # exits when its stdin closes
        mute.chmod(0o755)
        (tmp / "route.json").write_text(json.dumps({"name": "t", "model": "m"}))
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--daemon", str(mute), "--route", str(tmp / "route.json"),
                            "--out", str(tmp / "cli"), "--perf", "--timeout", "1"], capture_output=True, text=True, timeout=60)
        assert r.returncode == 2 and "engine_loop_ab: no daemon output within --timeout" in r.stderr, (r.returncode, r.stderr[-300:])


# ── Concurrency matrix (`--conc`, HIPF-472) ─────────────────────────────────
# `hipfire bench --concurrency` per (loop, backend) arm, the daemon behind a wire
# tap: the bench JSON gives the timing, the tapped wire every request's tokens,
# token ids and done envelope.
# the tap also keeps the requests the bench sent (`<wire>.in`): what reached the daemon, not config.
# `TAP_LOAD` (the route's `conc.load`) is merged into every `load` request's params: the bench has no
# knob for e.g. the Gemma 4 EAGLE drafter (HIPF-633). `TAP_IMAGE` (the route's `conc.image`) is added as the
# top-level `image` of every `generate` request: the bench is text-only (HIPF-2050)
TAP_FILTER = ('import json, os, sys\np = json.loads(os.environ.get("TAP_LOAD") or "{}")\n'
              'img = os.environ.get("TAP_IMAGE")\n'
              'for line in sys.stdin:\n'
              '    m = None\n'
              '    if p or img:\n'
              '        try:\n            m = json.loads(line)\n        except ValueError:\n            pass\n'
              '    if isinstance(m, dict) and m.get("type") == "load" and p:\n'
              '        m["params"] = {**(m.get("params") or {}), **p}\n'
              '        line = json.dumps(m) + "\\n"\n'
              '    elif isinstance(m, dict) and m.get("type") == "generate" and img:\n'
              '        m["image"] = img\n'
              '        line = json.dumps(m) + "\\n"\n'
              '    sys.stdout.write(line)\n    sys.stdout.flush()\n')
# The daemon reads its input through a process substitution: as a pipeline stage, bash would wait
# for the input tee, which waits for the client, so a daemon exit stayed hidden behind open stdout.
TAP = ('#!/usr/bin/env bash\nif [[ $1 == --version ]]; then exec "$TAP_DAEMON" "$@"; fi\n'
       ': "${TAP_INVOCATION:?missing bench invocation}"\n'
       'seal() { local digest; digest=$(sha256sum < "$1") && '
       'printf "%s %s\\n" "$TAP_INVOCATION" "${digest%% *}" > "$1.complete.tmp" '
       '&& mv -- "$1.complete.tmp" "$1.complete"; }\n'
       '"$TAP_DAEMON" "$@" < <(set -o pipefail; python3 -u -c "$TAP_FILTER" '
       '| tee --output-error=warn-nopipe -a "$TAP_OUT.in" && seal "$TAP_OUT.in") '
       '| (tee --output-error=warn-nopipe -a "$TAP_OUT" && seal "$TAP_OUT")\n'
       'exit "${PIPESTATUS[0]}"\n')
WORKLOADS = ("stateless", "multiturn")  # bench's order for `--workload both`


def bench_order(workloads, points, runs):
    """(workload, k) of bench sample n at index n-1: one backend per bench process,
    workloads in turn, k interleaved within each round (bench_concurrency.rs
    sweep_backend / sweep_order)."""
    return [(wl, k) for wl in workloads for _ in range(runs) for k in points]


def wire_generation_key(frame):
    rid, attempt = frame.get("id"), frame.get("attempt_id")
    if isinstance(rid, str) and rid and type(attempt) is int and 0 <= attempt < 1 << 64:
        return rid, attempt
    return None


# The daemon behind the tap unloads its model after the bench has returned, and the tap seals each
# tape only when its writer ends: 6.9 s after the CLI report on halo with a foreign build (HIPF-1345).
# One bound for both tapes of a capture; a seal that is still missing after it fails the capture.
SEAL_WAIT_S = 120


def sealed_tape(path, invocation, deadline):
    complete = Path(f"{path}.complete")
    while not complete.exists():
        if time.monotonic() >= deadline:
            raise ValueError(f"{path.name}: capture did not complete")
        time.sleep(0.01)
    marker = complete.read_text().split()
    if marker[:1] != [invocation]:
        raise ValueError(f"{path.name}: EOF marker invocation differs from expected bench invocation")
    data = path.read_bytes()
    if marker[1:] != [hashlib.sha256(data).hexdigest()]:
        raise ValueError(f"{path.name}: capture digest differs from EOF marker")
    return data


def sealed_capture(wire, invocation, wait=SEAL_WAIT_S):
    """Output and request tape of one capture, verified inside one shared wait."""
    deadline = time.monotonic() + wait
    return sealed_tape(wire, invocation, deadline), sealed_tape(Path(f"{wire}.in"), invocation, deadline)


def parse_wire(cli, data):
    """Decode LF frames with the exact parser from the bench binary."""
    parsed = subprocess.run([cli, "__bench-parse-wire"], input=data, capture_output=True)
    if parsed.returncode:
        raise ValueError(f"CLI wire parser failed: {parsed.stderr.decode(errors='replace').strip()}")
    return [json.loads(line) for line in parsed.stdout.splitlines()]


def wire_submissions(frames, image=None):
    """Submitted generation keys, each with its frame's `min_tokens` (bench --min-tokens). Every
    generate frame carries exactly the route's `conc.image` (none when unset): the tap added it, so a
    frame without it means the image never reached the daemon."""
    submitted = {}
    for frame in frames:
        if isinstance(frame, dict) and frame.get("type") == "generate":
            key = wire_generation_key(frame)
            if key is None:
                raise ValueError("generate submission has no valid attempt key")
            if key in submitted:
                raise ValueError(f"duplicate submission: {key}")
            if frame.get("image") != image:
                raise ValueError(f"generate submission {key} image {frame.get('image')!r} differs from {image!r}")
            submitted[key] = frame.get("min_tokens") or 0
    return submitted


def wire_events(lines, submitted, routed):
    """Keep delivered events plus raw duplicate terminals after the first delivered terminal."""
    terminals, succeeded = set(), set()
    for lineno, e in enumerate(lines, 1):
        generation = wire_generation_key(e) if isinstance(e, dict) else None
        if generation not in submitted:
            continue
        rid, attempt = generation
        typ = e.get("type")
        terminal = typ in ("done", "error")
        if generation in terminals:
            if terminal:
                yield e, generation, True
            continue
        if routed is not None:
            if lineno not in routed:
                continue
        elif attempt != 1 and (rid, attempt - 1) not in succeeded:
            # Historical tapes lack the pending-key sidecar.
            continue
        if terminal:
            terminals.add(generation)
            if typ == "done":
                succeeded.add(generation)
        yield e, generation, False


def wire_row_key(generation, order):
    rid, attempt = generation
    sample, nonce, conv = rid.rsplit("-", 3)[-3:]
    wl, k = order[int(sample) - 1]
    return f"{wl}/{k}/{nonce[1:]}/{conv}/{attempt - 1}"


def check_wire_submissions(submitted, order, backend):
    """Validate the bench identity before two wire keys can alias the same receipt row."""
    rounds, scheduled = {}, []
    for cell in order:
        rounds[cell] = rounds.get(cell, 0) + 1
        scheduled.append(rounds[cell])
    measured, warmups = set(), set()
    pattern = re.compile(r"bench-(noslots|batch|slots)-([1-9][0-9]*)-([WQ])([1-9][0-9]*)-(0|[1-9][0-9]*)")
    for generation in submitted:
        rid, attempt = generation
        match = pattern.fullmatch(rid)
        if not match:
            raise ValueError(f"invalid bench submission id: {rid}")
        submitted_backend, sample, phase, rnd, _ = match.groups()
        if submitted_backend != backend:
            raise ValueError(f"submission backend differs from configured {backend}: {rid}")
        n = int(sample)
        if n > len(order) or int(rnd) != scheduled[n - 1] or attempt < 1:
            raise ValueError(f"submission does not match the bench schedule: {generation}")
        if phase == "W":
            warmups.add(generation)
        else:
            key = wire_row_key(generation, order)
            if key in measured:
                raise ValueError(f"multiple submissions map to {key}")
            measured.add(key)
    return measured, warmups


def wire_requests(lines, order, submitted, routed=None, warmups=()):
    """Measured requests from a tapped wire, keyed `workload/k/round/conv/turn`."""
    live, out = {}, {}
    finished_warmups = set()
    warmup_error = None
    for e, generation, duplicate in wire_events(lines, submitted, routed):
        rid, _ = generation
        if not rid.rsplit("-", 2)[-2].startswith("Q"):  # W = warmup
            if duplicate:
                warmup_error = warmup_error or f"duplicate warmup terminal: {generation}"
            elif generation in warmups and e.get("type") in ("done", "error"):
                if e["type"] != "done" or e.get("finish_reason") not in NORMAL_FINISH:
                    warmup_error = warmup_error or f"unsuccessful warmup terminal: {generation}"
                else:
                    finished_warmups.add(generation)
            continue
        t = e.get("type")
        if t in ("token", "reasoning"):
            text = e.get("text")
            live.setdefault(generation, ([], []))[0].append([t[0], text if isinstance(text, str) else ""])
        elif t == "committed":
            live.setdefault(generation, ([], []))[1].append([e.get("tok_id"), e.get("pos")])
        elif t in ("done", "error"):
            key = wire_row_key(generation, order)
            if duplicate:
                out[key]["duplicate_terminal"] = True
                continue
            done = {x: v for x, v in e.items() if x not in ("type", "id", "attempt_id")}
            out[key] = result(t, *live.pop(generation, ([], [])), None, submitted[generation], done)
    if warmup_error:
        raise ConcReconciliationError(warmup_error, out)
    if finished_warmups != set(warmups):
        raise ConcReconciliationError("missing routed successful warmup terminals", out)
    return out


REFUSAL = re.compile(r"\[engine\] lane record (\d+) not continued")
RESIDENT_CANCEL = re.compile(r"\[engine\] request (\d+) cancelled on the resident state")


def pctl(xs, p):
    """Linear-interpolated percentile (numpy's default, as bench_concurrency.rs)."""
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * p
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def serialized(s, k):
    """A bench sample whose streams ran one after another: all k streams decode together
    for under half the steady window (bench OVERLAP_MIN_FRAC), or a first-wave stream (the
    first k dispatched) gets its first token only after another first-wave stream that
    decoded more than one token has ended (Loki HIPF-690 S1: later waves overlap, frac
    passes). The bench's TTFT-linearity rule rejects a correct engine at R2 0.898 (HIPF-646 S1)."""
    if (s["overlap"].get("frac_all_decoding") or 0) < 0.5:
        return True
    wave = sorted((x for x in s["streams"] if x.get("t_dispatch") is not None),
                  key=lambda x: x["t_dispatch"])[:k]
    # A stream with no text token counts at its end, as the bench does (`t_first.unwrap_or(t_end)`):
    # an early EOS before `a` ends is not a wait (Loki HIPF-710 S1), one behind `a`'s whole
    # decode is (Loki HIPF-881 S1).
    return any((b["t_first"] if b["t_first"] is not None else b["t_end"]) > a["t_end"]
               for a in wave if a["t_first"] is not None and a.get("tokens", 0) > 1 for b in wave if b is not a)


def cell_metrics(cell):
    """Median over a bench cell's samples of output tok/s and per-sample TTFT/TPOT
    p50/p99 (ms). Overlap-rejected samples count too: a loop that serializes is
    measured as it is. TTFT runs from t_send, so a client-side queue wait counts."""
    rows = []
    for s in cell["samples"] + cell["rejected_samples"]:
        st = [x for x in s["streams"] if x["ok"] and x["t_first"] is not None]
        if not st:
            continue
        ttft = [x["t_first"] - x["t_send"] for x in st]
        tpot = [(x["t_end"] - x["t_first"]) / (x["tokens"] - 1) for x in st if x["tokens"] > 1]
        wall = max(x["t_end"] for x in s["streams"]) - min(x["t_send"] for x in s["streams"])
        row = {"out_tok_s": sum(x["tokens"] for x in st) / wall if wall > 0 else None,
               "decode_concurrency": s["overlap"].get("decode_concurrency")}
        for name, xs in (("ttft", ttft), ("tpot", tpot)):
            for p in (50, 99):
                v = pctl(xs, p / 100)
                row[f"{name}_p{p}_ms"] = None if v is None else 1000 * v
        rows.append(row)
    every = cell["samples"] + cell["rejected_samples"]
    serialized_n = sum(serialized(s, cell["k"]) for s in every)
    m = {"status": cell["status"], "samples": len(rows), "overlap_rejected": len(cell["rejected_samples"]),
         "serialized_samples": serialized_n, "overlapped_samples": len(every) - serialized_n}
    for key in ("out_tok_s", "ttft_p50_ms", "ttft_p99_ms", "tpot_p50_ms", "tpot_p99_ms", "decode_concurrency"):
        xs = [r[key] for r in rows if r[key] is not None]
        m[key] = round(statistics.median(xs), 2) if xs else None
    return m


def conc_groups(route, points):
    """The k points of each bench process: one bench (and daemon) per k on a `chat_system`
    or `require_reuse` route, where a round's k>1 conversation would otherwise reuse its
    k=1 twin's long prefix (Loki HIPF-645 B1, HIPF-639 B1); else one bench for all k."""
    return [[k] for k in points] if route.get("chat_system") or route["conc"].get("require_reuse") else [points]


# The bench's last error when every sample of a k>1 cell was rejected (`failed_overlap_cells`).
OVERLAP_DIAGNOSTIC = re.compile(r"overlap check failed \(streams did not decode simultaneously"
                                r"(?:, FAIL \(serialized\))?\): \w+/\w+ k=\d+(?:, \w+/\w+ k=\d+)*")


def lane_gated(c, loop, backend):
    """Arms judged by the engine-arm gates (C1 == CN, tokens == ref, overlap, lane execution): every
    engine arm and the legacy arms the route lists in `gate_arms`. The legacy loop keeps no lane
    records, but a route whose lanes live there (Qwen4 image promotion, HIPF-1625) needs the same gates."""
    return loop == "engine" or [loop, backend] in c.get("gate_arms", [])


def bench_rc(rc, log, cells, c, loop, backend):
    """(rc, tolerated error) of one bench process. The bench exits 1 last on `overlap check
    failed` when every sample of a k>1 cell was rejected, by frac_all_decoding < 0.5 or by its
    TTFT-linearity rule; the latter also rejects a correct engine whose first-wave prefills
    are long (Loki HIPF-646 S1, HIPF-672 B1). Tolerated only where `serialized` judges overlap
    instead: `require_overlap` or `expect_serialized` on a gated batch arm (Loki HIPF-688 S1).
    The log must hold that one diagnostic, whole (`hipfire-cli` main.rs), and no other error."""
    errs = re.findall(r"^hipfire: (.*)$", log, re.M)
    if (rc == 1 and cells and len(errs) == 1 and OVERLAP_DIAGNOSTIC.fullmatch(errs[0])
            and (c.get("require_overlap") or c.get("expect_serialized"))
            and lane_gated(c, loop, backend) and backend == "batch"):
        return 0, errs[0]
    return rc, None


def conc_prompt_count(args, *, defaults=False):
    # Match the CLI workload defaults, not the number of captured rows.
    shape = "steady"
    args = iter(args)
    for arg in args:
        if arg == "--":
            break
        name, eq, value = arg.partition("=")
        if name == "--bench-shape":
            shape = value if eq else next(args, "")
        if name == "--num-prompts":
            value = value if eq else next(args, "")
            if not re.fullmatch(r"\+?[0-9]+", value):
                raise ValueError
            n = int(value)
            if not 0 < n < 1 << 64:
                raise ValueError
            return n
    if defaults:
        return 48 if shape == "betterbench" else 64


def conc_axes(c):
    points = sorted({int(x) for x in str(c.get("k", "1,2,4")).split(",")})
    return points, [w for w in WORKLOADS if w in c.get("workloads", WORKLOADS)]


def conc_expected(c, keys, n):
    """Every request key (`workload/k/round/conv/turn`) a conc route asks for: each route k,
    round 1..runs, conversation 0..n-1 (else the conversations seen in `keys`),
    turn 0 and, on multiturn, turn 1 plus any later turn seen (Loki HIPF-688 N1)."""
    pts, workloads = conc_axes(c)
    convs = range(n) if n is not None else sorted({k.split("/")[3] for k in keys})
    out = set()
    for wl in workloads:
        turns = {"0", "1"} if wl == "multiturn" else {"0"}
        turns |= {k.split("/")[4] for k in keys if k.startswith(wl + "/")}
        out |= {f"{wl}/{p}/{rnd}/{cv}/{t}" for p in pts for rnd in range(1, c.get("runs", 3) + 1)
                for cv in convs for t in turns}
    return out


def pending_ordinals(lines, submitted, trace):
    """Validate a single reader's ordered ordinals before looking at any receipt rows."""
    routed = set()
    previous = 0
    for ordinal in trace:
        n = int(ordinal)
        if not previous < n <= len(lines):
            raise ValueError("routing ordinals must increase within the raw tape")
        frame = lines[n - 1]
        if (not isinstance(frame, dict) or wire_generation_key(frame) not in submitted
                or frame.get("type") not in ("gen_start", "token", "reasoning", "committed", "done", "error")):
            raise ValueError(f"routing ordinal {n} does not name a submitted generation event")
        routed.add(n)
        previous = n
    if not routed:
        raise ValueError("missing pending routing records")
    return routed


def check_conc_report(report, backend):
    """Validate the report fields used by capture, schedule, and metrics."""
    def uint(value):
        return type(value) is int and 0 <= value < 1 << 64

    def time_value(value):
        return type(value) in (int, float) and 0 <= value <= sys.float_info.max

    if not isinstance(report, dict) or not isinstance(report.get("cells"), list):
        raise ValueError("invalid CLI cells")
    warmups = report.get("tap_warmup_keys")
    if not isinstance(warmups, list) or any(
        not isinstance(key, list) or len(key) != 2 or not isinstance(key[0], str) or not uint(key[1])
        for key in warmups
    ):
        raise ValueError("invalid CLI warmup inventory")
    for cell in report["cells"]:
        if not isinstance(cell, dict) or cell.get("backend") != backend:
            raise ValueError(f"CLI report backend differs from configured {backend}")
        if (cell.get("workload") not in WORKLOADS or not uint(cell.get("k"))
                or cell.get("status") not in ("ok", "FAIL (serialized)")
                or not all(isinstance(cell.get(name), list) for name in ("samples", "rejected_samples"))):
            raise ValueError("invalid CLI cell fields")
        for sample in cell["samples"] + cell["rejected_samples"]:
            if (not isinstance(sample, dict) or not all(uint(sample.get(key)) for key in ("round", "n", "n_ok"))
                    or not isinstance(sample.get("text_md5"), str) or not isinstance(sample.get("streams"), list)
                    or not isinstance(sample.get("overlap"), dict)):
                raise ValueError("invalid CLI sample fields")
            for name in ("frac_all_decoding", "decode_concurrency"):
                overlap = sample["overlap"]
                if name not in overlap or (overlap[name] is not None and not time_value(overlap[name])):
                    raise ValueError(f"invalid CLI overlap field: {name}")
            for stream in sample["streams"]:
                if (not isinstance(stream, dict)
                        or not all(uint(stream.get(key)) for key in ("conv", "turn", "tokens"))
                        or type(stream.get("ok")) is not bool
                        or not all(time_value(stream.get(key)) for key in ("t_send", "t_end"))
                        or any(key not in stream or (stream[key] is not None and not time_value(stream[key]))
                               for key in ("t_first", "t_dispatch"))):
                    raise ValueError("invalid CLI stream fields")


def reconcile_bench_requests(cells, reqs, order):
    """Match each round's CLI streams against their routed terminals, including rejected samples."""
    wire = {}
    for key, row in reqs.items():
        work, k, rnd, conv, turn = key.split("/")
        wire.setdefault((work, int(k), int(rnd)), {})[int(conv), int(turn)] = row

    def terminal_tokens(row):
        if row["type"] == "done":
            for name in ("tokens", "completion_tokens"):
                n = row["done"].get(name)
                if type(n) is int and 0 <= n < 1 << 64:
                    if n:
                        return n
                    break
        # The client falls back to counting emitted token/reasoning events for
        # zero or absent counts, including errors received after a partial response.
        return sum(kind in ("t", "r") for kind, _ in row["events"])

    scheduled = {}
    for cell in order:
        scheduled[cell] = scheduled.get(cell, 0) + 1
    seen = set()
    for cell in cells:
        cell_key = cell["workload"], cell["k"]
        if cell_key in seen or cell_key not in scheduled:
            raise ValueError(f"{cell_key}: duplicate or unscheduled CLI cell")
        seen.add(cell_key)
        samples = cell["samples"] + cell["rejected_samples"]
        rounds = [s["round"] for s in samples]
        if sorted(rounds) != list(range(1, scheduled[cell_key] + 1)):
            raise ValueError(f"{cell_key}: CLI rounds differ from the bench schedule")
        for sample in samples:
            key = cell["workload"], cell["k"], sample["round"]
            if key not in wire:
                raise ValueError(f"{key}: CLI sample has no routed round")
            rows = wire.pop(key)
            streams = sample["streams"]
            if (sample["n"] != len(streams)
                    or sample["n_ok"] != sum(s["ok"] and s["tokens"] > 0 for s in streams)):
                raise ValueError(f"{key}: inconsistent CLI success counts")
            measured = [(conv, turn, row["type"] == "done", terminal_tokens(row))
                        for (conv, turn), row in sorted(rows.items())]
            reported = sorted((s["conv"], s["turn"], s["ok"], s["tokens"]) for s in streams)
            text = "\0".join("".join(text for kind, text in row["events"] if kind == "t")
                             for _, row in sorted(rows.items()))
            if measured != reported or hashlib.md5(text.encode()).hexdigest() != sample["text_md5"]:
                raise ValueError(f"{key}: routed keys, success flags, token counts or text differ from CLI")
            for stream in streams:
                row = rows[stream["conv"], stream["turn"]]
                if (stream["t_first"] is not None) != any(kind in ("t", "r") for kind, _ in row["events"]):
                    raise ValueError(f"{key}: CLI t_first differs from routed token presence")
    if seen != scheduled.keys():
        raise ValueError("CLI report is missing scheduled cells")
    if wire:
        raise ValueError("routed requests have no CLI sample")


class ConcReconciliationError(ValueError):
    """Keep parsed request rows when they cannot corroborate a CLI report."""

    def __init__(self, message, reqs):
        super().__init__(message)
        self.reqs = reqs


def conc_input_digest(frames):
    # Follow-ups include generated text. Only initial requests identify the workload.
    initial = sorted((f for f in frames if isinstance(f, dict) and f.get("type") == "generate"
                      and wire_generation_key(f)[1] == 1), key=lambda f: f["id"])
    setup = [f for f in frames if isinstance(f, dict) and f.get("type") in ("configure", "load")]
    return json_digest([setup, initial])


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def conc_load_ack(lines):
    loaded = next((frame for frame in lines if isinstance(frame, dict) and frame.get("type") == "loaded"), {})
    return {key: loaded[key] for key in LOAD_ACK_FIELDS if key in loaded}



def read_conc_capture(wire, order, report, log, cli, backend, invocation, provenance=None, image=None):
    if not isinstance(report, dict) or report.get("tap_invocation") != invocation:
        raise ValueError("CLI report invocation differs from expected bench invocation")
    count = report.get("tap_num_prompts")
    if type(count) is not int or not 0 < count < 1 << 64:
        raise ValueError("invalid CLI planned prompt count")
    check_conc_report(report, backend)
    # Verify both retained byte sequences before replaying either.
    output, requests = sealed_capture(wire, invocation)
    inputs = parse_wire(cli, requests)
    submitted = wire_submissions(inputs, image)
    lines = parse_wire(cli, output)
    load_ack = conc_load_ack(lines)
    if provenance is not None:
        provenance["load_ack"] = load_ack
    with Path(f"{wire}.pending").open() as trace:
        ordinals = [int(n) for n in trace]
    expected = report.get("tap_pending")
    if not isinstance(expected, list) or any(type(n) is not int for n in expected) or ordinals != expected:
        raise ValueError("routing sequence differs from the CLI report")
    routed = pending_ordinals(lines, submitted, ordinals)
    measured, warmups = check_wire_submissions(submitted, order, backend)
    if len(report["tap_warmup_keys"]) != len(warmups) or warmups != {tuple(key) for key in report["tap_warmup_keys"]}:
        raise ValueError("CLI warmup inventory differs from submitted warmups")
    reqs = wire_requests(lines, order, submitted, routed, warmups)
    try:
        if reqs.keys() != measured:
            raise ValueError("measured submissions differ from routed terminals")
        reconcile_bench_requests(report["cells"], reqs, order)
    except ValueError as err:
        raise ConcReconciliationError(str(err), reqs) from err
    if provenance is not None:
        provenance["input_sha256"] = conc_input_digest(inputs)
    # Owner tags cannot identify the requests that selected their records.
    return reqs, [], [int(tag) for tag in REFUSAL.findall(log)], load_ack


def canonical_slot(value, minimum, limit):
    return (0 < len(value) <= 20 and value.isascii() and value.isdecimal()
            and (value == "0" or value[0] != "0") and minimum <= int(value) < limit)


def complete_conc_population(rows, cell, runs, count):
    turns = 2 if cell.startswith("multiturn/") else 1
    if len(rows) != count * runs * turns:
        return False
    # Unique canonical keys inside the scheduled bounds prove full coverage.
    return all(canonical_slot(rnd, 1, runs + 1) and canonical_slot(conv, 0, count)
               and canonical_slot(turn, 0, turns)
               for _, rnd, conv, turn in (key.rsplit("/", 3) for key in rows))


def conc_rows_by_cell(reqs):
    rows = {}
    for key, row in reqs.items():
        rows.setdefault(key.rsplit("/", 3)[0], {})[key] = row
    return rows


def run_conc(args, route, out):
    """One `hipfire bench --concurrency` process per `conc.arms` entry, and per k where
    `conc_groups` says so."""
    c = route["conc"]
    points, workloads = conc_axes(c)
    runs = c.get("runs", 3)
    tap = out / "daemon-tap.sh"
    tap.write_text(TAP)
    tap.chmod(0o755)
    arms = {}
    groups = conc_groups(route, points)
    for loop, backend in c.get("arms", CONC_ARMS):
        arm = {"loop": loop, "backend": backend, "rc": 0, "cmd": [], "host": None, "cells": {}, "reqs": {},
               "load_ack": {}, "load_ack_groups": [], "refused": [], "refusals_unmapped": [],
               "bench_overlap_fail": [], "captures": []}
        captured = {}
        def record_load_ack(ks, ack):
            arm["load_ack_groups"].append({"k": ks, "ack": ack})
            if len(arm["load_ack_groups"]) == 1:
                arm["load_ack"] = ack

        for ks in groups:
            base = out / (f"{route['name']}.conc.{loop}-{backend}" + ("" if len(groups) == 1 else f".k{ks[0]}"))
            invocation = os.urandom(16).hex()
            Path(f"{base}.invocation").write_text(invocation + "\n")
            wire = Path(f"{base}.wire.jsonl")
            wire.write_text("")
            Path(f"{wire}.in").write_text("")
            pending = Path(f"{wire}.pending")
            pending.unlink(missing_ok=True)
            for suffix in (".complete", ".in.complete"):
                Path(f"{wire}{suffix}").unlink(missing_ok=True)
            env = {**arm_env(route, loop), "HIPFIRE_DAEMON_BIN": str(tap), "TAP_FILTER": TAP_FILTER,
                   "TAP_LOAD": json.dumps({k: os.path.expanduser(v) if isinstance(v, str) else v
                                           for k, v in c.get("load", {}).items()}),
                   "TAP_IMAGE": c.get("image", ""),
                   "TAP_DAEMON": os.path.realpath(args.daemon), "TAP_OUT": str(wire),
                   "TAP_PENDING_OUT": str(pending), "TAP_INVOCATION": invocation}
            cmd = [args.hipfire, "bench", route["model"], "--concurrency", ",".join(map(str, ks)),
                   "--backend", backend, "--workload", workloads[0] if len(workloads) == 1 else "both",
                   "--runs", str(runs), "-j", *c.get("args", [])]
            if route.get("chat_system"):  # the bench's Q<round>-<i>. tag opens it, naming the conversation
                cmd += ["--system", CHAT_SYSTEM]
            wait_gpu_released()
            arm["host"] = arm["host"] or host_state()
            with open(f"{base}.json", "w") as fo, open(f"{base}.log", "w") as fe:
                rc, busy_s = run_timed(cmd, env, fo, fe)
            arm.setdefault("phases", {}).update({f"k{k}": {"foreign_build_s": busy_s} for k in ks})
            arm["cmd"].append(" ".join(cmd))
            log = Path(f"{base}.log").read_text(errors="replace")
            provenance = {"invocation": invocation, "k": ks}
            try:
                report = json.loads(Path(f"{base}.json").read_text())
                order = bench_order(workloads, ks, runs)
                reqs, refused, unmapped, load_ack = read_conc_capture(
                    wire, order, report, log, args.hipfire, backend, invocation, provenance, c.get("image"))
                provenance.pop("load_ack", None)
                record_load_ack(ks, load_ack)
                configured = conc_prompt_count(c.get("args", []), defaults=True)
            except (OSError, ValueError, KeyError) as err:
                if "load_ack" in provenance:
                    record_load_ack(ks, provenance.pop("load_ack"))
                if isinstance(err, ConcReconciliationError):
                    arm["reqs"].update(err.reqs)
                arm.setdefault("capture_errors", []).append(f"k={','.join(map(str, ks))}: {err}")
                arm["rc"] = arm["rc"] or rc or 1
                continue
            arm["reqs"].update(reqs)
            arm["refused"] += refused
            arm["refusals_unmapped"] += unmapped
            count = report["tap_num_prompts"]
            if count != configured:
                arm.setdefault("capture_errors", []).append(f"k={','.join(map(str, ks))}: wrong CLI planned prompt count")
                arm["rc"] = arm["rc"] or rc or 1
                continue
            arm["num_prompts"] = count
            provenance["env_sha256"] = json_digest({
                key: value for key, value in env.items()
                if key != "HIPFIRE_DAEMON_BIN" and key.startswith(("HIPFIRE_", "HSA_", "HIP_", "ROCR_", "ROCM_", "AMD_"))
            })
            arm["captures"].append(provenance)
            cells = report["cells"]
            rc, overlap_err = bench_rc(rc, log, cells, c, loop, backend)
            if overlap_err:
                arm["bench_overlap_fail"].append(overlap_err)
            arm["rc"] = arm["rc"] or rc
            rows = conc_rows_by_cell(reqs)
            for x in cells:
                cell = f"{x['workload']}/{x['k']}"
                if complete_conc_population(rows.get(cell, {}), cell, runs, count):
                    captured[cell] = x
                else:
                    arm.setdefault("capture_errors", []).append(f"{cell}: wrong measured request population")
                    arm["rc"] = arm["rc"] or 1
        if captured:
            candidates = {cell: {"samples": 1, "serialized_samples": 0} for cell in captured}
            for cell in measurement_cells({**arm, "cells": candidates}, c, arm["num_prompts"],
                                          route.get("expect_engine", False)):
                metrics = cell_metrics(captured[cell])
                if metrics["samples"]:
                    arm["cells"][cell] = metrics
                else:
                    arm.setdefault("empty_cells", []).append(cell)
        arm["cmd"] = " ; ".join(arm["cmd"])
        arms[f"{loop}-{backend}"] = arm
    return arms


def incomplete_terminal(row):
    return row["type"] != "done" or row["done"].get("finish_reason") not in NORMAL_FINISH


def loop_stamp(done):
    if "loop" not in done:
        return None
    value = done["loop"]
    return value if isinstance(value, str) and value in ("legacy", "engine") else "invalid"


def allowed_loop_stamps(arm, expect_engine):
    if arm["loop"] == "legacy" or expect_engine:
        return (arm["loop"],)
    stamped = any(row["type"] == "done" and loop_stamp(row["done"]) in ("legacy", "engine")
                  for row in arm["reqs"].values())
    return ("legacy", "engine") if stamped else (None,)


def valid_tau(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def spec_tau_required(c, arm):
    if c.get("spec"):
        return True
    # The target can run AR for timing. The selector requires tau on the
    # compared engine and reference arms, not on an AR-only target.
    if arm["loop"] != "engine" and [arm["loop"], arm["backend"]] != c.get("ref", ["legacy", "noslots"]):
        return False
    args = iter(c.get("args", []))
    for arg in args:
        if arg == "--":
            break
        name, eq, value = arg.partition("=")
        if name == "--spec":
            return (value if eq else next(args, "")) not in ("", "off", "auto")
    return False


def missing_tau(row, required):
    d = row["done"]
    return (required or d.get("spec") or d.get("rounds") or "tau" in d) and not valid_tau(d.get("tau"))


def receipt_prompt_count_matches(arm, expected):
    return "num_prompts" not in arm or (type(arm["num_prompts"]) is int and arm["num_prompts"] == expected)


def wrong_spec(row, expected):
    if not expected:
        return False
    done = row["done"]
    rounds = done.get("rounds")
    fallback = done.get("fallback", [])
    # lane_to_resident keeps the same speculator on the resident state (HIPF-690).
    return (done.get("spec") != expected or type(rounds) is not int or rounds <= 0
            or (fallback is not None and (not isinstance(fallback, list) or any(
                not isinstance(f, dict) or f.get("kind") != "lane_to_resident" for f in fallback))))


def overlap_evidence(metrics):
    samples = metrics.get("serialized_samples")
    return type(samples) is int and samples >= 0



def measurement_cells(arm, c, count, expect_engine):
    """Admit cells with timings, complete populations, valid stamps and required tau."""
    if not receipt_prompt_count_matches(arm, count):
        return {}
    rows = conc_rows_by_cell(arm["reqs"])
    points, workloads = conc_axes(c)
    runs = c.get("runs", 3)
    schedule = {f"{wl}/{k}" for wl in workloads for k in points}
    rounds = {str(rnd) for rnd in range(1, runs + 1)}
    allowed = allowed_loop_stamps(arm, expect_engine)
    required = spec_tau_required(c, arm)
    admitted = {}
    for cell, m in arm["cells"].items():
        batch = rows.get(cell, {})
        if cell not in schedule or m["samples"] <= 0 or not batch:
            continue
        if {k.rsplit("/", 3)[1] for k in batch} != rounds:
            continue
        if count is not None and not complete_conc_population(batch, cell, runs, count):
            continue
        if any(incomplete_terminal(row) or row.get("duplicate_terminal")
               or wrong_spec(row, c.get("spec")) or missing_tau(row, required)
               for row in batch.values()):
            continue
        if any(loop_stamp(row["done"]) not in allowed for row in batch.values()):
            continue
        if (c.get("require_overlap") and lane_gated(c, arm["loop"], arm["backend"]) and arm["backend"] == "batch"
                and not cell.endswith("/1") and not overlap_evidence(m)):
            continue
        admitted[cell] = m
    return admitted


def judge_conc(arms, c, expect_engine, eos_ids=(), legacy_spec_eos=False):
    """Every measured request needs one `done` with a normal finish. Require an engine
    arm when the route expects one. Legacy arms must stamp `legacy` on each `done`.
    Legacy fn-lanes are not row-exact by default (HIPF-469). Pure: --self-test drives it with fakes.
    Per engine arm:
    - `loop` stamps as in loop_checks
    - C1 == CN: each k>1 request's tokens and ids equal the same request at k=1, except
      an earlier turn of its conversation reused more at k>1 than at k=1
      (`c1_ne_cn_exempt`, Loki HIPF-597 N1); a cold prefill is not token-exact
      with a reused prefix
    - G-tok: tokens and ids equal the `ref` arm's (default legacy-noslots)
    - cache: each multi-turn follow-up reuses at least the ref arm's `cached_tokens`,
      and at k>1 at least the same request at k=1 (C1). The daemon logs only a
      refused record's owner, so no refusal tag exempts a request.
    - G-spec: mean tau per k=1 cell >= ref - 2 %. k>1 cells are not judged against
      ref: lane tau measures the lane window policy, which differs between engine
      lanes and legacy fn-lanes (HIPF-615)
    - `lane_drift` (Gemma 4 EAGLE lanes that share one verify forward, HIPF-700): k>1 may
      drift. C1 != CN, rounds != C1 and tokens != ref at k>1 are counted in
      `lane_drift`, not failed; k=1 stays token-exact; tau >= ref - 2 % in every cell;
      max_active_lanes == k at k>1; out tok/s at k>1 >= (1 + `lane_drift_min_gain`, 0.05)
      x the k=1 cell of the same run. A busy (more than `lane_drift_busy_s`, 5 s) or
      unrecorded k=1 phase leaves the clause unexercised; a busy or unrecorded k>1 phase
      passes when the ratio reaches the gain and is unexercised below it (HIPF-965 S1).
      A drifted k>1 request still starts with C1's first id and ends like C1 (same
      finish_reason; stop: same last id; length: same length), and at most
      `lane_drift_max_frac` (0.25) of the k>1 requests drift (HIPF-929 S1). A follow-up
      whose earlier turn in the same conversation drifted answers another prompt: the
      per-request check skips it, the bound counts it (HIPF-931 S1)
    - lane tau (k>1, with `lane_tau`, a stored engine baseline): every request of the
      cell reports tau, and the mean over its runs is >= the baseline mean - 15 %
    - target (k>1): out tok/s >= target - tol, TTFT p50 and p99 <= target + tol.
      With the route opt-in `p99_self_gate` (D55a, board report HIPF-2263,
      HIPF-1878) the p99 clause instead compares the engine with itself: at most
      +tol over the previous qualified engine build measured in the same session
      (`prev_engine_p99_ms`, per cell, the median over `prev_engine_receipts` >= 2
      same-session receipts) and at most the absolute cap `cap_ms` (per k);
      p50 and out tok/s stay against the target arm
    - count: every finished request's `done.tokens` is its ids minus a terminal EOS
      (`eos_ids`)"""
    tol = c.get("tol_pct", 2.0) / 100
    # out tok/s may get its own tolerance: the measured same-binary spread of a route
    # whose lanes add no batched compute (Gemma 4 EAGLE, HIPF-642)
    tok_tol = c.get("tok_tol_pct", c.get("tol_pct", 2.0)) / 100
    ref = arms.get("-".join(c.get("ref", ["legacy", "noslots"])))
    target = arms.get("-".join(c["target"])) if c.get("target") else None
    fails, unexercised, report = [], [], {}
    fails.extend(f"{tag}: capture: {error}" for tag, arm in arms.items()
                 for error in arm.get("capture_errors", []))
    strict = c.get("require_reuse")
    n = None
    try:
        n = conc_prompt_count(c.get("args", []))
    except ValueError:
        fails.append("--num-prompts must be a positive integer")
    else:
        if strict and n is None:
            fails.append("require_reuse needs an explicit --num-prompts")
        else:
            n = n or conc_prompt_count(c.get("args", []), defaults=True)
    if ref is None or (c.get("target") and target is None):
        fails.append("ref or target arm missing")
    points, workloads = conc_axes(c)
    want_cells = {f"{wl}/{k}" for wl in workloads for k in points}
    for tag in sorted({"-".join(arm) for arm in c.get("arms", CONC_ARMS)} - arms.keys()):
        fails.append(f"{tag}: configured arm missing")
    if expect_engine and not any(a["loop"] == "engine" for a in arms.values()):
        fails.append("expected engine arm missing")
    if c.get("require_overlap") and not any(lane_gated(c, a["loop"], a["backend"]) and a["backend"] == "batch"
                                            for a in arms.values()):
        unexercised.append("require_overlap: no gated batch arm")
    if c.get("require_lane_exec") and not any(lane_gated(c, a["loop"], a["backend"]) and a["backend"] == "batch"
                                              for a in arms.values()):
        unexercised.append("require_lane_exec: no gated batch arm")
    runs = c.get("runs", 3)
    for tag, a in arms.items():
        if a["loop"] != "engine" or a["backend"] != "batch":
            continue
        route_exact = c.get("ack_exact_greedy")
        if "ack_exact_greedy" not in c:
            fails.append(f"{tag}: route has no ack_exact_greedy")
        elif type(route_exact) is not bool:
            fails.append(f"{tag}: route ack_exact_greedy is not a bool")
        load_ack = a.get("load_ack")
        if not isinstance(load_ack, dict) or "continuous_batch_exact_greedy" not in load_ack:
            fails.append(f"{tag}: load ack has no continuous_batch_exact_greedy")
        elif type(load_ack["continuous_batch_exact_greedy"]) is not bool:
            fails.append(f"{tag}: load ack continuous_batch_exact_greedy is not a bool")
        elif type(route_exact) is bool and route_exact != load_ack["continuous_batch_exact_greedy"]:
            fails.append(f"{tag}: ack_exact_greedy {str(route_exact).lower()} != load ack "
                         f"{str(load_ack['continuous_batch_exact_greedy']).lower()}")
        groups = a.get("load_ack_groups", [])
        if any(not isinstance(group, dict) or not isinstance(group.get("ack"), dict)
               or type(group["ack"].get("continuous_batch_exact_greedy")) is not bool
               for group in groups):
            fails.append(f"{tag}: load ack group continuous_batch_exact_greedy is not a bool")
            continue
        for key in ("continuous_batch_exact", "continuous_batch_nonexact"):
            if isinstance(load_ack, dict) and key in load_ack and type(load_ack[key]) is not bool:
                fails.append(f"{tag}: load ack {key} is not a bool")
            if any(key in g["ack"] and type(g["ack"][key]) is not bool for g in groups):
                fails.append(f"{tag}: load ack group {key} is not a bool")
        if groups and any(group["ack"] != load_ack for group in groups):
            fails.append(f"{tag}: load ack differs across groups")
    for tag, a in arms.items():
        if a["rc"] != 0 or not a["cells"] or not a["reqs"]:
            fails.append(f"{tag}: bench rc {a['rc']}, {len(a['cells'])} cells, {len(a['reqs'])} requests")
        if not receipt_prompt_count_matches(a, n):
            fails.append(f"{tag}: receipt prompt count differs from the bench schedule")
        missing_cells = sorted(want_cells - a["cells"].keys())
        if missing_cells:
            fails.append(f"{tag}: missing cells {', '.join(missing_cells)}")
        empty_cells = sorted(want_cells & (set(a.get("empty_cells", [])) |
                             {cell for cell, m in a["cells"].items() if not m["samples"]}))
        if empty_cells:
            fails.append(f"{tag}: cells without samples {', '.join(empty_cells)}")
        rows = conc_rows_by_cell(a["reqs"])
        scheduled_rounds = {str(rnd) for rnd in range(1, runs + 1)}
        bad_rounds = sorted(cell for cell in want_cells & a["cells"].keys()
                            if {key.rsplit("/", 3)[1] for key in rows.get(cell, {})} != scheduled_rounds)
        if bad_rounds:
            fails.append(f"{tag}: wrong measured rounds in {', '.join(bad_rounds)}")
        if n is not None and (rows.keys() - want_cells or any(
            not complete_conc_population(rows.get(cell, {}), cell, runs, n)
            for cell in want_cells & (rows.keys() | a["cells"].keys())
        )):
            fails.append(f"{tag}: wrong measured request population")
        incomplete = sorted(k for k, x in a["reqs"].items() if incomplete_terminal(x))
        if incomplete:
            fails.append(f"{tag}: incomplete requests {len(incomplete)} (first {incomplete[0]})")
        duplicates = sorted(k for k, x in a["reqs"].items() if x.get("duplicate_terminal"))
        if duplicates:
            fails.append(f"{tag}: duplicate terminals {len(duplicates)} (first {duplicates[0]})")
        if a["loop"] == "legacy":
            wrong_loop = sorted(k for k, x in a["reqs"].items()
                                if x["type"] == "done" and loop_stamp(x["done"]) != "legacy")
            if wrong_loop:
                fails.append(f"{tag}: wrong loop stamp {len(wrong_loop)} (first {wrong_loop[0]})")
        not_spec = sorted(k for k, x in a["reqs"].items() if wrong_spec(x, c.get("spec")))
        if not_spec:
            fails.append(f"{tag}: not {c['spec']} {len(not_spec)} (first {not_spec[0]})")
        required = spec_tau_required(c, a)
        bad_tau = sorted(k for k, x in a["reqs"].items() if not incomplete_terminal(x) and missing_tau(x, required))
        if bad_tau:
            fails.append(f"{tag}: missing or invalid tau {len(bad_tau)} (first {bad_tau[0]})")
    same = lambda x, y: x is not None and y is not None and (x["events"], x["ids"]) == (y["events"], y["ids"])
    cached = lambda x: (x or {"done": {}})["done"].get("cached_tokens") or 0
    at = lambda key, k: "/".join([key.split("/")[0], str(k), *key.split("/")[2:]])
    def c1_ne_cn(reqs, cells):
        return sorted(k for k, x in reqs.items() if k.split("/")[1] != "1"
                      and at(k, 1).rsplit("/", 3)[0] in cells and not same(x, reqs.get(at(k, 1))))

    measured = {tag: measurement_cells(a, c, n, expect_engine) for tag, a in arms.items()}
    eligible = lambda rs, cells: {k: v for k, v in rs.items() if k.rsplit("/", 3)[0] in cells}
    ref_tag = "-".join(c.get("ref", ["legacy", "noslots"]))
    ref_cells = measured.get(ref_tag, {})
    drift = c.get("lane_drift", False)
    has_engine_batch = any(a["loop"] == "engine" and a["backend"] == "batch" for a in arms.values())
    raw_ref = (ref or {}).get("reqs", {})
    rr = eligible(raw_ref, ref_cells)
    # A separate engine-noslots arm is a comparison baseline when engine-batch exists.
    reference = {tag: len(c1_ne_cn(eligible(a["reqs"], measured[tag]), measured[tag]))
                 for tag, a in arms.items() if not lane_gated(c, a["loop"], a["backend"])}
    for tag, a in arms.items():
        if not lane_gated(c, a["loop"], a["backend"]):
            continue
        cells = measured[tag]
        arm_drift = drift and (a["backend"] == "batch" or not has_engine_batch)
        drift_k = lambda key: arm_drift and key.split("/")[1] != "1"
        baseline_only = has_engine_batch and tag == ref_tag and a["backend"] == "noslots"
        exact_acks = [a.get("load_ack")]
        exact_acks.extend(group.get("ack") for group in a.get("load_ack_groups", [])
                          if isinstance(group, dict))
        exact_greedy = arm_drift and a["backend"] == "batch" and any(
            isinstance(ack, dict) and ack.get("continuous_batch_exact_greedy") is True
            for ack in exact_acks)
        # Batch C1 parity never uses the cached-prefix exemption.
        strict_c1 = strict or a["backend"] == "batch"
        if any(k > 1 for k in points):
            for wl in workloads:
                if f"{wl}/1" not in cells:
                    unexercised.append(f"{tag}: C1 parity unexercised for {wl}: no validated k=1 cell")
        raw = a["reqs"]
        reqs = eligible(raw, cells)
        ks = sorted({x.split("/")[1] for x in rr}, key=int)
        r = report[tag] = {}
        r["errors"] = sorted(k for k, x in raw.items() if x["type"] != "done")
        r["miscounted"] = miscounted(reqs, eos_ids)
        loops = [loop_stamp(x["done"]) for x in raw.values() if x["type"] == "done"]
        r["loop"] = {str(v): loops.count(v) for v in set(loops)}
        allowed = allowed_loop_stamps(a, expect_engine)
        loop_bad = any(v not in allowed for v in loops)
        # Strict reuse reports earlier-turn reuse but grants no exemption.
        r["c1_ne_cn"], r["c1_ne_cn_exempt"] = [], {}
        for k in c1_ne_cn(reqs, cells):
            wl, kk, rnd, conv, turn = k.split("/")
            earlier = [f"{wl}/{kk}/{rnd}/{conv}/{t}" for t in range(int(turn))]
            why = next(
                (f"{e} reused {cached(reqs.get(e))} > C1 {cached(reqs.get(at(e, 1)))}" for e in earlier
                 if cached(reqs.get(e)) > cached(reqs.get(at(e, 1)))), None)
            if why and not strict_c1:
                r["c1_ne_cn_exempt"][k] = why
            else:
                r["c1_ne_cn"].append(k)
                if why:
                    r["c1_ne_cn_exempt"][k] = why
        # `exact_rounds` (lanes that run the singleton's windows, Gemma 4 EAGLE, HIPF-642):
        # each k>1 request that equals its C1 request also ran as many windows; greedy
        # verify keeps ids exact whatever the drafter proposes, so this catches lane
        # drafter-state defects (Loki HIPF-660 S2)
        r["rounds_ne_c1"] = sorted(
            k for k, x in reqs.items() if (c.get("exact_rounds") or arm_drift) and k.split("/")[1] != "1"
            and k not in r["c1_ne_cn"] and k not in r["c1_ne_cn_exempt"] and reqs.get(at(k, 1)) is not None
            and x["done"].get("rounds") != reqs[at(k, 1)]["done"].get("rounds"))
        # G-tok: against the ref request with the same prefix reuse (same k first),
        # since a reused prefix and a cold prefill are not token-exact
        refs = {k: next((y for y in (rr.get(at(k, kk)) for kk in [k.split("/")[1], *ks])
                         if y is not None and cached(y) == cached(x)), None) for k, x in reqs.items()}
        legacy_arch = ((ref or {}).get("load_ack") or {}).get("arch")
        gemma4_legacy_ref = (ref or {}).get("loop") == "legacy" and (
            legacy_arch == "gemma4" or (legacy_arch is None and c.get("spec") == "gemma4_eagle"))
        # Older receipts did not keep arch; retain their EAGLE comparison rule.
        # Intended diff 6: a legacy Gemma 4 request that ran speculation (EAGLE or n-gram; its done
        # carries `spec`) stamps positions from the first generated token. Legacy Gemma 4 AR and the
        # engine stamp the conversation position: engine pos == legacy pos + ref cached + prefill.
        # The prompt total (cached + prefill) must also match, so a wrong engine prefill count cannot
        # pass through positions the engine stamps from its own count (HIPF-710 S2).
        shifted = (lambda x, y: x["events"] == y["events"]
                   and cached(x) + (x["done"].get("prefill_tokens") or 0)
                   == cached(y) + (y["done"].get("prefill_tokens") or 0)
                   and x["ids"] == [[t, p + cached(y) + (y["done"].get("prefill_tokens") or 0)]
                                    for t, p in y["ids"]])
        # Intended diff 8: a legacy spec window commits its terminal EOS (and
        # counts it in `done.tokens`), while the engine omits it from ids and
        # count. Allow `legacy_spec_eos` only against a legacy ref arm.
        spec_eos_drop = (lambda x, y: legacy_spec_eos and (ref or {}).get("loop") == "legacy"
                         and x is not None and y is not None
                         and x["events"] == y["events"]
                         and terminal_eos(y, eos_ids) and y["ids"][:-1] == x["ids"]
                         and (y["done"].get("tokens"), x["done"].get("tokens")) == (len(y["ids"]), len(y["ids"]) - 1))
        tok_eq = lambda x, y: (
            (shifted if gemma4_legacy_ref and y["done"].get("spec") else same)(x, y)
            or spec_eos_drop(x, y)
        )
        # A k=1 engine-noslots reference is exact; a changed prefix cannot make it partial.
        unmatched_c1 = ({k for k in reqs if k in rr and k.split("/")[1] == "1" and refs[k] is None}
                        if ref_tag == "engine-noslots" else set())
        r["ne_ref"] = sorted(k for k, x in reqs.items()
                             if (k not in rr and k.rsplit("/", 3)[0] in ref_cells)
                             or k in unmatched_c1 or (refs[k] and not tok_eq(x, refs[k])))
        r["lane_drift_bad"], r["lane_drift_over"] = [], False
        if arm_drift:
            first_last = lambda x: ([t for t, _ in x["ids"]][:1], [t for t, _ in x["ids"]][-1:], len(x["ids"]),
                                    x["done"].get("finish_reason"))
            for k in r["c1_ne_cn"]:
                wl, kk, rnd, conv, turn = k.split("/")
                # a follow-up whose earlier turn drifted answers another prompt than its C1 twin
                if not drift_k(k) or any(f"{wl}/{kk}/{rnd}/{conv}/{t}" in r["c1_ne_cn"] for t in range(int(turn))):
                    continue
                # route key: a follow-up to a turn cut at the token cap is an open prompt whose first id can tie
                prev = (reqs.get(f"{wl}/1/{rnd}/{conv}/{int(turn) - 1}") or {}).get("done") or {}
                if c.get("lane_drift_after_length") and int(turn) > 0 and prev.get("finish_reason") == "length":
                    continue
                (f, l, n_, fin), (f1, l1, n1, fin1) = first_last(reqs[k]), first_last(reqs[at(k, 1)])
                if f != f1 or fin != fin1 or (fin == "stop" and l != l1) or (fin == "length" and n_ != n1):
                    r["lane_drift_bad"].append(k)
            # observed 14.6 % (HIPF-700, HIPF-911); the drift is deterministic, so the bound costs nothing
            r["lane_drift_over"] = len(r["c1_ne_cn"]) > c.get("lane_drift_max_frac", 0.25) * max(1, sum(drift_k(k) for k in reqs))
            r["lane_drift"] = {"requests": sum(drift_k(k) for k in reqs), "c1_ne_cn": len(r["c1_ne_cn"]),
                               "rounds_ne_c1": len(r["rounds_ne_c1"]),
                               "ne_ref": sum(drift_k(k) and k in rr for k in r["ne_ref"])}
        r["ref_reuse_unmatched"] = sorted(k for k in reqs if k in rr and refs[k] is None)
        if r["ref_reuse_unmatched"]:
            unexercised.append(f"{tag}: {len(r['ref_reuse_unmatched'])} requests reused a prefix length no ref "
                               f"request did (tokens not compared)")
        follow = [k for k in reqs if k.startswith("multiturn/") and not k.endswith("/0")]
        paired = [k for k in follow if k in rr]
        r["cache_below_ref"] = sorted(k for k in paired if cached(reqs[k]) < cached(rr[k]))
        # vs C1: legacy-noslots reuses nothing at k>1, so only C1 sees a lost record (Loki HIPF-586 S3)
        r["cache_below_c1"] = [] if baseline_only else sorted(
            k for k in follow if k.split("/")[1] != "1"
            and at(k, 1) in reqs and cached(reqs[k]) < cached(reqs[at(k, 1)]))
        r["refused"] = []
        r["refusals_unmapped"] = a.get("refusals_unmapped", [])
        r["cache_hits"] = ([sum(cached(reqs[k]) > 0 for k in paired), sum(cached(rr[k]) > 0 for k in paired),
                            len(paired)] if paired else None)
        # strict: every follow-up of this arm and of ref reuses, both arms have the same requests,
        # and every first turn starts cold (a warm first turn hides a lost own record, Loki HIPF-639)
        r["reused_none"] = sorted({f"{t}:{k}" for t, rs in ((tag, reqs), ("ref", rr)) for k in rs
                                   if k.startswith("multiturn/") and not k.endswith("/0") and not cached(rs[k])})
        r["warm_first"] = sorted({f"{t}:{k}" for t, rs in ((tag, reqs), ("ref", rr)) for k in rs
                                  if k.startswith("multiturn/") and k.endswith("/0") and cached(rs[k])})
        r["key_mismatch"] = sorted(set(raw) ^ set(raw_ref))
        # Every request the route asks for, on the engine, ref and target arms.
        # A request missing from every arm passes key_mismatch (Loki HIPF-672 S1, HIPF-688 N1).
        want = set()
        # A rejected count can be too large to enumerate. Keep the bench failure instead.
        if not (a["rc"] or (ref and ref["rc"])) and (n is not None or not strict):
            want = conc_expected(c, set(raw) | set(raw_ref), n)
        missing = (want - raw.keys()) | (want - raw_ref.keys())
        if target is not None:
            missing |= want - target["reqs"].keys()
        r["key_missing"] = sorted(missing)
        if strict and not paired:
            fails.append(f"{tag}: require_reuse without paired multi-turn follow-ups")
        elif paired and not r["cache_hits"][0] and not strict:
            unexercised.append(f"{tag}: no multi-turn follow-up reused a prefix")
        # `require_overlap`: a k>1 cell of a batch arm with a serialized sample (`serialized`)
        # fails; the bench reports such a cell `ok` on a serialized_by_design backend
        # (HIPF-633). A noslots arm runs one request at a time by design (HIPF-642).
        missing_overlap = sorted(cell for cell, m in a["cells"].items()
                                 if int(cell.split("/")[1]) > 1 and not overlap_evidence(m))
        if missing_overlap:
            reason = f"{tag}: overlap unexercised in {', '.join(missing_overlap)}"
            unexercised.append(reason)
            if (c.get("require_overlap") or c.get("expect_serialized")) and a["backend"] == "batch":
                fails.append(reason)
        r["serialized"] = sorted(cell for cell, m in cells.items() if int(cell.split("/")[1]) > 1
                                 and overlap_evidence(m) and m["serialized_samples"])
        if c.get("require_overlap") and a["backend"] == "batch" and r["serialized"]:
            fails.append(f"{tag}: serialized {r['serialized']}")
        # `expect_serialized`: the lanes decline every request, so a k>1 batch cell with an
        # overlapped sample (`overlapped_samples`, every sample of every round, with or without
        # tokens) parked one (HIPF-1801: Qwen3.5 MTP lanes and n-gram modifier requests)
        if c.get("expect_serialized") and a["backend"] == "batch":
            multi = {cell: m for cell, m in a["cells"].items() if int(cell.split("/")[1]) > 1}
            uncounted = sorted(cell for cell, m in multi.items()
                               if type(m.get("overlapped_samples")) is not int or m["overlapped_samples"] < 0)
            if uncounted:
                fails.append(f"{tag}: overlap count missing in {', '.join(uncounted)}")
            overlapped = sorted(cell for cell, m in multi.items() if cell not in uncounted and m["overlapped_samples"])
            if overlapped:
                fails.append(f"{tag}: overlapped {overlapped}")
        r["max_active_lanes"] = {cell: max((x["done"].get("continuous_batch", {}).get("max_active_lanes") or 0
                                            for k, x in reqs.items() if k.startswith(cell + "/")), default=None)
                                 for cell in cells}
        # `require_lane_exec`: each k>1 cell of a batch arm needs a request that ran in a lane. Tokens equal to
        # ref prove nothing when every request stayed a singleton (HIPF-1625 run 1).
        r["lane_exec"] = {cell: sum((x["done"].get("continuous_batch") or {}).get("executed") is True
                                    for k, x in reqs.items() if k.startswith(cell + "/"))
                          for cell in cells if a["backend"] == "batch" and int(cell.split("/")[1]) > 1}
        r["g_spec"], r["target"], r["shared_gain"], r["shared_gain_ratio"] = {}, {}, {}, {}
        r["tau"], r["lane_tau"] = {}, {}
        lt = c.get("lane_tau")
        base = (lt or {}).get("arms", {}).get(tag)
        if lt and base is None:
            unexercised.append(f"{tag}: no lane tau baseline")
        elif lt and lt.get("bench") != bench_params(c):  # the cell sequence moves lane tau (HIPF-604)
            unexercised.append(f"{tag}: lane tau baseline bench params differ")
            base = None
        mean = lambda t: round(statistics.mean(t), 4) if t else None
        for cell, m in cells.items():
            rows, ref_rows = ({k: x for k, x in rs.items() if k.startswith(cell + "/")} for rs in (reqs, rr))
            tau, ref_tau = ({k: x["done"]["tau"] for k, x in rs.items() if valid_tau(x["done"].get("tau"))}
                            for rs in (rows, ref_rows))
            taus = list(tau.values()), list(ref_tau.values())
            if base is not None and int(cell.split("/")[1]) > 1:
                complete = tau.keys() == rows.keys()
                if cell not in base:
                    unexercised.append(f"{tag}: lane tau {cell} not in the baseline")
                else:
                    # 15 %: clean runs-3 cell means spread up to 3.4 % sd between receipts
                    # (multiturn/2), ~4.2 % sd against a 2-receipt baseline (HIPF-604)
                    r["lane_tau"][cell] = {
                        "mean": mean(taus[0]) if complete else None, "baseline": base[cell]["mean"],
                        "n": [len(tau), len(rows)],
                        "pass": complete and statistics.mean(taus[0]) >= 0.85 * base[cell]["mean"]}
            if ref_rows and (tau or ref_tau) and cell.split("/")[1] == "1" and not (
                tau.keys() == ref_tau.keys() == rows.keys() == ref_rows.keys()
            ):
                fails.append(f"{tag}: G-spec incomplete paired tau coverage in {cell}")
            if ref_tau and tau.keys() == ref_tau.keys() == rows.keys() == ref_rows.keys():
                # 2 %: a clean multiturn/1 cell spreads ~2 % per bench run (HIPF-619 S1)
                ok_ = statistics.mean(taus[0]) >= 0.98 * statistics.mean(taus[1])
                r["tau"][cell] = {"engine_mean": mean(taus[0]), "ref_mean": mean(taus[1]),
                                  "n": [len(taus[0]), len(taus[1])], "pass": ok_}
                if cell.split("/")[1] == "1" or arm_drift:
                    r["g_spec"][cell] = ok_
            if arm_drift and int(cell.split("/")[1]) > 1:
                # same-run gain over the k=1 cell: a stored exact-mode number varies 11 % between
                # receipts and between builds (HIPF-964 S1). A busy or unrecorded k=1 phase inflates
                # the ratio; a busy or unrecorded k>1 phase only lowers it. Details below.
                wl, kk = cell.split("/")
                one = cells.get(f"{wl}/1")
                if one is None or not one["out_tok_s"] or m["out_tok_s"] is None:
                    r["shared_gain"][cell] = False
                else:
                    r["shared_gain_ratio"][cell] = round(m["out_tok_s"] / one["out_tok_s"], 5)
                    phases = a.get("phases") or {}
                    busy_s = {x: (phases.get(f"k{x}") or {}).get("foreign_build_s") for x in ("1", kk)}
                    limit, gain = c.get("lane_drift_busy_s", 5), 1 + c.get("lane_drift_min_gain", 0.05)
                    raw = m["out_tok_s"] / one["out_tok_s"]  # the gate reads the unrounded ratio (HIPF-970 N3)
                    # A foreign build only lowers a phase's tok/s. A busy k>1 phase that still beats
                    # the gain passes; one below it proves nothing. A busy or unrecorded k=1 phase
                    # inflates the ratio, so it proves nothing either (HIPF-965 S1). A k>1 phase with no
                    # record is treated like a busy one (HIPF-970 N4).
                    k1_bad = busy_s["1"] is None or busy_s["1"] > limit
                    kk_bad = busy_s[kk] is None or busy_s[kk] > limit
                    if k1_bad or (kk_bad and raw < gain):
                        why = [f"k{x}" + (" (no record)" if busy_s[x] is None else f" ({busy_s[x]:.1f} s)")
                               for x, bad in (("1", k1_bad), (kk, kk_bad and raw < gain)) if bad]
                        unexercised.append(f"{tag}: shared gain of {cell} unexercised: foreign build or no host "
                                           f"record in {', '.join(why)}")
                    else:
                        r["shared_gain"][cell] = raw >= gain
            t = measured.get("-".join(c.get("target") or ()), {}).get(cell)
            if t is not None and int(cell.split("/")[1]) > 1:
                # D55a (Björn, board report HIPF-2263, 2027-01-01; HIPF-1878; baseline
                # ruling on HIPF-1880, 2027-01-01T23:35Z): with the route opt-in
                # `p99_self_gate` the stateless TTFT p99 gate for this route compares
                # the engine with itself, not with legacy-batch: engine p99 at most
                # +tol (2 % by default) over the previous qualified engine build
                # measured in the SAME session — the per-cell MEDIAN over at least 2 of
                # that build's same-session receipts (`prev_engine_p99_ms` +
                # `prev_engine_receipts`, from prev_engine_p99_baseline; a one-receipt
                # baseline is not a valid gate, one-vs-one pairs fail on session noise) —
                # and at most the absolute cap (the legacy-batch middle level):
                # 361 ms at k=3 and 537 ms at k=4 (`cap_ms`, per k). A cell with no cap
                # entry, no baseline, or a baseline from fewer than 2 receipts leaves
                # that clause unexercised, not failed. Legacy-batch stays the reference
                # for TTFT p50 and out tok/s.
                p99_self = c.get("p99_self_gate")
                kk = cell.split("/")[1]
                clauses = [m[x] is not None and t[x] is not None and ok()
                           for x, ok in (("out_tok_s", lambda: m["out_tok_s"] >= t["out_tok_s"] * (1 - tok_tol)),
                                         ("ttft_p50_ms", lambda: m["ttft_p50_ms"] <= t["ttft_p50_ms"] * (1 + tol)))]
                if p99_self:
                    cap = (p99_self.get("cap_ms") or {}).get(kk)
                    prev = (p99_self.get("prev_engine_p99_ms") or {}).get(cell)
                    n_prev = p99_self.get("prev_engine_receipts", 1)
                    if m["ttft_p99_ms"] is None:
                        clauses.append(False)
                    else:
                        if cap is None:
                            unexercised.append(f"{tag}: target {cell}: no D55a p99 cap configured for k={kk}")
                        else:
                            clauses.append(m["ttft_p99_ms"] <= cap)
                        if prev is None:
                            unexercised.append(f"{tag}: target {cell}: no same-session previous-engine "
                                               f"p99 baseline (D55a)")
                        elif n_prev < 2:
                            unexercised.append(f"{tag}: target {cell}: previous-engine p99 baseline from "
                                               f"{n_prev} same-session receipt(s); D55a needs the median of at least 2")
                        else:
                            clauses.append(m["ttft_p99_ms"] <= prev * (1 + tol))
                    r.setdefault("target_p99_self", {})[cell] = {"measured_ms": m["ttft_p99_ms"],
                                                                 "cap_ms": cap, "prev_engine_ms": prev,
                                                                 "prev_engine_receipts": n_prev}
                else:
                    clauses.append(m["ttft_p99_ms"] is not None and t["ttft_p99_ms"] is not None
                                   and m["ttft_p99_ms"] <= t["ttft_p99_ms"] * (1 + tol))
                r["target"][cell] = all(clauses)
        # `lane_drift` counts k>1 drift (r["lane_drift"]) and fails none of it; a lane count
        # below k means the cell never shared a verify
        counted = lambda keys: [] if arm_drift and not exact_greedy else keys
        short = [cell for cell, peak in r["max_active_lanes"].items()
                 if drift_k(cell) and peak != int(cell.split("/")[1])]
        for name, bad in (("loop", loop_bad), ("C1 != CN", counted(r["c1_ne_cn"])),
                          ("rounds != C1", counted(r["rounds_ne_c1"])),
                          ("done.tokens", r["miscounted"]),
                          ("max_active_lanes != k", short),
                          ("drifted k>1 request differs from C1 in first id or ending", r["lane_drift_bad"]),
                          (f"drifted k>1 requests over {c.get('lane_drift_max_frac', 0.25):.0%}", r["lane_drift_over"]),
                          ("shared gain over k=1", [k for k, v in r["shared_gain"].items() if not v]),
                          ("tokens != ref", [k for k in r["ne_ref"]
                                             if not drift_k(k) or k not in rr or exact_greedy]),
                          ("cached_tokens < ref", r["cache_below_ref"]),
                          ("cached_tokens < C1", r["cache_below_c1"]),
                          ("follow-up reused 0", strict and r["reused_none"]),
                          ("warm first turn", strict and r["warm_first"]),
                          ("requests not in both arms", strict and r["key_mismatch"]),
                          ("expected requests missing", r["key_missing"]),
                          ("G-spec", not all(r["g_spec"].values())),
                          ("lane tau", [k for k, v in r["lane_tau"].items() if not v["pass"]]),
                          ("target", [k for k, v in r["target"].items() if not v]),
                          ("no request executed in a lane",
                           c.get("require_lane_exec") and [cell for cell, n in r["lane_exec"].items() if not n])):
            if bad:
                fails.append(f"{tag}: {name}" + (f" {len(bad)}" if isinstance(bad, list) else ""))
    return {"ok": not fails, "fails": fails, "unexercised": unexercised, "engine": report,
            "reference_c1_ne_cn": reference, "cells": measured}


def prev_engine_p99_baseline(receipts, arm="engine-batch"):
    """D55a same-session baseline (board ruling on HIPF-1880, 2027-01-01T23:35Z, within
    Björn's D55 a on board report HIPF-2263): the previous qualified engine build's
    per-cell MEDIAN TTFT p99 over its same-session receipts, as the `p99_self_gate`
    fragment of the route config. `receipts` is a list of judge_conc output JSONs of
    that build taken in the same hold session (one conc run shares one daemon build, so
    the previous build's numbers come from companion receipts; each `cells` maps arm tag
    -> cell -> metrics). Returns {"prev_engine_p99_ms": {cell: median},
    "prev_engine_receipts": N}. judge_conc evaluates the engine-vs-itself clause only
    for N >= 2: a one-receipt baseline is not a valid gate (one-vs-one pairs fail on
    session noise), and a missing or shorter baseline leaves the clause unexercised,
    not failed."""
    per_cell = {}
    for receipt in receipts:
        cells = (receipt.get("cells") or {}).get(arm) or {}
        for cell, row in cells.items():
            if isinstance(row, dict) and row.get("ttft_p99_ms") is not None:
                per_cell.setdefault(cell, []).append(row["ttft_p99_ms"])
    return {"prev_engine_p99_ms": {cell: statistics.median(values)
                                   for cell, values in per_cell.items()},
            "prev_engine_receipts": len(receipts)}


def bench_params(c):
    """The conc settings that move a cell's lane tau: cell order, run count (in multiturn
    cells the first run drafts highest), prompts and lengths (HIPF-604)."""
    return {x: c.get(x) for x in ("k", "runs", "workloads", "args")}


def baseline_capture_identity(arms, route):
    expected = conc_groups(route, conc_axes(route["conc"])[0])
    matching, invocations = {}, set()
    if all("captures" not in a for a in arms.values()):
        return None, invocations
    for tag, a in arms.items():
        captures = a.get("captures")
        if not isinstance(captures, list) or not all(isinstance(cap, dict) for cap in captures):
            raise ValueError(f"{tag}: missing capture provenance")
        if [cap.get("k") for cap in captures] != expected:
            raise ValueError(f"{tag}: capture provenance does not match the bench schedule")
        matching[tag] = []
        for cap in captures:
            invocation, inputs, env = (cap.get(key) for key in ("invocation", "input_sha256", "env_sha256"))
            if not all(isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{width}}}", value)
                       for value, width in ((invocation, 32), (inputs, 64), (env, 64))):
                raise ValueError(f"{tag}: invalid capture provenance")
            if invocation in invocations:
                raise ValueError(f"{tag}: duplicate capture invocation")
            invocations.add(invocation)
            matching[tag].append((inputs, env))
    return matching, invocations


def historical_variable_workload(c):
    args = c.get("args", [])
    for i, arg in enumerate(args):
        if arg == "--":
            break
        if arg == "--bench-shape=betterbench" or arg == "--bench-shape" and args[i + 1:i + 2] == ["betterbench"]:
            return True
    return False


def lane_tau_baseline(out, source, receipts):
    """Write the k>1 lane tau baseline (`conc.lane_tau`, HIPF-604) from conc receipts
    of one accepted build: per engine arm and k>1 cell, the mean tau over every
    request of every run, with the receipts' provenance."""
    taus, src = {}, []
    seen_paths, seen_bytes, seen_captures = set(), set(), set()
    identity = None
    for path in receipts:
        p = Path(path).resolve()
        data = p.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if p in seen_paths or digest in seen_bytes:
            raise SystemExit(f"{path}: duplicate baseline receipt")
        seen_paths.add(p)
        seen_bytes.add(digest)
        x = json.loads(data)
        arms = x["conc"]["arms"]
        if any(a.get("capture_errors") for a in arms.values()):
            raise SystemExit(f"{p}: lane tau baseline rejects capture errors")
        c = x["route"]["conc"]
        if c.get("runs", 3) < 3:
            raise SystemExit(f"{p}: lane tau baseline needs runs >= 3")
        if x["verdict"] not in ("pass", "pass-partial"):
            raise SystemExit(f"{p}: lane tau baseline needs a passing receipt")
        route = x["route"]
        current = judge_conc(arms, c, route.get("expect_engine", False), route.get("eos_ids", ()),
                             route.get("legacy_spec_eos", False))
        if not current["ok"]:
            raise SystemExit(f"{p}: lane tau baseline rejects current verdict: {'; '.join(current['fails'])}")
        try:
            captures, invocations = baseline_capture_identity(arms, route)
        except ValueError as err:
            raise SystemExit(f"{p}: {err}") from err
        if invocations & seen_captures:
            raise SystemExit(f"{p}: duplicate capture invocation")
        seen_captures.update(invocations)
        provenance = {"daemon_md5": x["daemon"]["md5"], "hipfire_md5": x["hipfire"]["md5"],
                      "fixture_sha256": x["fixture_sha256"], "harness_sha256": x["harness"]["sha256"]}
        if any(not isinstance(value, str) or not re.fullmatch(
            r"[0-9a-f]{32}" if name.endswith("_md5") else r"[0-9a-f]{64}", value
        ) for name, value in provenance.items()):
            raise SystemExit(f"{p}: invalid baseline build or fixture digest")
        route_settings = {key: value for key, value in route.items() if key not in ("name", "model")}
        key = (provenance, route_settings, captures)
        if identity is not None and key != identity:
            raise SystemExit(f"{p}: baseline receipts differ in workload, execution settings or build identity")
        identity = key
        # A standalone historical steady receipt has a fixed corpus pinned by its CLI.
        if captures is None and historical_variable_workload(c):
            raise SystemExit(f"{p}: baseline requires captured workload and execution identity")
        contributes = False
        for tag, a in arms.items():
            cells = current["cells"][tag]
            for key, q in a["reqs"].items() if a["loop"] == "engine" else ():
                wl, k, run = key.split("/")[:3]
                if int(k) > 1 and f"{wl}/{k}" in cells:
                    contributes = True
                    if not valid_tau(q["done"].get("tau")):
                        raise SystemExit(f"{p}: {tag} {key} has missing or invalid tau")
                    taus.setdefault(tag, {}).setdefault(f"{wl}/{k}", {}).setdefault((p, run), []).append(
                        q["done"]["tau"])
        if not contributes:
            raise SystemExit(f"{p}: lane tau baseline: no validated engine cells at k>1")
        src.append({"receipt": str(p), **provenance, "verdict": x["verdict"], "capture_identity": captures})
    if not src or (len(src) > 1 and identity[2] is None):
        raise SystemExit("baseline requires captured workload and execution identity")
    arms = {tag: {cell: {"mean": round(statistics.mean(t for v in rs.values() for t in v), 4),
                         "n": sum(map(len, rs.values())), "runs": len(rs),
                         "run_means": [round(statistics.mean(v), 4) for v in rs.values()]}
                  for cell, rs in sorted(cells.items())} for tag, cells in taus.items()}
    Path(out).write_text(json.dumps({"source": source, "bench": bench_params(c), "receipts": src,
                                     "arms": arms}, indent=1) + "\n")


def spec_unexercised(route, j, conc):
    """A report-only A/B G-spec (spec_noise) must not pass silently: some conc k=1
    cell has to gate tau (Loki HIPF-619 B1). conc is None without --conc."""
    if route.get("spec_noise") and j["g_spec"] is not None and not (
            conc and any(c["g_spec"] for c in conc["engine"].values())):
        return ["G-spec: report-only and no conc k=1 cell"]
    return []


def sha256_cached(path, out):
    """Fixture sha256, cached on (path, size, mtime) because the files are large."""
    st = os.stat(path)
    cache_f = Path(out) / "sha256-cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    key = f"{os.path.realpath(path)}:{st.st_size}:{st.st_mtime_ns}"
    if key not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while b := f.read(1 << 24):
                h.update(b)
        cache[key] = h.hexdigest()
        cache_f.write_text(json.dumps(cache, indent=1))
    return cache[key]


def fixture_sha256(path, out):
    """Fixture sha256 from `fixture-sha256` (one global cache; on PATH or in ~/.local/bin), else the per-`out` cache.
    The tool's digest is taken as is (format-checked only): it keys on dev, inode, size, mtime and ctime."""
    search = os.pathsep.join(filter(None, [os.environ.get("PATH"), os.path.expanduser("~/.local/bin")]))
    if not (tool := shutil.which("fixture-sha256", path=search)):
        return sha256_cached(path, out)
    try:
        digest = subprocess.check_output([tool, str(path)], text=True).split(maxsplit=1)[0]
    except (OSError, subprocess.CalledProcessError, IndexError) as e:
        raise RuntimeError(f"fixture-sha256 failed: {e}") from e
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise RuntimeError(f"fixture-sha256 printed {digest!r}, not a lowercase SHA-256")
    return digest


def fixture_sha256_self_test():
    digest = "f16d05ec6b29248d2c61adb1e9263f78e4f7bace1b955014a2d17872cfe4064d"  # sha256 of b"fixture"
    good = f"[ -f \"$1\" ] && printf '%s  %s\\n' '{digest}' \"$1\""  # the harness must pass the fixture path
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fixture = tmp / "fixture"
        fixture.write_bytes(b"fixture")
        home_bin, path_bin, empty = tmp / "home/.local/bin", tmp / "bin", tmp / "empty"
        for d in (home_bin, path_bin, empty):
            d.mkdir(parents=True)
        if git := shutil.which("git"):  # main() runs git; `empty` has nothing else, so no real fixture-sha256 shows up
            (empty / "git").symlink_to(git)

        def shadow(d, body):  # a stand-in `fixture-sha256`, the only one the harness can see
            for other in (home_bin, path_bin):
                (other / "fixture-sha256").unlink(missing_ok=True)
            if body is not None:
                (d / "fixture-sha256").write_text(f"#!/bin/sh\n{body}\n")
                (d / "fixture-sha256").chmod(0o755)

        n = [0]

        def fresh_out():
            n[0] += 1
            (tmp / f"out{n[0]}").mkdir()
            return tmp / f"out{n[0]}"

        saved = {k: os.environ.get(k) for k in ("HOME", "PATH")}
        old_fns = {k: globals()[k] for k in ("run_arm", "judge", "host_state", "run_conc", "judge_conc")}
        old_argv = sys.argv
        try:
            os.environ["HOME"] = str(tmp / "home")
            os.environ["PATH"] = str(empty)
            out = fresh_out()
            shadow(path_bin, good)  # on PATH: the harness must find it
            os.environ["PATH"] = f"{path_bin}{os.pathsep}{empty}"
            assert fixture_sha256(fixture, out) == digest
            os.environ["PATH"] = str(empty)
            shadow(home_bin, good)  # chains do not put ~/.local/bin on PATH: the harness must still find it
            assert fixture_sha256(fixture, out) == digest
            assert not (out / "sha256-cache.json").exists()  # `out` exists: the tool never hashes into it
            for body in ("exit 1", ":", "echo nope", good.replace(digest, digest.upper()),
                         good.replace(digest, digest[:-1]), good + "; exit 1"):
                shadow(home_bin, body)  # a bad tool is loud: no fallback, no wrong digest
                try:
                    fixture_sha256(fixture, out)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError(f"fixture-sha256 {body!r} was accepted")
            assert not (out / "sha256-cache.json").exists()
            shadow(home_bin, None)  # no tool: the per-out cache hashes the file
            assert fixture_sha256(fixture, out) == digest
            assert (out / "sha256-cache.json").exists()

            # the receipt line: main() to the receipt with stubbed arms takes the tool's digest, not the per-out cache
            shadow(home_bin, good)
            out = fresh_out()
            (tmp / "daemon").write_bytes(b"x")
            (tmp / "route.json").write_text(json.dumps({"name": "t", "model": str(fixture)}))
            globals()["run_arm"] = lambda *a, **k: {"eos_budget": [{"done": {"tokens": 1}}], "daemon_rc": 0}
            globals()["judge"] = lambda *a, **k: {
                "ok": True, "scenarios": {}, "isolation": {}, "loop": {"engine": "engine"}, "loop_ok": True,
                "tool_call": None, "required_exercised": {"required": [], "missing": []},
                "g_spec": None, "sampled": dict(tvd_first8=0, legacy_reproducible=1, engine_reproducible=1,
                                                legacy_distinct=1, engine_distinct=1)}
            globals()["host_state"] = lambda *a, **k: {}
            sys.argv = ["engine_loop_ab.py", "--daemon", str(tmp / "daemon"), "--route", str(tmp / "route.json"),
                        "--out", str(out)]
            with open(tmp / "stdout", "w") as sink, contextlib.redirect_stdout(sink):
                try:
                    main()
                except SystemExit as e:
                    assert e.code == 0, e.code
            assert json.loads((out / "t.json").read_text())["fixture_sha256"] == digest
            assert not (out / "sha256-cache.json").exists()

            # a conc run resolves `conc.image` against the route file and records it and the vision sidecar (HIPF-2050)
            out = fresh_out()
            for f in ("img/dog.png", "vision.hfq", "hipfire"):
                (tmp / f).parent.mkdir(exist_ok=True)
                (tmp / f).write_bytes(b"x")
            (tmp / "routes").mkdir()
            (tmp / "routes/route.json").write_text(json.dumps({"name": "t", "model": str(fixture), "conc": {
                "image": "../img/dog.png", "load": {"vision": str(tmp / "vision.hfq")}}}))
            seen = []
            globals()["run_conc"] = lambda args, route, out: seen.append(route["conc"]["image"]) or {}
            globals()["judge_conc"] = lambda *a, **k: {"ok": True, "fails": [], "unexercised": []}
            sys.argv = ["engine_loop_ab.py", "--daemon", str(tmp / "daemon"), "--route", str(tmp / "routes/route.json"),
                        "--out", str(out), "--conc-only"]
            with open(tmp / "stdout", "w") as sink, contextlib.redirect_stdout(sink):
                try:
                    main()
                except SystemExit as e:
                    assert e.code == 0, e.code
            assert seen == [str((tmp / "img/dog.png").resolve())], seen
            assert json.loads((out / "t.conc.json").read_text())["conc_fixtures"] == {"image": digest, "vision": digest}
            assert f" image {digest[:16]} vision {digest[:16]} |" in (out / "EVIDENCE.md").read_text()
        finally:
            sys.argv = old_argv
            globals().update(old_fns)
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="check the diff rules, no GPU")
    ap.add_argument("--daemon")
    ap.add_argument("--route", help="route JSON file (docs/engine-loop-ab.md)")
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, default=8, help="seed sweep size for the distribution check")
    ap.add_argument("--tvd-max", type=float, default=0.35)
    ap.add_argument("--perf", action="store_true", help="also run the perf arm")
    ap.add_argument("--perf-reps", type=positive_int, default=3)
    ap.add_argument("--timeout", type=float, default=1800, help="per-event timeout, seconds")
    ap.add_argument("--conc", action="store_true", help="also run the route's concurrency matrix (`conc`)")
    ap.add_argument("--conc-only", action="store_true", help="skip the A/B scenarios; run the concurrency matrix")
    ap.add_argument("--batch", action="store_true", help="also run the batch-path cache scenario")
    ap.add_argument("--batch-only", action="store_true", help="skip the A/B scenarios; run the batch-path scenario")
    ap.add_argument("--hipfire", help="hipfire CLI for --conc (default: next to --daemon)")
    ap.add_argument("--lane-tau-baseline", nargs="+", metavar="ARG",
                    help="OUT SOURCE_SHA CONC_RECEIPT...: write a k>1 lane tau baseline and exit")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.lane_tau_baseline:
        if len(args.lane_tau_baseline) < 3:
            ap.error("--lane-tau-baseline needs OUT SOURCE_SHA CONC_RECEIPT...")
        return lane_tau_baseline(*args.lane_tau_baseline[:2], args.lane_tau_baseline[2:])
    if not (args.daemon and args.route and args.out):
        ap.error("--daemon, --route and --out are required")
    mem_baseline_sample()  # baseline of the inter-arm memory wait, before any arm loads (HIPF-2209)
    route = json.loads(Path(args.route).read_text())
    route.setdefault("name", Path(args.route).stem)
    if isinstance((route.get("conc") or {}).get("lane_tau"), str):  # relative to the route file
        route["conc"]["lane_tau"] = json.loads(
            (Path(args.route).parent / os.path.expanduser(route["conc"]["lane_tau"])).read_text())
    conc_on, batch_on = args.conc or args.conc_only, args.batch or args.batch_only
    ab_on = not (args.conc_only or args.batch_only)
    if conc_on and "conc" not in route:
        ap.error("--conc needs a `conc` block in the route file")
    args.hipfire = args.hipfire or str(Path(args.daemon).with_name("hipfire"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = os.path.expanduser(route["model"])
    route["model"] = model
    # load paths (an EAGLE drafter) expand like the model, for the A/B and --batch daemons
    route["load"] = {k: os.path.expanduser(v) if isinstance(v, str) else v for k, v in route.get("load", {}).items()}
    # and so do env paths (`HIPFIRE_DFLASH_DRAFT` of a DFlash2 route, which `hipfire bench` reads)
    route["env"] = {k: os.path.expanduser(v) for k, v in route.get("env", {}).items()}
    # `conc.image` is relative to the route file, like `lane_tau`. It and the vision sidecar are fixtures too:
    # hash them now, so that a missing file fails before the run and not after its hours
    cfg = route.get("conc") or {}
    if cfg.get("image"):
        cfg["image"] = str((Path(args.route).parent / os.path.expanduser(cfg["image"])).resolve())
    conc_fixtures = {name: fixture_sha256(path, out) for name, path in (
        ("image", cfg.get("image")), ("vision", os.path.expanduser(cfg.get("load", {}).get("vision", "")))) if conc_on and path}

    # identify the harness when it starts: a run takes hours and the file may change under it
    me = Path(__file__).resolve()
    git = lambda *a: subprocess.run(["git", "-C", str(me.parent), *a], capture_output=True, text=True).stdout.strip()
    harness = {"sha256": hashlib.sha256(me.read_bytes()).hexdigest(), "git_head": git("rev-parse", "HEAD"),
               "dirty": bool(git("status", "--porcelain", "--", str(me)))}
    res, t0, j, perf, conc, unex, summary = {}, time.time(), {"ok": True}, None, None, [], []
    if ab_on:
        for arm in ARMS:
            res[arm] = run_arm(args, route, arm, out,
                               None if arm == "legacy" else res["legacy"]["eos_budget"][0]["done"].get("tokens", 0))
        perf = run_perf(args, route, out) if args.perf else None
        j = judge(res, route, args.tvd_max, perf)
        unex += ab_unexercised(j)
        # A required scenario that was not exercised is a failed route-specific gate.
        unex += [f"required scenario {sc} missing/unexercised" for sc in j["required_exercised"]["missing"]]
        sampled = j["sampled"]
        summary.append(", ".join(f"{k}={v['status']}" for k, v in j["scenarios"].items()))
        if sampled.get("skipped"):
            summary.append("sampled=skipped")
        else:
            summary.append(f"sampled tvd={sampled['tvd_first8']} repro={sampled['legacy_reproducible']}/"
                           f"{sampled['engine_reproducible']} distinct={sampled['legacy_distinct']}/{sampled['engine_distinct']}")
        if j["required_exercised"]["required"]:
            status = "pass" if not j["required_exercised"]["missing"] else "FAIL: " + ", ".join(j["required_exercised"]["missing"])
            summary.append(f"required-exercised={status}")
            for sc in j["required_exercised"]["missing"]:
                summary.extend(text for _, text in j["scenarios"].get(sc, {}).get("notes", []))
        if j["tool_call"] is not None:
            status = "pass" if j["tool_call"]["ok"] else "FAIL: " + "; ".join(j["tool_call"]["fails"])
            summary.append(f"tool_call={status}")
        summary.append(f"loop={j['loop']['engine']}" + ("" if j["loop_ok"] else " (FAIL)"))
        summary.append(f"isolation={j['isolation']}")
        bad_rc = {arm: res[arm]["daemon_rc"] for arm in ARMS if res[arm]["daemon_rc"] != 0}
        if bad_rc:
            summary.append(f"daemon_rc={bad_rc} (FAIL)")
        if j["g_spec"] is not None:
            summary.append(f"G-spec={j['g_spec']}" + (" (report-only)" if route.get("spec_noise") else ""))
        if perf:
            m = perf["median"]
            summary.append(f"G-perf={m['g_perf']} prefill {m['prefill_tok_s_delta_pct']}% "
                           f"decode {m['decode_tok_s_delta_pct']}%")
    if conc_on:
        arms = run_conc(args, route, out)
        conc = judge_conc(arms, route["conc"], route.get("expect_engine", False), route.get("eos_ids", ()),
                          route.get("legacy_spec_eos", False))
        unex += conc["unexercised"]
        summary.append("conc=" + ("pass" if conc["ok"] else "FAIL: " + "; ".join(conc["fails"])))
    if ab_on:
        unex += spec_unexercised(route, j, conc)
    batch = None
    if batch_on:
        brows = {arm: run_batch(args, route, arm, out) for arm in ARMS}
        # gated on the engine arm; legacy fn-lanes keep no lane records (reference row)
        mode = route.get("batch_reuse", "turn")
        batch = {"engine": batch_checks(brows["engine"], route.get("expect_engine", False), mode, brows["legacy"],
                                        route.get("eos_ids", ()), route.get("conc", {}).get("exact_rounds", False)),
                 "legacy_reference": batch_checks(brows["legacy"], False, mode), "arms": brows}
        loaded = brows["engine"]["loaded"]
        native_mtp = native_mtp_batch_candidate(route, loaded)
        if native_mtp:
            batch["occupancy"] = occupancy = {
                arm: batch_occupancy_checks(
                    (out / f"{route['name']}.batch.{arm}.jsonl").read_text().splitlines(), arm)
                for arm in ARMS
            }
            for arm, check in occupancy.items():
                if not check["overlap"]:
                    unex.append(f"batch: {arm} S0/S1 commits did not overlap")
                state = "pass" if check["overlap"] else "unexercised"
                if not check["ok"]:
                    state = "FAIL: " + "; ".join(check["fails"])
                summary.append(f"{arm} batch occupancy={state}")
        batch["native_mtp_prefill"] = run_native_mtp_prefill(args, route, out, loaded) if native_mtp else None
        unex += [f"batch: {u}" for u in batch["engine"]["unexercised"]]
        summary.append(f"batch reuse={batch['engine']['reuse']} "
                       + ("pass" if batch["engine"]["ok"] else "FAIL: " + "; ".join(batch["engine"]["fails"])))
        if batch["native_mtp_prefill"] is not None:
            mtp = batch["native_mtp_prefill"]
            summary.append("native MTP prefill=" + ("pass" if mtp["ok"] else "FAIL: " + "; ".join(mtp["fails"])))
    ok = (j["ok"] and (conc is None or conc["ok"])
          and (batch is None or (batch["engine"]["ok"]
                                 and all(check["ok"] for check in batch.get("occupancy", {}).values())
                                 and (batch["native_mtp_prefill"] is None or batch["native_mtp_prefill"]["ok"]))))
    verdict = ("pass-partial" if unex else "pass") if ok else "fail"
    summary = ", ".join(summary)

    receipt = {
        "route": route, "verdict": verdict, "unexercised": unex, **{k: v for k, v in j.items() if k != "ok"},
        "daemon": {"path": os.path.realpath(args.daemon),
                   "md5": hashlib.md5(Path(args.daemon).read_bytes()).hexdigest()},
        "fixture_sha256": fixture_sha256(model, out),
        # identifies the harness bytes even when run from a copy outside the repo
        "harness": harness,
        "host": host_state(), "wall_s": round(time.time() - t0, 1), "arms": res,
    }
    if perf:
        receipt["perf"] = perf
    if conc:
        receipt["hipfire"] = {"path": os.path.realpath(args.hipfire),
                              "md5": hashlib.md5(Path(args.hipfire).read_bytes()).hexdigest()}
        receipt["conc"] = {**conc, "arms": arms}
        if conc_fixtures:
            receipt["conc_fixtures"] = conc_fixtures
    if batch:
        receipt["batch"] = batch
    parts = [p for p, on in (("conc", conc_on), ("batch", batch_on)) if on]
    rpath = out / f"{route['name']}{'' if ab_on else '.' + '-'.join(parts)}.json"
    rpath.write_text(json.dumps(receipt, indent=1))

    ev = out / "EVIDENCE.md"
    if not ev.exists():
        ev.write_text("| route | harness sha256 | daemon md5 | fixture sha256 | command | receipt | result | disposition |\n"
                      "|---|---|---|---|---|---|---|---|\n")
    fixtures = receipt["fixture_sha256"][:16] + "".join(f" {name} {digest[:16]}" for name, digest in conc_fixtures.items())
    with ev.open("a") as f:
        f.write(f"| {route['name']} | {receipt['harness']['sha256'][:12]} | {receipt['daemon']['md5'][:8]} | "
                f"{fixtures} | `{' '.join(sys.argv)}` | {rpath} | {summary} | "
                f"{('current' + (' (unexercised: ' + ', '.join(unex) + ')' if unex else '')) if ok else 'failed'} |\n")
    print(json.dumps({"route": route["name"], "verdict": receipt["verdict"], "summary": summary}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, queue.Empty) as e:
        # queue.Empty has no message: name the timeout
        print(f"engine_loop_ab: {str(e) or 'no daemon output within --timeout'}", file=sys.stderr)
        sys.exit(2)
