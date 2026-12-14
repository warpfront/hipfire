#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.

"""Resident daemon phase harness for the default-off Redline graft.

Loads one model once, measures synthetic prefill and single-token decode
separately, and asks the daemon to delimit/fingerprint exactly one HIP launch
sequence for each phase. The optional DSpark / DFlash2 verify oracles
additionally lower one isolated fixed-B verify body and compare ordinary HIP,
captured HIP, and retained PM4 state without installing that route into serving.

`--g0` runs the railgun recording-invariance gate (design §5 G0) instead: the
same forward is run once eagerly with every launch observed (`is_recording()`
false) and once under a replay recording, and the two launch sequences are
compared kernel by kernel (geometry, LDS, exact kernarg bytes). Every
difference must be attributed to a `byte_exact` decision of the
`railgun-cert recording-inventory json` inventory, and no launch may bypass
the recorder funnels in either arm.
"""

import argparse
import json
import os
import queue
import select
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent


class Daemon:
    def __init__(
        self, binary: Path, log_path: Path, timeout_s: float, kv_mode: str, extra_env=None
    ):
        self.timeout_s = timeout_s
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log_path.open("w")
        env = dict(os.environ)
        env.update(
            HIPFIRE_REPLAY_BACKEND="shadow",
            HIPFIRE_REPLAY_MANUAL_CAPTURE="1",
            HIPFIRE_AR_GRAPH="0",
            HIPFIRE_GRAPH="0",
        )
        if kv_mode:
            env["HIPFIRE_KV_MODE"] = kv_mode
        env.update(extra_env or {})
        # A None value removes the variable (the product-default arm of
        # --inkling2 carries none of the shadow/graph switches).
        for key in [k for k, v in env.items() if v is None]:
            del env[key]
        self.proc = subprocess.Popen(
            [str(binary)],
            cwd=REPO,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        # select() cannot wait on anonymous Windows pipes. A single reader
        # thread preserves the same line protocol and timeout semantics.
        self._lines = queue.Queue() if os.name == "nt" else None
        if self._lines is not None:
            assert self.proc.stdout is not None

            def pump():
                for line in self.proc.stdout:
                    self._lines.put(line)
                self._lines.put(None)

            threading.Thread(target=pump, daemon=True).start()

    def _readline(self):
        assert self.proc.stdout is not None
        if self._lines is None:
            ready, _, _ = select.select([self.proc.stdout], [], [], self.timeout_s)
            if not ready:
                raise TimeoutError(f"daemon response timed out after {self.timeout_s}s")
            return self.proc.stdout.readline()
        try:
            line = self._lines.get(timeout=self.timeout_s)
        except queue.Empty as exc:
            raise TimeoutError(f"daemon response timed out after {self.timeout_s}s") from exc
        if line is None:
            return ""
        return line

    def request(self, message):
        if self.proc.poll() is not None:
            raise RuntimeError(f"daemon exited early with code {self.proc.returncode}")
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        try:
            line = self._readline()
        except TimeoutError as exc:
            raise TimeoutError(
                f"daemon response timed out after {self.timeout_s}s: {message['type']}"
            ) from exc
        if not line:
            raise RuntimeError(f"daemon closed while handling {message['type']}")
        response = json.loads(line)
        if response.get("type") == "error":
            raise RuntimeError(response.get("message", "daemon error"))
        return response

    def close(self):
        if self.proc.poll() is None:
            try:
                self.request({"type": "unload"})
            except Exception:
                pass
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.log.close()


def summarize(values):
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def capture_key(row):
    capture = row["redline_capture"]
    return (
        capture["launches"],
        capture["unique_kernels"],
        capture["sequence_hash"],
    )


# Bit-exact fields. A retained-PM4 window that disagrees with the shipping HIP
# window on any of these is a correctness failure, not a tolerance question.
DFLASH_EXACT_FIELDS = (
    "tokens_equal",
    "argmax_equal",
    "ring_head_equal",
    "ring_written_equal",
    "kv_active_hash_equal",
    "kv_guard_equal",
    "pbs_guard_equal",
    "gdn_frame_equal",
    "dn_ef_after_forward_equal",
    "dn_ef_after_rollback_equal",
)

# Arms judged against the `direct_capture_safe` reference. `hip_auto` remains
# diagnostic rather than verdict-bearing: this harness certifies the retained
# recorded-HIP/PM4 routes, not the separate HipGraph route.
DFLASH_COMPARED_ARMS = ("recorded_hip", "pm4")

# Qwen4 (Qwen3.8 Flash-Next) state surfaces. The retained replay and the
# exact-kernarg HIP oracle must agree with ordinary HIP on every one of these at
# every compared position: the decoded token is not the gate, the state is.
QWEN4_EXACT_FIELDS = (
    "tokens_equal",
    "argmax_equal",
    "position_equal",
    "lengths_equal",
    "state_bit_exact",
    "qsa_full_equal",
    "gdn_equal",
    "ple_equal",
)


def qwen4_shadow_failures(shadow):
    """Every reason this Qwen4 multi-position parity run is not evidence."""
    failures = []
    route = shadow.get("route") or {}
    counters = route.get("counters") or {}
    if route.get("phase") != "ready":
        failures.append(f"route phase is {route.get('phase')!r}, not 'ready'")
    if int(counters.get("replays") or 0) == 0:
        failures.append("route.counters.replays == 0")
    for name in ("replay_failures", "poison_count", "contract_failures", "prepare_failures"):
        if int(counters.get(name) or 0) != 0:
            failures.append(f"counters.{name} == {counters.get(name)}")

    capture = shadow.get("capture") or {}
    identity = shadow.get("prepared_identity") or {}
    if not identity.get("dispatch_equals_launches"):
        failures.append(
            f"prepared dispatches {identity.get('dispatch_count')} != "
            f"captured body launches {capture.get('body_launches', capture.get('launches'))}"
        )
    if not int(capture.get("body_launches") or 0) < int(capture.get("launches") or 0):
        failures.append(
            f"shadow plan covers the whole window ({capture.get('body_launches')} body of "
            f"{capture.get('launches')} launches): the LM head would replay twice"
        )
    if identity.get("queue_count") != 1 or identity.get("phase_count") != 1:
        failures.append(f"prepared route is not single-queue/single-phase: {identity!r}")

    if not shadow.get("bit_exact"):
        failures.append("retained transport != ordinary HIP over the compared state")
    if not shadow.get("blob_bit_exact"):
        failures.append("recorded-HIP oracle != ordinary HIP over the compared state")

    parity = shadow.get("parity") or {}
    windows = parity.get("windows") or []
    if not windows:
        failures.append("parity table has no windows")
    # The recorded-HIP oracle applies the same synthesized and program-declared
    # position bindings as the retained plan, so both arms carry the
    # multi-position claim.
    for window in windows:
        position = window.get("position")
        for arm in ("pm4", "recorded_hip"):
            row = window.get(arm) or {}
            if not row:
                failures.append(f"position {position}: {arm} arm missing from parity")
                continue
            failures.extend(qwen4_row_failures(row, f"position {position}: {arm}"))

    failure = shadow.get("failure_behavior") or {}
    if not failure:
        failures.append("failure_behavior missing")
    else:
        if not failure.get("route_poisoned"):
            failures.append("induced replay failure did not poison the route")
        if "exceeds prepared max_position" not in (failure.get("error") or ""):
            failures.append(
                f"induced failure did not surface the plan's refusal: {failure.get('error')!r}"
            )
        if not failure.get("fallback_reason"):
            failures.append("poisoned route has no fallback reason")
        if not failure.get("recovery_uses_hip"):
            failures.append("recovery forward is not on HIP")
        if not failure.get("recovered_bit_exact_against_clean_hip"):
            failures.append("recovery forward is not bit-exact against clean HIP")
        if failure.get("recovery_error"):
            failures.append(f"recovery forward failed: {failure['recovery_error']}")
    return failures


def qwen4_row_failures(row, label):
    failures = []
    for field in QWEN4_EXACT_FIELDS:
        if field not in row:
            failures.append(f"{label}.{field} missing")
        elif not row[field]:
            failures.append(f"{label}.{field} is false")
    for field, value in row.items():
        if isinstance(value, dict) and "max_abs" in value:
            if (value.get("max_abs") or 0) != 0 or (value.get("max_rel") or 0) != 0:
                failures.append(
                    f"{label}.{field} diverged max_abs={value.get('max_abs')} "
                    f"max_rel={value.get('max_rel')}"
                )
    return failures


def dflash_shadow_failures(shadow):
    """Every reason this shadow run is not evidence. Empty list == pass.

    Route state alone is never evidence: Ready with zero replays means the
    prepared IB was never submitted, and a parity table with no windows means
    nothing was compared.
    """
    failures = []
    route = shadow.get("route") or {}
    counters = route.get("counters") or {}
    phase = route.get("phase")
    replays = int(counters.get("replays") or 0)
    if phase != "ready":
        failures.append(f"route phase is {phase!r}, not 'ready' ({route.get('reason')})")
    if replays == 0:
        failures.append("replays == 0 (Ready state alone is never evidence)")
    for name in ("replay_failures", "poison_count", "contract_failures", "prepare_failures"):
        if int(counters.get(name) or 0) != 0:
            failures.append(f"counters.{name} == {counters.get(name)}")

    capture = shadow.get("capture") or {}
    if not capture.get("aql_equals_unique_kernels"):
        failures.append(
            f"AQL contracts {capture.get('aql_contracts')} != unique captured kernels"
        )
    identity = shadow.get("prepared_identity") or {}
    if not identity.get("dispatch_equals_launches"):
        failures.append(
            f"prepared dispatches {identity.get('dispatch_count')} != "
            f"captured body launches {capture.get('body_launches', capture.get('launches'))}"
        )
    if identity.get("queue_count") != 1 or identity.get("phase_count") != 1:
        failures.append(
            f"prepared route is not single-queue/single-phase: {identity!r}"
        )

    parity = shadow.get("parity") or {}
    if "q8_byte_parity_invalid" not in parity:
        failures.append("parity.q8_byte_parity_invalid missing")
    elif parity.get("q8_byte_parity_invalid"):
        failures.append("parity.q8_byte_parity_invalid is true (production Q8 EF evidence required)")
    windows = parity.get("windows") or []
    if not windows:
        failures.append("parity table has no windows")
    for window in windows:
        position = window.get("position")
        for arm in DFLASH_COMPARED_ARMS:
            row = window.get(arm) or {}
            if not row:
                failures.append(f"position {position}: arm {arm} missing from parity")
                continue
            for field in DFLASH_EXACT_FIELDS:
                if field not in row:
                    failures.append(f"position {position}: {arm}.{field} missing")
                elif not row[field]:
                    failures.append(f"position {position}: {arm}.{field} is false")
            for field, value in row.items():
                if isinstance(value, dict) and "max_abs" in value:
                    if (value.get("max_abs") or 0) != 0 or (value.get("max_rel") or 0) != 0:
                        failures.append(
                            f"position {position}: {arm}.{field} diverged "
                            f"max_abs={value.get('max_abs')} max_rel={value.get('max_rel')}"
                        )
    return failures


# The trunk tier this harness is allowed to certify.  Four bits on a dense
# trunk projection (which writes straight into the residual stream) produced a
# model that opened a reasoning block it could not close, and BF16 is the
# unpacked path this packing exists to replace.  A recipe that drifts to either
# one is a recipe error, so the gate below refuses to run rather than certify it.
QWEN4_ADMITTED_TRUNK_TYPES = {47, 35}  # MQ6G256V2, and MFP4G32E8SOA for the E8 A/B
QWEN4_REQUIRED_SOURCE_EXACT = ("embed_tokens.weight", "lm_head.weight", "hyper_connection")


def read_qwen4_index(model):
    """Return [(name, quant_type)] read from the artifact's own index.

    Ground truth, not the artifact's self-description: a hardcoded recipe can
    claim a trunk tier the payload does not carry.  Only the metadata/index
    region is read; the payload is never touched.
    """
    with model.open("rb") as handle:
        header = handle.read(32)
        if len(header) < 32 or header[:4] != b"HFQM":
            return None
        count = int.from_bytes(header[12:16], "little")
        metadata_offset = int.from_bytes(header[16:24], "little")
        data_offset = int.from_bytes(header[24:32], "little")
        if not 32 <= metadata_offset <= data_offset:
            return None
        handle.seek(metadata_offset)
        region = handle.read(min(data_offset - metadata_offset, 64 * 1024 * 1024))
    depth = 0
    in_string = False
    escaped = False
    cursor = None
    for index, byte in enumerate(region):
        char = chr(byte)
        if escaped:
            escaped = False
            continue
        if in_string:
            if char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                cursor = index + 1
                break
    if cursor is None:
        return None
    import struct as _struct

    position = cursor
    (index_count,) = _struct.unpack_from("<I", region, position)
    position += 4
    if index_count != count:
        return None
    entries = []
    for _ in range(index_count):
        (name_len,) = _struct.unpack_from("<H", region, position)
        position += 2
        name = region[position : position + name_len].decode("utf-8")
        position += name_len
        quant_type = region[position]
        position += 1
        n_dims = region[position]
        position += 1
        dims = _struct.unpack_from("<%dI" % n_dims, region, position)
        position += 4 * n_dims
        position += 4  # group size
        position += 8  # data length
        entries.append((name, quant_type, dims))
    return entries


def qwen4_recipe_failures(model):
    """Check the artifact's actual trunk tier and source-exact classes."""
    entries = read_qwen4_index(model)
    if entries is None:
        return ["artifact index is unreadable; its trunk tier cannot be certified"]
    trunk = []
    sensitive = []
    for name, quant_type, dims in entries:
        short = name.replace("model.language_model.", "")
        if short.startswith("mtp."):
            continue  # the drafter's Q8 projections are not trunk projections
        if any(
            marker in short
            for marker in ("embed_tokens.weight", "lm_head.weight", "hyper_connection")
        ):
            sensitive.append((short, quant_type))
            continue
        if not any(marker in short for marker in (".linear_attn.", ".self_attn.")):
            continue
        if len(dims) != 2 or dims[-1] % 128 != 0:
            continue
        trunk.append((short, quant_type))
    failures = []
    if not trunk:
        failures.append("no packed trunk projection found; the trunk decodes unpacked")
    wrong = sorted({quant_type for _, quant_type in trunk} - QWEN4_ADMITTED_TRUNK_TYPES)
    if wrong:
        named = ", ".join(
            f"{quant_type} ({name})" for name, quant_type in trunk if quant_type in wrong
        )[:400]
        failures.append(
            f"trunk projections carry quant types {wrong}, admitted is "
            f"{sorted(QWEN4_ADMITTED_TRUNK_TYPES)}; the first offenders: {named}"
        )
    # The input/output distributions ship at BF16 (16) or the eight-bit class
    # tier Q8F16 (3); anything narrower is the regression this gate exists for.
    # The one exception is recipe r2's language head at MQ6G256V2 (47), the
    # floor measured for it (weights.rs `QWEN4_LM_HEAD`).
    quantized_sensitive = sorted(
        {
            name
            for name, quant_type in sensitive
            if quant_type not in (16, 3) and not (name == "lm_head.weight" and quant_type == 47)
        }
    )
    if quantized_sensitive:
        failures.append(
            "these classes carry the model's input/output distribution and must stay "
            f"BF16 (16) or Q8F16 (3), the head also MQ6G256V2 (47): {quantized_sensitive[:6]}"
        )
    return failures


def g0_rows(arm):
    return arm.get("sequence") or []


def g0_decisions_by_kernel(inventory):
    by_kernel = {}
    for decision in inventory.get("decisions") or []:
        for kernel in decision.get("kernels") or []:
            by_kernel.setdefault(kernel, []).append(decision)
    return by_kernel


# A same-kernel geometry/argument difference can only come from a decision
# that changes launch shape; an inserted/removed/replaced kernel only from one
# that changes kernel selection.
G0_EFFECTS = {"shape": {"launch_shape"}, "sequence": {"kernel_selection"}}


def g0_attribute(kernel, kind, by_kernel):
    """Decisions that may cause a `kind` difference in `kernel` (exact symbol
    or `prefix*` inventory rows)."""
    found = list(by_kernel.get(kernel, []))
    for pattern, decisions in by_kernel.items():
        if pattern.endswith("*") and kernel.startswith(pattern[:-1]):
            found.extend(decisions)
    return [d for d in found if d.get("effect") in G0_EFFECTS[kind]]


def g0_pre_program_launches(inventory, program):
    """Declared pre-program launches of `program` (inventory
    `pre_program_launches`): host-input launches issued outside the recorder
    funnels before the program in every lowering. Empty without a program."""
    if program is None:
        return []
    return [
        launch for launch in inventory.get("pre_program_launches") or []
        if program in (launch.get("programs") or [])
    ]


def g0_compare(observe, record, inventory, program=None):
    """Compare one G0 observe arm with one record arm. Returns a verdict dict.

    A difference passes only when every kernel involved is attributed to an
    inventory decision and all attributed decisions are `byte_exact`; the
    byte-exactness itself is then G2 arm 3's to confirm on silicon. An arm's
    HIP launches outside the recorder funnels pass only when they equal the
    `per_forward` sum of `program`'s declared pre-program launches.
    """
    import difflib

    by_kernel = g0_decisions_by_kernel(inventory)
    declared = g0_pre_program_launches(inventory, program)
    allowed = sum(int(launch["per_forward"]) for launch in declared)
    failures = []
    outside = {}
    for arm in (observe, record):
        hip = arm.get("hip") or {}
        extra = int(hip.get("launch_kernel", -1)) - int(arm.get("launches", -2))
        outside[arm.get("arm")] = extra
        if extra != allowed:
            failures.append(
                f"{arm.get('arm')}: {hip.get('launch_kernel')} HIP launches but "
                f"{arm.get('launches')} reached the recorder funnels; {allowed} declared "
                f"pre-program launch(es) for {program} (a launch bypassed them)"
            )
    for counter in ("memcpy_dtod", "memcpy_htod", "memset"):
        a = (observe.get("hip") or {}).get(counter)
        b = (record.get("hip") or {}).get(counter)
        if a != b:
            failures.append(f"{counter}: observe={a} record={b}")

    obs, rec = g0_rows(observe), g0_rows(record)
    matcher = difflib.SequenceMatcher(
        a=[r["kernel"] for r in obs], b=[r["kernel"] for r in rec], autojunk=False
    )
    differences = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                fields = [
                    f for f in ("grid", "block", "shared_mem", "kernarg_hex") if obs[i][f] != rec[j][f]
                ]
                if fields:
                    differences.append(
                        {"kind": "shape", "observe_index": i, "record_index": j,
                         "kernels": [obs[i]["kernel"]], "fields": fields,
                         "observe": {f: obs[i][f] for f in fields},
                         "record": {f: rec[j][f] for f in fields}}
                    )
        else:
            differences.append(
                {"kind": "sequence", "op": tag, "observe": [i1, i2], "record": [j1, j2],
                 "kernels": sorted({r["kernel"] for r in obs[i1:i2]} | {r["kernel"] for r in rec[j1:j2]})}
            )
    for diff in differences:
        decisions = {}
        for kernel in diff["kernels"]:
            for decision in g0_attribute(kernel, diff["kind"], by_kernel):
                decisions[decision["id"]] = decision["verdict"]
        diff["decisions"] = decisions
        unattributed = [k for k in diff["kernels"] if not g0_attribute(k, diff["kind"], by_kernel)]
        if unattributed:
            failures.append(f"unattributed {diff['kind']} difference in {unattributed}")
        elif any(v != "byte_exact" for v in decisions.values()):
            failures.append(
                f"{diff['kind']} difference in {diff['kernels']} attributed to non-byte-exact "
                f"decision(s) {sorted(k for k, v in decisions.items() if v != 'byte_exact')}"
            )
    identical = not differences
    return {
        "observe_launches": len(obs),
        "record_launches": len(rec),
        "identical": identical,
        "differences": differences,
        "program": program,
        "pre_program_launches": {
            "declared": [
                {"id": launch["id"], "kernel": launch["kernel"], "per_forward": launch["per_forward"],
                 "site": launch["site"]}
                for launch in declared
            ],
            "outside_funnels": outside,
        },
        "failures": failures,
        "pass": not failures,
    }


def run_g0(daemon, args, report):
    inventory = json.loads(Path(args.inventory).read_text())
    if inventory.get("schema") != "railgun-recording-inventory":
        sys.exit(f"{args.inventory} is not a railgun-cert recording inventory")
    if args.g0_program is not None and args.g0_program not in (inventory.get("programs") or {}):
        sys.exit(f"--g0-program {args.g0_program} is not an inventory program")
    report["g0"] = {"inventory": str(args.inventory), "program": args.g0_program, "contexts": {}}
    ok = True
    for context in args.g0_contexts:
        if args.dflash_cycle:
            def arm(name):
                return daemon.request(
                    {"type": "railgun_g0_dflash_cycle", "context_tokens": context, "g0": name}
                )
        else:
            def arm(name):
                return daemon.request(
                    {"type": "bench_decode", "context_tokens": context, "iterations": 1, "g0": name}
                )["g0"]
        # First touch materialises lazy kernels/scratch; never compared.
        arm("observe")
        observe = arm("observe")
        record = arm("record")
        verdict = g0_compare(observe, record, inventory, args.g0_program)
        if args.dflash_cycle and observe.get("window") != record.get("window"):
            verdict["failures"].append(
                f"acceptance windows differ: observe={observe.get('window')} record={record.get('window')}"
            )
            verdict["pass"] = False
        report["g0"]["contexts"][str(context)] = {
            "observe": observe, "record": record, "verdict": verdict,
        }
        ok = ok and verdict["pass"]
        print(
            f"g0 context={context}: observe={verdict['observe_launches']} "
            f"record={verdict['record_launches']} identical={verdict['identical']} "
            f"differences={len(verdict['differences'])} pass={verdict['pass']}",
            flush=True,
        )
        for line in verdict["failures"]:
            print(f"  FAIL {line}", flush=True)
    report["pass"] = ok
    return ok


# --- Inkling-2-Mini (arch 24) served decode route proof -------------------
#
# The product decode of the admitted row on gfx1201 is the retained PM4 tape
# (graph under HIPFIRE_REPLAY_BACKEND=hip, eager under HIPFIRE_GRAPH=0). PM4 is
# the default on gfx1201 and gfx1100; there an explicit
# HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 runs it too, while on
# gfx1151 that request is refused by name and the graph runs (PM4 is not
# qualified for Inkling there; the gfx1151 default is eager).
# `--inkling2-graph-only` runs the graph, the unpinned default (no replay env:
# must be `--inkling2-default-backend`) and eager arms only. This mode loads the
# model once per arm with exactly that environment and drives the daemon's
# arch-24 `bench_decode` (the same `forward_plain_ar_gpu` wrapper `serve`
# decodes with), requiring: the executed backend is the arm's (no fallback,
# every timed step a replay), the FNV-1a digest of every step's full unpadded
# logits is identical across all arms and across repeated requests (exact
# C1), and the daemon log carries the typed route line. Manual shadow state
# comparison (KV/conv/tags/banks, blob oracle) lives in
# `crates/hipfire-arch-inkling2/tests/{decode_replay_hw,decode_serve_hw}.rs`.

INKLING2_ARMS = {
    # name: (extra env, backend the bench ledger must report, log marker)
    "pm4": (
        {
            # PM4 is an explicit opt-in while `PM4_DEFAULT_ON` is false.
            "HIPFIRE_REPLAY_BACKEND": "redline",
            "HIPFIRE_REPLAY_TRANSPORT": "pm4",
            "HIPFIRE_REPLAY_MANUAL_CAPTURE": None,
            # Windows gfx1100 defaults the AR graph off (#655); the explicit
            # replay arm must opt it back in or it silently measures eager.
            "HIPFIRE_AR_GRAPH": "1",
            "HIPFIRE_GRAPH": None,
            "HIPFIRE_REPLAY_ROUTE_PROOF_LOG": "1",
        },
        "pm4",
        "decode backend: retained PM4",
    ),
    "graph": (
        {
            "HIPFIRE_REPLAY_BACKEND": "hip",
            "HIPFIRE_REPLAY_MANUAL_CAPTURE": None,
            "HIPFIRE_AR_GRAPH": "1",
            "HIPFIRE_GRAPH": None,
        },
        "graph",
        "decode backend: graph",
    ),
    "eager": (
        {
            "HIPFIRE_REPLAY_BACKEND": "hip",
            "HIPFIRE_REPLAY_MANUAL_CAPTURE": None,
            "HIPFIRE_AR_GRAPH": None,
            "HIPFIRE_GRAPH": "0",
        },
        "eager",
        "decode backend: eager",
    ),
    # The unpinned load: no replay or graph env at all. On gfx1201 and gfx1100
    # the product default is the retained PM4 tape; on gfx1151 it is the eager
    # decode (no measured graph win; HIPFIRE_REPLAY_BACKEND=hip arms the graph).
    # The harness does not know the device arch, so the expectation is
    # `--inkling2-default-backend` (pm4|graph|eager, default pm4); see
    # `inkling2_arm_expectation`. Only meaningful in `--inkling2-graph-only`.
    "default": (
        {
            "HIPFIRE_REPLAY_BACKEND": None,
            "HIPFIRE_REPLAY_TRANSPORT": None,
            "HIPFIRE_REPLAY_MANUAL_CAPTURE": None,
            "HIPFIRE_AR_GRAPH": None,
            "HIPFIRE_GRAPH": None,
        },
        "graph",
        "decode backend: graph",
    ),
}

# Set by main() from `--inkling2-default-backend`.
INKLING2_DEFAULT_BACKEND = "pm4"


def inkling2_arm_expectation(arm):
    """(backend, log marker) wanted of an arm; the unpinned arm follows
    `--inkling2-default-backend` and takes that backend's arm marker."""
    _env, backend, marker = INKLING2_ARMS[arm]
    if arm == "default":
        _env, backend, marker = INKLING2_ARMS[INKLING2_DEFAULT_BACKEND]
    return backend, marker

# Arms of the all-arm proof (gfx1201: PM4 default / graph / eager) and of
# `--inkling2-graph-only` (no PM4 arm; the unpinned default is proven too).
INKLING2_ALL_ARMS = ("pm4", "graph", "eager")
INKLING2_GRAPH_ONLY_ARMS = ("graph", "default", "eager")


def inkling2_arm_names(graph_only):
    return INKLING2_GRAPH_ONLY_ARMS if graph_only else INKLING2_ALL_ARMS


def inkling2_arm_failures(arm, rows, log_text):
    """Failures of one arm's bench_decode rows (`rows` = list of responses)."""
    backend, marker = inkling2_arm_expectation(arm)
    failures = []
    if not rows:
        return [f"{arm}: no bench_decode rows"]
    for row in rows:
        label = f"{arm} ctx {row.get('context_tokens')}"
        ledger = row.get("inkling_decode")
        if row.get("type") != "decode_result" or not isinstance(ledger, dict):
            failures.append(f"{label}: not a decode_result with an inkling_decode ledger")
            continue
        steps = ledger.get("timed_steps")
        if not steps:
            failures.append(f"{label}: zero timed steps")
            continue
        if ledger.get("backend") != backend:
            failures.append(f"{label}: executed backend {ledger.get('backend')!r}, wanted {backend!r}")
        want = {
            "pm4": "timed_pm4_replays",
            "graph": "timed_graph_replays",
            "eager": "timed_eager_steps",
        }[backend]
        if ledger.get(want) != steps:
            failures.append(f"{label}: {want}={ledger.get(want)} of {steps} timed steps")
        other = {
            "pm4": ("timed_graph_replays", "timed_eager_steps", "timed_pm4_failed_steps"),
            "graph": ("timed_pm4_replays", "timed_eager_steps", "timed_graph_capture_failed_steps"),
            "eager": ("timed_pm4_replays", "timed_graph_replays"),
        }[backend]
        for key in other:
            if ledger.get(key):
                failures.append(f"{label}: {key}={ledger.get(key)} (a fallback or foreign route ran)")
        if ledger.get("pm4_sticky") or ledger.get("sticky") or ledger.get("arena_refusal"):
            failures.append(
                f"{label}: sticky/refusal pm4={ledger.get('pm4_sticky')!r} "
                f"graph={ledger.get('sticky')!r} arena={ledger.get('arena_refusal')!r}"
            )
        if not row.get("logits_fnv64"):
            failures.append(f"{label}: no logits digest")
    if marker not in log_text:
        failures.append(f"{arm}: the daemon log has no {marker!r} route line")
    return failures


def inkling2_failures(report, arm_names=INKLING2_ALL_ARMS):
    """Verdict over `report["arms"]` = {arm: {"rows": [...], "log": str}}."""
    failures = []
    digests = {}
    for arm in arm_names:
        data = report["arms"].get(arm)
        if data is None:
            failures.append(f"{arm}: arm missing")
            continue
        failures.extend(inkling2_arm_failures(arm, data["rows"], data["log"]))
        for row in data["rows"]:
            digests.setdefault(row.get("context_tokens"), {}).setdefault(
                row.get("logits_fnv64"), []
            ).append(arm)
    for ctx, by_digest in digests.items():
        if len(by_digest) != 1:
            failures.append(f"ctx {ctx}: logits digests differ across arms/requests: {by_digest}")
    return failures


def run_inkling2(args, model, daemon_path):
    arms = {}
    arm_names = inkling2_arm_names(args.inkling2_graph_only)
    report = {
        "mode": "inkling2",
        "model": str(model),
        "daemon": str(daemon_path),
        "graph_only": bool(args.inkling2_graph_only),
        "arm_names": list(arm_names),
        "contexts": args.inkling2_contexts,
        "iterations": args.inkling2_iterations,
        "repeats": args.inkling2_repeats,
        "arms": arms,
    }
    for arm in arm_names:
        env, _backend, _marker = INKLING2_ARMS[arm]
        log_path = Path(args.log).with_suffix(f".{arm}.log")
        # An isolated HIPFIRE_HOME: the caller's config.toml (for example an
        # iu4/A4 prefill tier) would change the recipe and refuse the admitted
        # row. No kv_mode: the real carrier-default F16 KV, no q8/FP8 override.
        home = log_path.parent / f"home-{arm}"
        home.mkdir(parents=True, exist_ok=True)
        arm_env = dict(env, HIPFIRE_HOME=str(home), HIPFIRE_NO_REGISTRY_FETCH="1")
        daemon = Daemon(daemon_path, log_path, args.timeout, "", arm_env)
        rows = []
        try:
            load = daemon.request(
                {
                    "type": "load",
                    "model": str(model),
                    "params": {
                        **({"max_seq": args.max_seq} if args.max_seq is not None else {}),
                        "dflash_mode": "off",
                        "dspark_mode": "off",
                        "mtp_mode": "off",
                        "ngram_draft": False,
                    },
                }
            )
            if load.get("type") != "loaded":
                raise RuntimeError(f"unexpected load response: {load}")
            for ctx in args.inkling2_contexts:
                for _ in range(args.inkling2_repeats):
                    rows.append(
                        daemon.request(
                            {
                                "type": "bench_decode",
                                "context_tokens": ctx,
                                "iterations": args.inkling2_iterations,
                                "warmup_iterations": 2,
                                "logits_digest": True,
                            }
                        )
                    )
        finally:
            daemon.close()
        arms[arm] = {"rows": rows, "log": log_path.read_text(errors="replace")}
        for row in rows:
            ledger = row.get("inkling_decode", {})
            print(
                f"inkling2 {arm:5s} ctx {row.get('context_tokens'):5} backend={ledger.get('backend')} "
                f"timed={ledger.get('timed_steps')} {row.get('us_per_token', 0) / 1000:.3f} ms/token "
                f"({row.get('tok_s', 0):.1f} tok/s) digest={row.get('logits_fnv64')}",
                flush=True,
            )
    failures = inkling2_failures(report, arm_names)
    report["failures"] = failures
    report["pass"] = not failures
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"report={output} pass={report['pass']}", flush=True)
    for line in failures:
        print(f"  FAIL {line}", flush=True)
    if failures:
        raise SystemExit(f"inkling2 route proof failed {len(failures)} check(s); see {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--daemon",
        default=str(REPO / "target/release/daemon"),
    )
    parser.add_argument("--out", default=str(REPO / ".redline-work/redline-daemon-phases.json"))
    parser.add_argument("--log", default=str(REPO / ".redline-work/redline-daemon-phases.log"))
    parser.add_argument("--prefill", type=int, nargs="+", default=[128, 512])
    parser.add_argument(
        "--skip-prefill",
        action="store_true",
        help="run only the decode capture, contract probe, and shadow parity gate",
    )
    parser.add_argument("--decode-context", type=int, default=128)
    parser.add_argument(
        "--kv-mode",
        choices=("q8", "fp8", "fwht2", "fwht3", "fwht4", "bf16"),
        help=(
            "KV layout used by capture, shadow replay, and the HIP oracle "
            "(default: q8; bf16 with --qwen4; Qwen4 also accepts fp8 on "
            "devices/model geometries admitted by the engine)"
        ),
    )
    parser.add_argument("--capture-repeats", type=int, default=2)
    parser.add_argument("--measure-repeats", type=int, default=5)
    parser.add_argument("--decode-iterations", type=int, default=100)
    parser.add_argument(
        "--shadow-iterations",
        type=int,
        default=1,
        help="consecutive token positions compared by the AQL/HIP/blob parity gate",
    )
    parser.add_argument(
        "--shadow-position-step",
        type=int,
        default=1,
        help="position increment per shadow replay; 0 isolates queue lifetime from context growth",
    )
    parser.add_argument(
        "--qwen4",
        action="store_true",
        help="gate the Qwen4 (Qwen3.8 Flash-Next) multi-position state-parity table",
    )
    parser.add_argument(
        "--shadow-replay-only",
        action="store_true",
        help="run only retained PM4 shadow replays, without HIP/blob parity arms",
    )
    parser.add_argument(
        "--kv-v",
        choices=("q8", "lloyd2", "lloyd3", "lloyd4"),
        help="V-cache tier sent as the load's kv_v override (default: the kv-mode's own V)",
    )
    parser.add_argument(
        "--kv-backend",
        choices=("auto", "legacy", "vmm"),
        help="KV storage backend sent as the load's kv_backend override (default: automatic)",
    )
    parser.add_argument(
        "--state-quant",
        choices=("q8", "fp32", "q4"),
        help=(
            "DeltaNet state precision for the run. Omit to validate the production "
            "default: Q8 with deterministic error feedback (q8_ef). "
            "Pass fp32 only when explicitly testing the FP32 state route."
        ),
    )
    parser.add_argument(
        "--max-seq",
        type=int,
        default=None,
        help=(
            "Explicit bounded-test sequence pin. Omit to validate the production "
            "load: no max_seq key is sent and the daemon picks its model bound "
            "(the loaded ack, archived in the report, records the result)."
        ),
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--prefix", type=int, help="compare only the first N captured launches")
    parser.add_argument(
        "--profile-prefix-step",
        type=int,
        help="profile retained-PM4 cumulative prefixes at this dispatch interval",
    )
    parser.add_argument(
        "--profile-prefix-repeats",
        type=int,
        default=3,
        help="GPU-timed repetitions per cumulative PM4 prefix (default: 3)",
    )
    parser.add_argument(
        "--profile-prefix-start",
        type=int,
        help="first cumulative dispatch prefix to profile (default: one step)",
    )
    parser.add_argument(
        "--profile-prefix-steady-state",
        action="store_true",
        help=(
            "prime the model once before retained-PM4 prefix timing instead of "
            "resetting and re-prefilling before every sample; diagnostic timing only"
        ),
    )
    parser.add_argument(
        "--pm4",
        action="store_true",
        help="lower --prefix to one retained PM4 indirect buffer",
    )
    parser.add_argument(
        "--dspark-verify-shadow",
        action="store_true",
        help=(
            "run the DSpark verify ordinary-HIP/capture-safe/blob/PM4 state oracle "
            "instead of the plain-AR phase harness"
        ),
    )
    parser.add_argument(
        "--dflash-verify-shadow",
        action="store_true",
        help=(
            "run the DFlash2 B=16 ordinary-HIP/capture-safe/blob/PM4 state oracle "
            "instead of the plain-AR phase harness"
        ),
    )
    parser.add_argument(
        "--dflash-timing-windows",
        type=int,
        default=200,
        help=(
            "interleaved HipGraph/PM4 steady-state windows for --dflash-verify-shadow "
            "(default: 200). Capture/prepare is amortized separately."
        ),
    )
    parser.add_argument(
        "--draft",
        help="draft sidecar path (required by --dspark-verify-shadow / --dflash-verify-shadow)",
    )
    parser.add_argument(
        "--g0",
        action="store_true",
        help=(
            "railgun G0 recording-invariance gate: compare an observed eager "
            "forward with a recorded one at every --g0-contexts value"
        ),
    )
    parser.add_argument(
        "--g0-contexts",
        type=int,
        nargs="+",
        default=[128, 2048, 4097, 8193],
        help="positions for --g0 (default spans the 2048/4096/8192 host thresholds)",
    )
    parser.add_argument(
        "--dflash-cycle",
        action="store_true",
        help="with --g0: one DFlash acceptance window (draft+verify+commit) instead of plain-AR decode",
    )
    parser.add_argument(
        "--inventory",
        help="railgun-cert recording-inventory json output (required by --g0)",
    )
    parser.add_argument(
        "--g0-program",
        help=(
            "inventory program under test (e.g. h2_gfx1201); its declared pre-program "
            "launches are the only HIP launches allowed outside the recorder funnels. "
            "Omitted: none are allowed"
        ),
    )
    parser.add_argument(
        "--verify-batch",
        type=int,
        default=3,
        help="fixed target verify batch for the DSpark shadow (default: 3)",
    )
    parser.add_argument(
        "--inkling2",
        action="store_true",
        help=(
            "Inkling-2-Mini (arch 24) served-decode route proof: one daemon load per arm "
            "(product-default PM4, HIPFIRE_REPLAY_BACKEND=hip graph, HIPFIRE_GRAPH=0 eager), "
            "arch-24 bench_decode with a logits digest; the digest must be identical across arms "
            "and every timed step must be a replay of the arm's own backend"
        ),
    )
    parser.add_argument(
        "--inkling2-graph-only",
        action="store_true",
        help=(
            "with --inkling2: run only the HIP-graph, unpinned-default (see "
            "--inkling2-default-backend) and eager arms with the same ledger, digest and route "
            "checks (gfx1151, where PM4 is not qualified for Inkling-2; or a PM4 card to "
            "prove its unpinned default). "
            "Not valid without --inkling2."
        ),
    )
    parser.add_argument(
        "--inkling2-default-backend",
        choices=("pm4", "graph", "eager"),
        default="pm4",
        help=(
            "backend the unpinned `default` arm must execute (default: pm4, gfx1201 / "
            "gfx1100). Pass eager on gfx1151, where the HIP graph is armed only by "
            "HIPFIRE_REPLAY_BACKEND=hip."
        ),
    )
    parser.add_argument("--inkling2-contexts", type=int, nargs="+", default=[128, 2048])
    parser.add_argument("--inkling2-iterations", type=int, default=48)
    parser.add_argument("--inkling2-repeats", type=int, default=2)
    args = parser.parse_args()
    if args.inkling2_graph_only and not args.inkling2:
        parser.error("--inkling2-graph-only requires --inkling2")
    global INKLING2_DEFAULT_BACKEND
    INKLING2_DEFAULT_BACKEND = args.inkling2_default_backend
    if args.inkling2 and args.kv_mode is None:
        args.kv_mode = ""
    if args.kv_mode is None:
        args.kv_mode = "bf16" if args.qwen4 else "q8"
    # Qwen4's shadow snapshot reads full_row_units in each tensor's native
    # dtype and compares raw storage bytes. FP8 rows include their scale
    # headers; they do not require a BF16/F32 conversion for parity.
    if args.qwen4 and args.kv_mode not in ("bf16", "fp8"):
        sys.exit(f"--qwen4 requires --kv-mode bf16 or fp8 (got {args.kv_mode})")

    model = Path(args.model).expanduser().resolve()
    daemon_path = Path(args.daemon).expanduser().resolve()
    if not model.is_file():
        sys.exit(f"model not found: {model}")
    if not daemon_path.is_file():
        sys.exit(f"daemon not found: {daemon_path}")
    if args.inkling2:
        run_inkling2(args, model, daemon_path)
        return
    draft = Path(args.draft).expanduser().resolve() if args.draft else None
    if args.dspark_verify_shadow and (draft is None or not draft.is_file()):
        sys.exit("--dspark-verify-shadow requires an existing --draft sidecar")
    if args.dflash_verify_shadow and (draft is None or not draft.is_file()):
        sys.exit("--dflash-verify-shadow requires an existing --draft sidecar")
    if args.dspark_verify_shadow and args.dflash_verify_shadow:
        sys.exit("choose one of --dspark-verify-shadow or --dflash-verify-shadow")
    if args.g0 and (args.dspark_verify_shadow or args.dflash_verify_shadow):
        sys.exit("--g0 is its own mode; use --g0 --dflash-cycle for the DFlash cycle")
    if args.g0 and not args.inventory:
        sys.exit("--g0 requires --inventory (railgun-cert recording-inventory json > FILE)")
    if args.dflash_cycle and not args.g0:
        sys.exit("--dflash-cycle is a --g0 option")
    if args.dflash_cycle and (draft is None or not draft.is_file()):
        sys.exit("--g0 --dflash-cycle requires an existing --draft sidecar")
    if args.dspark_verify_shadow:
        discovered_draft = model.with_name(f"{model.stem}-dspark{model.suffix}").resolve()
        if draft != discovered_draft:
            sys.exit(
                "DeepSeek4 discovers DSpark only as the sibling "
                f"{discovered_draft}; --draft resolved to {draft}"
            )

    if args.qwen4:
        recipe_failures = qwen4_recipe_failures(model)
        if recipe_failures:
            for line in recipe_failures:
                print(f"  FAIL {line}", flush=True)
            sys.exit(f"qwen4 artifact recipe preflight failed for {model}")

    report = {
        "model": str(model),
        "model_bytes": model.stat().st_size,
        "draft": str(draft) if draft is not None else None,
        "draft_bytes": draft.stat().st_size if draft is not None else None,
        "daemon": str(daemon_path),
        "kv_mode": args.kv_mode,
        "kv_v": args.kv_v,
        "kv_backend": args.kv_backend,
        "automatic_clocks_required": True,
        "prefill": {},
        "decode": {},
    }
    # G0 DFlash: the verify HipGraph's launches never reach the recorder
    # funnels, so both arms run the direct verify body.
    extra_env = {"HIPFIRE_VERIFY_GRAPH": "0"} if args.dflash_cycle else None
    daemon = Daemon(daemon_path, Path(args.log), args.timeout, args.kv_mode, extra_env)
    try:
        load_params = {
            **({"max_seq": args.max_seq} if args.max_seq is not None else {}),
            "kv_mode": args.kv_mode,
            "dflash_mode": "on" if (args.dflash_verify_shadow or args.dflash_cycle) else "off",
            "dspark_mode": "on" if args.dspark_verify_shadow else "off",
            "mtp_mode": "off",
            "ngram_draft": False,
            **({"kv_v": args.kv_v} if args.kv_v is not None else {}),
            **({"kv_backend": args.kv_backend} if args.kv_backend is not None else {}),
        }
        # DeepSeek4 discovers `<stem>-dspark.<ext>` itself. Passing the same file
        # through params.draft would incorrectly enter the Qwen DFlash lm_head
        # eligibility gate before architecture dispatch. Qwen DFlash *does*
        # take params.draft.
        load_body = {
            **load_params,
            **({"state_quant": args.state_quant} if args.state_quant else {}),
            **({"draft": str(draft)} if (args.dflash_verify_shadow or args.dflash_cycle) else {}),
        }
        loaded = daemon.request(
            {
                "type": "load",
                "model": str(model),
                "params": load_body,
            }
        )
        report["load_request"] = load_body
        if loaded.get("type") != "loaded":
            raise RuntimeError(f"unexpected load response: {loaded}")
        report["loaded"] = loaded
        print(
            f"loaded arch={loaded.get('arch')} dim={loaded.get('dim')} "
            f"layers={loaded.get('layers')} vocab={loaded.get('vocab')}",
            flush=True,
        )

        if args.g0:
            run_g0(daemon, args, report)
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"report={output} pass={report['pass']}", flush=True)
            if not report["pass"]:
                raise SystemExit("g0 failed; see the report")
            return
        if args.dflash_verify_shadow:
            shadow = daemon.request(
                {
                    "type": "redline_dflash_verify_shadow_pm4",
                    "verify_batch": 16 if args.verify_batch == 3 else args.verify_batch,
                    "iterations": max(args.shadow_iterations, 4),
                    "steady_state_windows": args.dflash_timing_windows,
                }
            )
            report["dflash_verify_shadow"] = shadow
            failures = dflash_shadow_failures(shadow)
            route = shadow.get("route") or {}
            counters = route.get("counters") or {}
            timing = shadow.get("timing") or {}
            print(
                f"dflash-verify-shadow: B={shadow.get('verify_batch')} "
                f"positions={shadow.get('positions')} "
                f"phase={route.get('phase')} "
                f"replays={counters.get('replays')} "
                f"median_delta_ms={timing.get('median_delta_ms')} "
                f"percent_delta={timing.get('percent_delta')} "
                f"p95_delta_ms={timing.get('p95_delta_ms')}",
                flush=True,
            )
            report["pass"] = not failures
            report["dflash_verify_failures"] = failures
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"report={output} pass={report['pass']}", flush=True)
            for line in failures:
                print(f"  FAIL {line}", flush=True)
            if failures:
                raise SystemExit(
                    f"dflash-verify-shadow failed {len(failures)} check(s); see {output}"
                )
            return
        if args.dspark_verify_shadow:
            shadow = daemon.request(
                {
                    "type": "redline_dspark_shadow_pm4",
                    "context_tokens": args.decode_context,
                    "verify_batch": args.verify_batch,
                    "iterations": args.shadow_iterations,
                }
            )
            report["dspark_verify_shadow"] = shadow
            report["pass"] = bool(shadow.get("bit_exact"))
            print(
                f"dspark-verify-shadow: B={args.verify_batch} "
                f"positions={args.shadow_iterations} exact={report['pass']} "
                f"launches={shadow.get('capture', {}).get('launches')} "
                f"hash={shadow.get('capture', {}).get('sequence_hash')}",
                flush=True,
            )
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"report={output} pass={report['pass']}", flush=True)
            if not report["pass"]:
                raise SystemExit(1)
            return

        for tokens in ([] if args.skip_prefill else args.prefill):
            captures = [
                daemon.request(
                    {
                        "type": "bench_prefill",
                        "tokens": tokens,
                        "redline_capture": True,
                    }
                )
                for _ in range(args.capture_repeats)
            ]
            measures = [
                daemon.request({"type": "bench_prefill", "tokens": tokens})
                for _ in range(args.measure_repeats)
            ]
            stable = len({capture_key(row) for row in captures}) == 1
            report["prefill"][str(tokens)] = {
                "captures": captures,
                "sequence_stable": stable,
                "measurement": {
                    "tok_s": summarize([row["tok_s"] for row in measures]),
                    "ms": summarize([row["ms"] for row in measures]),
                    "runs": measures,
                },
            }
            cap = captures[0]["redline_capture"]
            print(
                f"prefill{tokens}: stable={stable} launches={cap['launches']} "
                f"kernels={cap['unique_kernels']} hash={cap['sequence_hash']} "
                f"median={report['prefill'][str(tokens)]['measurement']['tok_s']['median']:.1f} tok/s",
                flush=True,
            )

        captures = [
            daemon.request(
                {
                    "type": "bench_decode",
                    "context_tokens": args.decode_context,
                    "iterations": 1,
                    "redline_capture": True,
                    "redline_detail": True,
                }
            )
            for _ in range(args.capture_repeats)
        ]
        measures = [
            daemon.request(
                {
                    "type": "bench_decode",
                    "context_tokens": args.decode_context,
                    "iterations": args.decode_iterations,
                }
            )
            for _ in range(args.measure_repeats)
        ]
        stable = len({capture_key(row) for row in captures}) == 1
        report["decode"] = {
            "context_tokens": args.decode_context,
            "capture_iterations": 1,
            "captures": captures,
            "sequence_stable": stable,
            "measurement_iterations": args.decode_iterations,
            "measurement": {
                "tok_s": summarize([row["tok_s"] for row in measures]),
                "us_per_token": summarize([row["us_per_token"] for row in measures]),
                "runs": measures,
            },
        }
        cap = captures[0]["redline_capture"]
        print(
            f"decode: stable={stable} launches={cap['launches']} "
            f"kernels={cap['unique_kernels']} hash={cap['sequence_hash']} "
            f"median={report['decode']['measurement']['tok_s']['median']:.1f} tok/s",
            flush=True,
        )
        report["aql_contract_probe"] = daemon.request({"type": "redline_probe_aql"})
        print(
            f"aql-contracts: kernels={report['aql_contract_probe']['kernels']}",
            flush=True,
        )
        if args.profile_prefix_step is not None:
            report["pm4_prefix_profile"] = daemon.request(
                {
                    "type": "redline_pm4_prefix_profile",
                    "context_tokens": args.decode_context,
                    "step": args.profile_prefix_step,
                    "repeats": args.profile_prefix_repeats,
                    "steady_state": args.profile_prefix_steady_state,
                    **(
                        {"start": args.profile_prefix_start}
                        if args.profile_prefix_start is not None
                        else {}
                    ),
                }
            )
            print(
                f"pm4-prefix-profile: rows={len(report['pm4_prefix_profile']['rows'])} "
                f"repeats={args.profile_prefix_repeats} "
                f"steady_state={args.profile_prefix_steady_state}",
                flush=True,
            )
        if args.prefix is None:
            report["aql_shadow"] = daemon.request(
                {
                    "type": "redline_shadow_pm4" if args.pm4 else "redline_shadow_aql",
                    "context_tokens": args.decode_context,
                    "iterations": args.shadow_iterations,
                    "position_step": args.shadow_position_step,
                    "replay_only": args.shadow_replay_only,
                }
            )
            shadow = report["aql_shadow"]
            if args.shadow_replay_only:
                shadow_pass = bool(shadow.get("replay_only"))
                print(
                    f"shadow: backend=pm4_ib replay_only=true "
                    f"iterations={shadow.get('iterations')} "
                    f"position_step={shadow.get('position_step')} "
                    f"queue_id={shadow.get('queue_id')} "
                    f"host_us={shadow.get('aql_host_us'):.1f}",
                    flush=True,
                )
            elif args.qwen4:
                failures = qwen4_shadow_failures(shadow)
                report["qwen4_shadow_failures"] = failures
                shadow_pass = not failures
                positions = [w.get("position") for w in (shadow.get("parity") or {}).get("windows", [])]
                print(
                    f"qwen4-shadow: positions={positions} "
                    f"bit_exact={shadow.get('bit_exact')} "
                    f"blob_bit_exact={shadow.get('blob_bit_exact')} "
                    f"state_bytes={shadow.get('state_bytes_compared_per_position')} "
                    f"failures={failures}",
                    flush=True,
                )
            else:
                frame_values = [
                    shadow.get(arm, {}).get("gdn_frame")
                    for arm in ("hip", "aql", "blob")
                ]
                frame_present = any(frame is not None for frame in frame_values)
                frame_exact = not frame_present or (
                    all(frame is not None for frame in frame_values)
                    and frame_values[0] == frame_values[1] == frame_values[2]
                )
                shadow["gdn_frame_exact"] = frame_exact
                shadow_pass = (
                    bool(shadow["bit_exact"])
                    and bool(shadow["blob_bit_exact"])
                    and frame_exact
                )
                backend = "pm4_ib" if args.pm4 else "aql_packets"
                replay_us = report["aql_shadow"]["aql_host_us"]
                hip_us = report["aql_shadow"]["hip_host_us"]
                # The daemon field is named `aql_host_us` for both transports;
                # label it by the backend that actually ran so a PM4 run never
                # reads as an AQL number.
                print(
                    f"shadow: backend={backend} "
                    f"exact={shadow_pass} gdn_frame_exact={frame_exact} "
                    f"{backend}={replay_us:.1f}us "
                    f"hip={hip_us:.1f}us "
                    f"delta={(replay_us / hip_us - 1.0) * 100.0:+.2f}%",
                    flush=True,
                )
        else:
            report["prefix_shadow"] = daemon.request(
                {
                    "type": "redline_prefix_shadow",
                    "context_tokens": args.decode_context,
                    "prefix": args.prefix,
                    "pm4": args.pm4,
                }
            )
            shadow_pass = report["prefix_shadow"]["equal"]
            print(
                f"prefix-shadow: backend={'pm4_ib' if args.pm4 else 'aql_packets'} "
                f"prefix={args.prefix} exact={shadow_pass} "
                f"differing={report['prefix_shadow']['differing']}",
                flush=True,
            )

        report["pass"] = all(
            row["sequence_stable"] for row in report["prefill"].values()
        ) and report["decode"]["sequence_stable"] \
            and report["aql_contract_probe"]["kernels"] > 0 \
            and shadow_pass
    finally:
        daemon.close()

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"report={output} pass={report['pass']}", flush=True)
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
