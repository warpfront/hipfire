#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare LFM3-VL on the two loops. Run with PYTHONPATH=scripts on gfx1151."""
import base64
import json
import struct
import sys
import tempfile
import zlib
from pathlib import Path

from engine_loop_ab import Daemon, arm_env, chat_start, greedy, tool_call_checks


def solid_png_b64(width, height):
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xffffffff)

    scanline = b"\0" + bytes((220, 80, 40)) * width
    raw = scanline * height
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw))
           + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


def run(daemon, model, image, other, out, loop, tool):
    image_b64 = base64.b64encode(Path(image).read_bytes()).decode("ascii")
    other_b64 = base64.b64encode(Path(other).read_bytes()).decode("ascii")
    with tempfile.TemporaryDirectory() as home:
        env = dict(arm_env({}, loop), HIPFIRE_HOME=home)
        env.pop("HIPFIRE_VL_MAX_PIXELS", None)
        d = Daemon(daemon, env, out / loop, 180)
        rows = {}

        def turn(name, question, payload=image_b64, abort=None, **kw):
            req = greedy(question, 256, thinking_enabled=False, repeat_penalty=1.0, **kw)
            if payload is not None:
                req["images_base64"] = [payload]
            row = d.generate(name, req, abort_at_token=abort)
            done = row["done"]
            print(loop, name, done, row["sha"], flush=True)
            assert row["type"] == "done" and done["loop"] == loop and not done.get("fallback")
            if abort:
                assert done["finish_reason"] == "aborted" and row["abort_send_ms"] is not None
            else:
                assert done["finish_reason"] in ("stop", "length", "tool_calls")
                assert len(row["ids"]) == done["tokens"] > 0
                rows[name] = row
            return row

        try:
            print(d.load(model, {"max_seq": 4096}), flush=True)
            question = "Describe the picture in one short English sentence."
            history = chat_start({"chat_system": True}, "VL")
            first_messages = history + [{"role": "user", "content": "\ufffc\n" + question}]
            first = turn("first", question, messages=first_messages)
            if loop == "engine":
                prefill = first["done"]["prefill_tokens"]
                assert type(prefill) is int and 0 < prefill < 4096
                exact = d.generate(
                    "exact_fit",
                    greedy(question, 4096 - prefill, images_base64=[image_b64],
                           thinking_enabled=False, repeat_penalty=1.0, messages=first_messages),
                )
                done = exact["done"]
                print(loop, "exact_fit", done, exact["sha"], flush=True)
                assert exact["type"] == "done" and done["loop"] == "legacy" and done.get("fallback")
                assert done["finish_reason"] == "stop"
                assert signature(exact) == signature(first)

            turn("text_then_image", question,
                 messages=history + [{"role": "user", "content": question + "\ufffc"}])
            continued = turn("history", question, messages=history + [
                {"role": "user", "content": question},
                {"role": "assistant", "content": first["text"]},
                {"role": "user", "content": "\ufffc\n" + question}])
            if loop == "engine":
                assert continued["done"]["cached_tokens"] >= 256
            earlier = first_messages + [
                {"role": "assistant", "content": first["text"]},
                {"role": "user", "content": "What else can you say about the picture?"}]
            turn("earlier_turn", earlier[-1]["content"], messages=earlier)
            turn("unmarked", question, messages=history + [{"role": "user", "content": question}])
            turn("thin_default", question, payload=solid_png_b64(1, 20000),
                 messages=history + [{"role": "user", "content": "\ufffc\n" + question}])
            long = "Describe the image. " + "Use clear, precise language. " * 60
            turn("prefix", long)
            reused = turn("extension", long + " Include the colors.")
            changed = turn("changed", long + " Include the colors.", other_b64)
            if loop == "engine":
                assert reused["done"]["cached_tokens"] >= 256
                assert changed["done"]["cached_tokens"] < 256
            assert changed["ids"] != reused["ids"], "images must distinguish the two answers"
            turn("cancel", long, abort=2)
            turn("retry", long)
            turn("tool", tool["prompt"], tools=tool["tools"])
            text_history = history + [
                {"role": "user", "content": "I have a question without an image."},
                {"role": "assistant", "content": "Go ahead."},
                {"role": "user", "content": tool["prompt"]}]
            turn("text_history_tool", tool["prompt"], payload=None,
                 messages=text_history, tools=tool["tools"])
            return rows
        finally:
            assert d.close() == 0


def run_resize_cap(daemon, model, out, loop):
    with tempfile.TemporaryDirectory() as home:
        env = dict(arm_env({}, loop), HIPFIRE_HOME=home, HIPFIRE_VL_MAX_PIXELS="65536")
        d = Daemon(daemon, env, out / f"{loop}-resize-65536", 180)
        try:
            print(d.load(model, {"max_seq": 4096}), flush=True)
            question = "Describe the picture in one short English sentence."
            messages = chat_start({"chat_system": True}, "VL") + [
                {"role": "user", "content": "\ufffc\n" + question}]
            row = d.generate(
                "resize_100x200",
                greedy(question, 256, images_base64=[solid_png_b64(100, 200)],
                       thinking_enabled=False, repeat_penalty=1.0, messages=messages),
            )
            done = row["done"]
            print(loop, "resize_100x200", done, row["sha"], flush=True)
            assert row["type"] == "done" and done["loop"] == loop and not done.get("fallback")
            assert done["finish_reason"] in ("stop", "length")
            assert len(row["ids"]) == done["tokens"] > 0
            return row
        finally:
            assert d.close() == 0


def signature(row):
    return row["ids"], row["text"], row["done"]["finish_reason"], row.get("calls")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled.")
    daemon, model, image, other, directory = sys.argv[1:]
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    route = json.loads((Path(__file__).resolve().parents[2] / "benchmarks/engine-loop-ab/lfm3.json").read_text())
    arms = {}
    for loop in ("legacy", "engine"):
        arms[loop] = run(daemon, model, image, other, out, loop, route["tool_call"])
        arms[loop]["resize_100x200"] = run_resize_cap(daemon, model, out, loop)
    for name in ("tool", "text_history_tool"):
        check = tool_call_checks({k: {"tool_call": [v[name]]} for k, v in arms.items()}, route)
        assert check["ok"], check
    for name, row in arms["legacy"].items():
        assert signature(row) == signature(arms["engine"][name]), name
    assert signature(arms["engine"]["prefix"]) == signature(arms["engine"]["retry"])


