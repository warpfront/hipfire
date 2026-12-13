#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
"""Planted tests of the V2 ISA class check (g4-isa-class.py). CPU only; no ROCm needed.

The scanner is exercised on synthetic disassembly of a pair-object kernel, and the whole tool end to end through a
fake `llvm-objdump` (LLVM_OBJDUMP) that prints the planted disassembly: the allowlisted `s_set_inst_prefetch_distance`
passes, and each of `s_dcache_inv`, `s_prefetch_data`, `s_prefetch_inst`, a data prefetch, a scalar store and a store
with a cache-policy operand fails.

    python3 scripts/railgun/test_g4_isa_class.py
"""
import importlib.util
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "g4-isa-class.py")


def load(objdump=None):
    if objdump:
        os.environ["LLVM_OBJDUMP"] = objdump
    spec = importlib.util.spec_from_file_location("isa_class", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# A merge_pos-shaped pair-object kernel body (gfx11 syntax as llvm-objdump prints it), with the compiler's loop-alignment
# instruction-prefetch configuration around the loop and a plain scalar-cache read of producer data.
CLEAN = """
0000000000005000 <inkling2_attn_fa2_merge_pos_gfx11>:
\ts_load_b128 s[4:7], s[0:1], 0x0                           // 000000005000: F4080100 F8000000
\ts_waitcnt lgkmcnt(0)                                      // 000000005008: BF89FC07
\ts_load_b64 s[8:9], s[2:3], 0x10                           // 00000000500C: F4040201 F8000010
\ts_set_inst_prefetch_distance 0x1                          // 000000005074: BF840001
\tglobal_load_b32 v1, v0, s[4:5]                            // 000000005078: DC520000 01040001
\tglobal_store_b32 v0, v1, s[6:7]                           // 00000000507C: DC6A0000 00060100
\ts_set_inst_prefetch_distance 0x2                          // 000000005154: BF840002
\ts_endpgm                                                  // 000000005158: BFB00000
"""


def plant(line):
    """CLEAN with `line` inserted before s_endpgm."""
    return CLEAN.replace("\ts_endpgm", "\t" + line + "\n\ts_endpgm")


def scan_text(mod, text):
    rows, flags = [], []
    mod.scan(text, re.compile("."), "obj", "sha", rows, flags)
    return rows, flags


class Scanner(unittest.TestCase):
    def setUp(self):
        self.mod = load()

    def test_the_allowlisted_op_passes_and_is_counted(self):
        rows, flags = scan_text(self.mod, CLEAN)
        self.assertEqual(flags, [])
        self.assertEqual(rows[0]["inst_prefetch_cfg"], 2)
        self.assertEqual(rows[0]["prefetch"] + rows[0]["prefetch_inst"] + rows[0]["dcache"], 0)

    def test_planted_cache_control_ops_fail(self):
        cases = {
            "s_dcache_inv": "s_dcache",
            "s_dcache_wb": "s_dcache",
            "s_prefetch_data s[4:5], 0x0, null, 0": "prefetch",
            "s_prefetch_data_pc_rel 0x40, null, 0": "prefetch",
            "global_prefetch_b8 v0, s[4:5]": "prefetch",
            "s_prefetch_inst s[4:5], 0x0, null, 0": "prefetch-inst",
            "s_prefetch_inst_pc_rel 0x40, null, 0": "prefetch-inst",
            "s_store_dword s4, s[0:1], 0x0": "scalar-store",
            "s_buffer_store_dword s4, s[0:3], 0x0": "scalar-store",
            "global_store_b32 v0, v1, s[6:7] glc": "store-policy",
            "global_store_b32 v0, v1, s[6:7] slc": "store-policy",
            "global_store_b32 v0, v1, s[6:7] dlc": "store-policy",
            "global_store_b32 v0, v1, s[6:7] scope:SCOPE_SYS": "store-policy",
            "global_store_b32 v0, v1, s[6:7] th:TH_STORE_NT": "store-policy",
        }
        for line, kind in cases.items():
            rows, flags = scan_text(self.mod, plant(line))
            self.assertEqual([f[1] for f in flags], [kind], line)

    def test_matching_is_exact_on_the_mnemonic(self):
        # a lookalike mnemonic is not the allowlisted one; a kernel or operand name containing `prefetch` is not an op
        rows, flags = scan_text(self.mod, plant("s_set_inst_prefetch_distance_x 0x1"))
        self.assertEqual([f[1] for f in flags], ["prefetch"])
        text = CLEAN.replace("inkling2_attn_fa2_merge_pos_gfx11", "prefetch_like_kernel")
        rows, flags = scan_text(self.mod, text.replace("0x10 ", "0x10 // prefetch note "))
        self.assertEqual(flags, [])

    def test_an_unflagged_store_and_scalar_loads_are_not_flags(self):
        rows, flags = scan_text(self.mod, plant("global_store_b32 v0, v1, s[6:7] offset:4"))
        self.assertEqual(flags, [])
        self.assertEqual(rows[0]["stores"], {"global_store_b32": 2})
        self.assertEqual(rows[0]["first_base"], "s[0:1]")
        self.assertIn("s[2:3]", rows[0]["sloads"])


class EndToEnd(unittest.TestCase):
    """The tool as a process, through a fake llvm-objdump that prints the planted disassembly."""

    def run_tool(self, disasm):
        with tempfile.TemporaryDirectory(dir=HERE, prefix=".isa-test-") as d:
            fake = os.path.join(d, "fake-objdump")
            text = os.path.join(d, "disasm.txt")
            open(text, "w").write(disasm)
            open(fake, "w").write(f'#!/bin/sh\ncat "{text}"\n')
            os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
            objs = os.path.join(d, "objs")
            os.makedirs(objs)
            open(os.path.join(objs, "pair.hsaco"), "wb").write(b"\x7fELF" + bytes(60))
            env = dict(os.environ, LLVM_OBJDUMP=fake)
            r = subprocess.run(
                [sys.executable, SCRIPT, "--objects", objs, "--arch", "gfx1100", "--out", os.path.join(d, "out")],
                capture_output=True, text=True, env=env,
            )
            flags = open(os.path.join(d, "out", "gfx1100.isa-class.flags.tsv")).read()
            return r.returncode, r.stdout, flags

    def test_clean_pair_object_with_the_allowlisted_op_passes(self):
        rc, out, flags = self.run_tool(CLEAN)
        self.assertEqual(rc, 0, out)
        self.assertIn("2 allowlisted s_set_inst_prefetch_distance", out)

    def test_s_dcache_inv_in_a_pair_object_fails(self):
        rc, out, flags = self.run_tool(plant("s_dcache_inv"))
        self.assertEqual(rc, 1, out)
        self.assertIn("inkling2_attn_fa2_merge_pos_gfx11\ts_dcache\t", flags)

    def test_s_prefetch_data_in_a_pair_object_fails(self):
        rc, out, flags = self.run_tool(plant("s_prefetch_data s[4:5], 0x0, null, 0"))
        self.assertEqual(rc, 1, out)
        self.assertIn("inkling2_attn_fa2_merge_pos_gfx11\tprefetch\t", flags)

    def test_the_allowlist_does_not_hide_a_planted_op_next_to_it(self):
        rc, out, flags = self.run_tool(plant("s_prefetch_inst s[4:5], 0x0, null, 0"))
        self.assertEqual(rc, 1, out)
        self.assertIn("prefetch-inst", flags)


if __name__ == "__main__":
    unittest.main()
